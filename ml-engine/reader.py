"""No enrollment. Only images from this utterance may propose text."""

import re
from dataclasses import replace
from math import sqrt

import cv2
import numpy as np
import torch
from causal_rank import MAX_CHARS, MAX_MASKS, SentenceScorer, context_batch
from cnvsr import CNVSR, WIDTH
from consensus import minimum_risk
from motion_profile import observations
from proposal import propose
from setup_models import ASSETS, CAUSAL, CHECKPOINTS, MODEL, verified
from spatial_prefix import crops


def load(device="auto"):
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    for name in (MODEL, "char_units.txt"):
        if not verified(CHECKPOINTS / name, ASSETS[name][0]):
            raise FileNotFoundError("Missing visual assets. See README.md.")
    model = CNVSR(CHECKPOINTS / MODEL, CHECKPOINTS / "char_units.txt", device)
    context = SentenceScorer(device) if CAUSAL.is_dir() else None
    return model, context


def check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError


def select(paths, tokens, context, cancel=None):
    """Allow a single batch of LM scores, bounded by the existing visual pool."""
    check(cancel)
    if not paths or not paths[0].ids:
        return [], [], False
    texts = {}
    for path in paths:
        text = "".join(tokens[t] for t in path.ids)
        if re.fullmatch(r"[一-鿿]{1,128}", text):
            texts.setdefault(text, path)
    if not texts:
        return [], [], False
    pool = list(texts.values())[:24]
    names = list(texts)[:24]
    used = (
        context is not None
        and len(names) > 1
        and max(map(len, names)) <= MAX_CHARS
        and sum(map(len, names)) <= MAX_MASKS
    )
    if used:
        ranked = context_batch(pool, names, context, cancel=cancel)
        pool = sorted(ranked, key=lambda p: -p.score)
    check(cancel)
    top = ["".join(tokens[i] for i in p.ids) for p in minimum_risk(pool)[:3]]
    return top, names, used


@torch.inference_mode()
def visual(
    model, mouth, cancel=None, *, profile=None, geometry=None, mode="full", seed=0
):
    """Native, wide and horizontally flipped tight crop. A missing motion profile means no adaptation."""
    if mouth.dtype != np.uint8 or not 1 <= len(mouth) <= 450:
        raise ValueError("Expected a single segment of aligned grayscale mouth frames")
    signals = (
        observations(geometry, mode, seed)
        if profile is not None and geometry is not None
        else None
    )
    streams = []
    for view in crops(mouth):
        check(cancel)
        cells = model.visual_cells(view)
        x = model._linear("encoder.embed.0", cells.mean(-1)) * sqrt(WIDTH)
        if signals is not None:
            x = profile.apply(x, signals)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    logp = model._linear("ctc.ctc_lo", features).log_softmax(-1).cpu().numpy()
    if not np.isfinite(logp).all():
        raise ArithmeticError("Non-finite visual scores")
    paths = propose(
        model,
        logp,
        features,
        width=8,
        weights=(0.30, 0.55, 0.12),
        cancel=cancel,
        incremental=True,
    )
    if not paths or not paths[0].ids:
        return []
    check(cancel)
    reverse = model.rescore(features, [x.ids for x in paths], reverse=True)
    if not np.isfinite(reverse).all():
        raise ArithmeticError("Non-finite reverse scores")
    reranked = [
        replace(
            path,
            score=0.30 * path.ctc_score + 0.35 * (path.attention_score + float(back)),
        )
        for path, back in zip(paths, reverse, strict=True)
    ]
    return sorted(reranked, key=lambda p: -p.score)


def read(model, mouth, context=None, cancel=None, **kwargs):
    return select(visual(model, mouth, cancel, **kwargs), model.tokens, context, cancel)
