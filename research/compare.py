"""Opt-in local research. Do not import or activate a user profile. Report only aggregate metrics."""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("Run with python -I from ml-engine. See README.md.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-engine"))

import calibrate
import numpy as np
import reader
from consensus import distance
from geometry import INNER_SPAN
from motion_profile import MODES, fit
from motion_take import read_motion_clip
from pypinyin import Style, lazy_pinyin
from setup_models import DATA


def panel(folder):
    manifest = folder / "score.json"
    if folder.resolve() != folder or manifest.is_symlink():
        raise ValueError("Expected local holdout files")
    spec = json.loads(manifest.read_bytes())
    if (
        not isinstance(spec, dict)
        or set(spec) != {"purpose", "takes"}
        or spec["purpose"] != "evaluation-only"
        or not isinstance(spec["takes"], list)
        or not 1 <= len(spec["takes"]) <= 64
    ):
        raise ValueError("Use an evaluation-only manifest with 1–64 takes")
    for i, row in enumerate(spec["takes"], 1):
        if (
            not isinstance(row, dict)
            or set(row) != {"file", "text"}
            or not isinstance(row["text"], str)
            or not re.fullmatch("[一-鿿]{1,64}", row["text"])
            or not isinstance(row["file"], str)
            or not re.fullmatch(r"[^/\\\x00]+\.(si02|h5)", row["file"])
        ):
            raise ValueError(f"Check holdout record #{i}")
        path = folder / row["file"]
        if (
            path.is_symlink()
            or path.name.endswith(".part.h5")
            or not path.is_file()
            or path.stat().st_size > 300_000_000
        ):
            raise ValueError(f"Missing, linked or incomplete holdout record #{i}")
        yield read_motion_clip(path, cheek_span=INNER_SPAN), row["text"]


def distinct(train, test):
    # Detect renamed or re-wrapped clips by their aligned mouth images.
    seen = set()
    trained = {label for _, label in train}
    for clip, _ in train + test:
        key = hashlib.sha256(clip.mouth.tobytes()).digest()
        if key in seen:
            raise ValueError("Repeated mouth sequence")
        seen.add(key)
    if not test or trained.intersection(label for _, label in test):
        raise ValueError("Use a separate set of new sentences")


def streams(text):
    yield text
    for style in (Style.NORMAL, Style.INITIALS, Style.FINALS):
        yield tuple(
            lazy_pinyin(char, style=style, strict=True)[0] or "∅" for char in text
        )


def report(refs, entries):
    if not refs or len(refs) != len(entries) or not all(refs):
        raise ValueError("Every take needs one score")
    count = sum(map(len, refs))
    errors = [0] * 4
    exact = top3 = pooled = empty = scored = 0
    times = []
    for ref, (choices, pool, lm, ms) in zip(refs, entries, strict=True):
        first = choices[0] if choices else ""
        if (
            not set(choices) <= set(pool)
            or len(choices) > 3
            or not 0 < ms < float("inf")
        ):
            raise ValueError("Invalid timing or choices")
        for i, (a, b) in enumerate(zip(streams(ref), streams(first), strict=True)):
            errors[i] += distance(a, b)
        exact += ref == first
        top3 += ref in choices
        pooled += ref in pool
        empty += not first
        scored += lm
        times.append(ms)
    return {
        "n": len(refs),
        "characters": count,
        "empty": empty,
        "error_percent": dict(
            zip(
                ("han", "pinyin", "initial", "final"),
                [round(x * 100 / count, 2) for x in errors],
                strict=True,
            )
        ),
        "exact": exact,
        "top3": top3,
        "pool": pooled,
        "lm_calls": scored,
        "inference_ms_p50_p95": np.percentile(times, [50, 95], method="inverted_cdf")
        .round(2)
        .tolist(),
    }


def compare(model, lm, profile, clips):
    modes = ("standard", *MODES) if profile is not None else ("standard",)
    out = defaultdict(list)
    for i, clip in enumerate(clips):
        j = i % len(modes)
        for mode in modes[j:] + modes[:j]:
            base = mode == "standard"
            start = perf_counter()
            paths = reader.visual(
                model,
                clip.mouth,
                geometry=clip.geometry,
                profile=None if base else profile,
                mode="full" if base else mode,
                seed=413 + i,
            )
            elapsed = perf_counter() - start
            if base:
                start = perf_counter()
                plain = reader.select(paths, model.tokens, None)
                out["visual"].append(
                    (*plain, (elapsed + perf_counter() - start) * 1000)
                )
            start = perf_counter()
            selected = reader.select(paths, model.tokens, lm)
            out[mode].append((*selected, (elapsed + perf_counter() - start) * 1000))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--with-training",
        action="store_true",
        help="Fit only the separate enrollment set in memory for this comparison",
    )
    args = cli.parse_args()
    train = list(calibrate.load_training()) if args.with_training else []
    test = list(panel(DATA / "holdout"))
    distinct(train, test)
    model, lm = reader.load()
    profile = fit(model, train)[0] if train else None
    predictions = compare(model, lm, profile, [clip for clip, _ in test])
    refs = [label for _, label in test]
    print(json.dumps({k: report(refs, v) for k, v in predictions.items()}, indent=2))


if __name__ == "__main__":
    main()
