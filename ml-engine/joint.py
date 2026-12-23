"""Joint attention and CTC beam search for a single visual utterance.

The attention decoder proposes likely characters at each output position.
CTC evaluates how much probability remains for any timing alignment starting
with those characters. Only completed paths use the exact sequence score.
"""

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

    from cnvsr import CNVSR


@dataclass(frozen=True)
class JointCandidate:
    ids: tuple[int, ...]
    score: float
    ctc_score: float
    attention_score: float


def _advance(
    previous: np.ndarray, emitted: np.ndarray, blank: np.ndarray, step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CTC masses of retained paths ending in blank / non-blank.

    Column j means j frames consumed. The earliest possible final character
    requires at least one frame for each character before it.
    """
    n, frames = emitted.shape
    end_blank = np.full((n, frames + 1), -np.inf)
    end_char = np.full_like(end_blank, -np.inf)
    # Factor the product of emissions out of the forward sum. Two scans
    # replace a Python loop over frames. Exact zeros require the recurrence
    # below, since subtracting two -inf prefix sums would produce NaN.
    if np.isfinite(emitted).all() and np.isfinite(blank).all():
        for prior, output, scores in (
            (previous, end_char, emitted), (end_char, end_blank, blank[None]),
        ):
            cumulative = np.cumsum(scores[:, step:], axis=1, dtype=np.float64)
            terms = prior[:, step:frames].astype(np.float64, copy=True)
            terms[:, 1:] -= cumulative[:, :-1]
            output[:, step + 1:] = np.logaddexp.accumulate(terms, axis=1) + cumulative
        return end_blank, end_char
    for j in range(step, frames):
        end_blank[:, j + 1] = np.logaddexp(end_blank[:, j], end_char[:, j]) + blank[j]
        end_char[:, j + 1] = np.logaddexp(end_char[:, j], previous[:, j]) + emitted[:, j]
    return end_blank, end_char


def joint_search(
    model: "CNVSR",
    log_probs: np.ndarray,
    features: "Tensor",
    beam_size: int = 8,
    ctc_weight: float = 0.3,
    *, cancel=None, proposals: int | None = None, trace: list | None = None,
) -> list[JointCandidate]:
    """Return highest-scoring completed paths, possibly including silence.

    Token IDs follow CNVSRC conventions (0 blank, 1 unknown, last SOS/EOS).
    No external text, lexicon or list of allowed sentences is consulted.
    Offline diagnostics may vary the per-parent proposal limit and retain
    the search trace. The normal path never constructs the trace.
    """
    if not 0 < ctc_weight < 1 or beam_size < 1:
        raise ValueError("Expected 0 < ctc_weight < 1 and beam_size >= 1")
    if log_probs.ndim != 2 or not len(log_probs) or log_probs.shape[1] < 4:
        raise ValueError("Expected nonempty [time,vocabulary] CTC log probabilities")
    frames, vocab = log_probs.shape
    eos = vocab - 1
    # Reserve blank, unknown, EOS. EOS is evaluated separately for every path.
    proposal_count = min(eos - 2, max(12, 3 * beam_size // 2))
    if proposals is not None:
        if proposals < 1:
            raise ValueError("Expected a positive proposal count")
        proposal_count = min(eos - 2, proposals)
    prefixes = np.array([[eos]], dtype=np.int64)
    attention = np.zeros(1)
    blank = log_probs[:, 0]
    end_blank = np.r_[0.0, blank.cumsum(dtype=np.float64)][None, :]
    end_char = np.full_like(end_blank, -np.inf)
    finished: list[JointCandidate] = []
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消临时识别")
    prepare = getattr(model, "prepare_decoder", None)
    next_logits = prepare(features) if prepare else partial(model.next_log_probs, features)
    for step in range(frames + 1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("已取消临时识别")
        predictions = next_logits(prefixes)
        exact = np.logaddexp(end_blank, end_char)
        for ids, ctc, att in zip(prefixes, exact[:, -1], attention + predictions[:, eos]):
            score = ctc_weight * ctc + (1 - ctc_weight) * att
            if np.isfinite(score):
                finished.append(JointCandidate(
                    tuple(ids[1:].tolist()), float(score), float(ctc), float(att)
                ))
        finished.sort(key=lambda item: item.score, reverse=True)
        del finished[beam_size:]
        if trace is not None:
            trace.append({
                "active": prefixes[:, 1:].tolist(),
                "eos": predictions[:, eos].tolist(),
                "completed": [list(c.ids) for c in finished],
                "stop": "frames" if step == frames else None,
            })
        if step == frames:
            break

        # For each possible next token, sum disjoint events where its first
        # emission occurs at frame j. Repeated characters require a blank.
        ranked = np.argpartition(-predictions[:, 2:eos], proposal_count - 1, axis=1)
        choices = ranked[:, :proposal_count] + 2
        if trace is not None:
            trace[-1]["choices"] = choices.tolist()
        new_attention = attention[:, None] + np.take_along_axis(predictions, choices, axis=1)
        repeats = choices == prefixes[:, -1:]
        previous = np.where(repeats[:, :, None], end_blank[:, None, :-1], exact[:, None, :-1])
        emitted = log_probs.T[choices]
        prefix_ctc = np.logaddexp.reduce(previous + emitted, axis=2)
        bounds = ctc_weight * prefix_ctc + (1 - ctc_weight) * new_attention
        # Adding any suffix can only reduce this joint log probability.
        if len(finished) == beam_size and bounds.max() <= finished[-1].score:
            if trace is not None:
                trace[-1]["stop"] = "bound"
            break
        top = np.argsort(-bounds, axis=None)[:beam_size]
        top = top[np.isfinite(bounds.ravel()[top])]
        if not len(top):
            if trace is not None:
                trace[-1]["stop"] = "empty"
            break
        row, col = np.unravel_index(top, bounds.shape)
        prefixes = np.column_stack((prefixes[row], choices[row, col]))
        attention = new_attention[row, col]
        end_blank, end_char = _advance(previous[row, col], emitted[row, col], blank, step)
    return finished
