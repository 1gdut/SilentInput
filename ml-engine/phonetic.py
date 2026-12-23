"""Joint search over Chinese characters and their untoned Mandarin readings.

CTC collapses repeats in the original alphabet before projection to pinyin.
This order matters. Adjacent different characters with the same reading can
both be emitted without an intervening blank. A repeated character cannot.
The attention decoder always sees its actual character prefix.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from pypinyin import Style, lazy_pinyin

from joint import JointCandidate, _advance

if TYPE_CHECKING:
    from torch import Tensor

    from cnvsr import CNVSR


@lru_cache(maxsize=4)
def _readings(characters: tuple[str, ...]) -> np.ndarray:
    # Match the diagnostic convention in evidence.py. Polyphonic characters
    # use their default dictionary reading, independent of any transcript.
    names = [lazy_pinyin(c, style=Style.NORMAL)[0] for c in characters]
    return np.unique(names, return_inverse=True)[1]


def _sum_by_reading(probabilities: np.ndarray, readings: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(readings, weights=row) for row in probabilities])


def _members(readings: np.ndarray) -> np.ndarray:
    """Map each reading to a list of local character columns, padded by -1."""
    counts = np.bincount(readings)
    result = np.full((len(counts), counts.max()), -1, dtype=np.int64)
    for i, count in enumerate(counts):
        result[i, :count] = np.flatnonzero(readings == i)
    return result


class CTCPaths:
    """CTC forward probabilities for a beam, grouped by character or reading.

    Each row is a prefix. total[b,t] sums all exact alignments ending after t
    frames. For a common final reading, keep separate states for every possible
    last character until the next transition has been scored.
    """

    def __init__(self, blank: np.ndarray, letters: np.ndarray, readings: np.ndarray | None = None):
        self.blank = blank
        # Column -1 is padding for readings with fewer than the maximum members.
        self.letters = np.pad(letters, ((0, 0), (0, 1)), constant_values=-np.inf)
        self.mass = np.exp(letters)
        if readings is None:
            self.members = np.arange(letters.shape[1])[:, None]
        else:
            self.members = _members(readings)
            self.mass = _sum_by_reading(self.mass, readings)
        self.total = np.r_[0.0, blank.cumsum(dtype=np.float64)][None, :]
        self.last = None

    def bounds(self) -> np.ndarray:
        """Log mass of all paths starting with each possible one-unit extension."""
        prior = self.total[:, :-1]
        shift = prior.max(axis=1, keepdims=True)
        shift[~np.isfinite(shift)] = 0.0
        # Sum disjoint first-emission events across time. Scaling the rows
        # allows a single matrix multiply over the whole vocabulary.
        with np.errstate(divide="ignore"):
            result = np.log(np.exp(prior - shift) @ self.mass) + shift
        if self.last is not None:
            # Only the last group can contain the previous character.
            repeat = np.logaddexp.reduce(self.allowed + self.emissions, axis=(1, 2))
            result[np.arange(len(prior)), self.last] = repeat
        return result

    def advance(self, rows: np.ndarray, labels: np.ndarray, step: int) -> None:
        """Carry the selected prefixes into the next step of the beam."""
        columns = self.members[labels]
        width = int((columns >= 0).sum(axis=1).max())
        emissions = self.letters.T[columns[:, :width]]
        starts = np.broadcast_to(self.total[rows, None, :-1], emissions.shape).copy()
        if self.last is not None:
            same = labels == self.last[rows]
            overlap = min(width, self.allowed.shape[1])
            starts[same, :overlap] = self.allowed[rows[same], :overlap]

        # An exact path has a unique last emitted character. Advance each
        # alternative separately, then sum those mutually exclusive paths.
        shape = (-1, len(self.blank))
        silence, active = _advance(starts.reshape(shape), emissions.reshape(shape), self.blank, step)
        silence = np.logaddexp.reduce(silence.reshape(len(rows), width, -1), axis=1, keepdims=True)
        active = active.reshape(len(rows), width, -1)
        self.total = np.logaddexp(silence[:, 0], np.logaddexp.reduce(active, axis=1))

        # allowed[b,k,t] excludes alignments ending in the exact character k.
        # Prefix and suffix sums avoid subtracting nearly equal probabilities.
        self.allowed = np.broadcast_to(silence[:, :, :-1], emissions.shape).copy()
        if width > 1:
            left = np.logaddexp.accumulate(active[:, :-1, :-1], axis=1)
            right = np.logaddexp.accumulate(active[:, :0:-1, :-1], axis=1)[:, ::-1]
            self.allowed[:, 1:] = np.logaddexp(self.allowed[:, 1:], left)
            self.allowed[:, :-1] = np.logaddexp(self.allowed[:, :-1], right)
        self.last = labels
        self.emissions = emissions


def _score(char_ctc, syllable_ctc, char_attention, syllable_attention):
    # Keep the baseline's 30% CTC and 70% attention weight. Require direct
    # character evidence even when a homophone is a strong visual match.
    return 0.10 * char_ctc + 0.20 * syllable_ctc + 0.35 * (char_attention + syllable_attention)


def phonetic_search(
    model: "CNVSR",
    logp: np.ndarray,
    features: "Tensor",
    beam_size: int = 8,
) -> list[JointCandidate]:
    """Search all supported characters using CTC and attention at two levels.

    The returned score mixes four log probabilities. ctc_score and
    attention_score remain the raw character-level scores, including EOS for
    attention. No prompt, phrase list, external language model or audio input.
    """
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    if logp.ndim != 2 or not len(logp) or logp.shape[1] < 4 or logp.shape[1] != len(model.tokens):
        raise ValueError("Expected nonempty [time,vocabulary] character CTC log probabilities")
    if np.isnan(logp).any() or (logp > 0).any():
        raise ValueError("Invalid CTC log probabilities")

    # Zero is CTC blank, 1 is unknown, and the last token is both SOS and EOS.
    eos = len(model.tokens) - 1
    readings = _readings(tuple(model.tokens[2:eos]))
    letters = logp[:, 2:eos].astype(np.float64)
    chars = CTCPaths(logp[:, 0], letters)
    syllables = CTCPaths(logp[:, 0], letters, readings)
    ids = np.array([[eos]], dtype=np.int64)
    attention = np.zeros(1)
    phonetic = np.zeros(1)
    finished: list[JointCandidate] = []
    for step in range(len(logp) + 1):
        predictions = model.next_log_probs(features, ids).astype(np.float64)
        end = predictions[:, eos]
        char_ctc = chars.total[:, -1]
        scores = _score(char_ctc, syllables.total[:, -1], attention + end, phonetic + end)
        for i in np.flatnonzero(np.isfinite(scores)):
            finished.append(JointCandidate(
                tuple(ids[i, 1:].tolist()), float(scores[i]), float(char_ctc[i]), float(attention[i] + end[i])
            ))
        finished.sort(key=lambda item: item.score, reverse=True)
        del finished[beam_size:]
        if step == len(logp):
            break

        next_char = predictions[:, 2:eos]
        with np.errstate(divide="ignore"):
            next_sound = np.log(_sum_by_reading(np.exp(next_char), readings))
        letter_scores = attention[:, None] + next_char
        sound_scores = phonetic[:, None] + next_sound
        bounds = _score(chars.bounds(), syllables.bounds()[:, readings], letter_scores, sound_scores[:, readings])
        if len(finished) == beam_size and bounds.max() <= finished[-1].score:
            break
        width = min(beam_size, bounds.size)
        top = np.argpartition(-bounds, width - 1, axis=None)[:width]
        top = top[np.isfinite(bounds.ravel()[top])]
        if not len(top):
            break
        rows, columns = np.unravel_index(top, bounds.shape)
        sounds = readings[columns]
        ids = np.column_stack((ids[rows], columns + 2))
        attention = letter_scores[rows, columns]
        phonetic = sound_scores[rows, sounds]
        chars.advance(rows, columns, step)
        syllables.advance(rows, sounds, step)
    return finished
