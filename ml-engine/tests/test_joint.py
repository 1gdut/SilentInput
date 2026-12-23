"""Check joint beam scores against exhaustive alignments on a tiny alphabet."""

from collections import defaultdict
from itertools import groupby, pairwise, product
from typing import ClassVar

import numpy as np
import pytest

from joint import joint_search


class TinyAttention:
    # Column IDs are blank, unknown, two symbols and SOS/EOS.
    table: ClassVar[dict[int, np.ndarray]] = {
        2: np.array([0, 0, 0.50, 0.15, 0.35]),
        3: np.array([0, 0, 0.60, 0.05, 0.35]),
        4: np.array([0, 0, 0.70, 0.25, 0.05]),
    }

    def next_log_probs(self, features, prefixes):
        assert np.all(prefixes[:, 0] == 4)
        with np.errstate(divide="ignore"):
            return np.log([self.table[last] for last in prefixes[:, -1]])


def test_joint_matches_all_alignments_and_all_lengths():
    probs = np.array([
        [0.2, 0, 0.6, 0.2, 0],
        [0.5, 0, 0.3, 0.2, 0],
        [0.1, 0, 0.7, 0.2, 0],
    ])
    exact = defaultdict(float)
    for alignment in product((0, 2, 3), repeat=len(probs)):
        ids = tuple(k for k, _ in groupby(alignment) if k)
        exact[ids] += probs[np.arange(len(probs)), alignment].prod()
    with np.errstate(divide="ignore"):
        candidates = joint_search(TinyAttention(), np.log(probs), None, beam_size=32)
    assert {c.ids for c in candidates} == set(exact)
    assert (2, 2) in exact and () in exact
    assert candidates == sorted(candidates, key=lambda c: c.score, reverse=True)
    for c in candidates:
        symbols = (4, *c.ids, 4)
        att = sum(np.log(TinyAttention.table[a][b]) for a, b in pairwise(symbols))
        assert c.ctc_score == pytest.approx(np.log(exact[c.ids]))
        assert c.attention_score == pytest.approx(att)
        assert c.score == pytest.approx(0.3 * np.log(exact[c.ids]) + 0.7 * att)


def test_all_blank_does_not_invent_characters():
    ctc = np.full((20, 5), -np.inf)
    ctc[:, 0] = 0
    actual = joint_search(TinyAttention(), ctc, None)
    assert len(actual) == 1 and actual[0].ids == ()
    assert actual[0].ctc_score == 0


@pytest.mark.parametrize("kwargs", [{"ctc_weight": -1}, {"ctc_weight": 1}, {"beam_size": 0}])
def test_invalid_search_parameters(kwargs):
    with pytest.raises(ValueError):
        joint_search(TinyAttention(), np.zeros((1, 5)), None, **kwargs)


@pytest.mark.parametrize("step", [0, 7, 374])
def test_vectorized_forward_matches_framewise_recurrence(step):
    from joint import _advance

    rng = np.random.default_rng(14)
    n = 375
    prior = -rng.random((8, n)) * 100
    prior[:, ::11] = -np.inf
    emitted = (-rng.random(prior.shape) * 40).astype(np.float32)
    blank = (-rng.random(n) * 15).astype(np.float32)
    expected_sil = np.full((8, n + 1), -np.inf)
    expected_char = expected_sil.copy()
    for j in range(step, n):
        expected_sil[:, j + 1] = np.logaddexp(expected_sil[:, j], expected_char[:, j]) + blank[j]
        expected_char[:, j + 1] = np.logaddexp(expected_char[:, j], prior[:, j]) + emitted[:, j]
    sil, char = _advance(prior, emitted, blank, step)
    np.testing.assert_allclose(sil, expected_sil, rtol=0, atol=1e-9)
    np.testing.assert_allclose(char, expected_char, rtol=0, atol=1e-9)
