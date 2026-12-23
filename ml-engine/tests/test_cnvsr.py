"""Input validation and optional numerical parity with the CNVSRC reference."""

from pathlib import Path

import numpy as np
import pytest

from cnvsr import CNVSR, load_tokens, prepare_frames


def test_prepare_frames_center_crop_and_scaling():
    frames = np.zeros((2, 96, 96), dtype=np.uint8)
    frames[0, 4:92, 4:92] = 255
    frames[1, 4:92, 4:92] = 128
    result = prepare_frames(frames).numpy()
    assert result.shape == (2, 88, 88)
    np.testing.assert_allclose(result[0], (1 - 0.421) / 0.165, rtol=1e-6)
    np.testing.assert_allclose(result[1], (128 / 255 - 0.421) / 0.165, rtol=1e-6)
    np.testing.assert_array_equal(prepare_frames(frames[:, 4:92, 4:92]), result)


@pytest.mark.parametrize("frames", [
    np.empty((0, 96, 96), dtype=np.uint8),
    np.empty((2, 96, 96), dtype=np.float32),
    np.empty((2, 96, 96, 3), dtype=np.uint8),
    np.empty((2, 64, 64), dtype=np.uint8),
    np.empty((751, 88, 88), dtype=np.uint8),
])
def test_invalid_inputs(frames):
    with pytest.raises(ValueError):
        prepare_frames(frames)


def test_vocabulary_rejects_reordered_and_truncated_ids(tmp_path):
    path = tmp_path / "dict"
    for content in ("<unk> 1\n字 3\n", "<unk> 1\n"):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_tokens(path)


def test_checkpoint_matches_reference():
    """Synthetic pixels test tensor math only. No samples or network required."""
    root = Path(__file__).resolve().parents[2] / "data" / "checkpoints"
    checkpoint = root / "model_avg_cncvs_2_3_cnvsrc.pth"
    vocab = root / "char_units.txt"
    if not checkpoint.is_file() or not vocab.is_file():
        pytest.skip("Optional CNVSRC 2025 research assets are not installed")
    model = CNVSR(checkpoint, vocab)
    assert model.tokens[:3] == ["<blank>", "<unk>", "邈"]
    assert model.tokens[-2:] == ["隘", "<eos>"]
    frames = (np.arange(12 * 96 * 96).reshape(12, 96, 96) % 251).astype(np.uint8)
    probs, features = model.encode(frames)
    assert probs.shape == (12, 4470) and features.shape == (12, 768)
    taps = dict.fromkeys([4, 8, 10, 11])
    observed = model._blocks(model.intermediate(frames, 0), 0, 12, taps=taps)
    np.testing.assert_array_equal(model.finish(observed, 12), features)
    np.testing.assert_array_equal(taps[4], model.finish(model.intermediate(frames, 4), 12))
    np.testing.assert_allclose(np.exp(probs).sum(-1), 1.0, atol=1e-5)
    # CPU reference from CNVSRC2025 e5c4454, visual E2E in eval mode.
    expected = [
        [-25.356735, -25.444939, -18.063025],
        [-29.252716, -29.064234, -22.885418],
        [-28.467648, -28.151779, -22.120832],
        [-23.558731, -23.568092, -18.650291],
    ]
    np.testing.assert_allclose(probs[::3, [2, 345, 4320]], expected, atol=0.005)
    paths = [[], [2, 43], [4, 1001, 1201, 399, 120, 43, 53]]
    rescored = model.rescore(features, paths)
    np.testing.assert_allclose(rescored, [-1.752061, -21.721064, -72.986015], atol=0.005)
    next_scores = model.next_log_probs(features, np.array([[4469]]))
    assert next_scores[0, 4469] == pytest.approx(rescored[0], abs=0.001)
    assert model.rescore(features, []).size == 0
    with pytest.raises(ValueError):
        model.rescore(features, [[0]])
    # Interleaved searches may share a model, never a video's projected context.
    first = model.prepare_decoder(features)
    other = features.flip(0) * 0.5
    second = model.prepare_decoder(other)
    for prefixes in (np.array([[4469]]), np.array([[4469, 2], [4469, 56]])):
        for scorer, video in ((first, features), (second, other), (first, features)):
            np.testing.assert_allclose(scorer(prefixes), model.next_log_probs(video, prefixes), atol=1e-5)

    # Two concurrent, opposite searches with different source videos. Survivors
    # branch, change order and shrink, including a noncontiguous parent index.
    scorers = [(model.incremental_decoder(x, reverse=r), model.prepare_decoder(x, reverse=r))
               for x, r in ((features, False), (other, True))]
    prefixes = np.array([[4469]])
    for parent, token in [(None, [4469]), ([0, 0, 0], [2, 43, 1201]),
                          ([1, 1, 0, 2], [7, 32, 4, 43]), ([3, 0], [56, 98]), ([1], [388])]:
        if parent is not None:
            parent = np.repeat(parent, 2)[::2]
            prefixes = np.column_stack((prefixes[parent], token))
        for advance, full in scorers:
            np.testing.assert_allclose(advance(prefixes[:, -1], parent), full(prefixes), atol=1e-4)
    with pytest.raises(ValueError):
        scorers[0][0](np.array([3]), np.array([1]))
    with pytest.raises(ValueError):
        model.incremental_decoder(features)(np.array([2]))
