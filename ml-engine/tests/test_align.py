from dataclasses import replace

import numpy as np
import pytest

from align import align
from protocol import MultimodalFrame
from vision import resample


def base():
    return [
        MultimodalFrame(
            i,
            1 + i / 60,
            0,
            True,
            mouth=np.full((128, 128), i, np.uint8),
            rgb=np.full((128, 128, 3), i, np.uint8),
            mesh_ids=np.array([3, 12], np.uint16),
            mesh_vertices=np.full((2, 3), 0.01, np.float16),
        )
        for i in range(60)
    ]


def with_depth(f, delay=0):
    return replace(
        f, depth_timestamp=f.timestamp - delay, depth_mm=np.full((128, 128), 400 + f.seq_id, np.float16)
    )


def test_sparse_depth_not_reused_and_rgb_pairing():
    frames = [with_depth(f) if f.seq_id % 4 == 0 else f for f in base()]
    # Force two camera callbacks to reference the exact same depth timestamp.
    frames[1] = replace(with_depth(frames[1]), depth_timestamp=frames[0].depth_timestamp)
    a = align(frames)
    np.testing.assert_array_equal(a["mouth"], resample([(f.timestamp, f.mouth) for f in frames]))
    np.testing.assert_array_equal(a["mesh_ids"], [3, 12])
    assert np.allclose(a["mesh_mm"], 10, atol=0.01)
    mask = a["depth_seq"] >= 0
    assert mask.sum() == 15
    assert np.unique(a["depth_time"][mask]).size == 15
    assert np.isnan(a["depth_mm"][~mask]).all()
    assert not a["valid_fraction"][~mask].any()
    np.testing.assert_array_equal(a["depth_rgb"][mask, 0, 0, 0], a["depth_seq"][mask])
    assert (np.abs(a["depth_time"][mask] - a["time"][mask]) <= 0.020001).all()


def test_bad_pair_missing_mesh_and_time_skew():
    frames = base()
    frames[0] = replace(with_depth(frames[0]), rgb=None, mesh_ids=None, mesh_vertices=None)
    frames[10] = with_depth(frames[10], 0.050)
    frames[20] = replace(with_depth(frames[20]), depth_mm=np.full((128, 128), np.nan))
    a = align(frames)
    assert not a["rgb_mask"][0]
    assert np.isnan(a["mesh_mm"][0]).all()
    assert not a["valid_fraction"].any()
    frames[2] = replace(frames[2], mesh_ids=np.array([5, 9], np.uint16))
    with pytest.raises(ValueError, match="网格"):
        align(frames)


@pytest.mark.parametrize("span", [44, 52])
def test_online_motion_matches_offline_for_missing_repeated_and_skewed_depth(span):
    from geometry import extract_geometry
    from motion_take import MotionTake

    frames = [with_depth(f) if f.seq_id % 4 == 0 else f for f in base()]
    frames[1] = replace(with_depth(frames[1]), depth_timestamp=frames[0].depth_timestamp)
    frames[4] = with_depth(frames[4], 0.05)
    frames[6] = replace(frames[6], mouth=None)
    frames[12] = replace(frames[12], rgb=None)
    frames[16] = replace(frames[16], depth_mm=np.full((128, 128), np.nan))
    take = MotionTake(cheek_span=span)
    for i, frame in enumerate(frames):
        if frame.depth_mm is not None:
            frame.depth_mm[48:56, 48:80] += i
        take.add_frame(frame)
    assert all(x is None or x[0].shape == (8,) for x in take.observations)
    clip = take.snapshot().finish()
    assert clip.geometry.cheek_span == span
    data = align(frames)
    np.testing.assert_array_equal(clip.mouth, data["mouth"])
    g = extract_geometry(data, cheek_span=span)
    for name in ("depth_gate", "mesh_gate", "depth", "mesh"):
        np.testing.assert_array_equal(getattr(clip.geometry, name), getattr(g, name))
