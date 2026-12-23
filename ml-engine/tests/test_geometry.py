"""Synthetic motions, never real recordings or transcripts."""

import numpy as np
import pytest
import torch

from align import align
from geometry import (
    DEPTH_DIM,
    MESH_DIM,
    GeometryAdapter,
    extract_geometry,
    fit_geometry,
)
from protocol import MultimodalFrame


def fixture(moving=True):
    # Regular face-local points, fixed 25 Hz grid and alternating depth holes.
    # The synthetic depth and mesh can be switched independently after align().
    y, x = np.mgrid[0:-81:-5, -48:49:6]
    xyz = np.stack((x, y, 55 - (x / 15) ** 2), axis=-1).reshape(-1, 3).astype(np.float32)
    mouth_mask = (np.abs(xyz[:, 0]) <= 25) & (xyz[:, 1] <= -43)
    ramp = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
    frames = []
    for i in range(24):
        t = 1 + i / 25
        motion = np.sin(i / 3) * 6 if moving else 0
        vertices = xyz.copy()
        vertices[mouth_mask, 1] += motion
        vertices[mouth_mask, 2] += motion / 3
        depth = np.full((128, 128), 480, np.float32)
        depth[46:58, 48:80] += motion
        frames.append(
            MultimodalFrame(
                i,
                t,
                t if i % 2 == 0 else 0,
                True,
                mouth=ramp,
                rgb=np.zeros((128, 128, 3), np.uint8),
                depth_mm=depth if i % 2 == 0 else None,
                mesh_ids=np.arange(len(xyz), dtype=np.uint16),
                mesh_vertices=vertices / 1000,
            )
        )
    return align(frames)


def scores(n):
    return torch.arange(n * 6, dtype=torch.float32).reshape(n, 6).sin().log_softmax(-1).numpy()


def test_motion_from_align_and_sparse_depth():
    a = fixture()
    g = extract_geometry(a)
    n = len(a["time"])
    assert g.mesh.shape == (n, MESH_DIM) and g.depth.shape == (n, DEPTH_DIM)
    for x in (g.mesh, g.depth, g.mesh_gate, g.depth_gate):
        assert x.dtype == np.float32 and np.isfinite(x).all()
    assert np.all(g.mesh_gate > 0)
    np.testing.assert_array_equal(g.depth_gate > 0, np.arange(n) % 2 == 0)
    assert not np.any(g.depth[1::2])
    assert np.std(g.mesh[:, 5]) > 0.1
    assert np.std(g.depth[::2, 2]) > 0.1
    # Depth arrives at half rate. The derivative is per model step, not
    # per valid observation, and carries no signal on the first valid frame.
    assert not g.depth[0, DEPTH_DIM // 2 :].any()
    assert g.depth[2, 10] == pytest.approx((g.depth[2, 2] - g.depth[0, 2]) / 2)


def test_compensate_rigid_head_motion_and_planar_depth_tilt():
    a = fixture(False)
    a["depth_mm"] = a["depth_mm"].astype(np.float32)
    y, x = np.mgrid[:128, :128]
    for i in range(len(a["time"])):
        angle = 0.06 * np.sin(i)
        c, s = np.cos(angle), np.sin(angle)
        a["mesh_mm"][i] = a["mesh_mm"][i] @ [[c, 0, s], [0, 1, 0], [-s, 0, c]] + [i, 2, -2 * i]
        a["depth_mm"][i] += i + (i % 3) * (x / 16 - y / 8)
    g = extract_geometry(a)
    assert (g.depth_gate > 0).sum() == 12 and np.min(g.mesh_gate) > 0.9
    np.testing.assert_allclose(g.depth, 0, atol=1e-5)
    np.testing.assert_allclose(g.mesh, 0, atol=1e-4)


def test_gate_bad_sync_holes_and_avoid_derivative_across_gap():
    a = fixture()
    a["mesh_mm"][0] = np.nan
    a["source_time"][1] += 0.03
    a["depth_time"][2] -= 0.03
    a["depth_mm"][4, 32:44, 48:80] = np.nan
    a["depth_mm"][6] = 3000
    a["depth_time"][8] += 0.015
    a["mesh_mm"][9, :, 0] *= 2
    g = extract_geometry(a)
    assert not g.mesh_gate[[0, 1, 9]].any() and not g.mesh[[0, 1, 9]].any()
    assert not g.depth_gate[[2, 4, 6]].any() and not g.depth[[2, 4, 6]].any()
    assert 0 < g.depth_gate[8] < g.depth_gate[10]
    assert not g.depth[8, DEPTH_DIM // 2 :].any()


def test_shuffled_only_moves_measured_depth():
    g = extract_geometry(fixture())
    sh = g.shuffled(seed=7)
    np.testing.assert_array_equal(sh.mesh, g.mesh)
    np.testing.assert_array_equal(sh.depth_gate, g.depth_gate)
    np.testing.assert_array_equal(sh.depth, g.shuffled(seed=7).depth)
    assert not sh.depth[1::2].any()
    assert np.all(np.any(sh.depth[::2] != g.depth[::2], axis=1))
    assert sorted(map(tuple, sh.depth)) == sorted(map(tuple, g.depth))


def test_zero_initialization_and_missing_data_fall_back_exactly():
    a = fixture()
    g = extract_geometry(a)
    lp = scores(len(g.mesh))
    model = GeometryAdapter(lp.shape[1])
    np.testing.assert_array_equal(model.fuse(lp, g), lp)
    with torch.no_grad():
        model.mesh[-1].weight[2] = 1
        model.depth[-1].weight[3] = 1
    assert not np.array_equal(model.fuse(lp, g), lp)
    a["mesh_mm"] = a["mesh_mm"][:, :0]
    a["mesh_ids"] = a["mesh_ids"][:0]
    a["depth_seq"][:] = -1
    missing = extract_geometry(a)
    for geo, mode in ((g, "visual"), (None, "full"), (missing, "full"), (missing, "shuffled")):
        np.testing.assert_array_equal(model.fuse(lp, geo, mode), lp)
    with pytest.raises(ValueError, match="可用"):
        fit_geometry([(lp, missing, [2])])


@pytest.mark.parametrize("mode", ["mesh", "depth", "full"])
def test_fit_only_selected_branch_on_synthetic_ctc(mode):
    g = extract_geometry(fixture())
    lp = scores(len(g.mesh))
    original = lp.copy()
    ids = [2, 4, 2]
    model = fit_geometry([(lp, g, ids)], mode=mode, epochs=4, seed=5)
    fused = model.fuse(lp, g)
    np.testing.assert_array_equal(lp, original)
    np.testing.assert_allclose(np.exp(fused).sum(1), 1, atol=1e-6)
    assert not np.array_equal(lp, fused)

    def loss(values):
        return torch.nn.functional.ctc_loss(
            torch.from_numpy(values), torch.tensor(ids), [len(lp)], [len(ids)]
        )

    assert loss(fused) < loss(lp)
    if mode == "mesh":
        np.testing.assert_array_equal(fused, model.fuse(lp, g, "shuffled"))
        np.testing.assert_array_equal(lp, model.fuse(lp, g, "depth"))
    else:
        np.testing.assert_array_equal(fused[1::2], model.fuse(lp, g, "mesh")[1::2])
        assert not np.array_equal(fused, model.fuse(lp, g, "shuffled"))
    if mode == "depth":
        np.testing.assert_array_equal(lp, model.fuse(lp, g, "mesh"))
    restored = GeometryAdapter(lp.shape[1])
    restored.load_state_dict(model.state_dict())
    np.testing.assert_array_equal(fused, restored.fuse(lp, g))


def test_malformed_inputs_and_impossible_ctc_rejected():
    a = fixture()
    g = extract_geometry(a)
    lp = scores(len(g.mesh))
    with pytest.raises(ValueError, match="时间轴"):
        GeometryAdapter(6).fuse(lp[:-1], g)
    with pytest.raises(ValueError, match="训练标签"):
        fit_geometry([(lp, g, [1] * 13)])
    with pytest.raises(ValueError, match="训练模式"):
        fit_geometry([(lp, g, [1])], mode="shuffled")
    a["mesh_ids"][2] = 0
    with pytest.raises(ValueError, match="网格编号"):
        extract_geometry(a)


def test_reject_untrainable_modalities_but_allow_mesh_only():
    a = fixture()
    a["depth_seq"][:] = -1
    g = extract_geometry(a)
    lp = scores(len(g.mesh))
    samples = [(lp, g, [2, 3])]
    for mode in ("full", "depth"):
        with pytest.raises(ValueError, match="depth"):
            fit_geometry(samples, mode=mode)
    fit_geometry(samples, mode="mesh", epochs=1)
    with pytest.raises(ValueError, match="可用"):
        fit_geometry([(lp, extract_geometry(fixture(False)), [2])])


def test_fitting_reproducible_with_inference_context_and_bounded_residual():
    g = extract_geometry(fixture())
    lp = scores(len(g.mesh))
    samples = [(lp, g, [2, 4])]
    state = torch.random.get_rng_state()
    with torch.inference_mode():
        model = fit_geometry(samples, epochs=2, seed=11)
        fused = model.fuse(lp, g)
        for layer in (model.depth, model.mesh):
            layer[-1].weight.mul_(1e5)
        lp[0] = -100
        lp[0, 2] = 0
        delta = model(torch.from_numpy(lp), g).numpy()
        assert not delta[0].any()
        assert np.all(np.abs(delta) <= 2 * (1 - np.exp(lp.max(axis=1, keepdims=True))) + 1e-6)
    lp[:] = scores(len(g.mesh))
    again = fit_geometry(samples, epochs=2, seed=11)
    np.testing.assert_array_equal(again.fuse(lp, g), fused)
    assert torch.equal(state, torch.random.get_rng_state())


def test_inner_cheeks_keep_plane_compensation_and_reject_mouth_holes():
    from geometry import CHEEK_SPAN, INNER_SPAN, depth_observation

    y, x = np.mgrid[:128, :128]
    z = 410.0 + 0.5 * x - 0.25 * y
    for span in (CHEEK_SPAN, INNER_SPAN):
        raw, quality = depth_observation(z, cheek_span=span)
        np.testing.assert_allclose(raw, 0, atol=1e-5)
        assert quality == 1
    z[52:64, 32:40] = np.nan
    assert depth_observation(z) is None
    assert 0 < depth_observation(z, cheek_span=INNER_SPAN)[1] < 1
    z[46:58, 48:80] = 0
    assert depth_observation(z, cheek_span=INNER_SPAN) is None
    with pytest.raises(ValueError, match="间距"):
        depth_observation(z, cheek_span=40)
