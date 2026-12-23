"""Small CTC adapter for measured, sparse iPhone geometry.

Use align.align() on one utterance at a time. All centering is within this
utterance and needs no transcript. Only fit_geometry() consumes calibration
labels. It never updates the visual encoder, CTC head or attention decoder.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from align import HALF_STEP
from vision import FPS

MESH_DIM = 3 * 4 * 2  # three regions, four statistics, position and velocity
DEPTH_DIM = 4 * 2 * 2  # four regions, two statistics, position and velocity
CHEEK_SPAN = 52
INNER_SPAN = 44
TRAIN_MODES = ("mesh", "depth", "full")
MODES = (*TRAIN_MODES, "visual", "shuffled")


@dataclass(frozen=True)
class Geometry:
    """Time-aligned [T,D] motion descriptors and [T] reliability in [0,1]."""

    mesh: np.ndarray
    depth: np.ndarray
    mesh_gate: np.ndarray
    depth_gate: np.ndarray
    cheek_span: int = CHEEK_SPAN

    def __post_init__(self):
        if self.cheek_span not in (CHEEK_SPAN, INNER_SPAN):
            raise ValueError("不支持的脸颊参考区间距")
        n = len(self.mesh_gate)
        for values, gate, dim in (
            (self.mesh, self.mesh_gate, MESH_DIM),
            (self.depth, self.depth_gate, DEPTH_DIM),
        ):
            if values.shape != (n, dim) or gate.shape != (n,):
                raise ValueError("几何特征和门控维度不匹配")
            if not np.isfinite(values).all() or not ((gate >= 0) & (gate <= 1)).all():
                raise ValueError("几何特征或门控值无效")

    def has_motion(self, name):
        """Ignore unusable frames and roundoff from rigid alignment."""
        return bool(np.any(np.abs(getattr(self, name)) * getattr(self, name + "_gate")[:, None] > 1e-5))

    def shuffled(self, seed=0):
        """Random cycle on valid rows only. Preserve all gaps and gate values."""
        order = np.random.default_rng(seed).permutation(np.flatnonzero(self.depth_gate > 0))
        depth = self.depth.copy()
        depth[order] = self.depth[np.roll(order, 1)]
        return Geometry(self.mesh, depth, self.mesh_gate, self.depth_gate, self.cheek_span)


def _timing(grid, measured):
    dt = np.abs(grid - measured)
    return np.where(dt <= HALF_STEP + 1e-8, 1 - 0.5 * (dt / HALF_STEP) ** 2, 0).astype(np.float32)


def _motion(raw, times, gate, scale_mm):
    """Robust within-take deviations and true-time first differences.

    Fixed millimetre scales avoid amplifying noise on stationary takes. Never
    fill gaps. Suppress derivatives across long gaps or repeated timestamps.
    """
    rows = np.flatnonzero(gate > 0)
    out = np.zeros((len(times), 2 * raw.shape[1]), np.float32)
    if len(rows) < 2:
        return out, np.zeros_like(gate)
    centered = (raw[rows] - np.median(raw[rows], axis=0)) / scale_mm
    velocity = np.zeros_like(centered)
    dt = np.diff(times[rows])
    ok = (dt >= 0.5 / FPS) & (dt <= 3 / FPS + 1e-8)
    velocity[np.flatnonzero(ok) + 1] = np.diff(centered, axis=0)[ok] / (FPS * dt[ok, None])
    out[rows] = np.clip(np.column_stack((centered, velocity)), -3, 3)
    return out, gate


def _mesh(a, grid):
    xyz = np.asarray(a["mesh_mm"], dtype=np.float32)
    t = np.asarray(a["source_time"])
    ids = np.asarray(a["mesh_ids"])
    if xyz.shape != (len(grid), len(ids), 3) or t.shape != grid.shape:
        raise ValueError("网格顶点或时间轴维度不匹配")
    if (ids[1:] <= ids[:-1]).any():
        raise ValueError("网格编号必须严格递增")
    raw = np.zeros((len(grid), MESH_DIM // 2), np.float32)
    gate = _timing(grid, t)
    gate[~(np.abs(xyz) < 1000).all(axis=(1, 2))] = 0
    rows = np.flatnonzero(gate > 0)

    def unavailable():
        return np.zeros((len(grid), MESH_DIM), np.float32), np.zeros_like(gate)

    if len(rows) < 2 or len(ids) < 24:
        return unavailable()

    # Select regions once on a median reference, never by a frame's current
    # lip opening. ARKit coordinates already follow the face (+y up, +z out).
    x = xyz[rows]
    ref = np.median(x, axis=0)
    lateral = ref[:, 0] - np.median(ref[:, 0])
    width = np.quantile(np.abs(lateral), 0.95)
    bottom, top = np.quantile(ref[:, 1], [0.02, 0.98])
    if width < 10 or top - bottom < 15:
        return unavailable()
    height = (top - ref[:, 1]) / (top - bottom)
    center = np.abs(lateral) < width * 0.6
    anchor = height < 0.26
    regions = [
        center & (height >= lo) & (height < hi) for lo, hi in ((0.30, 0.52), (0.52, 0.70), (0.70, np.inf))
    ]
    if anchor.sum() < 6 or any(mask.sum() < 3 for mask in regions):
        return unavailable()

    # Remove residual rigid motion by a proper rotation on upper-face IDs.
    # Large anchor registration errors also reduce confidence in that frame.
    ref = ref - ref[anchor].mean(axis=0)
    x = x - x[:, anchor].mean(axis=1, keepdims=True)
    u, _, vh = np.linalg.svd(x[:, anchor].transpose(0, 2, 1) @ ref[anchor])
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
    delta = x @ (u @ vh) - ref
    error = np.median(np.linalg.norm(delta[:, anchor], axis=2), axis=1)
    gate[rows] *= np.clip(1 - (error / 4) ** 2, 0, 1)

    # For the upper mouth, lower mouth and jaw, retain lateral expansion,
    # vertical movement, forward movement and vertical deformation spread.
    for i, mask in enumerate(regions):
        d = delta[:, mask]
        low, high = np.quantile(d[:, :, 1], [0.2, 0.8], axis=1)
        raw[rows, i * 4 : i * 4 + 4] = np.column_stack(
            (
                np.median(d[:, :, 0] * np.sign(lateral[mask]), axis=1),
                np.median(d[:, :, 1], axis=1),
                np.median(d[:, :, 2], axis=1),
                high - low,
            )
        )
    return _motion(raw, t, gate, 3)


def _depth_regions(span):
    # SI02 lower crop places the mouth near (64,45). Use four cheek
    # patches to estimate a plane and four central strips for depth shape.
    # Inner patches stop at the edge of the central mouth strips. Keep
    # the reference fixed across the whole clip to avoid motion artifacts.
    cheeks = [(y, x) for y in (22, 58) for x in (64 - span // 2, 64 + span // 2)]
    strips = [(32, 44), (46, 58), (64, 80), (83, 99)]
    boxes = [(slice(y - 6, y + 6), slice(x - 6, x + 6)) for y, x in cheeks]
    boxes += [(slice(y0, y1), slice(48, 80)) for y0, y1 in strips]
    yy, xx = np.mgrid[:128, :128]
    return boxes, xx, yy


_REGIONS = {s: _depth_regions(s) for s in (CHEEK_SPAN, INNER_SPAN)}


def depth_observation(frame, *, cheek_span=CHEEK_SPAN):
    """Extract eight values per depth exposure as it arrives, before sentence end."""
    if cheek_span not in _REGIONS:
        raise ValueError("不支持的脸颊参考区间距")
    boxes, xx, yy = _REGIONS[cheek_span]
    frame = np.asarray(frame, dtype=np.float32)
    raw = np.zeros(DEPTH_DIM // 2, np.float32)
    valid = (frame >= 100) & (frame <= 1500)
    if valid.mean() < 0.4:
        return None
    # Reject background and holes. Missing pixels never become zeros.
    valid &= np.abs(frame - np.median(frame[valid])) <= 120
    coverage = min(valid[b].mean() for b in boxes)
    if coverage < 0.4:
        return None
    quality = np.sqrt(coverage * valid.mean())
    anchors = np.array([np.median(frame[b][valid[b]]) for b in boxes[:4]]).reshape(2, 2)
    # Slopes from averaged opposite sides of a rectangle. Pixel means
    # are half-integers because patches have even width and height.
    dx = (anchors[:, 1] - anchors[:, 0]).mean() / cheek_span
    dy = (anchors[1] - anchors[0]).mean() / 36
    for j, box in enumerate(boxes[4:]):
        residual = frame[box] - anchors.mean() - dx * (xx[box] - 63.5) - dy * (yy[box] - 39.5)
        low, mid, high = np.quantile(residual[valid[box]], [0.2, 0.5, 0.8])
        raw[2 * j : 2 * j + 2] = (mid, high - low)
    return raw, quality


def depth_motion(grid, t, observations):
    raw = np.zeros((len(grid), DEPTH_DIM // 2), np.float32)
    gate = _timing(grid, t)
    for i, observation in enumerate(observations):
        if observation is None:
            gate[i] = 0
        else:
            raw[i], quality = observation
            gate[i] *= quality
    return _motion(raw, t, gate, 6)


def _depth(a, grid, cheek_span):
    """Fit a cheek plane for translation/tilt compensation, not 3D registration."""
    z = np.asarray(a["depth_mm"], dtype=np.float32)
    t = np.asarray(a["depth_time"])
    seq = np.asarray(a["depth_seq"])
    if z.shape != (len(grid), 128, 128) or t.shape != grid.shape or seq.shape != grid.shape:
        raise ValueError("深度图或时间轴维度不匹配")
    observations = [depth_observation(z[i], cheek_span=cheek_span) if seq[i] >= 0 else None for i in range(len(grid))]
    return depth_motion(grid, t, observations)



def extract_geometry(aligned, *, cheek_span=CHEEK_SPAN) -> Geometry:
    """Extract independent mesh/depth features from one align.align() result."""
    grid = np.asarray(aligned["time"])
    if grid.ndim != 1 or not np.isfinite(grid).all() or (np.diff(grid) <= 0).any():
        raise ValueError("模型时间轴无效")
    mesh, mesh_gate = _mesh(aligned, grid)
    depth, depth_gate = _depth(aligned, grid, cheek_span)
    return Geometry(mesh, depth, mesh_gate, depth_gate, cheek_span)


def _branch(dim, vocab_size):
    # No bias: stationary geometry cannot encode a transcript prior.
    output = nn.Linear(8, vocab_size, bias=False)
    nn.init.zeros_(output.weight)
    return nn.Sequential(nn.Linear(dim, 8, bias=False), nn.Tanh(), output)


class GeometryAdapter(nn.Module):
    """Independent low-rank CTC residuals. The final projections start at zero."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.mesh = _branch(MESH_DIM, vocab_size)
        self.depth = _branch(DEPTH_DIM, vocab_size)

    def forward(self, base: torch.Tensor, geometry: Geometry, mode="full") -> torch.Tensor:
        """Return a bounded additive correction to the frozen visual logits."""
        if mode not in TRAIN_MODES:
            raise ValueError("几何训练模式无效")
        if base.shape != (len(geometry.mesh), self.vocab_size):
            raise ValueError("视觉分数和几何时间轴不匹配")
        delta = torch.zeros_like(base)
        for name in ("mesh", "depth"):
            if mode in (name, "full"):
                x = base.new_tensor(getattr(geometry, name))
                gate = base.new_tensor(getattr(geometry, name + "_gate"))
                delta = delta + gate[:, None] * getattr(self, name)(x)
        # Preserve confident visual decisions and cap the total logit change.
        uncertainty = (1 - base.amax(dim=1, keepdim=True).exp()).clamp(0, 1)
        return uncertainty * 2 * torch.tanh(delta / 2)

    @torch.inference_mode()
    def fuse(self, log_probs: np.ndarray, geometry: Geometry | None, mode="full", seed=0) -> np.ndarray:
        """Return CTC log probabilities. Zero residuals are bit-exact passthrough."""
        if mode not in MODES:
            raise ValueError("几何推理模式无效")
        if mode == "visual" or geometry is None:
            return log_probs
        if mode == "shuffled":
            geometry = geometry.shuffled(seed)
            mode = "full"
        base = torch.as_tensor(log_probs, dtype=torch.float32)
        delta = self(base, geometry, mode)
        active = delta.ne(0).any(dim=1)
        out = np.array(log_probs, copy=True)
        if active.any():
            out[active.numpy()] = (base[active] + delta[active]).log_softmax(-1).numpy()
        return out


@torch.inference_mode(False)
@torch.enable_grad()
def fit_geometry(
    samples: Iterable[tuple[np.ndarray, Geometry | None, Sequence[int]]],
    *,
    mode="full",
    epochs=8,
    seed=0,
) -> GeometryAdapter:
    """Fit on calibration tuples (frozen CTC log_probs, Geometry, target_ids).

    Fit separate instances with mode='mesh', 'depth' or 'full'. Compare the
    full instance to itself with mode='shuffled' at evaluation time. Each
    requested branch must have measured movement in the calibration set.
    """
    if mode not in TRAIN_MODES or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("几何训练模式或轮次无效")
    required = {"mesh", "depth"} if mode == "full" else {mode}
    observed = set()
    train = []
    vocab_size = None
    for scores, geo, ids in samples:
        if geo is None:
            continue
        lp = torch.as_tensor(scores, dtype=torch.float32).detach()
        if lp.ndim != 2 or len(lp) != len(geo.mesh) or not torch.isfinite(lp).all():
            raise ValueError("训练视觉分数无效")
        if vocab_size is None:
            vocab_size = lp.shape[1]
        if lp.shape[1] != vocab_size:
            raise ValueError("训练词表不一致")
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or min(ids) <= 0
            or max(ids) >= vocab_size
        ):
            raise ValueError("训练标签为空或包含无效字符编号")
        if len(ids) + sum(x == y for x, y in pairwise(ids)) > len(lp):
            raise ValueError("CTC 训练标签超过有效帧数")
        # Zero inputs to a bias-free branch cannot train its parameters.
        # Ignore roundoff-scale changes in the rigid alignment of a static mesh.
        signal = {name for name in required if geo.has_motion(name)}
        if signal:
            observed.update(signal)
            train.append((lp, geo, torch.tensor(ids, dtype=torch.long)))
    if missing := required - observed:
        raise ValueError("没有可用的几何训练信号：" + "、".join(sorted(missing)))

    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GeometryAdapter(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(epochs):
        for i in rng.permutation(len(train)):
            lp, geo, target = train[i]
            optimizer.zero_grad(set_to_none=True)
            delta = model(lp, geo, mode)
            loss = F.ctc_loss((lp + delta).log_softmax(-1), target, [len(lp)], [len(target)])
            if not torch.isfinite(loss):
                raise ValueError("几何分支 CTC 训练损失异常")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return model.eval()
