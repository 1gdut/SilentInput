"""Opt-in personal calibration before the temporal encoder. No text in weights."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from cnvsr import WIDTH
from geometry import DEPTH_DIM, INNER_SPAN, MESH_DIM
from safetensors import safe_open
from safetensors.torch import save
from setup_models import ASSETS, DATA, MODEL
from torch.nn import functional as F

DEFAULT = DATA / "private" / "motion-v1.safetensors"
DIM = MESH_DIM + DEPTH_DIM
FLOOR = np.repeat(np.array([0.05, 0.15], np.float32), [MESH_DIM, DEPTH_DIM])
SCHEMA = {"format": "si-motion-1", "base": ASSETS[MODEL][0], "span": str(INNER_SPAN)}
MODES = ("full", "mesh", "depth", "shuffle_mesh", "shuffle_depth", "shuffle_both")


def observations(g, mode="full", seed=0):
    if g.cheek_span != INNER_SPAN or mode not in MODES:
        raise ValueError("Inconsistent sensor layout or ablation mode")
    channels = []
    for sensor in ("mesh", "depth"):
        x = getattr(g, sensor)
        gate = getattr(g, sensor + "_gate")
        if mode in ("shuffle_" + sensor, "shuffle_both"):
            # Only permute measured values. Keep all gaps and the gates unchanged.
            ix = np.random.default_rng(seed).permutation(np.flatnonzero(gate))
            x = x.copy()
            x[ix] = x[np.roll(ix, 1)]
        if mode in ("mesh", "depth") and mode != sensor:
            x = np.zeros_like(x)
        channels.append(x * gate[:, None])
    return np.column_stack(channels).astype(np.float32)


@dataclass
class MotionProfile:
    weight: torch.Tensor
    rms: torch.Tensor
    scale: torch.Tensor

    def validate(self):
        for v, size in (
            (self.weight, (DIM, WIDTH)),
            (self.rms, (DIM,)),
            (self.scale, (WIDTH,)),
        ):
            if (
                v.dtype != torch.float32
                or tuple(v.shape) != size
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Invalid motion profile")
        if (self.rms <= 0).any() or (self.scale <= 0).any() or (self.scale > 1).any():
            raise ValueError("Invalid motion scaling")

    def apply(self, x, signals):
        if signals.shape != (len(x), DIM):
            raise ValueError("Camera and motion clocks differ")
        z = (torch.as_tensor(signals, device=x.device) / self.rms).clamp(-3, 3)
        # No bias. Unavailable or stationary sensors cannot introduce a residual.
        return x + 0.5 * self.scale * torch.tanh(2 * (z @ self.weight))

    def write(self, path=DEFAULT):
        self.validate()
        payload = save(
            {k: v.detach().cpu().contiguous() for k, v in vars(self).items()},
            metadata=SCHEMA,
        )
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with path.open("xb") as f:
            f.write(payload)

    @classmethod
    def read(cls, device, path=DEFAULT):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 200000:
            raise ValueError("Unsafe or invalid motion profile")
        with safe_open(path, framework="pt", device="cpu") as src:
            if src.metadata() != SCHEMA or set(src.keys()) != {
                "rms",
                "scale",
                "weight",
            }:
                raise ValueError("Incompatible motion profile")
            obj = cls(
                **{k: src.get_tensor(k).to(device) for k in ("scale", "weight", "rms")}
            )
        obj.validate()
        return obj


def fit(model, pairs):
    """One fixed training schedule. Supply only consented calibration takes."""
    if not 1 <= len(pairs) <= 64:
        raise ValueError("Select 1 to 64 dedicated calibration clips")
    if any(t.requires_grad or t.is_inference() for t in model.w.values()):
        raise ValueError("Load the frozen model outside inference_mode for fitting")
    from spatial_prefix import crops

    lookup = {
        v: i for i, v in enumerate(model.tokens) if 2 <= i < len(model.tokens) - 1
    }
    rows = []
    for clip, label in pairs:
        if not label or any(c not in lookup for c in label):
            raise ValueError("Use only characters from the model dictionary")
        required = len(label) + sum(a == b for a, b in pairwise(label))
        if required > len(clip.mouth) or len(clip.mouth) != len(clip.geometry.mesh):
            raise ValueError("Insufficient frames or misaligned motion")
        views = [model.intermediate(v, 0).clone() for v in crops(clip.mouth)]
        rows.append(
            (
                views,
                observations(clip.geometry),
                torch.tensor([lookup[c] for c in label]),
            )
        )
    if any(
        not any(clip.geometry.has_motion(key) for clip, _ in pairs)
        for key in ("mesh", "depth")
    ):
        raise ValueError("Calibration needs both measured mesh and depth motion")
    inputs = np.concatenate([m for _, m, _ in rows])
    rms = np.maximum(np.sqrt(np.mean(inputs**2, axis=0)), FLOOR)
    scale = torch.cat([x[0] for x, _, _ in rows]).std(0, correction=0).clamp(0.05, 1)
    weight = torch.zeros(DIM, WIDTH, device=model.device, requires_grad=True)
    profile = MotionProfile(weight, torch.tensor(rms, device=model.device), scale)
    optimizer = torch.optim.Adam([weight], lr=0.01)
    losses = []
    for step in range(12):
        optimizer.zero_grad(set_to_none=True)
        acc = 0.0
        for i, (views, z, target) in enumerate(rows):
            # Four sensor masks and three crops cover all 12 combinations per take.
            view = views[(step + i) % 3]
            masked = z.copy()
            if (step + i) % 4 == 0:
                masked[:, :MESH_DIM] = 0
            if (step + i) % 4 == 1:
                masked[:, MESH_DIM:] = 0
            h = model.finish(profile.apply(view, masked), 0)
            p = model._linear("ctc.ctc_lo", h).log_softmax(-1)
            loss = F.ctc_loss(
                p.cpu(), target, torch.tensor(len(h)), torch.tensor(len(target))
            )
            if not torch.isfinite(loss):
                raise ArithmeticError("Invalid CTC loss")
            (loss / len(rows)).backward()
            acc += loss.item()
        weight.square().sum(0).mean().backward()
        torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(acc / len(rows))
    weight.requires_grad_(False)
    profile.validate()
    return profile, losses
