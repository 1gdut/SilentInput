"""Discardable spatial work on mouth frames that have already arrived.

Nothing here chooses words, moves a cut or uses a partial sensor trajectory.
A cache is owned by one serial worker. It lives only inside a single take.
"""

from dataclasses import dataclass

import numpy as np
import torch

from transcribe import side_views
from vision import FPS, resample

RADIUS = 2
STEP = 24
HOLD = RADIUS + 1


def due(seconds):
    """Emit at most one prefix per step, never advance a paused camera clock."""
    return int(seconds * FPS) // STEP


def crops(frames):
    wide, tight = side_views(frames)
    return frames, wide, np.ascontiguousarray(tight[:, :, ::-1])


@dataclass(frozen=True)
class Bank:
    owner: object
    model: object
    support: tuple
    cells: tuple
    count: int

    @property
    def size(self):
        return sum(im.nbytes for im in self.support) + sum(
            t.numel() * t.element_size() for t in self.cells
        )

    def accepts(self, owner, model, index, view):
        return (
            owner is self.owner
            and owner is not None
            and model is self.model
            and 0 <= index < len(self.cells)
            and len(view) >= self.count + RADIUS
            and self.support[index].dtype == view.dtype
            and np.array_equal(self.support[index], view[: self.count + RADIUS])
        )


def next_cells(model, owner, index, view, bank, end):
    """Slice only inside the five-frame convolution. Pad only at true edges."""
    used = 0
    if (
        bank is not None
        and bank.count <= end
        and bank.accepts(owner, model, index, view)
    ):
        used = bank.count
    if used == end:
        return bank.cells[index], used
    lo = max(0, used - RADIUS)
    new = model.visual_cells(view[lo : end + RADIUS])
    part = new[used - lo : end - lo]
    if used:
        part = torch.cat((bank.cells[index], part), 0)
    else:
        # Do not retain the temporary halo through a tensor view.
        part = part.clone()
    if len(part) != end:
        raise ValueError("卷积没有覆盖所有要求的帧")
    return part, used


@torch.inference_mode()
def extend(model, owner, samples, previous=None, cancel=None):
    """Withhold one endpoint as well as the two future neighbours."""
    if owner is None:
        raise ValueError("缓存必须归属于当前片段")
    frames = resample(samples)
    end = len(frames) - HOLD
    views = crops(frames)
    cells = []
    for j, v in enumerate(views):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        block, _ = next_cells(model, owner, j, v, previous, end)
        cells.append(block)
    if cancel is not None and cancel.is_set():
        raise InterruptedError
    return Bank(
        owner, model, tuple(v[: end + RADIUS].copy() for v in views), tuple(cells), end
    )


class Final:
    """A short-lived model proxy. All calls except spatial convolution pass through."""

    def __init__(self, model, owner, bank):
        self.model = model
        self.owner = owner
        self.bank = bank
        self.reused = []

    def __getattr__(self, key):
        return getattr(self.model, key)

    @torch.inference_mode()
    def visual_cells(self, frames):
        result, used = next_cells(
            self.model, self.owner, len(self.reused), frames, self.bank, len(frames)
        )
        self.reused.append(used)
        return result
