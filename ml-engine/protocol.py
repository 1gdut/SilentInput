"""SI02, a single camera observation. See shared-protocol/protocol_spec.md."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"SI02"
HEADER = struct.Struct("<4sIddHH")
TRACKED, MOUTH, RGB, DEPTH, MESH = 1, 2, 4, 8, 16
SIDE = 128
MAX_VERTICES = 4096
MAX_PACKET = HEADER.size + SIDE**2 * (1 + 3 + 2) + MAX_VERTICES * 8


@dataclass(frozen=True)
class MultimodalFrame:
    seq_id: int
    timestamp: float
    depth_timestamp: float
    tracked: bool
    mouth: np.ndarray | None = None
    rgb: np.ndarray | None = None
    depth_mm: np.ndarray | None = None
    mesh_ids: np.ndarray | None = None
    mesh_vertices: np.ndarray | None = None

    @property
    def flags(self) -> int:
        return (
            (TRACKED if self.tracked else 0)
            | (MOUTH if self.mouth is not None else 0)
            | (RGB if self.rgb is not None else 0)
            | (DEPTH if self.depth_mm is not None else 0)
            | (MESH if self.mesh_ids is not None else 0)
        )


def validate_header(timestamp: float, depth_ts: float, flags: int, n: int):
    """Validate the SI02 frame metadata shared by network and HDF5 readers."""
    if flags & ~(TRACKED | MOUTH | RGB | DEPTH | MESH) or (flags and not flags & TRACKED):
        raise ValueError("invalid tracking or payload flags")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("invalid camera timestamp")
    if not math.isfinite(depth_ts) or depth_ts < 0 or bool(flags & DEPTH) != bool(depth_ts):
        raise ValueError("invalid depth timestamp or depth flag")
    if n > MAX_VERTICES or bool(flags & MESH) != bool(n):
        raise ValueError("invalid mesh count or mesh flag")


def validate_geometry(depth, ids, vertices):
    if depth is not None and (np.isinf(depth).any() or (depth <= 0).any()):
        raise ValueError("expected positive depth in mm or NaN")
    if ids is not None and ((ids[1:] <= ids[:-1]).any() or not np.isfinite(vertices).all()):
        raise ValueError("invalid mesh IDs or coordinates")


def decode_si02(packet: bytes) -> MultimodalFrame:
    """Parse one complete packet. Array views retain the packet, including in a queue."""
    if len(packet) < HEADER.size:
        raise ValueError("truncated SI02 header")
    magic, seq, timestamp, depth_ts, flags, n = HEADER.unpack_from(packet)
    if magic != MAGIC:
        raise ValueError("expected SI02")
    validate_header(timestamp, depth_ts, flags, n)
    image_bytes = (SIDE**2 if flags & MOUTH else 0) + (3 * SIDE**2 if flags & RGB else 0)
    expected = HEADER.size + image_bytes + (2 * SIDE**2 if flags & DEPTH else 0) + 8 * n
    if len(packet) != expected:
        raise ValueError(f"SI02 payload length {len(packet)}, expected {expected}")

    offset = HEADER.size

    def take(dtype, *shape):
        nonlocal offset
        array = np.frombuffer(packet, dtype=dtype, count=math.prod(shape), offset=offset)
        offset += array.nbytes
        return array.reshape(shape)

    mouth = take("u1", SIDE, SIDE) if flags & MOUTH else None
    rgb = take("u1", SIDE, SIDE, 3) if flags & RGB else None
    depth = take("<f2", SIDE, SIDE) if flags & DEPTH else None
    ids = take("<u2", n) if n else None
    vertices = take("<f2", n, 3) if n else None
    validate_geometry(depth, ids, vertices)
    return MultimodalFrame(seq, timestamp, depth_ts, bool(flags & TRACKED), mouth, rgb, depth, ids, vertices)


class SessionOrder:
    """Require fixed vertex identities, not just the same number of vertices."""

    def __init__(self):
        self.last_seq = None
        self.last_timestamp = None
        self.mesh_ids = None

    def observe(self, frame: MultimodalFrame) -> int:
        """Validate a session frame and return the number skipped since the previous one."""
        skipped = 0
        if self.last_seq is not None:
            skipped = frame.seq_id - self.last_seq - 1
            if skipped < 0 or frame.timestamp <= self.last_timestamp:
                raise ValueError("non-increasing sequence or camera timestamp")
        if frame.mesh_ids is not None:
            if self.mesh_ids is None:
                self.mesh_ids = frame.mesh_ids.copy()
            elif not np.array_equal(self.mesh_ids, frame.mesh_ids):
                raise ValueError("mesh identities changed during session")
        self.last_seq = frame.seq_id
        self.last_timestamp = frame.timestamp
        return skipped
