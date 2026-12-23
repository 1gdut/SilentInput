"""Private SI02 archives. One HDF5 row per received camera packet, including tracking loss."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path
from time import strftime

import h5py
import numpy as np

from protocol import (
    DEPTH,
    HEADER,
    MAX_PACKET,
    MAX_VERTICES,
    MESH,
    MOUTH,
    RGB,
    SIDE,
    TRACKED,
    MultimodalFrame,
    SessionOrder,
    decode_si02,
    validate_geometry,
    validate_header,
)

_CLOCKS = {"seq_id": "<u4", "timestamp": "<f8", "depth_timestamp": "<f8", "flags": "<u2"}
_IMAGES = {
    "mouth": (MOUTH, "u1", (SIDE, SIDE)),
    "rgb": (RGB, "u1", (SIDE, SIDE, 3)),
    "depth_mm": (DEPTH, "<f2", (SIDE, SIDE)),
}
_BATCH = 16


class SessionRecorder:
    """A single recording, started lazily on the first validated packet."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.path = None
        self._file = None
        self._pending = []
        self._order = SessionOrder()

    def _dataset(self, name, dtype, shape=()):
        self._file.create_dataset(
            name, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype,
            chunks=(_BATCH, *shape), compression="lzf" if shape else None,
            fillvalue=np.nan if dtype == "<f2" else 0,
        )

    def _open(self):
        self.out_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.out_dir, prefix=strftime("si02_%Y%m%d_%H%M%S_"), suffix=".part.h5", delete=False
        ) as temp:
            self.path = Path(temp.name)
        self._file = h5py.File(self.path, "w")
        self._file.attrs["protocol"] = "SI02"
        self._file.attrs["complete"] = False
        for name, dtype in _CLOCKS.items():
            self._dataset(name, dtype)
        for name, (_, dtype, shape) in _IMAGES.items():
            self._dataset(name, dtype, shape)

    def add(self, frame: MultimodalFrame):
        if self.path is not None and self._file is None:
            raise RuntimeError("recording already closed")
        self._order.observe(frame)
        if self._file is None:
            self._open()
        self._pending.append(frame)
        if len(self._pending) >= _BATCH:
            self.flush()

    def flush(self):
        if not self._pending:
            return
        f = self._file
        start = len(f["seq_id"])
        stop = start + len(self._pending)
        names = [*_IMAGES]
        if self._order.mesh_ids is not None:
            if "mesh_ids" not in f:
                ids = self._order.mesh_ids
                f.create_dataset("mesh_ids", data=ids)
                self._dataset("mesh_vertices", "<f2", (len(ids), 3))
            names.append("mesh_vertices")
        for name in names:
            dataset = f[name]
            dataset.resize(stop, axis=0)
            rows = [getattr(frame, name) for frame in self._pending]
            if any(row is not None for row in rows):
                batch = np.full((len(rows), *dataset.shape[1:]), dataset.fillvalue, dtype=dataset.dtype)
                for i, row in enumerate(rows):
                    if row is not None:
                        batch[i] = row
                dataset[start:stop] = batch
        for name in _CLOCKS:
            dataset = f[name]
            dataset.resize(stop, axis=0)
            dataset[start:stop] = [getattr(frame, name) for frame in self._pending]
        f.flush()
        self._pending.clear()

    def close(self, complete=True) -> Path | None:
        if self._file is None:
            return self.path
        try:
            self.flush()
            self._file.attrs["complete"] = complete
        finally:
            self._file.close()
            self._file = None
        if complete:
            self.path = self.path.rename(self.path.with_suffix("").with_suffix(".h5"))
        return self.path


def _read_mobile(path):
    with path.open("rb") as stream:
        while prefix := stream.read(4):
            if len(prefix) != 4:
                raise ValueError("truncated SI02 length prefix")
            length, = struct.unpack("<I", prefix)
            if not HEADER.size <= length <= MAX_PACKET:
                raise ValueError("invalid SI02 packet length")
            packet = stream.read(length)
            if len(packet) != length:
                raise ValueError("truncated SI02 packet")
            yield decode_si02(packet)


def _read_h5(path):
    with h5py.File(path, "r") as f:
        if f.attrs.get("protocol") != "SI02" or not f.attrs.get("complete"):
            raise ValueError("expected a complete SI02 recording")
        names = [*_CLOCKS, *_IMAGES]
        if any(name not in f for name in names) or f["seq_id"].ndim != 1:
            raise ValueError("incomplete SI02 datasets")
        n = len(f["seq_id"])
        # Check shapes once. Presence flags always take precedence over fill values.
        for name, dtype in _CLOCKS.items():
            if f[name].shape != (n,) or f[name].dtype != dtype:
                raise ValueError(f"invalid metadata: {name}")
        for name, (_, dtype, shape) in _IMAGES.items():
            if f[name].shape != (n, *shape) or f[name].dtype != dtype:
                raise ValueError(f"invalid data: {name}")
        ids = None
        if ("mesh_ids" in f) != ("mesh_vertices" in f):
            raise ValueError("incomplete mesh in recording")
        if "mesh_ids" in f:
            indexes, vertices = f["mesh_ids"], f["mesh_vertices"]
            if (
                indexes.ndim != 1 or not 0 < len(indexes) <= MAX_VERTICES
                or indexes.dtype != "<u2" or vertices.dtype != "<f2"
                or vertices.shape != (n, len(indexes), 3)
            ):
                raise ValueError("invalid mesh in recording")
            ids = indexes[:]
            ids.flags.writeable = False
            names.append("mesh_vertices")
        datasets = {name: f[name] for name in names}
        for start in range(0, n, _BATCH):
            batch = {name: dataset[start:start + _BATCH] for name, dataset in datasets.items()}
            for i, raw_flags in enumerate(batch["flags"]):
                flags = int(raw_flags)
                timestamp = float(batch["timestamp"][i])
                depth_ts = float(batch["depth_timestamp"][i])
                frame_ids = ids if flags & MESH else None
                validate_header(timestamp, depth_ts, flags, 0 if frame_ids is None else len(frame_ids))
                images = {name: batch[name][i] for name, (bit, _, _) in _IMAGES.items() if flags & bit}
                xyz = batch["mesh_vertices"][i] if flags & MESH else None
                validate_geometry(images.get("depth_mm"), frame_ids, xyz)
                yield MultimodalFrame(
                    int(batch["seq_id"][i]), timestamp, depth_ts, bool(flags & TRACKED),
                    **images, mesh_ids=frame_ids, mesh_vertices=xyz,
                )


def read_frames(path: Path | str):
    """Read SI02 mobile exports (.si02) or Mac recordings (.h5), in acquisition order."""
    path = Path(path)
    order = SessionOrder()
    reader = _read_mobile if path.suffix.lower() == ".si02" else _read_h5
    for frame in reader(path):
        order.observe(frame)
        yield frame
    if order.last_seq is None:
        raise ValueError("empty recording")
