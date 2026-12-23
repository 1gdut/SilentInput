"""Extract depth while recording. Never hold a queue of RGB or depth images."""

from dataclasses import dataclass

import numpy as np

from align import HALF_STEP, depth_pairs
from geometry import CHEEK_SPAN, Geometry, _mesh, depth_motion, depth_observation
from recording import read_frames
from vision import MAX_SECONDS, Take, sample_grid


@dataclass(frozen=True)
class MotionClip:
    mouth: np.ndarray
    geometry: Geometry


class MotionTake(Take):
    def __init__(self, *, cheek_span=CHEEK_SPAN):
        super().__init__()
        self.cheek_span = cheek_span
        self.ids = None
        self.vertices = []
        self.stamps = []
        self.observations = []

    def add_frame(self, frame):
        self.add(frame.timestamp, frame.mouth)
        if self.count > 2400 or self.duration > MAX_SECONDS + 0.1:
            raise ValueError("单次采集过长")
        if frame.mouth is not None:
            if frame.mesh_ids is None:
                self.vertices.append(None)
            else:
                if self.ids is None:
                    self.ids = frame.mesh_ids.copy()
                elif not np.array_equal(self.ids, frame.mesh_ids):
                    raise ValueError("网格顶点索引发生变化")
                # The received arrays may be views into a much larger packet.
                self.vertices.append(frame.mesh_vertices.copy())
        if (frame.depth_mm is not None and frame.rgb is not None
                and abs(frame.timestamp - frame.depth_timestamp) <= HALF_STEP + 1e-8):
            valid = np.isfinite(frame.depth_mm).any()
            self.stamps.append((frame.timestamp, frame.depth_timestamp, valid))
            self.observations.append(
                depth_observation(frame.depth_mm, cheek_span=self.cheek_span) if valid else None
            )

    def snapshot(self):
        prefix = super().snapshot()
        prefix.vertices = self.vertices.copy()
        prefix.stamps = self.stamps.copy()
        prefix.observations = self.observations.copy()
        return prefix

    def finish(self):
        mouth = super().finish()
        grid, indices = sample_grid(self.samples)
        ids = np.empty(0, np.uint16) if self.ids is None else self.ids
        xyz = np.full((len(grid), len(ids), 3), np.nan, np.float32)
        for i, index in enumerate(indices):
            if self.vertices[index] is not None:
                xyz[i] = self.vertices[index].astype(np.float32) * 1000
        mesh, mg = _mesh({
            "mesh_ids": ids, "mesh_mm": xyz,
            "source_time": np.asarray([self.samples[j][0] for j in indices]),
        }, grid)
        times = np.full(len(grid), np.nan)
        observations = [None] * len(grid)
        for slot, i in depth_pairs(grid, self.stamps):
            times[slot] = self.stamps[i][1]
            observations[slot] = self.observations[i]
        depth, dg = depth_motion(grid, times, observations)
        return MotionClip(mouth, Geometry(mesh, depth, mg, dg, self.cheek_span))


def read_motion_clip(path, *, cheek_span=CHEEK_SPAN):
    take = MotionTake(cheek_span=cheek_span)
    for frame in read_frames(path):
        take.add_frame(frame)
    return take.finish()
