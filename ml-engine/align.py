"""Prepare synchronous, sparse RGB-D and mesh features for a video-only baseline.

Each measured depth frame can occupy at most one model time step. Pair it with
its own lower-face RGB image. Keep missing depth explicit, never replicate it.
"""

import argparse
from pathlib import Path

import numpy as np

from recording import read_frames
from setup_models import DATA
from vision import FPS, MAX_SECONDS, Take, sample_grid

HALF_STEP = 0.5 / FPS


def depth_pairs(grid, stamps):
    """Closest finite observation per 40 ms slot. Never reuse a depth timestamp."""
    pairs = []
    for i, (time, depth_time, valid) in enumerate(stamps):
        slot = round((depth_time - grid[0]) * FPS)
        if valid and 0 <= slot < len(grid):
            dt = abs(grid[slot] - depth_time)
            skew = abs(time - depth_time)
            if max(dt, skew) <= HALF_STEP + 1e-8:
                pairs.append((dt, skew, i, slot))
    used, occupied = set(), set()
    for _, _, i, slot in sorted(pairs):
        measured = stamps[i][1]
        if slot not in occupied and measured not in used:
            occupied.add(slot)
            used.add(measured)
            yield slot, i


def align(frames):
    take = Take()
    mouths = []
    depths = []
    for f in frames:
        take.add(f.timestamp, f.mouth)
        if take.count > 2400 or take.duration > MAX_SECONDS + 0.1:
            raise ValueError("单次采集过长")
        if f.mouth is not None:
            mouths.append(f)
        if f.depth_mm is not None and f.rgb is not None:
            depths.append(f)
    mouth = take.finish()
    grid, indices = sample_grid(take.samples)
    chosen = [mouths[j] for j in indices]
    ids = next((f.mesh_ids for f in mouths if f.mesh_ids is not None), np.array([], dtype=np.uint16))
    n = len(grid)
    mesh = np.full((n, len(ids), 3), np.nan, np.float32)
    rgb = np.zeros((n, 128, 128, 3), np.uint8)
    has_rgb = np.zeros(n, bool)
    depth = np.full((n, 128, 128), np.nan, np.float16)
    paired_rgb = np.zeros_like(rgb)
    depth_time = np.full(n, np.nan)
    depth_seq = np.full(n, -1, np.int64)
    for index, item in enumerate(chosen):
        if item.rgb is not None:
            rgb[index] = item.rgb
            has_rgb[index] = True
        if item.mesh_ids is not None:
            if not np.array_equal(ids, item.mesh_ids):
                raise ValueError("网格顶点索引发生变化")
            mesh[index] = item.mesh_vertices.astype(np.float32) * 1000
    stamps = [(f.timestamp, f.depth_timestamp, np.isfinite(f.depth_mm).any()) for f in depths]
    for slot, i in depth_pairs(grid, stamps):
        f = depths[i]
        depth[slot] = f.depth_mm
        depth_time[slot] = f.depth_timestamp
        depth_seq[slot] = f.seq_id
        paired_rgb[slot] = f.rgb
    return {
        "time": grid,
        "mouth": mouth,
        "source_time": np.array([f.timestamp for f in chosen]),
        "source_seq": np.array([f.seq_id for f in chosen]),
        "rgb": rgb,
        "rgb_mask": has_rgb,
        "mesh_mm": mesh,
        "mesh_ids": ids,
        "depth_mm": depth,
        "depth_rgb": paired_rgb,
        "depth_seq": depth_seq,
        "depth_time": depth_time,
        "valid_fraction": np.isfinite(depth).mean(axis=(1, 2)).astype(np.float32),
    }


def report(a):
    valid = a["depth_seq"] != -1
    n = len(a["time"])
    print(f"视觉 {n} 帧 · {FPS} Hz · 网格 {len(a['mesh_ids'])} 点 · 同步深度 {valid.sum()}/{n}")
    if valid.any():
        error = np.abs(a["depth_time"] - a["time"])[valid] * 1000
        print(
            f"相对模型网格的时差 p95 {np.percentile(error, 95):.2f} ms · "
            f"配对深度有效像素 {a['valid_fraction'][valid].mean():.1%}"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="将本机 SI02/HDF5 录制对齐到模型采样时刻，默认只统计")
    cli.add_argument("clip", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = align(read_frames(args.clip))
    report(result)
    if args.output:
        if not args.output.resolve().is_relative_to(DATA) or args.output.suffix != ".npz":
            cli.error("多模态对齐数据须保存到本地 data/ 下的 .npz 文件")
        args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            np.savez_compressed(output, **result)
