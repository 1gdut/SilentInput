"""Receive visual-only SI02 packets on a trusted LAN, or replay a local recording."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import logging
import secrets
import subprocess
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve as ws_serve
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from protocol import MAX_PACKET, SessionOrder, decode_si02
from recording import SessionRecorder, read_frames

DEFAULT_PORT = 8765
DEFAULT_RECORD_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_recordings"
_NETWORKS = tuple(map(ipaddress.ip_network, ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
LOG = logging.getLogger("silentinput.receiver")


def _local(address: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(address)
    except ipaddress.AddressValueError:
        return False
    return any(ip in network for network in _NETWORKS)


def lan_ip() -> str | None:
    """Resolve common macOS interfaces locally, without contacting a remote service."""
    for interface in ("en0", "en1"):
        try:
            result = subprocess.run(
                ["/usr/sbin/ipconfig", "getifaddr", interface],
                capture_output=True, text=True, timeout=1, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        address = result.stdout.strip()
        if result.returncode == 0 and _local(address):
            return address
    return None


def pairing_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


class SessionStats:
    """Capture-rate metrics; no assumptions about Mac vs. iPhone wall clocks."""

    def __init__(self):
        self.frames = self.tracked = self.skipped = 0
        self.rgb = self.mouth = self.mesh = self.depth = self.unique_depth = 0
        self.valid_pixels = self.total_pixels = 0
        self._start = self._last_depth = None
        self._skew_ms = deque(maxlen=36_000)
        self._order = SessionOrder()

    def observe(self, frame):
        self.skipped += self._order.observe(frame)
        self.frames += 1
        if self._start is None:
            self._start = frame.timestamp
        self.tracked += frame.tracked
        self.rgb += frame.rgb is not None
        self.mouth += frame.mouth is not None
        self.mesh += frame.mesh_ids is not None
        if frame.depth_mm is not None:
            self.depth += 1
            if self._last_depth is None or frame.depth_timestamp > self._last_depth:
                self.unique_depth += 1
                self._last_depth = frame.depth_timestamp
            self._skew_ms.append(abs(frame.timestamp - frame.depth_timestamp) * 1000)
            self.valid_pixels += np.count_nonzero(np.isfinite(frame.depth_mm))
            self.total_pixels += frame.depth_mm.size

    @property
    def fps(self):
        if self.frames < 2:
            return 0.0
        return (self.frames - 1) / (self._order.last_timestamp - self._start)

    def summary(self) -> str:
        if not self.frames:
            return "无采集帧"
        scale = self.fps / self.frames
        summary = (
            f"{self.frames} 帧 · 序号缺 {self.skipped} 帧 · 跟踪 {self.tracked/self.frames:.1%} · "
            f"总/嘴/RGB/网格/新深度 FPS {self.fps:.1f}/{self.mouth*scale:.1f}/{self.rgb*scale:.1f}/"
            f"{self.mesh*scale:.1f}/{self.unique_depth*scale:.1f} · 深度 {self.depth}/{self.frames}"
        )
        if self.depth:
            p50, p95, peak = np.percentile(self._skew_ms, [50, 95, 100])
            summary += (
                f" · 有效像素 {self.valid_pixels/self.total_pixels:.1%}"
                f" · |图像−深度| p50/p95/max {p50:.2f}/{p95:.2f}/{peak:.2f} ms"
            )
        return summary


@asynccontextmanager
async def serve(
    host: str,
    port: int = DEFAULT_PORT,
    *,
    code: str,
    on_frame=None,
    on_event=None,
    on_saved=None,
    link=None,
    can_pair=None,
    max_duration=None,
    record_dir: Path | str | None = None,
    verbose: bool = False,
):
    """One phone per receiver. Callbacks run synchronously; enqueue expensive work elsewhere.

    Events are paired, start (on first frame), stop or aborted, then disconnected.
    A connection with no frames only emits paired and disconnected.
    """
    if not _local(host) and host != "0.0.0.0":
        raise ValueError("host must be a private IPv4 address, loopback, or 0.0.0.0")
    if not (isinstance(code, str) and len(code) == 6 and code.isascii() and code.isdigit()):
        raise ValueError("expected a six-digit pairing code")

    busy = False
    failures = deque(maxlen=6)

    def emit(event):
        if on_event is not None:
            on_event(event)
        if verbose:
            print(f"[SI02] {event}", flush=True)

    async def controlled(ws):
        """A normal socket close cannot commit a take. Only END can."""
        stats = recorder = None
        link.socket = ws
        try:
            await ws.send("SI02 LINKED")
            link.update("ready")
            while True:
                # A connected phone can sit idle. A lost camera must not leave a live dictation open.
                if link.dictation and stats is not None:
                    packet = await asyncio.wait_for(ws.recv(), timeout=5)
                else:
                    packet = await ws.recv()
                if packet == "NOFACE" and link.state == "starting":
                    link.update("ready")
                    emit("no_face")
                    continue
                if packet == "BEGIN" and link.state == "starting" and (not can_pair or can_pair()):
                    stats = SessionStats()
                    recorder = SessionRecorder(Path(record_dir)) if record_dir is not None else None
                    link.update("recording")
                    emit("start")
                    continue
                if stats is None:
                    await ws.close(1008, "wait for START")
                    return
                if packet == "END":
                    path = recorder.close(True) if recorder is not None else None
                    received = stats.frames > 0
                    ok = received and (on_saved is None or (path is not None and on_saved(path, stats) is not False))
                    stats = recorder = None
                    emit("stop" if received else "aborted")
                    await ws.send("SAVED" if ok else "RETRY")
                    link.update("ready")
                    continue
                if not isinstance(packet, bytes):
                    await ws.close(1007, "invalid message")
                    return
                frame = decode_si02(packet)
                stats.observe(frame)
                if stats.frames == 1:
                    first = frame.timestamp
                if (not link.dictation and (stats.frames > 2400 or frame.timestamp - first > (max_duration or 15.1))):
                    await ws.close(1009, "utterance too long")
                    return
                if recorder is not None:
                    recorder.add(frame)
                if on_frame:
                    on_frame(frame)
        except ConnectionClosed:
            pass
        except TimeoutError:
            await ws.close(1011, "camera stalled")
        except (ValueError, TypeError):
            await ws.close(1007, "invalid SI02 frame")
        finally:
            link.socket = None
            link.update("offline")
            if stats is not None:
                if recorder is not None:
                    recorder.close(False)
                emit("aborted")

    async def handle(ws):
        nonlocal busy
        if not _local(ws.remote_address[0]) or ws.request.path != "/":
            await ws.close(1008, "LAN only")
            return
        if len(failures) == failures.maxlen and time.monotonic() - failures[0] < 30:
            await ws.close(1008, "try again later")
            return
        try:
            hello = await asyncio.wait_for(ws.recv(), 6)
        except (TimeoutError, ConnectionClosed):
            return
        linked = False
        if link is not None and isinstance(hello, str):
            if link.dictation:
                linked = any(secrets.compare_digest(hello.encode(), f"SI02 INPUT {key}".encode())
                             for key in (link.key, code))
            elif record_dir is not None and on_saved is not None:
                linked = secrets.compare_digest(hello.encode(), f"SI02 LINK {link.key}".encode())
        if not linked and (
            not isinstance(hello, str) or not secrets.compare_digest(hello.encode(), f"SI02 {code}".encode())
        ):
            failures.append(time.monotonic())
            await ws.close(1008, "pairing failed")
            return
        if busy or (not linked and can_pair is not None and not can_pair()):
            await ws.close(1013, "already paired")
            return

        busy = True
        if linked:
            try:
                await controlled(ws)
            finally:
                busy = False
                emit("disconnected")
            return
        stats = SessionStats()
        recorder = SessionRecorder(Path(record_dir)) if record_dir is not None else None
        complete = False
        next_update = time.monotonic() + 1
        try:
            await ws.send("SI02 OK")
            emit("paired")
            while True:
                packet = await ws.recv()
                try:
                    if not isinstance(packet, bytes):
                        raise TypeError("binary SI02 packets required")
                    frame = decode_si02(packet)
                    stats.observe(frame)
                except (ValueError, TypeError) as exc:
                    LOG.warning("拒绝无效采集帧 %s", exc)
                    await ws.close(1007, "invalid SI02 frame")
                    return
                if stats.frames == 1:
                    first_time = frame.timestamp
                    emit("start")
                if max_duration is not None and frame.timestamp - first_time > max_duration:
                    await ws.close(1009, "utterance too long")
                    return
                if recorder is not None:
                    recorder.add(frame)
                if on_frame is not None:
                    on_frame(frame)
                if verbose and time.monotonic() >= next_update:
                    print(stats.summary(), flush=True)
                    next_update = time.monotonic() + 1
        except ConnectionClosedOK as exc:
            # Only an explicit normal stop on the phone finishes an utterance.
            complete = exc.rcvd is not None and exc.rcvd.code == 1000
        except ConnectionClosed:
            LOG.warning("传输中断，仅保留已接收部分")
        finally:
            try:
                if recorder is not None:
                    path = recorder.close(complete)
                    if path is not None and complete and on_saved is not None:
                        on_saved(path, stats)
                    if path is not None and verbose:
                        print(f"录制文件 {path}", flush=True)
                if stats.frames:
                    if verbose:
                        print(stats.summary(), flush=True)
                    emit("stop" if complete else "aborted")
            finally:
                busy = False
                emit("disconnected")

    async with ws_serve(
        handle, host, port, max_queue=4, max_size=MAX_PACKET,
        origins=[None], compression=None, close_timeout=2,
    ) as server:
        yield server


async def main():
    parser = argparse.ArgumentParser(description="接收 iPhone SI02 视觉数据或回放本地录制")
    parser.add_argument("--host", help="Mac 私网 IPv4，默认尝试 en0/en1，找不到则仅本机")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="每次连接保存独立 HDF5，默认不保存")
    mode.add_argument("--replay", type=Path, help="读取 .h5 或 .si02 并汇总，无网络监听")
    args = parser.parse_args()
    if args.replay:
        stats = SessionStats()
        for frame in read_frames(args.replay):
            stats.observe(frame)
        print(stats.summary())
        return

    host = args.host or lan_ip() or "127.0.0.1"
    code = pairing_code()
    out = DEFAULT_RECORD_DIR if args.record else None
    async with serve(host, args.port, code=code, record_dir=out, verbose=True) as server:
        ip = (lan_ip() or "<Mac 私网 IPv4>") if host == "0.0.0.0" else host
        port = server.sockets[0].getsockname()[1]
        print("只在可信私网使用，WebSocket 未加密。配对码仅用于防误连。")
        if host.startswith("127."):
            print("仅限本机回环测试。真机请用 --host 指定 Mac 私网地址。")
        print(f"ws://{ip}:{port}/    配对码 {code}    录制 {out or '关闭'}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError) as error:
        raise SystemExit(f"无法进行采集或回放，{error}")
