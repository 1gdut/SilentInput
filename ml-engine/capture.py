"""Qt workers. Device and network sessions exist only after an explicit click."""

import asyncio
import contextlib
import queue
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from websockets.exceptions import ConnectionClosed

from dictation import Segmenter
from pairing import Link, handoff
from receiver import (
    DEFAULT_PORT,
    DEFAULT_RECORD_DIR,
    SessionStats,
    lan_ip,
    pairing_code,
    serve,
)
from setup_models import DATA
from vision import FPS, MouthTracker, Take


class Source(QThread):
    opened = Signal(str)
    preview = Signal(object, object, object, str)
    recording = Signal(bool)
    complete = Signal(object, str, float)
    prefix = Signal(object)
    drafts_enabled = False
    error = Signal(str)
    input_started = Signal()
    sentence = Signal(object, str)
    input_ended = Signal(bool, float)
    auto_split = True
    stream = None

    def __init__(self):
        super().__init__()
        self.boundary = threading.Event()

    def start_input(self, cheek_span=None):
        self.boundary.clear()
        self.next_prefix = 25
        self.stream = Segmenter(self.emit_sentence, cheek_span=cheek_span, auto=self.auto_split)
        self.input_started.emit()

    def emit_sentence(self, take, reason):
        self.next_prefix = 25
        self.sentence.emit(take, reason)

    def receive_sample(self, timestamp, mouth, frame=None):
        if self.boundary.is_set():
            self.boundary.clear()
            self.stream.flush("manual")
        self.stream.feed(timestamp, mouth, frame)
        if self.stream.take is not None:
            self.update_prefix(self.stream.take)

    def end_input(self, complete=True):
        stop = time.monotonic()
        if self.stream is None:
            return
        if complete:
            self.stream.flush()
        self.stream = None
        self.input_ended.emit(complete, stop)

    def progress(self):
        if self.stream.take is None:
            return "等待口型变化"
        return f"第 {self.stream.count + 1} 句 · {self.stream.take.duration:.1f} 秒"

    def begin_take(self):
        self.next_prefix = 25
        self.recording.emit(True)

    def update_prefix(self, take):
        if self.drafts_enabled and take.duration * FPS >= self.next_prefix - 0.5:
            self.next_prefix += 16
            self.prefix.emit(take.snapshot())

    def finish_take(self, take, stats="", *, stop=None):
        if self.isInterruptionRequested():
            return
        self.recording.emit(False)
        if stop is None:
            stop = time.monotonic()
        try:
            self.complete.emit(take.finish(), stats, stop)
        except ValueError as exc:
            self.error.emit(str(exc))

    def run(self):
        try:
            self.capture()
        except Exception as exc:  # noqa: BLE001 - worker boundary, show failure in the UI
            self.error.emit(f"采集未启动或已中断 · {exc}")
        finally:
            self.end_input(False)


class Camera(Source):
    def __init__(self):
        super().__init__()
        self.record = threading.Event()

    def capture(self):
        tracker = MouthTracker()
        camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        previous = 0
        try:
            if not camera.isOpened():
                raise RuntimeError("无法打开相机，请检查 macOS 的相机权限或使用本地视频")
            self.opened.emit("")
            while not self.isInterruptionRequested():
                ok, image = camera.read()
                if not ok:
                    raise RuntimeError("无法读取摄像头画面")
                now = time.monotonic()
                mouth = tracker.track(image)
                if self.record.is_set():
                    if self.stream is None:
                        self.start_input()
                    self.receive_sample(now, mouth)
                elif self.stream is not None:
                    self.end_input()
                if now - previous > 0.08:
                    previous = now
                    status = "口型已定位" if mouth is not None else "请保持单人正对镜头"
                    if self.stream is not None:
                        status += "   " + self.progress()
                    self.preview.emit(mouth, None, None, status)
        finally:
            camera.release()


def depth_view(depth):
    """Per-frame display only. Missing depth stays black. Archives retain metric values."""
    valid = np.isfinite(depth)
    image = np.zeros(depth.shape, np.uint8)
    if np.any(valid):
        pixels = depth[valid].astype(np.float32)
        image[valid] = np.clip(138 + (np.median(pixels) - pixels) * 1.5, 1, 255).astype(np.uint8)
    cmap = cv2.applyColorMap(image, cv2.COLORMAP_VIRIDIS)
    cmap[~valid] = 0
    return cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)


class Phone(Source):
    invitation = Signal(str)
    link_state = Signal(str)

    def __init__(self, save=False, host=None, port=DEFAULT_PORT):
        super().__init__()
        # HDF5 LZF compression exceeds the default Qt worker stack on macOS.
        self.setStackSize(8 * 1024 * 1024)
        self.save = save
        self.host = host
        self.port = port
        self.code = pairing_code()
        self.cheek_span = None
        self.link = Link(self.link_state.emit, dictation=True)
        self.commands = queue.SimpleQueue()
        self.composing = threading.Event()

    def request(self, expected):
        # A queued stop can never become a start if the phone finished first.
        self.commands.put((self.link.socket, expected))

    async def offer(self, ticket):
        with contextlib.suppress(OSError, TimeoutError, ValueError, TypeError, KeyError):
            await handoff(ticket, DATA)

    def capture(self):
        asyncio.run(self.listen())

    async def listen(self):
        host = self.host or lan_ip()
        if not host:
            raise RuntimeError("未找到局域网 IPv4，请连接 Wi-Fi 或改用离线样本")
        self.take = None
        async with serve(
            host,
            self.port,
            code=self.code,
            on_event=self.receive_event,
            on_frame=self.frame,
            record_dir=DEFAULT_RECORD_DIR if self.save else None,
            link=self.link,
            can_pair=lambda: not self.composing.is_set(),
            max_duration=15.1,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            self.opened.emit(f"{host}:{port}\n{self.code[:3]} {self.code[3:]}")
            ticket = self.link.invite(f"{host}:{port}")
            self.invitation.emit(ticket)
            offer = None if self.host else asyncio.create_task(self.offer(ticket))
            try:
                while not self.isInterruptionRequested():
                    while not self.commands.empty():
                        ws, expected = self.commands.get_nowait()
                        if ws is not None and ws is self.link.socket:
                            with contextlib.suppress(ConnectionClosed, ConnectionError):
                                await self.link.toggle(True, expected=expected)
                    await asyncio.sleep(.025)
            finally:
                if offer is not None:
                    offer.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await offer

    def receive_event(self, event):
        if event == "start":
            controlled = self.link.state == "recording"
            if controlled:
                # Keep legacy one-shot clients out until even late results have drained.
                self.composing.set()
                self.start_input(self.cheek_span)
            elif self.cheek_span is not None:
                from motion_take import MotionTake

                self.take = MotionTake(cheek_span=self.cheek_span)
            else:
                self.take = Take()
            self.last_frame = None
            self.stats = SessionStats()
            self.last_preview = -1
            self.last_depth = None
            self.depth_time = -1
            if not controlled:
                self.begin_take()
        elif event == "no_face":
            self.error.emit("暂未定位到口型，请正对手机后再按 ⌘ ↩")
        elif event in ("stop", "aborted") and self.stream is not None:
            self.end_input(event == "stop")
        elif event == "stop":
            self.finish_take(self.take, self.stats.summary(), stop=self.last_frame)
            self.take = None
        elif event == "aborted":
            self.recording.emit(False)
            self.error.emit("连接中断，已丢弃未完成的句子")
            self.take = None

    def frame(self, frame):
        self.last_frame = time.monotonic()
        if self.stream is not None:
            self.receive_sample(frame.timestamp, frame.mouth, frame)
        elif self.cheek_span is not None:
            self.take.add_frame(frame)
        else:
            self.take.add(frame.timestamp, frame.mouth)
        if self.stream is None:
            self.update_prefix(self.take)
        self.stats.observe(frame)
        if frame.depth_mm is not None:
            self.last_depth = frame.depth_mm
            self.depth_time = frame.timestamp
        if frame.timestamp - self.last_preview < 0.09:
            return
        self.last_preview = frame.timestamp
        depth = None
        if frame.timestamp - self.depth_time < 0.25 and self.last_depth is not None:
            depth = depth_view(self.last_depth)
        stats = self.stats
        fps = stats.fps
        progress = self.progress() if self.stream is not None else f"{self.take.duration:.1f} s"
        label = (
            f"{progress}    画面 {fps:.0f} fps    "
            f"深度 {fps * stats.unique_depth / stats.frames:.0f} fps"
        )
        if frame.mouth is None:
            label = "口型丢失 · 请正对镜头"
        self.preview.emit(frame.mouth, frame.rgb, depth, label)
