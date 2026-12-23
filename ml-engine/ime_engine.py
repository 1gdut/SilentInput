"""Explicit local input-method receiver. Anonymous pipes only. No UI, keystrokes or document text."""

import json
import math
import os
import re
import sys
from pathlib import Path

# Python -I drops the script directory. Add only this engine, never the caller's cwd.
if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtCore import QCoreApplication, QObject, QSocketNotifier as QSocketNotifier, QTimer, Signal

from capture import Phone
from dictation import punctuate
from geometry import INNER_SPAN
from infer_worker import InputWorker
from receiver import lan_ip

ID = re.compile("[a-f0-9]{32}")
LIMIT = 12
# Private queue tag. The pipe carries only an operation and a UUID.
DIRECT = "direct/"


def parse(line):
    d = json.loads(line)
    if not isinstance(d, dict):
        raise TypeError("invalid command")
    op = d.get("op")
    if op in ("listen", "quit") and set(d) == {"op"}:
        return op, None
    if (
        op in ("start", "direct", "split", "stop", "cancel")
        and set(d) == {"op", "id"}
        and isinstance(d["id"], str)
        and ID.fullmatch(d["id"])
    ):
        return op, d["id"]
    raise ValueError("unexpected envelope")


def emit(kind, **kwargs):
    print(
        json.dumps({"kind": kind, **kwargs}, ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


def sentence(result, *, direct=False):
    options = list(dict.fromkeys(x for x in result["choices"] if x))[:3]
    if not options:
        raise ValueError("无有效输出")
    if any(len(t) > 64 for t in options):
        # Older services carry a full candidate pool. Keep their packet budget unchanged.
        # The direct client already accepts 130 UTF-16 units per unmarked choice.
        if (
            not direct
            or set(result) - {"id", "reason", "choices"}
            or result["reason"]
            not in {"stop", "limit", "manual", "pause", "split", "tracking"}
            or not all(
                isinstance(t, str) and re.fullmatch("[一-鿿]{1,128}", t)
                for t in options
            )
        ):
            raise ValueError("无效的长片")
        if len(options[0]) <= 64:
            # A longer alternative cannot participate in the client's equal-length
            # word preference. Do not let it cancel an otherwise valid first choice.
            options = [t for t in options if len(t) <= 64]
    choices = [punctuate(x, result["reason"]) for x in options]
    hint = result.get("suggestion")
    pool = result.get("pool", ())
    original = options[0]
    if (
        hint
        and hint not in options
        and hint not in pool
        and len(hint) == len(original)
        and sum(a != b for a, b in zip(original, hint, strict=True)) == 1
        and all(
            "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff"
            for a, b in zip(original, hint, strict=True)
            if a != b
        )
    ):
        # A suggestion is a single edit. A separate question-mark change would invalidate
        # that invariant and must never make the original candidate disappear in the client.
        hint = hint + choices[0][len(original) :]
    else:
        hint = None
    piece = {"choices": choices, "suggestion": hint}
    # All numbered slots stay complete sentences. No cursor or edits travel back.
    more = list(
        dict.fromkeys(
            punctuate(t, result["reason"])
            for t in pool
            if 0 < len(t) <= 64 and t not in options
        )
    )
    reserve = [t for t in more if t not in choices and t != hint][: 108 - len(choices)]
    if reserve:
        piece["more"] = reserve
    return piece


def direct_layout(pieces, reasons, model):
    """Keep complete visual choices until stop. Only split for the client's mark slots."""
    from ime_punctuation import layout

    if model is None or len(pieces) != len(reasons):
        return pieces
    if all(len(p["choices"][0]) <= 65 for p in pieces):
        return layout(pieces, reasons, model)

    # The 0.5.3 client validates <=64 insertion positions per piece. A synthetic
    # limit is neutral to the mark model. Use only the original first choice for
    # both halves, so the client cannot splice two different visual hypotheses.
    chunks = []
    edges = []
    for p, why in zip(pieces, reasons, strict=True):
        original = p["choices"][0]
        if len(original) <= 65:
            chunks.append(p)
        else:
            if not re.fullmatch("[一-鿿]{65,128}[，。？]", original):
                return pieces
            mid = (len(original) - 1) // 2
            chunks.append({"choices": [original[:mid] + "，"], "suggestion": None})
            edges.append("limit")
            chunks.append({"choices": [original[mid:]], "suggestion": None})
        edges.append(why)
    if len(chunks) > LIMIT:
        return pieces
    marked = layout(chunks, edges, model)
    # Missing model or invalid marks must never put the synthetic comma into text.
    return pieces if marked is chunks else marked


class InputPhone(Phone):
    """Meter the existing ~100 ms visual comparisons without changing segmentation."""

    activity = Signal(int)

    def receive_sample(self, timestamp, mouth, frame=None):
        super().receive_sample(timestamp, mouth, frame)
        reference = self.stream.reference
        if mouth is None or reference is None or reference[0] != timestamp:
            # No valid observation. The indicator automatically decays to rest.
            return
        score = self.stream.motion_score
        if math.isfinite(score):
            # Compress fast movement while retaining contrast in the middle.
            magnitude = max(0.0, score - 0.6)
            self.activity.emit(round(-100.0 * math.expm1(-magnitude / 5.0)))


class Session(QObject):
    """Exactly one active dictation. Never reassign a late result to a subsequent client."""

    def __init__(self, loopback=False, send=emit, *, punctuation=False):
        super().__init__()
        self.punctuation = punctuation
        self.reasons = []
        self.loopback = loopback
        self.send = send
        self.phone = None
        self.worker = None
        self.request = None
        self.direct = False
        self.started = False
        self.ended = False
        self.abort = False
        self.pending = 0
        self.pieces = []
        self.phase = "offline"
        self.exiting = False
        self.stop_sent = False
        self.input = b""
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.expire)

    def listen(self):
        if self.worker or self.exiting:
            return
        host = "127.0.0.1" if self.loopback else lan_ip()
        if not host:
            self.send("error", code="network")
            return
        self.phone = InputPhone(False, host, 0)
        self.phone.cheek_span = INNER_SPAN
        self.phone.link_state.connect(self.status)
        self.phone.invitation.connect(self.invite)
        self.phone.input_started.connect(self.begin)
        self.phone.activity.connect(self.activity)
        self.phone.sentence.connect(self.queue)
        self.phone.input_ended.connect(self.end)
        self.phone.error.connect(self.problem)
        self.phone.finished.connect(self.closed)
        self.worker = InputWorker(self.punctuation)
        self.worker.ready.connect(self.ready)
        self.worker.result.connect(self.receive)
        self.worker.error.connect(self.failed)
        self.worker.failed.connect(self.unavailable)
        self.worker.start()

    def unavailable(self, *_):
        self.send("error", code="model")
        self.shutdown()

    def closed(self):
        if not self.exiting:
            self.send("error", code="closed")
            self.shutdown()

    def ready(self, *_):
        if not self.exiting:
            self.phone.start()

    def invite(self, value):
        self.send("invite", ticket=value)

    def status(self, value):
        self.phase = value
        if value == "offline":
            if self.request:
                self.abort = True
                if not self.started:
                    self.ended = True
                self.finish()
            self.send("offline")
        elif value == "ready" and not self.request:
            self.send("ready")

    def problem(self, *_):
        if self.request:
            self.abort = True
            if not self.started:
                self.ended = True
            self.finish()
        else:
            self.send("error", code="camera")

    def command(self, op, request):
        if op == "quit":
            self.shutdown()
            return
        if self.exiting:
            return
        if op == "listen":
            self.listen()
            return
        if op in ("start", "direct"):
            if self.request is not None or self.phase != "ready" or not self.phone:
                self.send("rejected", id=request, code="busy")
                return
            self.request = request
            self.direct = op == "direct"
            self.stop_sent = self.started = self.ended = self.abort = False
            self.pieces = []
            self.reasons = []
            self.timer.start(90000)
            self.phone.request("ready")
            return
        if request != self.request or not self.request:
            return
        if op == "split" and self.started and not self.ended:
            self.phone.boundary.set()
        if op == "cancel":
            self.abort = True
            self.pieces.clear()
        if op in ("cancel", "stop") and not self.stop_sent:
            self.stop_sent = True
            if self.started and not self.ended:
                self.phone.request("recording")

    def expire(self):
        if self.request:
            self.command("cancel", self.request)

    def begin(self):
        if not self.request or self.started:
            self.phone.request("recording")
            return
        self.started = True
        if not self.abort:
            self.send("recording", id=self.request)
        if self.stop_sent:
            self.phone.request("recording")

    def activity(self, level):
        if (
            self.direct
            and self.request
            and self.started
            and not (self.stop_sent or self.ended or self.abort or self.exiting)
            and 0 <= level <= 100
        ):
            self.send("motion", id=self.request, level=level)

    def queue(self, take, reason):
        if not self.request or not self.started or self.abort:
            return
        try:
            source = DIRECT + self.request if self.direct else self.request
            if self.pending + len(self.pieces) >= LIMIT or not self.worker.submit(
                take.finish(), source, reason
            ):
                raise ValueError("busy")
            self.pending += 1
        except (ValueError, RuntimeError):
            self.command("cancel", self.request)

    def receive(self, result):
        if result["id"] != self.request or self.pending <= 0:
            return
        self.pending -= 1
        if not self.abort:
            try:
                self.pieces.append(
                    sentence(result, direct=self.direct and self.punctuation)
                )
                self.reasons.append(result["reason"])
            except (ValueError, KeyError):
                self.command("cancel", self.request)
        self.finish()

    def failed(self, *_):
        if self.request and self.pending > 0:
            self.pending -= 1
            self.command("cancel", self.request)
            self.finish()

    def end(self, complete, _stop):
        if not self.request:
            self.phone.composing.clear()
            return
        self.abort |= not complete
        self.ended = True
        if not self.abort:
            self.send("decoding", id=self.request)
        self.finish()

    def finish(self):
        if not self.request or not self.ended or self.pending:
            return
        self.timer.stop()
        request = self.request
        self.request = None
        self.phone.composing.clear()
        if self.abort or not self.pieces or self.exiting:
            self.send("discarded", id=request)
        else:
            # If the last segment hit a duration limit it no longer has a continuation.
            last = self.pieces[-1]
            for key in ("choices", "more"):
                if key in last:
                    last[key] = [
                        s[:-1] + "。" if s.endswith("，") else s for s in last[key]
                    ]
            if (last["suggestion"] or "").endswith("，"):
                last["suggestion"] = last["suggestion"][:-1] + "。"
            pieces = self.pieces
            if self.direct and self.punctuation:
                pieces = direct_layout(pieces, self.reasons, self.worker.punctuator)
            self.send("result", id=request, pieces=pieces)
        self.pieces = []
        self.reasons = []
        if self.phase == "ready":
            self.send("ready")

    def read_commands(self, *_):
        chunk = os.read(0, 4096)
        if not chunk:
            self.shutdown()
            return
        self.input += chunk
        while b"\n" in self.input:
            line, self.input = self.input.split(b"\n", 1)
            try:
                if len(line) > 256:
                    raise ValueError("size")
                op, request = parse(line)
            except (ValueError, TypeError, UnicodeError):
                self.shutdown()
                return
            self.command(op, request)
        if len(self.input) > 256:
            self.shutdown()

    def shutdown(self):
        if self.exiting:
            return
        self.exiting = True
        if hasattr(self, "notifier"):
            self.notifier.setEnabled(False)
        self.timer.stop()
        self.send = lambda *a, **kw: None
        for task in (self.phone, self.worker):
            if task:
                task.requestInterruption()
        self.drain()

    def drain(self):
        if any(t is not None and t.isRunning() for t in (self.phone, self.worker)):
            QTimer.singleShot(30, self.drain)
        else:
            QCoreApplication.quit()
