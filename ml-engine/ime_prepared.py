"""Explicit camera connection, prepared frames and tail recovery."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("需要隔离的输入法进程")
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import ime_engine as ime
from rescue_worker import Worker
from spatial_worker import Phone as PrefixPhone
from tail_replace import REPLACE, ImmediateTail


class Phone(PrefixPhone):
    def start_input(self, cheek_span=None):
        if self.request_key is None:
            return super().start_input(cheek_span)
        self.boundary.clear()
        self.next_prefix = 25
        self.stream = ImmediateTail(
            self.emit_sentence, cheek_span=cheek_span, auto=self.auto_split
        )
        self.input_started.emit()


class Session(ime.Session):
    def __init__(self, *, loopback, send=ime.emit):
        super().__init__(loopback=loopback, send=send, punctuation=True)
        self.cut = None
        self.replaced = False
        self.retiring = False

    def listen(self):
        # Explicit construction avoids global patches to the everyday receiver.
        if self.worker or self.exiting:
            return
        host = "127.0.0.1" if self.loopback else ime.lan_ip()
        if not host:
            self.send("error", code="network")
            return
        phone = self.phone = Phone(False, host, 0)
        phone.cheek_span = ime.INNER_SPAN
        phone.link_state.connect(self.status)
        phone.invitation.connect(self.invite)
        phone.input_started.connect(self.begin)
        phone.activity.connect(self.activity)
        phone.sentence.connect(self.queue)
        phone.input_ended.connect(self.end)
        phone.error.connect(self.problem)
        phone.finished.connect(self.closed)
        phone.prefix.connect(self.preview)
        worker = self.worker = Worker(self.punctuation)
        worker.ready.connect(self.ready)
        worker.result.connect(self.receive)
        worker.error.connect(self.failed)
        worker.failed.connect(self.unavailable)
        worker.start()

    def release_images(self):
        self.cut = None
        if self.phone:
            self.phone.request_key = None
        if self.worker:
            self.worker.clear()

    def command(self, op, request):
        if (
            op in ("start", "direct")
            and not self.exiting
            and self.request is None
            and self.phase == "ready"
            and self.phone
            and self.worker
        ):
            self.worker.reset()
            self.cut = None
            self.retiring = self.replaced = False
            self.phone.request_key = request if op == "direct" else None
        elif op == "cancel" and request and request == self.request:
            self.release_images()
        super().command(op, request)

    def preview(self, item):
        key, owner, samples = item
        if (
            self.direct
            and key
            and key == self.request
            and self.started
            and self.worker
            and not (self.stop_sent or self.abort or self.ended or self.exiting)
        ):
            self.worker.preview(samples, owner)

    def queue(self, take, reason):
        if (
            not self.request
            or not self.started
            or self.abort
            or self.ended
            or self.exiting
        ):
            return
        if not self.direct:
            if reason == REPLACE:
                self.command("cancel", self.request)
                return
            return super().queue(take, reason)
        if self.replaced:
            self.command("cancel", self.request)
            return
        self.worker.owner = getattr(take, "owner", None)
        try:
            if reason == REPLACE:
                self.replace_tail(take)
            else:
                super().queue(take, reason)
                self.cut = (
                    (self.request, take.start, take.count, reason)
                    if (not self.abort and reason in ("pause", "limit"))
                    else None
                )
        except (ValueError, RuntimeError):
            self.command("cancel", self.request)
        finally:
            self.worker.owner = None

    def replace_tail(self, take):
        cut, self.cut = self.cut, None
        if (
            not cut
            or cut[:2] != (self.request, take.start)
            or cut[2] >= take.count
            or not 1 <= self.pending + len(self.pieces) <= ime.LIMIT
            or len(self.pieces) != len(self.reasons)
            or (not self.pending and self.reasons[-1] != cut[3])
        ):
            raise ValueError("短尾与上一分段不匹配")
        self.replaced = True
        action = self.worker.replace_last(take.finish(), ime.DIRECT + self.request)
        if action == "queued" and self.pending:
            return
        if action != "submitted":
            raise ValueError("不能替换上一分段")
        if self.pending:
            # FIFO: the obsolete result is immediately before the replacement.
            # Earlier segments still count. Never send either version before END.
            self.retiring = True
        else:
            self.pieces.pop()
            self.reasons.pop()
        self.pending += 1

    def receive(self, result):
        if result["id"] != self.request or self.pending <= 0:
            return
        if self.retiring and self.pending == 2:
            self.retiring = False
            self.pending -= 1
        elif result.get("retired"):
            self.failed()
        else:
            super().receive(result)

    def finish(self):
        if self.request and self.ended and not self.pending:
            self.release_images()
        super().finish()

    def status(self, value):
        if value == "offline":
            self.release_images()
        super().status(value)

    def shutdown(self):
        self.release_images()
        super().shutdown()


def serve(*, loopback):
    os.umask(0o077)
    torch.set_num_threads(3)
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.25)
    app = ime.QCoreApplication([])
    bridge = Session(loopback=loopback)
    bridge.notifier = ime.QSocketNotifier(0, ime.QSocketNotifier.Type.Read)
    bridge.notifier.activated.connect(bridge.read_commands)
    return app.exec()


if __name__ == "__main__":
    if sys.argv[1:] not in (["--punctuation"], ["--punctuation", "--loopback"]):
        raise SystemExit("需要标准输入法启动参数")
    sys.exit(serve(loopback="--loopback" in sys.argv))
