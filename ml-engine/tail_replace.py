"""Isolated direct-input experiment. No change to the installed engine or SI02.

Start decoding automatic cuts immediately. A short trailing take at stop may
replace the most recent automatic cut of this request, but may never append
its own partial text. No speculative text leaves the process.
"""

from ime_engine import DIRECT, InputWorker
from stable_tail import StableTail

REPLACE = "replace_automatic_tail"


class ImmediateTail(StableTail):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.delivered = 0

    def _release(self):
        # This cut was already submitted. Drop only our short-lived reference.
        self.pending = None

    def _dispatch(self, take, reason):
        self._release()
        if self.auto and reason in ("pause", "limit"):
            self.pending = take, reason
        if reason == "stop" and self.rescues > self.delivered:
            self.delivered = self.rescues
            reason = REPLACE
        self.send(take, reason)


class ReplaceableWorker(InputWorker):
    """The existing single serial consumer is the only producer of results."""

    def __init__(self, punctuation=False):
        super().__init__(punctuation)
        self.last_token = None
        self.last_source = None

    def submit(self, clip, source, stats="", stop=None):
        with self.condition:
            if not super().submit(clip, source, stats, stop):
                return False
            self.last_token = self.jobs[-1].cancel
            self.last_source = source
            return True

    def replace_last(self, clip, source):
        with self.condition:
            if (
                not source.startswith(DIRECT)
                or self.last_source != source
                or self.last_token is None
            ):
                raise ValueError("不能替换别的请求")
            if self.jobs:
                queued = self.jobs[-1]
                if queued.cancel is not self.last_token or queued.stats not in (
                    "pause",
                    "limit",
                ):
                    raise ValueError("队尾不符")
                # Work still queued. Keep pending count and FIFO position unchanged.
                queued.clip = clip
                queued.stats = "stop"
                self.last_token = None
                return "queued"
            # Work in flight, its result in transit, or already delivered. A
            # completed worker may still emit one late result. Drain by order.
            self.last_token.set()
            if not self.submit(clip, source, "stop"):
                raise RuntimeError("不能提交修订")
            self.last_token = None
            return "submitted"

    def infer(self, model, job):
        try:
            if job.cancel.is_set():
                raise InterruptedError
            super().infer(model, job)
        except InterruptedError:
            if not job.cancel.is_set() or not job.source.startswith(DIRECT):
                raise
            # This is a private queue completion, never a candidate or wire message.
            self.result.emit({"id": job.source.removeprefix(DIRECT), "retired": True})
