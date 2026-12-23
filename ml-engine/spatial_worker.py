import time

import torch

import ime_engine as ime
import spatial_prefix as early


class Phone(ime.InputPhone):
    request_key = None

    def update_prefix(self, take):
        key = self.request_key
        if not key:
            return
        stage = early.due(take.duration)
        if stage <= getattr(take, "preview_stage", 0):
            return
        if not hasattr(take, "owner"):
            take.owner = object()
        take.preview_stage = stage
        # Only the immutable image samples. Sensor values stay in MotionTake.
        self.prefix.emit((key, take.owner, take.samples.copy()))


class Worker(ime.InputWorker):
    def __init__(self, punctuation=False):
        super().__init__(punctuation)
        self.bank = None
        self.owner = None
        self.reset()

    def clear(self):
        with self.condition:
            self.cancel_drafts()
            self.bank = None
            self.owner = None

    def reset(self):
        with self.condition:
            self.clear()
            self.epoch = object()
            self.traces = []
            self.cost = []
            self.failures = 0
            self.skipped = 0
            self.peak = 0

    def submit(self, clip, source, stats="", stop=None):
        with self.condition:
            if not super().submit(clip, source, stats, stop):
                return False
            self.jobs[-1].owner = self.owner
            return True

    @torch.inference_mode()
    def partial(self, model, job):
        with self.condition:
            if job.cancel.is_set():
                return
            before, epoch = self.bank, self.epoch
        start = time.perf_counter()
        try:
            bank = early.extend(model, job.generation, job.clip, before, job.cancel)
            if model.device.type == "mps":
                torch.mps.synchronize()
        except InterruptedError:
            with self.condition:
                if self.epoch is epoch:
                    self.skipped += 1
            return
        except Exception:  # noqa: BLE001 - count any failure at the worker boundary
            with self.condition:
                if self.epoch is epoch:
                    self.failures += 1
            return
        with self.condition:
            if self.epoch is not epoch:
                return
            if job.cancel.is_set():
                self.skipped += 1
                return
            self.bank = bank
            self.peak = max(self.peak, bank.size)
            self.cost.append(1000 * (time.perf_counter() - start))

    def infer(self, model, job):
        if job.generation is not None:
            self.partial(model, job)
            return
        with self.condition:
            bank, self.bank = self.bank, None
        if job.owner is None:
            self.traces.append([len(job.clip.mouth), []])
            return super().infer(model, job)
        active = early.Final(model, job.owner, bank)
        # The list fills before the inherited method emits the result.
        self.traces.append([len(job.clip.mouth), active.reused])
        return super().infer(active, job)

    def stats(self):
        with self.condition:
            return {
                "traces": self.traces,
                "steps": self.cost,
                "bytes": self.peak,
                "aborted": self.skipped,
                "failed": self.failures,
            }
