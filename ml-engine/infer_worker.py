"""One opt-in receiver worker. Only an explicitly activated local motion profile can be used."""

import threading
from collections import deque
from dataclasses import dataclass, field

import reader
from motion_profile import DEFAULT, MotionProfile
from PySide6.QtCore import QThread, Signal


@dataclass
class Job:
    clip: object
    source: str = ""
    stats: str = ""
    generation: object = None
    owner: object = None
    cancel: threading.Event = field(default_factory=threading.Event)


class InputWorker(QThread):
    ready = Signal(str)
    result = Signal(object)
    error = Signal(str)
    failed = Signal(str)

    def __init__(self, punctuation=False):
        super().__init__()
        self.setStackSize(8 * 1024 * 1024)
        self.punctuation = punctuation
        self.punctuator = self.context = None
        self.condition = threading.Condition()
        self.jobs = deque()
        self.latest = self.active = None

    def submit(self, clip, source, stats="", stop=None):
        with self.condition:
            self.cancel_drafts()
            if len(self.jobs) >= 2:
                return False
            self.jobs.append(Job(clip, source, stats))
            self.condition.notify()
            return True

    def preview(self, take, generation):
        with self.condition:
            self.latest = Job(take, generation=generation)
            self.condition.notify()

    def cancel_drafts(self):
        with self.condition:
            self.latest = None
            if self.active is not None:
                self.active.cancel.set()

    def run(self):
        try:
            model, self.context = reader.load()
            self.profile = (
                MotionProfile.read(model.device) if DEFAULT.exists() else None
            )
            if self.punctuation:
                from ime_punctuation import load_optional

                self.punctuator = load_optional()
        except Exception:  # noqa: BLE001 - do not echo personal text or paths on the pipe
            self.failed.emit("model")
            return
        self.ready.emit(str(model.device).upper())
        while not self.isInterruptionRequested():
            with self.condition:
                self.condition.wait_for(lambda: self.jobs or self.latest, timeout=0.2)
                if self.jobs:
                    job = self.jobs.popleft()
                else:
                    self.active, self.latest = self.latest, None
                    job = self.active
            if job is None:
                continue
            try:
                self.infer(model, job)
            except Exception:  # noqa: BLE001 - do not echo personal text or paths on the pipe
                if job.generation is None:
                    self.error.emit("inference")
            finally:
                with self.condition:
                    self.active = None
                del job

    def infer(self, model, job):
        choices, _, _ = reader.read(
            model,
            job.clip.mouth,
            self.context,
            job.cancel,
            profile=self.profile,
            geometry=job.clip.geometry,
        )
        self.result.emit(
            {
                "id": job.source.removeprefix("direct/"),
                "choices": choices,
                "reason": job.stats,
            }
        )
