"""Online visual sentence boundaries. No microphone, transcript, or language generation."""

from collections import deque

import cv2
import numpy as np

from motion_take import MotionTake
from vision import Take

STEP = .095
PREROLL = .8
PAUSE = 1.05
LONG_PAUSE = .38
LONG_AT = 8.
CAP = 12.
GAP = .28


def _crop(mouth):
    x = cv2.resize(mouth, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (x - x.mean()) / max(8., float(x.std()))


class Segmenter:
    """Keep a short lead-in during silence and only one bounded live utterance.

    The callback receives each disjoint Take in order. The end of a sentence
    neither switches off capture nor authorizes a write into the editor.
    """

    def __init__(self, cut, *, cheek_span=None, auto=True):
        self.cut = cut
        self.cheek_span = cheek_span
        self.auto = auto
        self.take = None
        self.count = 0
        self.lead = deque(maxlen=64)
        self.last = self.last_valid = self.last_motion = None
        self.reference = None
        self.motion_score = 0.
        self.hits = deque(maxlen=4)

    def _observe(self, stamp, mouth, frame):
        if self.reference is not None and stamp - self.reference[0] < STEP:
            return
        old = self.reference
        vertices = frame.mesh_vertices if frame is not None else None
        mesh = vertices.astype(np.float32) if vertices is not None and len(vertices) >= 24 else None
        image = _crop(mouth)
        self.reference = stamp, image, mesh
        if old is None:
            return
        # Compare face-local vertices roughly 100 ms apart. When no mesh is
        # available, measure contrast-normalized change near the lips relative
        # to a band of skin above them.
        if mesh is not None and old[2] is not None and mesh.shape == old[2].shape:
            mm = np.linalg.norm(mesh - old[2], axis=1) * 1000.
            score = float(np.percentile(mm, 90)) / .32
        else:
            delta = np.abs(image - old[1])
            score = float(delta[10:22, 6:26].mean()) / max(.052, 1.22 * float(delta[:6].mean()))
        self.motion_score = score  # Read-only feedback for the native input method.
        self.hits.append(score >= 1.)
        if score >= (.78 if self.take is not None else 1.):
            self.last_motion = stamp

    def _append(self, stamp, mouth, frame):
        if self.cheek_span is None:
            self.take.add(stamp, mouth)
        else:
            self.take.add_frame(frame)

    def feed(self, stamp, mouth, frame=None):
        if self.last is not None and stamp <= self.last:
            raise ValueError("输入时间戳未前进")
        self.last = stamp
        if self.last_valid is not None and stamp - self.last_valid > GAP:
            self.flush("tracking")
            self.last_valid = None
        if mouth is None:
            return
        self.last_valid = stamp
        self._observe(stamp, mouth, frame)
        if self.take is None:
            while self.lead and stamp - self.lead[0][0] > PREROLL:
                self.lead.popleft()
            self.lead.append((stamp, mouth, frame))
            if sum(self.hits) < 2:
                return
            self.take = Take() if self.cheek_span is None else MotionTake(cheek_span=self.cheek_span)
            for sample in self.lead:
                self._append(*sample)
            self.lead.clear()
        else:
            self._append(stamp, mouth, frame)
        duration = self.take.duration
        quiet = stamp - self.last_motion
        if self.auto and quiet >= (LONG_PAUSE if duration >= LONG_AT else PAUSE):
            self.flush("pause")
        elif duration >= CAP or self.take.count >= 2200:
            self.flush("limit")

    def flush(self, reason="stop"):
        take, self.take = self.take, None
        self.reference = self.last_motion = None
        self.motion_score = 0.
        self.lead.clear()
        self.hits.clear()
        if take is not None:
            self.count += 1
            self.cut(take, reason)


def punctuate(text, reason, enabled=True):
    """Formatting is strictly separate from the decoder's visual candidate strings."""
    if not enabled or not text or text[-1] in "。？！；，、…：.!?,;:":
        return text
    if reason == "limit":
        return text + "，"
    return text + ("？" if text.endswith(("吗", "呢", "是不是", "好不好", "行不行", "对不对")) else "。")
