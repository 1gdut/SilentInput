"""Experimental stop recovery preserving all valid Segmenter cuts.

Use only in direct, final-only offline tests. Callbacks can be delayed until
the next valid prefix. Never request new samples after a stop. Never combine
two sessions, a tracking gap, manual cuts or a stream with a bad frame rate.
"""

import numpy as np

from dictation import GAP, Segmenter
from motion_take import MotionTake
from vision import MAX_SECONDS, sample_grid


def complete(take):
    if not take.samples or len(take.samples) != take.count:
        return False
    stamps = [s[0] for s in take.samples]
    if (
        take.count > 2400
        or take.start != stamps[0]
        or not np.isclose(take.duration, stamps[-1] - stamps[0], atol=1e-8, rtol=0)
    ):
        return False
    return not (
        isinstance(take, MotionTake)
        and (
            len(take.vertices) != take.count
            or len(take.stamps) != len(take.observations)
            or any(not stamps[0] <= s[0] <= stamps[-1] for s in take.stamps)
        )
    )


def admissible(samples):
    try:
        sample_grid(samples)
        return True
    except ValueError:
        return False


def short_only(take):
    if not complete(take) or take.duration >= 0.50 or admissible(take.samples):
        return False
    stamps = np.array([s[0] for s in take.samples], dtype=float)
    if not np.isfinite(stamps).all():
        return False
    if len(stamps) == 1:
        return True
    delta = np.diff(stamps)
    # Enforce timing checks on the tail itself, even when the median on
    # hundreds of earlier frames would disguise poor timing after the cut.
    return bool(np.all(delta > 0) and delta.max() <= GAP and np.median(delta) <= 0.09)


def joined(before, after):
    if (
        type(before) is not type(after)
        or not complete(before)
        or not admissible(before.samples)
        or not short_only(after)
        or before.count + after.count > 2400
        or not 0 < after.start - before.samples[-1][0] <= GAP
        or after.samples[-1][0] - before.start > MAX_SECONDS + 0.1
    ):
        return None
    result = before.snapshot()
    if isinstance(result, MotionTake):
        if result.cheek_span != after.cheek_span or (
            result.ids is not None
            and after.ids is not None
            and not np.array_equal(result.ids, after.ids)
        ):
            return None
        if result.ids is None:
            result.ids = after.ids
        result.vertices.extend(after.vertices)
        result.stamps.extend(after.stamps)
        result.observations.extend(after.observations)
    result.samples.extend(after.samples)
    result.count += after.count
    result.duration = result.samples[-1][0] - result.start
    return result if complete(result) and admissible(result.samples) else None


class StableTail(Segmenter):
    """Defer the most recent automatic cut. Restore exactly the same cut if valid."""

    def __init__(self, cut, *, auto=True, cheek_span=None):
        self.pending = None
        self.send = cut
        self.rescues = 0
        super().__init__(self._dispatch, auto=auto, cheek_span=cheek_span)

    def _release(self):
        if self.pending is not None:
            item, self.pending = self.pending, None
            self.send(*item)

    def _dispatch(self, take, reason):
        self._release()
        if self.auto and reason in ("pause", "limit"):
            self.pending = (take, reason)
        else:
            self.send(take, reason)

    def feed(self, stamp, mouth, frame=None):
        super().feed(stamp, mouth, frame)
        if self.pending is None:
            return
        samples = self.take.samples if self.take is not None else self.lead
        if (
            samples
            and samples[-1][0] - samples[0][0] >= 0.44
            and admissible([(v[0], v[1]) for v in samples])
        ):
            self._release()
        if self.pending is not None and stamp - self.pending[0].samples[-1][0] > 0.80:
            self._release()

    def flush(self, reason="stop"):
        if self.pending is not None:
            if reason == "stop" and self.take is not None:
                take = joined(self.pending[0], self.take)
                if take is not None:
                    self.pending = None
                    self.take = take
                    self.count -= 1
                    self.rescues += 1
            self._release()
        super().flush(reason)
