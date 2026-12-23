import numpy as np
import pytest

from dictation import CAP, Segmenter, punctuate
from protocol import MultimodalFrame


class Stream:
    def __init__(self, auto=True, mesh=False):
        self.out = []
        self.mesh = mesh
        self.seg = Segmenter(lambda t, r: self.out.append((t, r)), auto=auto, cheek_span=44 if mesh else None)
        self.t = 10.
        self.frame = np.tile(np.arange(128, dtype=np.uint8), (128, 1))
        self.frames = 0

    def feed(self, length, activity):
        for i in range(round(30 * length)):
            image = self.frame.copy()
            if activity and i % 6 < 3:
                image[44:84, 20:108] = 190
            if activity is None:
                image = None
            self.t += 1 / 30
            self.frames += 1
            frame = MultimodalFrame(self.frames, self.t, 0., image is not None, image)
            self.seg.feed(self.t, image, frame if self.mesh else None)


@pytest.mark.parametrize("mesh", [True, False])
def test_no_input_until_motion_then_short_pause_long_pause_and_manual_end(mesh):
    s = Stream(mesh=mesh)
    s.feed(22., False)
    assert len(s.seg.lead) < 30 and s.seg.take is None and not s.out
    s.feed(1.6, True)
    s.feed(.42, False)
    s.feed(2., True)
    assert not s.out
    s.feed(2., False)
    assert len(s.out) == 1
    s.feed(2., True)
    s.seg.flush()
    assert [r for _, r in s.out] == ["pause", "stop"]
    assert s.out[0][0].samples[-1][0] < s.out[1][0].samples[0][0]
    for t, _ in s.out:
        clip = t.finish()
        if mesh:
            assert len(clip.mouth) == len(clip.geometry.mesh)
    s.seg.flush()
    assert len(s.out) == 2


def test_missing_tracking_and_manual_split_never_join_unrelated_time_ranges():
    s = Stream(auto=False)
    s.feed(1., True)
    s.feed(2., False)
    assert not s.out
    s.seg.flush("manual")
    s.feed(1., True)
    s.feed(.5, None)
    s.feed(1., True)
    s.seg.flush()
    assert [r for _, r in s.out] == ["manual", "tracking", "stop"]
    for t, _ in s.out:
        t.finish()
    with pytest.raises(ValueError):
        s.seg.feed(s.t, s.frame)


def test_long_activity_has_disjoint_bounded_windows_without_stopping():
    s = Stream()
    s.feed(2 * CAP + 3, True)
    s.seg.flush()
    assert [r for _, r in s.out] == ["limit", "limit", "stop"]
    stamps = [stamp for t, _ in s.out for stamp, _ in t.samples]
    assert np.diff(stamps) == pytest.approx(1 / 30)
    assert len(stamps) == s.frames
    assert max(t.duration for t, _ in s.out) <= CAP + .04
    for t, _ in s.out:
        t.finish()


def test_punctuation_only_changes_boundary_and_is_optional():
    assert punctuate("到了吗", "stop") == "到了吗？"
    assert punctuate("到了！", "pause") == "到了！"
    assert punctuate("到了", "manual") == "到了。"
    assert punctuate("到了", "limit") == "到了，"
    assert punctuate("", "stop") == ""
    assert punctuate("到了", "stop", False) == "到了"
