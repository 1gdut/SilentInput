"""Video-only front end. Keep tracking and sampling independent of text and model."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "data" / "checkpoints"
FPS = 25
MAX_SECONDS = 15


class MouthTracker:
    """Map the eye axis to horizontal and sample around the lip corners.

    The reference scale uses a 54-pixel eye distance in a 96-pixel crop.
    Estimate scale from eyes, never from instantaneous mouth width.
    """

    def __init__(self, weights=CHECKPOINTS / "yunet.onnx"):
        if not weights.is_file():
            raise FileNotFoundError("缺少人脸定位模型，请先运行 setup_models.py")
        self.detector = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), 0.80, 0.3)
        self.previous = None

    def track(self, bgr):
        h, w = bgr.shape[:2]
        scale = min(640 / max(h, w), 1)
        small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) != 1:
            self.previous = None
            return None
        eyes_l, eyes_r, _, lip_l, lip_r = faces[0][4:14].reshape(5, 2) / scale
        eye_axis = eyes_r - eyes_l
        eye_dist = np.linalg.norm(eye_axis)
        if eye_dist < 22:
            self.previous = None
            return None
        center = (lip_l + lip_r) * 0.5
        if self.previous is not None:
            prev_center, prev_axis = self.previous
            if np.linalg.norm(center - prev_center) < eye_dist * 0.3:
                center = 0.45 * center + 0.55 * prev_center
                eye_axis = 0.20 * eye_axis + 0.80 * prev_axis
        self.previous = center, eye_axis
        x, y = eye_axis / 54.0
        matrix = np.array(
            [[x, -y, center[0] - 47.5 * (x - y)], [y, x, center[1] - 47.5 * (x + y)]], dtype=np.float32
        )
        mouth = cv2.warpAffine(
            bgr,
            matrix,
            (96, 96),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
        return cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)


def sample_grid(samples):
    """Map a timestamped series of single-face crops to the model's 25 Hz grid."""
    if len(samples) < 2:
        raise ValueError("没有足够的有效画面，请保持单人正对镜头")
    ts = np.asarray([t for t, _ in samples], dtype=np.float64)
    dt = np.diff(ts)
    if not np.isfinite(ts).all() or np.any(dt <= 0):
        raise ValueError("采集时间戳异常，请重新录制")
    if ts[-1] - ts[0] > MAX_SECONDS + 0.1:
        raise ValueError(f"一次最多识别 {MAX_SECONDS} 秒，请按句停顿")
    if dt.max() > 0.30 or np.median(dt) > 0.09:
        raise ValueError("画面中断或帧率过低，请检查光线、跟踪和连接")
    grid = np.arange(ts[0], ts[-1] + 0.5 * np.median(dt), 1 / FPS)
    if len(grid) < 12:
        raise ValueError("片段太短，请连续无声说出一句话")
    idx = np.searchsorted((ts[1:] + ts[:-1]) / 2, grid)
    return grid, idx


def resample(samples):
    _, idx = sample_grid(samples)
    frames = np.stack([samples[i][1] for i in idx])
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1] != frames.shape[2]:
        raise ValueError("无效的灰度嘴部序列")
    if frames.shape[1] != 96:
        frames = np.stack([cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA) for im in frames])
    if frames.std() < 3:
        raise ValueError("嘴部画面无有效细节")
    return frames


class Take:
    """Keep only the mouth crops, with a hard duration and memory limit."""

    def __init__(self):
        self.count = 0
        self.start = None
        self.duration = 0
        self.samples = []

    def add(self, timestamp, mouth):
        if self.start is None:
            self.start = timestamp
        self.duration = timestamp - self.start
        self.count += 1
        if mouth is not None and self.duration <= MAX_SECONDS + 0.1 and self.count <= 2400:
            self.samples.append((timestamp, mouth.copy()))

    def snapshot(self):
        # Copies only the lists. Already captured arrays are never modified.
        from copy import copy

        prefix = copy(self)
        prefix.samples = self.samples.copy()
        return prefix

    def finish(self):
        if self.duration > MAX_SECONDS + 0.1 or self.count > 2400:
            raise ValueError(f"超过 {MAX_SECONDS} 秒，请分成两句重试")
        if len(self.samples) < self.count * 0.8:
            raise ValueError("超过两成画面没有定位到嘴部，请正对相机重试")
        return resample(self.samples)


def read_clip(path):
    """Read local video (image channel only) or a single captured SI02 utterance."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".h5", ".si02"}:
        from receiver import read_frames

        take = Take()
        for frame in read_frames(path):
            take.add(frame.timestamp, frame.mouth)
            if take.count > 2400 or take.duration > MAX_SECONDS + 0.1:
                raise ValueError("录制过长，请按句导入")
        return take.finish()
    tracker = MouthTracker()
    stream = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        rate = stream.get(cv2.CAP_PROP_FPS)
        if not 1 <= rate <= 240:
            raise ValueError("视频读取失败或帧率无效")
        samples = []
        n = 0
        while True:
            ok, bgr = stream.read()
            if not ok:
                break
            if n >= (MAX_SECONDS + 0.1) * rate:
                raise ValueError(f"请导入 {MAX_SECONDS} 秒以内的单句视频")
            roi = tracker.track(bgr)
            if roi is not None:
                samples.append((n / rate, roi))
            n += 1
        if len(samples) < 0.8 * n:
            raise ValueError("超过两成画面未稳定识别到单人嘴部")
        return resample(samples)
    finally:
        stream.release()
