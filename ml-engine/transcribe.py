import cv2
import numpy as np


def _zoom(frames, scale):
    height, width = frames.shape[1:]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 0, scale)
    return np.stack([
        cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        for frame in frames
    ])


def side_views(frames, varied=False):
    """Keep the native crop. Change lighting and alignment on separate views."""
    if not varied:
        return _zoom(frames, 0.87), _zoom(frames, 1.14)
    # A single map per observed prefix avoids frame-wise flicker. The targets
    # approximate the frozen encoder's input normalization in 8-bit units.
    pixels = frames.astype(np.float32)
    scaled = (pixels - pixels.mean()) * (42 / max(pixels.std(), 16)) + 107
    balanced = np.clip(scaled + 0.5, 0, 255).astype(np.uint8)
    lower = np.pad(frames, ((0, 0), (3, 0), (0, 0)), mode="reflect")[:, :-3]
    return _zoom(balanced, 0.87), _zoom(lower, 1.14)
