"""Local self-check, or explicitly decode one recording of your own."""

import argparse
import os
from pathlib import Path

import numpy as np
from geometry import INNER_SPAN
from motion_profile import DEFAULT, MotionProfile
from motion_take import read_motion_clip
from reader import load, read
from setup_models import CHECKPOINTS
from setup_punctuation import MODEL as PUNCTUATION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, help="one local .si02/.h5 recording")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    args = parser.parse_args()
    if args.clip:
        if not args.clip.is_file() or args.clip.suffix not in (".si02", ".h5"):
            parser.error("Choose a single local .si02 or .h5 recording")
        clip = read_motion_clip(args.clip, cheek_span=INNER_SPAN)
        frames, geometry = clip.mouth, clip.geometry
    else:
        frames = np.random.default_rng(13).integers(0, 256, (25, 96, 96), dtype="uint8")
        geometry = None
    model, lm = load(args.device)
    profile = MotionProfile.read(model.device) if DEFAULT.exists() else None
    if PUNCTUATION.exists():
        from ct_punc import Punctuator

        scores = Punctuator().scores("能看见吗")
        if scores.shape != (4, 6) or not np.isfinite(scores).all():
            raise RuntimeError("Unexpected punctuation scores")
    choices, pool, _ = read(model, frames, lm, profile=profile, geometry=geometry)
    if not set(choices).issubset(pool):
        raise RuntimeError("Unexpected candidate outside visual evidence")
    print(
        f"device={model.device} verified={CHECKPOINTS.exists()} Qwen={lm is not None} "
        f"punctuation={PUNCTUATION.is_file()} calibration={profile is not None}"
    )
    if args.clip:
        print(choices[0] if choices else "未识别到有效内容")
    else:
        print("Synthetic forward pass OK. No recognition quality measured.")


if __name__ == "__main__":
    os.umask(0o077)
    main()
