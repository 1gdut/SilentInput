"""Fit only deliberately selected, locally recorded training takes. No auto-discovery."""

import argparse
import json
import os
import re

from geometry import INNER_SPAN
from motion_profile import DEFAULT, fit
from motion_take import read_motion_clip
from reader import load
from setup_models import DATA

ROOT = DATA / "enrollment"


def load_training():
    manifest = ROOT / "fit.json"
    if ROOT.is_symlink() or manifest.is_symlink():
        raise ValueError("Use a local enrollment folder without links")
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    if set(plan) != {"purpose", "takes"} or plan["purpose"] != "personal-training":
        raise ValueError("Explicit personal-training manifest required")
    if not isinstance(plan["takes"], list) or not 1 <= len(plan["takes"]) <= 64:
        raise ValueError("Select 1–64 takes")
    seen = set()
    for i, take in enumerate(plan["takes"], 1):
        if (
            not isinstance(take, dict)
            or set(take) != {"file", "text"}
            or not isinstance(take["file"], str)
            or not isinstance(take["text"], str)
            or not re.fullmatch(r"[一-鿿]{1,64}", take["text"])
            or not re.fullmatch(r"[^/\\\x00]+\.(si02|h5)", take["file"])
        ):
            raise ValueError(
                f"Invalid take #{i}. Use one local clip and its Han transcription."
            )
        path = ROOT / take["file"]
        if (
            not path.is_file()
            or path.is_symlink()
            or path in seen
            or path.name.endswith(".part.h5")
            or path.stat().st_size > 300_000_000
        ):
            raise ValueError(f"Missing, incomplete or duplicate take #{i}")
        seen.add(path)
        yield read_motion_clip(path, cheek_span=INNER_SPAN), take["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", required=True)
    parser.add_argument(
        "--activate", action="store_true", help="Use for new connections"
    )
    args = parser.parse_args()
    os.umask(0o077)
    target = DEFAULT if args.activate else ROOT / "candidate.safetensors"
    if target.exists() or target.is_symlink():
        raise FileExistsError("Move your previous profile before creating another one.")
    takes = list(load_training())
    model, _ = load()
    profile, losses = fit(model, takes)
    profile.write(target)
    print(
        f"{len(takes)} training clips, {len(losses)} updates. Training loss {losses[0]:.3f} → {losses[-1]:.3f}"
    )
    print(
        "Local calibration active at next launch."
        if args.activate
        else "Saved without activation."
    )


if __name__ == "__main__":
    main()
