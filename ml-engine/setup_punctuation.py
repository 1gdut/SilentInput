"""Prepare the optional Mandarin-only table from Alibaba FunASR CT-Punc, off the IME path.

Source and attribution: https://huggingface.co/funasr/ct-punc (Alibaba Group).
See docs/punctuation.md for model terms. Never download during dictation.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from setup_models import CHECKPOINTS, CURL, verified

REVISION = "d0e55e2b8722a78b63705ff443d09c4f86e5d750"
FILES = {
    "config.yaml": "c5ffb25cd063ed366cb26283908dca05a08ecfef8e90bef1d498ef9ffacd7552",
    "tokens.json": "89951fe0669380ed33298ee048c4a2b0ebcaaf6ee8f332d85c281c41d0f38392",
    "model.pt": "7176cae922a872e130e6b88aef9a1153581711baf79c9124c7c95be383cd6f81",
}
MODEL = CHECKPOINTS / "funasr-ct-punc-zh.safetensors"
SHA = "3bc1e6b227fc433368b3bc65a4652c7a5d5919c15a41b0a326e524a365290fac"


def compress(source, target):
    """Retain every single Han token and the original unknown row in full precision."""
    if not all(verified(source / name, value) for name, value in FILES.items()):
        raise ValueError("缺少固定版本的 CT-Punc 资源")
    vocab = json.loads((source / "tokens.json").read_bytes())
    state = torch.load(
        source / "model.pt", weights_only=True, map_location="cpu", mmap=True
    )
    keep = [vocab.index("<unk>")]
    lookup = torch.zeros(0xA000 - 0x4E00, dtype=torch.int32)
    for i, token in enumerate(vocab):
        if len(token) == 1 and "一" <= token <= "鿿":
            lookup[ord(token) - 0x4E00] = len(keep)
            keep.append(i)
    if len(keep) != 6108 or state["embed.weight"].shape != (len(vocab), 516):
        raise ValueError("字表或维度不符")
    state["embed.weight"] = state["embed.weight"][keep]
    state["han"] = lookup
    save_file(state, target)


def install(source=None):
    if verified(MODEL, SHA):
        return
    MODEL.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as work:
        if source is None:
            source = Path(work)
            for name in FILES:
                url = f"https://huggingface.co/funasr/ct-punc/resolve/{REVISION}/{name}"
                subprocess.run(
                    [*CURL, "--max-time", "900", "-o", str(source / name), url],
                    check=True,
                )
        bundle = Path(work) / MODEL.name
        compress(source, bundle)
        if not verified(bundle, SHA):
            raise ValueError("标点模型未生成")
        os.link(bundle, MODEL)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument(
        "--install",
        action="store_true",
        help="Fetch and compact FunASR CT-Punc (1.13 GB temporary)",
    )
    entry.add_argument(
        "--from-dir", type=Path, help="Use a local copy of the three pinned files"
    )
    args = parser.parse_args()
    if args.install or args.from_dir:
        install(args.from_dir)
    if not verified(MODEL, SHA):
        parser.error("本机尚未准备可选的 CT-Punc 模型")
    print("FunASR CT-Punc 本机中文标点模型校验通过")
