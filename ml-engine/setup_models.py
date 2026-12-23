import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CHECKPOINTS = DATA / "checkpoints"
CAUSAL = CHECKPOINTS / "Qwen3-0.6B-Base"
CAUSAL_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
CAUSAL_FILES = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
}
MODEL = "model_avg_cncvs_2_3_cnvsrc.pth"
ASSETS = {
    "char_units.txt": (
        "635e12ebb5f7dcd60637a4f3c329cd543f1e0e34aa4a6d62ba87185c3666aae0",
        (
            "https://raw.githubusercontent.com/liu12366262626/CNVSRC2025/"
            "e5c4454016ba4eef9e586e77dd58e8981bb5c3e1/VSR/datamodule/char_units.txt"
        ),
    ),
    MODEL: (
        "577cd9558eea111683a406bc25d69c7161cdb79534c2273fc0d0f044c356231c",
        f"https://www.modelscope.cn/models/PaintedVeil/CNVSRC2025Baseline/resolve/master/{MODEL}",
        (
            "https://huggingface.co/ReflectionL/CNVSRC2025Baseline/resolve/"
            f"b16f238d0df860da7e3b9834f959780b1d388f44/{MODEL}"
        ),
    ),
}
CURL = [
    "curl",
    "-q",
    "-fsSL",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
    "--retry",
    "4",
    "--retry-all-errors",
    "--connect-timeout",
    "12",
]


def verified(path: Path, digest: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"{path} 校验失败，已保留原文件。请检查并移开后重试")
    return True


def install_causal():
    _download_context(CAUSAL, "Qwen/Qwen3-0.6B-Base", CAUSAL_REV, CAUSAL_FILES)


def _download_context(folder, repo, revision, files):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, checksum in files.items():
        target = folder / name
        if verified(target, checksum):
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        print(f"下载中文上下文模型 {name}…", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / name
            subprocess.run([*CURL, "--max-time", "900", "-o", str(path), url], check=True)
            if not verified(path, checksum):
                raise ValueError("未取得中文上下文参数")
            path.replace(target)


def install():
    CHECKPOINTS.mkdir(exist_ok=True, parents=True)
    for name, (digest, *urls) in ASSETS.items():
        dest = CHECKPOINTS / name
        if not verified(dest, digest):
            print(f"下载 {name}…", flush=True)
            with tempfile.TemporaryDirectory(dir=CHECKPOINTS) as temp:
                path = Path(temp) / name
                for url in urls:
                    result = subprocess.run(
                        [*CURL, "--max-time", "1800", "-o", str(path), url], check=False
                    )
                    if result.returncode == 0 and verified(path, digest):
                        path.replace(dest)
                        break
                else:
                    raise RuntimeError(f"下载失败 {name}")
        print(f"✓ {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch research assets only after reviewing THIRD_PARTY.md")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--visual", action="store_true")
    options.add_argument("--full", action="store_true")
    args = parser.parse_args()
    install()
    if args.full:
        import setup_punctuation
        install_causal()
        setup_punctuation.install()
