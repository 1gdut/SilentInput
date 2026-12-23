"""Frozen local reader for the CNVSRC 2025 Chinese VSR baseline.

The architecture and parameter names target the visual-only checkpoint at
https://huggingface.co/ReflectionL/CNVSRC2025Baseline. The checkpoint and
dictionary are external research assets. No audio or reference text is used.
"""

from collections.abc import Sequence
from functools import partial
from math import log, sqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

WIDTH = 768
HEADS = 12
DEPTH = WIDTH // HEADS
VOCAB_SIZE = 4470
LAYERS = 12


def load_tokens(path: str | Path) -> list[str]:
    """Preserve the checkpoint's numeric character IDs, including <unk>."""
    tokens = ["<blank>"]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        char, index = line.rsplit(maxsplit=1)
        if int(index) != len(tokens):
            raise ValueError(f"Unexpected vocabulary ID {index}, expected {len(tokens)}")
        tokens.append(char)
    tokens.append("<eos>")
    if len(tokens) != VOCAB_SIZE or tokens[1] != "<unk>":
        raise ValueError("Expected the CNVSRC 2025 character dictionary")
    return tokens


def prepare_frames(frames: np.ndarray) -> Tensor:
    """Center crop aligned 25 fps grayscale mouth frames and normalize."""
    if frames.ndim != 3 or frames.shape[1:] not in ((88, 88), (96, 96)):
        raise ValueError("Expected [T,96,96] or [T,88,88] mouth frames")
    if frames.dtype != np.uint8 or not 1 <= len(frames) <= 750:
        raise ValueError("Expected 1 to 750 uint8 frames")
    start = (frames.shape[1] - 88) // 2
    roi = frames[:, start : start + 88, start : start + 88]
    return (torch.tensor(np.ascontiguousarray(roi), dtype=torch.float32) / 255 - 0.421) / 0.165


def _sinusoid(indices: Tensor) -> Tensor:
    freq = torch.exp(torch.arange(0, WIDTH, 2, device=indices.device) * (-log(10000) / WIDTH))
    phase = indices[:, None] * freq
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)


def _heads(x: Tensor) -> Tensor:
    return x.unflatten(-1, (HEADS, DEPTH)).transpose(-3, -2)


class CNVSR:
    """Single-utterance visual encoder and batched candidate scorer."""

    def __init__(self, checkpoint: str | Path, vocab_path: str | Path, device: str = "cpu"):
        self.tokens = load_tokens(vocab_path)
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if state["ctc.ctc_lo.weight"].shape != (VOCAB_SIZE, WIDTH):
            raise ValueError("Checkpoint is incompatible with CNVSRC 2025")
        self.w = {
            name: tensor.to(self.device)
            for name, tensor in state.items()
            if name.startswith(("encoder.", "ctc.", "decoder.", "r_decoder."))
        }

    def _linear(self, key: str, x: Tensor) -> Tensor:
        return F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

    def _norm(self, key: str, x: Tensor) -> Tensor:
        return F.layer_norm(x, (WIDTH,), self.w[key + ".weight"], self.w[key + ".bias"], eps=1e-12)

    def _bn(self, key: str, x: Tensor) -> Tensor:
        return F.batch_norm(
            x, self.w[key + ".running_mean"], self.w[key + ".running_var"],
            self.w[key + ".weight"], self.w[key + ".bias"],
        )

    def _ff(self, key: str, x: Tensor) -> Tensor:
        return self._linear(key + ".w_2", F.relu(self._linear(key + ".w_1", x)))

    def _visual_map(self, frames: Tensor) -> Tensor:
        # The temporal 5-frame kernel can run as 2D convolution with 5
        # channels. This also works on MPS versions without conv3d.
        windows = F.pad(frames, (0, 0, 0, 0, 2, 2)).unfold(0, 5, 1).movedim(-1, 1)
        stem = "encoder.frontend.frontend3D"
        x = F.conv2d(windows, self.w[stem + ".0.weight"][:, 0], stride=2, padding=3)
        x = F.max_pool2d(F.silu(self._bn(stem + ".1", x)), 3, 2, 1)
        for stage in range(1, 5):
            for block in range(2):
                key = f"encoder.frontend.trunk.layer{stage}.{block}."
                stride = 2 if stage > 1 and block == 0 else 1
                skip = x
                if stride == 2:
                    skip = F.conv2d(x, self.w[key + "downsample.0.weight"], stride=2)
                    skip = self._bn(key + "downsample.1", skip)
                x = F.conv2d(x, self.w[key + "conv1.weight"], stride=stride, padding=1)
                x = F.silu(self._bn(key + "bn1", x))
                x = F.conv2d(x, self.w[key + "conv2.weight"], padding=1)
                x = F.silu(self._bn(key + "bn2", x) + skip)
        return x

    def _visual(self, frames: Tensor) -> Tensor:
        x = self._visual_map(frames)
        return self._linear("encoder.embed.0", x.mean(dim=(-2, -1))) * sqrt(WIDTH)

    @torch.inference_mode()
    def visual_cells(self, frames: np.ndarray) -> Tensor:
        """Retain the 3 x 3 grid before spatial averaging for personal pooling."""
        return self._visual_map(prepare_frames(frames).to(self.device)).flatten(2)

    def _relative_attention(self, key: str, x: Tensor, pos: Tensor, offsets: Tensor) -> Tensor:
        q, k, v = (_heads(self._linear(key + ".linear_" + tag, x)) for tag in "qkv")
        p = _heads(self._linear(key + ".linear_pos", pos))
        content = (q + self.w[key + ".pos_bias_u"][:, None]) @ k.transpose(1, 2)
        distance = (q + self.w[key + ".pos_bias_v"][:, None]) @ p.transpose(1, 2)
        weights = ((content + distance.gather(2, offsets)) / sqrt(DEPTH)).softmax(dim=-1)
        return self._linear(key + ".linear_out", (weights @ v).transpose(0, 1).flatten(1))

    def _temporal(self, key: str, x: Tensor) -> Tensor:
        def conv(name: str, z: Tensor, **kwargs) -> Tensor:
            layer = key + "." + name
            return F.conv1d(z, self.w[layer + ".weight"], self.w[layer + ".bias"], **kwargs)

        # "cov" is the spelling in the public parameter names.
        z = F.glu(conv("pointwise_cov1", x.T[None]), dim=1)
        z = conv("depthwise_conv", z, padding=15, groups=WIDTH)
        return conv("pointwise_cov2", F.silu(self._bn(key + ".norm", z)))[0].T

    def _blocks(self, x: Tensor, start: int, stop: int, *, taps=None) -> Tensor:
        if not 0 <= start <= stop <= LAYERS:
            raise ValueError("Invalid encoder layer range")
        if start == stop:
            return x
        t = len(x)
        pos = _sinusoid(torch.arange(t - 1, -t, -1, device=self.device))
        idx = torch.arange(t, device=self.device)
        # Select the relative embedding at distance i-j for each (query,key).
        offsets = (t - 1 - idx[:, None] + idx).expand(HEADS, t, t)
        for layer in range(start, stop):
            key = f"encoder.encoders.{layer}."
            x = x + 0.5 * self._ff(key + "feed_forward_macaron", self._norm(key + "norm_ff_macaron", x))
            q = self._norm(key + "norm_mha", x)
            x = x + self._relative_attention(key + "self_attn", q, pos, offsets)
            x = x + self._temporal(key + "conv_module", self._norm(key + "norm_conv", x))
            x = x + 0.5 * self._ff(key + "feed_forward", self._norm(key + "norm_ff", x))
            x = self._norm(key + "norm_final", x)
            if taps is not None and layer + 1 in taps:
                taps[layer + 1] = self._norm("encoder.after_norm", x)
        return x

    @torch.inference_mode()
    def intermediate(self, frames: np.ndarray, layer: int) -> Tensor:
        """Frozen visual features after the first `layer` Conformer blocks."""
        x = self._visual(prepare_frames(frames).to(self.device))
        return self._blocks(x, 0, layer)

    def finish(self, x: Tensor, layer: int) -> Tensor:
        """Continue from an intermediate representation, allowing input gradients."""
        return self._norm("encoder.after_norm", self._blocks(x, layer, LAYERS))

    @torch.inference_mode()
    def encode(self, frames: np.ndarray) -> tuple[np.ndarray, Tensor]:
        """Return framewise CTC log probabilities [T,4470] and features [T,768]."""
        x = self.finish(self.intermediate(frames, LAYERS), LAYERS)
        probs = self._linear("ctc.ctc_lo", x).log_softmax(dim=-1)
        return probs.cpu().numpy(), x

    def ctc(self, frames: np.ndarray) -> np.ndarray:
        return self.encode(frames)[0]

    def _kv(self, key: str, source: Tensor) -> tuple[Tensor, Tensor]:
        return (_heads(self._linear(key + ".linear_k", source)),
                _heads(self._linear(key + ".linear_v", source)))

    def _attention(self, key: str, query: Tensor, memory: tuple[Tensor, Tensor] | None = None) -> Tensor:
        q = _heads(self._linear(key + ".linear_q", query))
        k, v = self._kv(key, query) if memory is None else memory
        result = F.scaled_dot_product_attention(q, k, v, is_causal=memory is None)
        return self._linear(key + ".linear_out", result.transpose(1, 2).flatten(2))

    @torch.inference_mode()
    def prepare_decoder(self, features: Tensor, *, reverse=False):
        """One forward beam owns its projected video. Never cache it on the model."""
        head = "r_decoder" if reverse else "decoder"
        memory = [self._kv(f"{head}.decoders.{i}.src_attn", features[None])
                  for i in range(3 if reverse else 6)]
        return partial(self.next_log_probs, features, reverse=reverse, memory=memory)

    @torch.inference_mode()
    def incremental_decoder(self, features: Tensor, *, reverse=False):
        """One search, one frame sequence, one direction. Gather the actual surviving parents."""
        head = "r_decoder" if reverse else "decoder"
        layers = [f"{head}.decoders.{i}." for i in range(3 if reverse else 6)]
        memory = [self._kv(key + "src_attn", features[None]) for key in layers]
        positions = _sinusoid(torch.arange(len(features) + 1, device=self.device))
        history = []
        step = 0

        @torch.inference_mode()
        def advance(symbols: np.ndarray, parents: np.ndarray | None = None) -> np.ndarray:
            nonlocal step, history
            if (step >= len(positions) or symbols.ndim != 1 or not len(symbols)
                    or symbols.dtype.kind not in "iu" or symbols.min() < 1 or symbols.max() >= len(self.tokens)):
                raise ValueError("增量解码的步数或字符编号无效")
            if not step:
                if parents is not None or not np.all(symbols == len(self.tokens) - 1):
                    raise ValueError("首步需要起始符且不能带父路径")
                index = None
            else:
                if (parents is None or parents.shape != symbols.shape or parents.dtype.kind not in "iu"
                        or parents.min() < 0 or parents.max() >= history[0][0].size(0)):
                    raise ValueError("缺少有效的上一步候选索引")
                index = torch.as_tensor(np.ascontiguousarray(parents), dtype=torch.long, device=self.device)
            ids = torch.as_tensor(np.ascontiguousarray(symbols), dtype=torch.long, device=self.device)
            x = F.embedding(ids[:, None], self.w[head + ".embed.0.weight"]) * sqrt(WIDTH) + positions[step]
            updated = []
            for i, key in enumerate(layers):
                q = self._norm(key + "norm1", x)
                kv = self._kv(key + "self_attn", q)
                if index is not None:
                    kv = tuple(torch.cat((old.index_select(0, index), new), dim=2)
                               for old, new in zip(history[i], kv, strict=True))
                updated.append(kv)
                # Only the newest query is present. All cached positions are in its past.
                x = x + self._attention(key + "self_attn", q, kv)
                x = x + self._attention(key + "src_attn", self._norm(key + "norm2", x), memory[i])
                x = x + self._ff(key + "feed_forward", self._norm(key + "norm3", x))
            history = updated
            step += 1
            last = self._norm(head + ".after_norm", x)[:, -1]
            return self._linear(head + ".output_layer", last).log_softmax(-1).cpu().numpy()

        return advance

    def _decode(self, features: Tensor, ids: Tensor, *, reverse=False, memory=None) -> Tensor:
        head = "r_decoder" if reverse else "decoder"
        x = F.embedding(ids, self.w[head + ".embed.0.weight"]) * sqrt(WIDTH)
        x = x + _sinusoid(torch.arange(ids.shape[1], device=self.device))
        for layer in range(3 if reverse else 6):
            key = f"{head}.decoders.{layer}."
            x = x + self._attention(key + "self_attn", self._norm(key + "norm1", x))
            kv = self._kv(key + "src_attn", features[None]) if memory is None else memory[layer]
            x = x + self._attention(key + "src_attn", self._norm(key + "norm2", x), kv)
            x = x + self._ff(key + "feed_forward", self._norm(key + "norm3", x))
        return self._norm(head + ".after_norm", x)

    @torch.inference_mode()
    def next_log_probs(self, features: Tensor, prefixes: np.ndarray, *, reverse=False, memory=None) -> np.ndarray:
        """Predict the next character for equal-length prefixes including SOS."""
        ids = torch.as_tensor(prefixes, device=self.device, dtype=torch.long)
        last = self._decode(features, ids, reverse=reverse, memory=memory)[:, -1]
        head = "r_decoder" if reverse else "decoder"
        return self._linear(head + ".output_layer", last).log_softmax(-1).cpu().numpy()

    @torch.inference_mode()
    def rescore(self, features: Tensor, paths: Sequence[Sequence[int]], *, reverse=False) -> np.ndarray:
        """Score natural-order paths including EOS with the forward or reverse decoder."""
        if not paths:
            return np.empty(0, dtype=np.float32)
        eos = len(self.tokens) - 1
        length = 1 + max(map(len, paths))
        # SOS and EOS share a token. Zero marks padding only, and is ignored
        # in the sum. A causal mask keeps padding out of the useful positions.
        rows = []
        for path in paths:
            if any(i <= 0 or i >= eos for i in path):
                raise ValueError("Expected character IDs without blank or EOS")
            sequence = reversed(path) if reverse else path
            rows.append([eos, *sequence, eos] + [0] * (length - 1 - len(path)))
        ids = torch.tensor(rows, device=self.device, dtype=torch.long)
        head = "r_decoder" if reverse else "decoder"
        logits = self._linear(head + ".output_layer", self._decode(features, ids[:, :-1], reverse=reverse))
        target = ids[:, 1:]
        scores = logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
        return scores.masked_fill(target == 0, 0).sum(dim=1).cpu().numpy()
