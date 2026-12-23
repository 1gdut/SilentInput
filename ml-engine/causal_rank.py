"""Local, single-pass likelihood of complete visual hypotheses. No free decoding."""

from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from setup_models import CAUSAL, CAUSAL_FILES, verified

LIMIT = 24
WEIGHT = .30
BOS = 151643
HEAD = 128


MAX_CHARS = 48
MAX_MASKS = 576


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消临时识别")


def context_batch(pool, texts, scorer, *, cancel=None):
    """One bounded likelihood batch. Preserve visual order for paired comparisons."""
    scores = np.asarray(scorer.likelihood(texts, cancel=cancel), dtype=np.float64)
    _check(cancel)
    if scores.shape != (len(pool),) or not np.isfinite(scores).all():
        raise ArithmeticError("整句候选评分异常")
    return [replace(path, score=path.score + WEIGHT * 12 * float(score) / len(text))
            for path, text, score in zip(pool, texts, scores, strict=True)]


def _norm(x, weight):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class SentenceScorer:
    """The fixed Qwen3-0.6B-Base decoder used strictly as a scoring function."""

    def __init__(self, device, folder=CAUSAL):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        if not all(verified(folder / name, sha) for name, sha in CAUSAL_FILES.items()):
            raise ValueError("缺少本地整句评分模型")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "mps" else torch.float32
        raw = load_file(folder / "model.safetensors")
        self.w = {name.removeprefix("model.").removesuffix(".weight"): value.to(self.device, dtype)
                  for name, value in raw.items() if name.startswith("model.")}
        for i in range(28):
            key = f"layers.{i}."
            for block, names in (("self_attn", "qkv"), ("mlp", ("gate", "up"))):
                prefix = key + block + "."
                self.w[prefix + "joined"] = torch.cat([self.w.pop(prefix + n + "_proj") for n in names])

    @torch.inference_mode()
    def likelihood(self, texts, *, cancel=None):
        if (not texts or len(texts) > LIMIT or any(not t or len(t) > MAX_CHARS for t in texts)
                or sum(map(len, texts)) > MAX_MASKS):
            raise ValueError("候选数量、长度或总字数无效")
        _check(cancel)
        sequences = [row.ids for row in self.tokenizer.encode_batch(texts, add_special_tokens=False)]
        length = max(map(len, sequences))
        if not all(sequences) or length > 4 * MAX_CHARS:
            raise ValueError("候选编码无效")
        rows = [[BOS, *ids, *([0] * (length - len(ids)))] for ids in sequences]
        data = torch.tensor(rows, device=self.device)
        w = self.w
        x = F.embedding(data[:, :-1], w["embed_tokens"])
        angles = torch.outer(torch.arange(length, dtype=torch.float32),
                             1. / (1_000_000 ** (torch.arange(0, HEAD, 2).float() / HEAD))).repeat(1, 2)
        cos, sin = angles.cos().to(x), angles.sin().to(x)
        for i in range(28):
            if i % 4 == 0:
                _check(cancel)
            key = f"layers.{i}."
            att = key + "self_attn."
            z = _norm(x, w[key + "input_layernorm"])
            packed = F.linear(z, w[att + "joined"]).unflatten(-1, (32, HEAD)).transpose(1, 2)
            q, k, v = packed.split((16, 8, 8), dim=1)
            q = _rotate(_norm(q, w[att + "q_norm"]), cos, sin)
            k = _rotate(_norm(k, w[att + "k_norm"]), cos, sin)
            # All padding is on the right. A real target never attends to a padded key.
            z = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                                               is_causal=True)
            x = x + F.linear(z.transpose(1, 2).flatten(2), w[att + "o_proj"])
            z = _norm(x, w[key + "post_attention_layernorm"])
            gate, up = F.linear(z, w[key + "mlp.joined"]).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, w[key + "mlp.down_proj"])
        # Score only observed target tokens. No EOS bonus, prompt, prefix completion or sampling.
        lengths = list(map(len, sequences))
        features = torch.cat([row[:n] for row, n in zip(_norm(x, w["norm"]), lengths, strict=True)])
        targets = torch.cat([row[:n] for row, n in zip(data[:, 1:], lengths, strict=True)])
        scores = []
        for block, target in zip(features.split(384), targets.split(384), strict=True):
            _check(cancel)
            logits = F.linear(block, w["embed_tokens"]).float()
            scores.append(logits.log_softmax(-1).gather(-1, target[:, None]).flatten())
        return torch.stack([row.sum() for row in torch.cat(scores).split(lengths)]).cpu().numpy()
