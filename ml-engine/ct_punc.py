"""One text-only forward pass for Alibaba FunASR CT-Punc (SANM, Chinese characters).

Model: https://huggingface.co/funasr/ct-punc
Independent inference for the pinned 12-layer configuration, see docs/punctuation.md.
Output positions only. Never predict characters, use audio or access the network.
"""

import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from setup_models import verified
from setup_punctuation import MODEL, SHA

MARKS = ("", "", "，", "。", "？", "、")
LIMIT = 12 * 64  # Same envelope as the native direct-input protocol.
WIDTH = 516
HEADS = 12


class Punctuator:
    def __init__(self, path=MODEL):
        if not verified(path, SHA):
            raise FileNotFoundError("本机缺少可选标点模型")
        weights = load_file(path, device="cpu")
        self.lookup = weights.pop("han").tolist()
        self.w = weights
        positions = torch.arange(1, LIMIT + 1, dtype=torch.float32)
        scale = torch.exp(
            torch.arange(WIDTH // 2) * (-math.log(10000) / (WIDTH // 2 - 1))
        )
        phase = torch.outer(positions, scale)
        self.pe = torch.cat([phase.sin(), phase.cos()], dim=1)

    @torch.inference_mode()
    def logits(self, text):
        if not 1 <= len(text) <= LIMIT or not all("一" <= c <= "鿿" for c in text):
            raise ValueError("标点模型仅接受限定长度的纯汉字")
        w = self.w

        def linear(x, name):
            return F.linear(x, w[name + ".weight"], w[name + ".bias"])

        def norm(x, name):
            return F.layer_norm(
                x, (WIDTH,), w[name + ".weight"], w[name + ".bias"], eps=1e-12
            )

        n = len(text)
        ids = [self.lookup[ord(c) - 0x4E00] for c in text]
        x = w["embed.weight"][ids] * math.sqrt(WIDTH) + self.pe[:n]
        for index in range(12):
            prefix = (
                "encoder.encoders0.0."
                if index == 0
                else f"encoder.encoders.{index - 1}."
            )
            att = prefix + "self_attn."
            packed = linear(norm(x, prefix + "norm1"), att + "linear_q_k_v")
            q, k, v = packed.view(n, 3, HEADS, -1).permute(1, 2, 0, 3)
            context = (
                F.scaled_dot_product_attention(q, k, v)
                .transpose(0, 1)
                .reshape(n, WIDTH)
            )
            value = packed[:, -WIDTH:]
            # Avoid 516 tiny convolution dispatches per layer on Apple CPU.
            local = F.pad(value, (0, 0, 5, 5)).unfold(0, 11, 1)
            memory = (local * w[att + "fsmn_block.weight"][:, 0, :]).sum(-1)
            x = x + (linear(context, att + "linear_out") + (value + memory))
            hidden = linear(norm(x, prefix + "norm2"), prefix + "feed_forward.w_1")
            x = x + linear(F.relu(hidden), prefix + "feed_forward.w_2")
        return linear(norm(x, "encoder.after_norm"), "decoder")

    def scores(self, text):
        prob = self.logits(text).softmax(-1)
        if not torch.isfinite(prob).all():
            raise ArithmeticError("标点分数无效")
        return prob.numpy()
