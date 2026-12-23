"""Display marks for one completed direct input. Choices remain completely unchanged."""

import re

import numpy as np

from ct_punc import LIMIT, MARKS, Punctuator

# These are observations of a cut, not instructions to insert a comma every 12 seconds.
CUTS = frozenset(("pause", "limit", "tracking", "split", "manual", "stop"))
NUMBER = "零〇一二三四五六七八九十百千万亿两幺"
UNIT = "点分秒年月日号周天块元岁个度折米公里万元亿成"
QUESTIONS = re.compile(
    "吗|么|哪|谁|几|多少|怎么|为何|为什么|何时|能否|是否|可否|怎么样|如何|"
    "要不要|好不好|行不行|对不对|可不可以|能不能|是不是|有没有|呢$"
)


def load_optional():
    try:
        return Punctuator()
    except (OSError, ValueError, RuntimeError, ArithmeticError):
        return None


def protected(left, right):
    """Do not separate a negative from its verb, or split a time/amount."""
    return (
        left in "不没无未别勿莫非每第"
        or (left in NUMBER and right in NUMBER + UNIT)
        or (left in "周于" and right in NUMBER)
        or (left, right) in (("星", "期"), ("百", "分"), ("分", "之"))
    )


def boundaries(text, edges, scores):
    """Return one mark or underscore per input character. All indices are Han positions."""
    if (
        not 0 < len(text) <= LIMIT
        or not re.fullmatch("[一-鿿]+", text)
        or scores.shape != (len(text), len(MARKS))
        or not np.isfinite(scores).all()
        or not 0 <= scores.min() <= scores.max() <= 1
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-4)
        or not edges
        or len(text) not in edges
        or any(k < 1 or k > len(text) or v not in CUTS for k, v in edges.items())
    ):
        raise ValueError("标点与首选文字不匹配")
    result = []
    start = 0
    for i, (c, scores_at_i) in enumerate(zip(text, scores, strict=True), 1):
        mark = MARKS[int(scores_at_i.argmax())]
        reason = edges.get(i)
        final = i == len(text)
        hard = reason in ("manual", "split", "tracking")
        clause = text[start:i]
        if not final and not hard and protected(c, text[i]):
            mark = ""
        elif mark == "？" and not QUESTIONS.search(clause):
            mark = "。"
        if final or hard:
            if mark != "？":
                mark = (
                    "？"
                    if clause.endswith(("吗", "好不好", "是不是", "行不行", "对不对"))
                    else "。"
                )
        elif (
            reason == "pause"
            and not protected(c, text[i])
            and mark != "？"
            and (mark or scores_at_i[1] < 0.95)
        ):
            # A real pause can separate sentences even when their words run together.
            mark = "。"
        if mark in ("。", "？"):
            start = i
        result.append(mark or "_")
    return "".join(result)


def layout(pieces, reasons, model):
    """The only new field on the pipe is a bounded alphabet of insertion positions."""
    if model is None or not 1 <= len(pieces) <= 12 or len(reasons) != len(pieces):
        return pieces
    chunks = []
    edges = {}
    total = 0
    for piece, reason in zip(pieces, reasons, strict=True):
        first = piece["choices"][0]
        if (
            not re.fullmatch("[一-鿿]{1,64}[，。？]", first)
            or reason not in CUTS
            or piece.get("suggestion")
            or piece.get("more")
            or piece.get("letters")
        ):
            return pieces
        chunks.append(first[:-1])
        total += len(chunks[-1])
        edges[total] = reason
    text = "".join(chunks)
    try:
        marks = boundaries(text, edges, model.scores(text))
    except (
        ArithmeticError,
        ValueError,
        RuntimeError,
        OSError,
        TypeError,
        LookupError,
        AttributeError,
    ):
        return pieces
    out = []
    pos = 0
    for piece, chunk in zip(pieces, chunks, strict=True):
        end = pos + len(chunk)
        out.append(dict(piece, marks=marks[pos:end]))
        pos = end
    return out
