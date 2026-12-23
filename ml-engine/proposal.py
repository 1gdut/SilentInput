"""Generate character hypotheses from the complete visual and attention scores."""

from dataclasses import dataclass
from functools import partial
from itertools import zip_longest

import numpy as np

from joint import JointCandidate
from phonetic import CTCPaths


def _best(scores, width):
    n = min(width, scores.size)
    indices = np.argpartition(-scores, n - 1, axis=None)[:n]
    return indices[np.isfinite(scores.ravel()[indices])]


def propose(model, logp, features, width=8, *, weights=(0.3,), auxiliary=(), ctc_scale=1.0, cancel=None,
            incremental=False):
    """Share a single decoder call per step across the union of the beams.

    Each CTC weight keeps up to width extensions. The first weight scores
    completed paths. Subsequent weights only affect which prefixes survive.
    """
    return _pools(model, logp, features, width, weights, auxiliary, ctc_scale, cancel, False, incremental)[0]


def _pools(model, logp, features, width, weights, auxiliary, ctc_scale, cancel, paired, incremental=False):
    """Share the expensive forward pass. Each search prunes its own prefixes."""
    if width < 1 or not weights or any(not 0 < w < 1 for w in weights) or not 0 < ctc_scale <= 1:
        raise ValueError("Invalid character search configuration")
    if logp.ndim != 2 or not len(logp) or logp.shape[1] < 4 or np.isnan(logp).any() or (logp > 0).any():
        raise ValueError("Expected visual log probabilities")
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消临时识别")
    eos = logp.shape[1] - 1
    paths = CTCPaths(logp[:, 0], logp[:, 2:eos].astype(np.float64))
    # Each speech unit owns its alignment clock. Consecutive characters can
    # share an initial or a final, which needs a blank in that stream alone.
    streams = []
    remaining = ctc_scale
    for unit, strength in auxiliary:
        if strength == 0:
            continue
        values, mapping = unit.logp, unit.mapping
        if (not 0 < strength < remaining or values.ndim != 2 or len(values) != len(logp)
                or mapping.shape != (eos - 2,) or mapping.dtype.kind not in "iu"
                or mapping.min() < 1 or mapping.max() >= values.shape[1]
                or np.isnan(values).any() or (values > 0).any()):
            raise ValueError("声韵输入、时间轴或融合权重无效")
        remaining -= strength
        streams.append((CTCPaths(values[:, 0], values[:, 1:].astype(np.float64)), mapping - 1, strength))
    parents = None
    if incremental:
        next_logits = model.incremental_decoder(features)
    else:
        prepare = getattr(model, "prepare_decoder", None)
        next_logits = prepare(features) if prepare else partial(model.next_log_probs, features)
    prefix = np.array([[eos]], dtype=np.int64)
    attention = np.zeros(1)
    weight = weights[0]
    limit = width * len(weights)
    pools = [[] for _ in range(2 if paired else 1)]
    masks = [np.ones(1, dtype=bool) for _ in pools]
    for step in range(len(logp) + 1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("已取消临时识别")
        scores = next_logits(prefix[:, -1], parents) if incremental else next_logits(prefix)
        final = attention + scores[:, eos]
        att = attention[:, None] + scores[:, 2:eos]
        exact = paths.total[:, -1]
        ctc = paths.bounds() if step < len(logp) else None
        retained_by_pool = []
        for i, (ended, active) in enumerate(zip(pools, masks, strict=True)):
            # The last pool uses phonetic evidence. The optional first pool
            # always uses exactly the original character search objective.
            if i == len(pools) - 1 and remaining != 1:
                exact = remaining * exact
                if ctc is not None:
                    ctc *= remaining
                for stream, labels, strength in streams:
                    exact += strength * stream.total[:, -1]
                    if ctc is not None:
                        ctc += strength * stream.bounds()[:, labels]
            joint = weight * exact + (1 - weight) * final
            for j in np.flatnonzero(active & np.isfinite(joint)):
                ended.append(JointCandidate(tuple(prefix[j, 1:].tolist()), float(joint[j]),
                                            float(exact[j]), float(final[j])))
            ended.sort(key=lambda item: item.score, reverse=True)
            del ended[limit:]
            if ctc is None:
                continue
            main = weight * ctc + (1 - weight) * att
            main[~active] = -np.inf
            if len(ended) == limit and main.max() <= ended[-1].score:
                retained_by_pool.append(np.empty(0, dtype=np.int64))
                continue
            indices = [_best(main, width)]
            for w in weights[1:]:
                extra = w * ctc + (1 - w) * att
                extra[~active] = -np.inf
                indices.append(_best(extra, width))
            retained_by_pool.append(np.concatenate(indices))
        if not retained_by_pool:
            break
        retained = np.unique(np.concatenate(retained_by_pool))
        if not len(retained):
            break
        masks = [np.isin(retained, pool) for pool in retained_by_pool] if paired else [np.ones(len(retained), bool)]
        rows, columns = np.unravel_index(retained, att.shape)
        parents = rows
        attention = att[rows, columns]
        prefix = np.column_stack((prefix[rows], columns + 2))
        paths.advance(rows, columns, step)
        for stream, labels, _ in streams:
            stream.advance(rows, labels[columns], step)
    return pools


def coverage_search(model, logp, features, width=8, *, auxiliary=(), ctc_scale=1.0, cancel=None,
                    incremental=False):
    """Keep visual and contextual alternatives until the utterance is complete."""
    pool = propose(model, logp, features, width, weights=(0.30, 0.55, 0.12),
                   auxiliary=auxiliary, ctc_scale=ctc_scale, cancel=cancel, incremental=incremental)
    return _rank(pool, width)


def _rank(pool, width):
    ranked = [
        JointCandidate(h.ids, 0.20 * h.ctc_score + 0.80 * h.attention_score, h.ctc_score, h.attention_score)
        for h in pool
    ]
    return sorted(ranked, key=lambda h: h.score, reverse=True)[:width]


@dataclass(frozen=True)
class Alternative(JointCandidate):
    origin: str


def assisted_search(model, logp, features, width, *, auxiliary, cancel=None):
    """Keep the original first choice, alternate distinct suggestions without comparing unlike scores."""
    pools = _pools(model, logp, features, width, (0.30, 0.55, 0.12), auxiliary, 1.0, cancel, True)
    primary, secondary = (_rank(pool, width) for pool in pools)
    if not primary or not primary[0].ids:
        return primary
    result = {}
    for pair in zip_longest(primary, secondary):
        for name, path in zip(("coverage", "parts"), pair, strict=True):
            if path and path.ids and path.ids not in result:
                result[path.ids] = Alternative(path.ids, path.score, path.ctc_score, path.attention_score, name)
    return list(result.values())[:width]
