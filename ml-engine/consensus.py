"""Choose an existing hypothesis with the lowest expected character edit count."""

from math import exp


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def minimum_risk(paths):
    """One comparable score space, one character per ID. No additional inference."""
    if len(paths) < 2 or not paths[0].ids:
        return paths
    pool = paths[:8]
    offset = max(p.score for p in pool)
    # Normalizing these weights would divide every risk by the same constant.
    weights = [exp(p.score - offset) for p in pool]
    risk = [0.] * len(pool)
    for i, path in enumerate(pool):
        for j in range(i):
            edits = distance(path.ids, pool[j].ids)
            risk[i] += weights[j] * edits
            risk[j] += weights[i] * edits
    best = min(range(len(pool)), key=risk.__getitem__)
    return [paths[best], *paths[:best], *paths[best + 1:]]
