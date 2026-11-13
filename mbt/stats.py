"""Small statistics helpers shared by the analyses."""
from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np


def gini(values: Iterable[float]) -> float:
    """Gini coefficient of non-negative values (0 = equal, ->1 = concentrated)."""
    x = np.sort(np.asarray(list(values), dtype=float))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def lorenz(values: Iterable[float]) -> List[Tuple[float, float]]:
    """Lorenz curve points (cumulative share of units, cumulative share of total)."""
    x = np.sort(np.asarray(list(values), dtype=float))
    if x.size == 0 or x.sum() == 0:
        return [(0.0, 0.0), (1.0, 1.0)]
    cum = np.concatenate([[0.0], np.cumsum(x) / x.sum()])
    share = np.linspace(0.0, 1.0, x.size + 1)
    return [(float(a), float(b)) for a, b in zip(share, cum)]


def top_share(values: Iterable[float], k: int) -> float:
    x = np.sort(np.asarray(list(values), dtype=float))[::-1]
    return float(x[:k].sum() / x.sum()) if x.sum() else 0.0
