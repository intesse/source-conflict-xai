"""Contrastive value function, exact Shapley over sources and leave-one-out."""
from __future__ import annotations

import itertools
import math

from .data import Item
from .prompts import messages


def all_subsets(n: int):
    ids = list(range(1, n + 1))
    for r in range(n + 1):
        for c in itertools.combinations(ids, r):
            yield frozenset(c)


def coalition_values(scorer, item: Item, y: str, y_prime: str, template: str = "T0") -> dict[frozenset, float]:
    """v(S) = log p(y | q, S) - log p(y' | q, S) for every subset S of sources."""
    subsets = list(all_subsets(len(item.sources)))
    pairs = []
    for S in subsets:
        m = messages(item, S, template)
        pairs += [(m, y), (m, y_prime)]
    lps = scorer.score_pairs(pairs)
    return {S: lps[2 * k] - lps[2 * k + 1] for k, S in enumerate(subsets)}


def shapley(vals: dict[frozenset, float], n: int) -> dict[int, float]:
    players = range(1, n + 1)
    phi = {}
    for i in players:
        tot = 0.0
        for S, vS in vals.items():
            if i in S:
                continue
            w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
            tot += w * (vals[S | {i}] - vS)
        phi[i] = tot
    return phi


def loo(vals: dict[frozenset, float], n: int) -> dict[int, float]:
    full = frozenset(range(1, n + 1))
    return {i: vals[full] - vals[full - {i}] for i in range(1, n + 1)}


def efficiency_gap(vals, phi, n) -> float:
    full = frozenset(range(1, n + 1))
    return sum(phi.values()) - (vals[full] - vals[frozenset()])
