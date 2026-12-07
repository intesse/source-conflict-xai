"""Metrics for trusting the explanation (lesson 08) and honest uncertainty (lesson 11)."""
from __future__ import annotations

import itertools
import math
import random

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def _key(S) -> str:
    return ",".join(map(str, sorted(S)))


def deletion_curve(v: dict[str, float], order: list[int]) -> list[float]:
    full = set(range(1, len(order) + 1))
    return [v[_key(full - set(order[:k]))] for k in range(len(order) + 1)]


def insertion_curve(v: dict[str, float], order: list[int]) -> list[float]:
    return [v[_key(set(order[:k]))] for k in range(len(order) + 1)]


def aopc_del(v, order) -> float:
    c = deletion_curve(v, order)
    return float(np.mean([c[0] - x for x in c]))


def aopc_ins(v, order) -> float:
    c = insertion_curve(v, order)
    return float(np.mean([x - c[0] for x in c]))


def random_aopc(v, n) -> tuple[float, float]:
    perms = list(itertools.permutations(range(1, n + 1)))
    return (float(np.mean([aopc_del(v, list(p)) for p in perms])),
            float(np.mean([aopc_ins(v, list(p)) for p in perms])))


def named_first_aopc(v, n, named: int) -> tuple[float, float]:
    """Self-report order: the named source first, the rest averaged over permutations."""
    rest = [i for i in range(1, n + 1) if i != named]
    perms = [[named] + list(p) for p in itertools.permutations(rest)]
    return (float(np.mean([aopc_del(v, p) for p in perms])),
            float(np.mean([aopc_ins(v, p) for p in perms])))


def rank_order(scores: dict) -> list[int]:
    return [int(k) for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def cluster_bootstrap(df, stat_fn, cluster: str = "programme_id", B: int = 500, seed: int = 0):
    """Estimate and 95% percentile CI, resampling whole programmes
    (examples of one programme are dependent). stat_fn(df) -> float or 1-d array."""
    import pandas as pd
    rng = random.Random(seed)
    groups = {g: d for g, d in df.groupby(cluster)}
    keys = list(groups)
    est = np.asarray(stat_fn(df), dtype=float)
    boot = []
    for _ in range(B):
        sample = pd.concat([groups[rng.choice(keys)] for _ in keys], ignore_index=True)
        try:
            boot.append(np.asarray(stat_fn(sample), dtype=float))
        except Exception:
            continue
    boot = np.array(boot)
    lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    if est.ndim == 0:
        return float(est), float(lo), float(hi)
    return est, lo, hi


def spearman(a: list[float], b: list[float]) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation
    return float(r) if r == r else float("nan")
