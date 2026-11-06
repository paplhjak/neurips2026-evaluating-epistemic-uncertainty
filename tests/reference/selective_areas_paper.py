"""Reference implementation of the selective areas: the code that computed the paper's selective and generalized
areas (experiments/common/selective_areas.py), kept unchanged as the reference for the equivalence tests.

For a score s (lower = accepted first) and per-point values v (risk T* or regret E*):

    selective curve   R_k = (1/k) * sum of v over the k inputs with the lowest score, k = 1..N
    area              A(s) = (1/N) * sum_k R_k            (mean selective value over coverages k/N)
    oracle            A(v): order the inputs by v itself (minimises every prefix sum)
    random            E[R_k] = mean(v) for every k, so the random area is the full-coverage mean
    normalised        n-A(s) = (A(s) - A_oracle) / (mean(v) - A_oracle)   (0 = oracle, 1 = random)

Ties: the paper's selector randomises at ties. ties="average" returns the exact expected curve
under uniform random tie-breaking (each tied group's values are replaced by the group mean
before the cumulative sum); ties="stable" orders tied inputs by their position.

generalised_area computes the generalized areas (cumulative sum divided by N on the (N+1)-point grid, trapezoid
rule).
"""
from __future__ import annotations

import numpy as np


def _prep(score, value):
    s = np.asarray(score, dtype=np.float64).ravel()
    v = np.asarray(value, dtype=np.float64).ravel()
    if s.shape != v.shape:
        raise ValueError(f"score and value lengths differ: {s.shape} vs {v.shape}")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(v))):
        raise ValueError("non-finite score or value")
    return s, v


def _sorted_values(s: np.ndarray, v: np.ndarray, ties: str) -> np.ndarray:
    order = np.argsort(s, kind="stable")
    vs = v[order]
    if ties == "stable":
        return vs
    if ties != "average":
        raise ValueError(f"unknown ties rule {ties!r}")
    ss = s[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    counts = np.diff(np.append(starts, len(ss)))
    means = np.add.reduceat(vs, starts) / counts
    return np.repeat(means, counts)


def selective_curve(score, value, ties: str = "average") -> np.ndarray:
    """R_k for k = 1..N."""
    s, v = _prep(score, value)
    vs = _sorted_values(s, v, ties)
    return np.cumsum(vs) / np.arange(1, len(vs) + 1)


def area(score, value, ties: str = "average") -> float:
    """Mean selective value over the coverages k/N (the paper's AuRC / AuReC estimator)."""
    return float(selective_curve(score, value, ties).mean())


def oracle_area(value) -> float:
    v = np.sort(np.asarray(value, dtype=np.float64).ravel())
    return float((np.cumsum(v) / np.arange(1, len(v) + 1)).mean())


def normalise(a: float, oracle: float, random: float) -> float:
    d = random - oracle
    return float((a - oracle) / d) if d > 0 else 0.0


def normalised_area(score, value, ties: str = "average") -> float:
    v = np.asarray(value, dtype=np.float64).ravel()
    return normalise(area(score, v, ties), oracle_area(v), float(v.mean()))


def generalised_area(score, value) -> float:
    """Generalized areas: stable order, cumulative sum divided by N on the (N+1)-point grid, trapezoid rule."""
    s, v = _prep(score, value)
    n = len(s)
    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(v[np.argsort(s, kind="stable")], out=cum[1:])
    cum /= float(n)
    rho = np.linspace(0.0, 1.0, n + 1)
    return float(np.sum((cum[1:] + cum[:-1]) * np.diff(rho)) / 2.0)


if __name__ == "__main__":  # self-test on toy data
    rng = np.random.default_rng(0)
    v = rng.random(1000)
    assert abs(area(v, v) - oracle_area(v)) < 1e-12
    assert abs(np.mean([area(rng.random(1000), v, "stable") for _ in range(400)]) - v.mean()) < 5e-3
    s = np.zeros(1000)  # all tied -> expected curve is flat at the mean
    assert abs(area(s, v) - v.mean()) < 1e-12
    s = rng.integers(0, 5, 1000).astype(float)  # tie average equals the Monte-Carlo mean over tie orders
    mc = np.mean([area(s + 1e-9 * rng.random(1000), v, "stable") for _ in range(2000)])
    assert abs(area(s, v) - mc) < 2e-3, (area(s, v), mc)
    print("selective_areas self-test OK")
