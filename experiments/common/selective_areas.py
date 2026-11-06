"""Selective risk and regret areas (AuRC and AuReC) and their normalized forms n-AuRC and n-AuReC.

For a score s (lower scores are accepted first) and per-input values v on N test inputs (the realized risk T* for
AuRC, the realized regret E* for AuReC):

    selective curve   R_k = (1/k) * sum of v over the k inputs with the lowest score, k = 1..N
    area              A(s) = (1/N) * sum_k R_k            (mean selective value over the coverages k/N)
    oracle            A(v): the inputs ordered by v itself (minimizes every prefix sum)
    random            E[R_k] = mean(v) for every k, so the random area is the full-coverage mean
    normalized        n-A(s) = (A(s) - A_oracle) / (mean(v) - A_oracle)   (0 = oracle, 1 = random)

Ties: the selector breaks ties at random. ties="average" returns the exact expected curve under uniform random
tie-breaking (the values of each tied group are replaced by the group mean before the cumulative sum); ties="stable"
orders tied inputs by their position (the convention of probly's regret_coverage functions), for sensitivity checks.

generalised_area reproduces probly.evaluation.regret_coverage.aurec/aurc, the generalized area (cumulative sum
divided by N on the (N+1)-point coverage grid, trapezoid rule, stable order). Running the module executes a self-test
on synthetic data.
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
    """Mean selective value over the coverages k/N (the AuRC or AuReC estimator)."""
    return float(selective_curve(score, value, ties).mean())


def oracle_area(value) -> float:
    """Area of the ordering by the values themselves, the smallest area of any score."""
    v = np.sort(np.asarray(value, dtype=np.float64).ravel())
    return float((np.cumsum(v) / np.arange(1, len(v) + 1)).mean())


def normalise(a: float, oracle: float, random: float) -> float:
    """(a - oracle) / (random - oracle); 0 when the oracle and the random area coincide."""
    d = random - oracle
    return float((a - oracle) / d) if d > 0 else 0.0


def normalised_area(score, value, ties: str = "average") -> float:
    """n-AuRC (value = T*) or n-AuReC (value = E*) of a score."""
    v = np.asarray(value, dtype=np.float64).ravel()
    return normalise(area(score, v, ties), oracle_area(v), float(v.mean()))


def generalised_area(score, value) -> float:
    """Replica of probly's aurec/aurc: stable order, cumulative sum divided by N on the (N+1)-point grid, trapezoid
    rule."""
    s, v = _prep(score, value)
    n = len(s)
    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(v[np.argsort(s, kind="stable")], out=cum[1:])
    cum /= float(n)
    rho = np.linspace(0.0, 1.0, n + 1)
    return float(np.sum((cum[1:] + cum[:-1]) * np.diff(rho)) / 2.0)


if __name__ == "__main__":  # self-test on synthetic data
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
