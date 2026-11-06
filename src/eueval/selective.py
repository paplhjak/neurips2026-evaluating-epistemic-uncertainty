"""Selective risk and regret curves, their areas and normalized areas (Sections 3 and 4.1 of the paper).

A score s orders the inputs (lower = accepted first). For per-input values v, the true risk T* or the regret E*:

    selective curve   R_k = (1/k) sum of v over the k inputs with the lowest score, k = 1..N
    area              A(s) = (1/N) sum_k R_k            (mean selective value over the coverages k/N)
    oracle            the ordering by v itself, which minimizes every prefix sum
    random            E[R_k] = mean(v) for every k, so the random area is the full-coverage mean
    normalized        n-A(s) = (A(s) - A_oracle) / (mean(v) - A_oracle)      (0: oracle ordering, 1: random)

The area under the selective risk curve with the true risk as v is AuRC (selective prediction); with the regret as v
it is AuReC (the regret task). Ties: the paper's selector randomizes at ties, and ties='average' returns the exact
expected curve under uniform random tie-breaking (each tied group's values are replaced by their mean before the
cumulative sum); ties='stable' orders tied inputs by their position.

Generalized areas (Traub et al., 2024; Appendix F.1): the cumulative sum is divided by N instead
of k, on the (N + 1)-point coverage grid with the trapezoid rule; the random ordering then has area mean(v) / 2.
"""
from __future__ import annotations

import numpy as np


def _prep(score, value) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=np.float64).ravel()
    v = np.asarray(value, dtype=np.float64).ravel()
    if s.shape != v.shape:
        raise ValueError(f"score and value lengths differ: {s.shape} vs {v.shape}")
    if len(s) == 0:
        raise ValueError("empty input")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(v))):
        raise ValueError("non-finite score or value")
    return s, v


def _sorted_values(s: np.ndarray, v: np.ndarray, ties: str) -> np.ndarray:
    order = np.argsort(s, kind="stable")
    vs = v[order]
    if ties == "stable":
        return vs
    if ties != "average":
        raise ValueError(f"unknown ties rule {ties!r}; expected 'average' or 'stable'")
    ss = s[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    counts = np.diff(np.append(starts, len(ss)))
    return np.repeat(np.add.reduceat(vs, starts) / counts, counts)


def selective_curve(score, value, ties: str = "average") -> np.ndarray:
    """R_k for k = 1..N: the mean value over the k inputs with the lowest score."""
    s, v = _prep(score, value)
    return np.cumsum(_sorted_values(s, v, ties)) / np.arange(1, len(v) + 1)


def area(score, value, ties: str = "average") -> float:
    """Mean selective value over the coverages k/N (the paper's AuRC / AuReC estimator)."""
    return float(selective_curve(score, value, ties).mean())


def oracle_area(value) -> float:
    """Area of the ordering by the value itself (the minimum over all orderings)."""
    v = np.sort(np.asarray(value, dtype=np.float64).ravel())
    return float((np.cumsum(v) / np.arange(1, len(v) + 1)).mean())


def normalize(a: float, oracle: float, random: float) -> float:
    """(a - oracle) / (random - oracle); 0 when the oracle and random areas coincide."""
    d = random - oracle
    return float((a - oracle) / d) if d > 0 else 0.0


def normalized_area(score, value, ties: str = "average") -> float:
    """n-AuRC (value = T*) or n-AuReC (value = E*): 0 for the ordering by the value, 1 for a random ordering."""
    v = np.asarray(value, dtype=np.float64).ravel()
    return normalize(area(score, v, ties), oracle_area(v), float(v.mean()))


def generalized_area(score, value) -> float:
    """Area under the generalized curve (cumulative sum / N on the (N + 1)-point grid, trapezoid; stable ties)."""
    s, v = _prep(score, value)
    n = len(s)
    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(v[np.argsort(s, kind="stable")], out=cum[1:])
    cum /= float(n)
    rho = np.linspace(0.0, 1.0, n + 1)
    return float(np.sum((cum[1:] + cum[:-1]) * np.diff(rho)) / 2.0)


def normalized_generalized_area(score, value) -> float:
    """Generalized area normalized between the oracle ordering (0) and a random one (1, area mean(v) / 2)."""
    v = np.asarray(value, dtype=np.float64).ravel()
    return normalize(generalized_area(score, v), generalized_area(v, v), 0.5 * float(v.mean()))


def auroc(negatives, positives) -> float:
    """Probability that a positive scores above a negative (ties count one half); Mann-Whitney U / (n_pos n_neg)."""
    from scipy.stats import rankdata  # noqa: PLC0415

    neg = np.asarray(negatives, dtype=np.float64).ravel()
    pos = np.asarray(positives, dtype=np.float64).ravel()
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def selective_prediction_auroc(score, correct) -> float:
    """AUROC of the score separating the incorrect predictions (positives) from the correct ones."""
    s = np.asarray(score, dtype=np.float64).ravel()
    c = np.asarray(correct, dtype=bool).ravel()
    return auroc(s[c], s[~c])
