"""Reference implementation of the Pareto gap: the functions of experiments/common/true_components_pareto.py and
true_components_pareto_scaled.py that computed the gaps of Tables 4, 5 and 15 of the paper, kept unchanged in their
numerical steps as the reference for the equivalence tests. Requires numba and paretoset."""
from __future__ import annotations

import math

import numba
import numpy as np
from numba import prange
from paretoset import paretoset

N_LAMBDA = 51


# ------------------------------------------------------------------------------------------------ surfaces
def sweep(score: np.ndarray, t_star: np.ndarray, e_star: np.ndarray) -> np.ndarray:
    """Selective (1 - coverage, risk, regret) for k = 1..N of the ordering by score (lowest accepted first), ties
    averaged (the expected curve under random tie-breaking)."""
    n = len(score)
    order = np.argsort(score, kind="stable")
    ss, ts, es = score[order], t_star[order], e_star[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    if len(starts) < n:  # ties
        counts = np.diff(np.append(starts, n))
        ts = np.repeat(np.add.reduceat(ts, starts) / counts, counts)
        es = np.repeat(np.add.reduceat(es, starts) / counts, counts)
    k = np.arange(1, n + 1, dtype=np.float64)
    return np.column_stack((1.0 - k / n, np.cumsum(ts) / k, np.cumsum(es) / k))


def front(points: np.ndarray, tags: np.ndarray | None = None):
    mask = paretoset(points, sense=["min", "min", "min"], distinct=True)
    return points[mask], (tags[mask] if tags is not None else None)


@numba.njit(parallel=True, fastmath=False, cache=False)
def _igd_plus(ref, ach):
    n = ref.shape[0]
    out = np.empty(n)
    arg = np.empty(n, dtype=np.int64)
    for i in prange(n):
        r0, r1, r2 = ref[i, 0], ref[i, 1], ref[i, 2]
        best, bj = np.inf, -1
        for j in range(ach.shape[0]):
            d0 = ach[j, 0] - r0
            d1 = ach[j, 1] - r1
            d2 = ach[j, 2] - r2
            s = (d0 * d0 if d0 > 0 else 0.0) + (d1 * d1 if d1 > 0 else 0.0) + (d2 * d2 if d2 > 0 else 0.0)
            if s < best:
                best, bj = s, j
        out[i] = math.sqrt(best)
        arg[i] = bj
    return out, arg


def igd_plus(ref: np.ndarray, ach: np.ndarray):
    d, arg = _igd_plus(np.ascontiguousarray(ref), np.ascontiguousarray(ach))
    return float(d.mean()), arg


def scaled_gaps(a_hat, e_hat, a_star, e_star, n_dir: int = 361, chunk: int = 91) -> dict:
    """The gaps as computed for the paper: risk and regret divided by their full-coverage means, normalized by the gap
    of a random ordering; the pair on n_dir angles of the standardized estimates, merged with the single curves."""
    t_star = a_star + e_star
    lams = np.linspace(0.5, 1.0, N_LAMBDA)
    scale = np.array([1.0, 1.0 / max(t_star.mean(), 1e-300), 1.0 / max(e_star.mean(), 1e-300)])
    ref = np.concatenate([sweep((1 - l) * a_star + l * e_star, t_star, e_star) for l in lams]) * scale
    g_rand, _ = igd_plus(ref, np.array([[0.0, t_star.mean(), e_star.mean()]]) * scale)
    singles = {"E": e_hat, "A": a_hat, "T": a_hat + e_hat}
    curves = {k: sweep(v, t_star, e_star) for k, v in singles.items()}
    row = {}
    for k, c in curves.items():
        f, _ = front(c)
        row[f"nsgap_{k}"] = igd_plus(ref, f * scale)[0] / g_rand
    sa, se = (a_hat.std() or 1.0), (e_hat.std() or 1.0)
    a, e = a_hat / sa, e_hat / se
    th = 2 * np.pi * np.arange(n_dir) / n_dir
    acc, _ = front(np.concatenate(list(curves.values())))
    for i in range(0, n_dir, chunk):
        pts = np.concatenate([sweep(np.cos(t) * a + np.sin(t) * e, t_star, e_star) for t in th[i:i + chunk]])
        pf, _ = front(pts)
        acc, _ = front(np.concatenate([acc, pf]))
    row["nsgap_pairaug"] = igd_plus(ref, acc * scale)[0] / g_rand
    return row
