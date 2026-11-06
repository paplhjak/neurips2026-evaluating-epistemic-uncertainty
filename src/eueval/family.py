"""The risk-regret family and the Pareto gap (Section 4.2 and Appendix D.1 of the paper).

A selector accepts the inputs whose score is at most a threshold. On N test inputs, a score gives the N non-empty
selectors of its ordering (lowest score accepted first, ties averaged). Each selector has a selective coverage, risk
and regret, a point in (1 - coverage, risk, regret)-space in which all three coordinates are minimized.

* The optimal surface S* consists of the points of the scores (1 - lambda) A* + lambda E* of the realized components,
  for 51 values of lambda equally spaced in [1/2, 1] (Theorem 1).
* A single estimate (E_hat, A_hat or T_hat = A_hat + E_hat) attains the points of its own ordering.
* The pair (A_hat, E_hat) attains the points of the scores cos(t) A_hat / sd(A_hat) + sin(t) E_hat / sd(E_hat) for
  361 angles t equally spaced in [0, 2 pi), together with the points of the three single estimates. These scores are
  the weighted sums w1 A_hat + w2 E_hat with w1 = cos(t) / sd(A_hat) and w2 = sin(t) / sd(E_hat), where sd is the
  standard deviation over the test inputs. Only the direction of (w1, w2) matters, and dividing by the standard
  deviations keeps an evenly spaced grid of angles meaningful when the two estimates differ in scale by orders of
  magnitude.
* The Pareto gap is the modified inverted generational distance IGD+ (Ishibuchi et al., 2015) from S* to the attained
  points. The risk and the regret are divided by their full-coverage means, so that all three axes are unitless, and
  the gap is divided by that of a random ordering: 0 means that the method attains the optimal surface, 1 that it is
  no better than a random ordering.

numba and paretoset speed up the computation (``pip install eueval[fast]``); without them, numpy code computes the
same numbers more slowly.
"""
from __future__ import annotations

import math

import numpy as np

N_LAMBDA = 51
N_ANGLES = 361

try:  # optional accelerators
    import numba as _numba
except ImportError:  # pragma: no cover - depends on the environment
    _numba = None
try:
    from paretoset import paretoset as _paretoset
except ImportError:  # pragma: no cover
    _paretoset = None


# ------------------------------------------------------------------------------------------------ curves and fronts
def sweep(score, t_star, e_star) -> np.ndarray:
    """Selective (1 - coverage, risk, regret) of the N non-empty selectors of the ordering by ``score``.

    The k-th row belongs to the selector that accepts the k inputs with the lowest scores. Ties are averaged, which
    gives the expected curve under random tie-breaking. Returns an (N, 3) array.
    """
    score = np.asarray(score, dtype=np.float64)
    t_star = np.asarray(t_star, dtype=np.float64)
    e_star = np.asarray(e_star, dtype=np.float64)
    n = len(score)
    order = np.argsort(score, kind="stable")
    ss, ts, es = score[order], t_star[order], e_star[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    if len(starts) < n:
        counts = np.diff(np.append(starts, n))
        ts = np.repeat(np.add.reduceat(ts, starts) / counts, counts)
        es = np.repeat(np.add.reduceat(es, starts) / counts, counts)
    k = np.arange(1, n + 1, dtype=np.float64)
    return np.column_stack((1.0 - k / n, np.cumsum(ts) / k, np.cumsum(es) / k))


def nondominated_mask(points: np.ndarray) -> np.ndarray:
    """Mask of the points that no other point dominates (all coordinates minimized); of equal points one is kept."""
    pts = np.asarray(points, dtype=np.float64)
    if _paretoset is not None:
        return np.asarray(_paretoset(pts, sense=["min"] * pts.shape[1], distinct=True))
    order = np.lexsort(pts.T[::-1])     # lexicographic: every dominating point precedes the points it dominates
    keep = np.zeros(len(pts), dtype=bool)
    kept = np.empty_like(pts)           # the non-dominated points found so far, in kept[:m]
    m = 0
    for i in order:
        x = pts[i]
        # a point is dropped if an earlier kept point is at most as large in every coordinate (dominates or equals it)
        if m and np.any(np.all(kept[:m] <= x, axis=1)):
            continue
        keep[i] = True
        kept[m] = x
        m += 1
    return keep


def front(points: np.ndarray) -> np.ndarray:
    """The non-dominated points of ``points``."""
    points = np.asarray(points, dtype=np.float64)
    return points[nondominated_mask(points)] if len(points) else points


def _igd_plus_numpy(ref: np.ndarray, ach: np.ndarray, chunk: int = 256) -> np.ndarray:
    out = np.empty(ref.shape[0])
    for i in range(0, ref.shape[0], chunk):
        d = np.maximum(ach[None, :, :] - ref[i:i + chunk, None, :], 0.0)
        out[i:i + chunk] = np.sqrt((d * d).sum(axis=2).min(axis=1))
    return out


if _numba is not None:
    @_numba.njit(parallel=True, fastmath=False, cache=False)
    def _igd_plus_numba(ref, ach):  # pragma: no cover - compiled
        n = ref.shape[0]
        out = np.empty(n)
        for i in _numba.prange(n):
            r0, r1, r2 = ref[i, 0], ref[i, 1], ref[i, 2]
            best = np.inf
            for j in range(ach.shape[0]):
                d0 = ach[j, 0] - r0
                d1 = ach[j, 1] - r1
                d2 = ach[j, 2] - r2
                s = (d0 * d0 if d0 > 0 else 0.0) + (d1 * d1 if d1 > 0 else 0.0) + (d2 * d2 if d2 > 0 else 0.0)
                if s < best:
                    best = s
            out[i] = math.sqrt(best)
        return out


def igd_plus(ref: np.ndarray, ach: np.ndarray) -> float:
    """IGD+ from the reference points to the attained points.

    For every reference point, the distance to the nearest attained point counts only the coordinates in which the
    attained point is worse; IGD+ is the mean of these distances over the reference points.
    """
    ref = np.ascontiguousarray(ref, dtype=np.float64)
    ach = np.ascontiguousarray(ach, dtype=np.float64)
    d = (_igd_plus_numba if _numba is not None else _igd_plus_numpy)(ref, ach)
    return float(d.mean())


# ------------------------------------------------------------------------------------------------ surfaces
def optimal_surface(a_star, e_star, n_lambda: int = N_LAMBDA) -> np.ndarray:
    """The points of the optimal surface S*: the selectors of (1 - lambda) A* + lambda E* for ``n_lambda`` values of
    lambda equally spaced in [1/2, 1]."""
    a_star = np.asarray(a_star, dtype=np.float64)
    e_star = np.asarray(e_star, dtype=np.float64)
    t_star = a_star + e_star
    lams = np.linspace(0.5, 1.0, n_lambda)
    return np.concatenate([sweep((1 - lam) * a_star + lam * e_star, t_star, e_star) for lam in lams])


def pair_front(a_hat, e_hat, t_star, e_star, n_angles: int = N_ANGLES, standardize: bool = True,
               extra: list | None = None, chunk: int = 91) -> np.ndarray:
    """Non-dominated points attained by the weighted sums of the pair (see the module docstring).

    ``extra`` holds further point sets merged into the front, the curves of the single estimates in the paper. The
    angles are processed in chunks of ``chunk`` to bound the memory; the result does not depend on the chunk size.
    """
    a = np.asarray(a_hat, dtype=np.float64)
    e = np.asarray(e_hat, dtype=np.float64)
    if standardize:
        a = a / (a.std() or 1.0)
        e = e / (e.std() or 1.0)
    acc = front(np.concatenate(extra)) if extra else np.empty((0, 3))
    angles = 2 * np.pi * np.arange(n_angles) / n_angles
    for i in range(0, n_angles, chunk):
        pts = np.concatenate([sweep(np.cos(t) * a + np.sin(t) * e, t_star, e_star) for t in angles[i:i + chunk]])
        acc = front(np.concatenate([acc, front(pts)]))
    return acc


# ------------------------------------------------------------------------------------------------ Pareto gap
def pareto_gaps(a_hat, e_hat, a_star, e_star, t_hat=None, with_pair: bool = True, n_angles: int = N_ANGLES,
                standardize: bool = True) -> dict:
    """Normalized Pareto gaps of a method's estimates, as reported in the paper (Tables 4, 5 and 15).

    Args:
        a_hat, e_hat: the method's aleatoric and epistemic estimates on the N test inputs.
        a_star, e_star: the realized Bayes risk and regret of the same inputs (``components.true_components``).
        t_hat: the total estimate; defaults to ``a_hat + e_hat``.
        with_pair: also compute the gap of the pair (slower than the single estimates).
        n_angles, standardize: the grid of the pair (361 angles on the standardized estimates in the paper).

    Returns:
        ``pareto_gap_E``, ``pareto_gap_A``, ``pareto_gap_T``: the gaps of the single estimates;
        ``pareto_gap_pair``: the gap of the pair, which is never larger than that of its best single estimate;
        ``pareto_pair_reduction``: (best single gap - pair gap) / best single gap, the reduction quoted in the paper.
        All gaps are 0 for the optimal surface and 1 for a random ordering.
    """
    a_hat = np.asarray(a_hat, dtype=np.float64)
    e_hat = np.asarray(e_hat, dtype=np.float64)
    a_star = np.asarray(a_star, dtype=np.float64)
    e_star = np.asarray(e_star, dtype=np.float64)
    t_hat = a_hat + e_hat if t_hat is None else np.asarray(t_hat, dtype=np.float64)
    t_star = a_star + e_star
    scale = np.array([1.0, 1.0 / max(t_star.mean(), 1e-300), 1.0 / max(e_star.mean(), 1e-300)])
    ref = optimal_surface(a_star, e_star) * scale
    # a random ordering attains, in expectation, only its full-coverage point
    g_random = igd_plus(ref, np.array([[0.0, t_star.mean(), e_star.mean()]]) * scale)
    curves = {name: sweep(s, t_star, e_star) for name, s in (("E", e_hat), ("A", a_hat), ("T", t_hat))}
    out = {f"pareto_gap_{name}": igd_plus(ref, front(c) * scale) / g_random for name, c in curves.items()}
    if with_pair:
        pts = pair_front(a_hat, e_hat, t_star, e_star, n_angles, standardize, extra=list(curves.values()))
        out["pareto_gap_pair"] = igd_plus(ref, pts * scale) / g_random
        best = min(out["pareto_gap_E"], out["pareto_gap_A"], out["pareto_gap_T"])
        out["pareto_pair_reduction"] = (best - out["pareto_gap_pair"]) / best if best > 0 else float("nan")
    return out
