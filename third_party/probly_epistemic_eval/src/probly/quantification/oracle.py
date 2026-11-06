"""Per-loss oracle quantities from the annotator distribution ``p*(y | x)``.

Given the annotator distribution ``p*(y | x)`` of each test point (an
``(N, K)`` matrix, e.g. normalized vote counts), this module computes
the Bayes-optimal predictor ``H*``, its expected loss ``A*`` (the Bayes
risk, i.e. the aleatoric component) and its regret ``E*`` under one of
four losses:

* ``"cross_entropy"``: log loss on a probability vector.
* ``"zero_one"``: 0/1 loss on a hard label.
* ``"squared"``: squared loss on a real-valued prediction.
* ``"absolute"``: absolute loss on a real-valued prediction.

Properties of the outputs:

1. **``E*`` is identically zero for every loss.** It is the regret of
   ``H*`` itself, which is Bayes-optimal under ``p*``. The realized
   regret ``E*`` of a trained predictor is computed by
   :mod:`probly.quantification.realized_regret`.
2. **The shape of ``H*`` is loss-specific.** The log loss returns the
   full ``(N, K)`` soft predictor (``p*`` itself); the 0/1 loss returns
   ``(N,)`` integer labels; the squared and absolute losses return
   ``(N,)`` real-valued predictions. ``A*`` and ``E*`` are always
   ``(N,)`` float32.
3. **Unknown loss strings raise ``ValueError``**; there is no default.

The companion module :mod:`probly.quantification.decomposition` exposes
:func:`decompose`, which computes the estimates ``(A_hat, E_hat,
H_hat)`` from a learned method's ``(N, K, S)`` posterior samples.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from probly.quantification._validation import (
    _check_1d_finite_real,
    _check_2d_finite_real,
    _check_loss_string,
    _check_support_matches_k,
)

#: Implementation version, part of the cache keys of ``compute_oracle.py``
#: for the per-loss ``oracle_<loss>.npz`` files and the loss-independent
#: ``p_star.npz`` sidecar (``p_star``, ``support``, ``indices``); caches
#: written with a different version are recomputed.
_ORACLE_VERSION = 2

LossName = Literal["cross_entropy", "zero_one", "squared", "absolute"]


def _normalise_p_star(p_star: np.ndarray) -> np.ndarray:
    """Coerce, validate and row-normalize ``p_star``.

    Rejects non-finite entries via :func:`_check_2d_finite_real` and
    negative entries, then divides each row by its row sum. Rows with
    zero mass raise ``ValueError`` rather than being replaced by a
    default distribution.
    """
    arr = _check_2d_finite_real(p_star, name="p_star")
    arr = arr.astype(np.float64, copy=True)
    if np.any(arr < 0):
        msg = "`p_star` must have non-negative entries."
        raise ValueError(msg)
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        msg = "`p_star` must have a strictly positive row sum for every row."
        raise ValueError(msg)
    return arr / row_sums


def _validate_support(support: np.ndarray | object, k: int) -> np.ndarray:
    """Validate ``support`` and confirm length agreement with ``K``."""
    arr = _check_1d_finite_real(support, name="support")
    _check_support_matches_k(arr, k)
    return arr


def _lower_median_index(p: np.ndarray) -> np.ndarray:
    """Return the lower-median column index of every row of ``p``.

    For each row, the lower median is the smallest column index ``k``
    whose cumulative probability mass reaches 0.5. Implemented via
    ``(cdf >= 0.5).argmax(axis=1)``: on a ``bool`` array, ``argmax``
    returns the first ``True`` index, which gives the lower median.

    Args:
        p: ``(N, K)`` row-stochastic probability matrix.

    Returns:
        ``(N,)`` int64 array of column indices.
    """
    cdf = np.cumsum(p, axis=1)
    return np.asarray((cdf >= 0.5).argmax(axis=1), dtype=np.int64)


def _oracle_cross_entropy(p_star: np.ndarray) -> dict[str, np.ndarray]:
    """Log-loss (cross-entropy) oracle.

    ``H*`` is ``p*`` itself (the optimal soft predictor); ``A*`` is its
    Shannon entropy in nats (with ``0 * log 0 = 0``); ``E*`` is
    identically zero.
    """
    safe = np.where(p_star > 0, p_star, 1.0)  # log(1.0) == 0 contributes nothing
    aleatoric = -np.sum(p_star * np.log(safe), axis=1)
    return {
        "H_star": p_star.astype(np.float32, copy=False),
        "A_star": aleatoric.astype(np.float32, copy=False),
        "E_star": np.zeros(p_star.shape[0], dtype=np.float32),
    }


def _oracle_zero_one(p_star: np.ndarray) -> dict[str, np.ndarray]:
    """0/1-loss oracle.

    ``H*`` is the lowest-index argmax of every row (numpy's default
    tiebreak), ``A*`` is ``1 - max_k p_star[i, k]``, ``E*`` is zero.
    """
    h_star = np.asarray(p_star.argmax(axis=1), dtype=np.int64)
    aleatoric = (1.0 - p_star.max(axis=1)).astype(np.float32, copy=False)
    return {
        "H_star": h_star,
        "A_star": aleatoric,
        "E_star": np.zeros(p_star.shape[0], dtype=np.float32),
    }


def _oracle_squared(p_star: np.ndarray, support: np.ndarray) -> dict[str, np.ndarray]:
    """Squared-loss oracle.

    ``H*`` is the conditional mean ``sum_k support[k] * p_star[i, k]``;
    ``A*`` is the conditional variance ``sum_k (support[k] - H*)^2 *
    p_star[i, k]``; ``E*`` is zero.
    """
    support_f = support.astype(np.float64, copy=False)
    h_star = (p_star * support_f[None, :]).sum(axis=1)
    diffs = support_f[None, :] - h_star[:, None]
    aleatoric = (p_star * diffs * diffs).sum(axis=1)
    return {
        "H_star": h_star.astype(np.float32, copy=False),
        "A_star": aleatoric.astype(np.float32, copy=False),
        "E_star": np.zeros(p_star.shape[0], dtype=np.float32),
    }


def _oracle_absolute(p_star: np.ndarray, support: np.ndarray) -> dict[str, np.ndarray]:
    """Absolute-loss oracle.

    ``H*`` is the lower median of ``p_star`` over ``support``,
    ``A*`` is the conditional mean absolute deviation around ``H*``,
    ``E*`` is zero.

    The output dtype of ``H*`` is ``int64`` if the input ``support`` is
    integer and ``float32`` otherwise. ``A*`` is always ``float32``.
    """
    support_f = support.astype(np.float64, copy=False)
    median_idx = _lower_median_index(p_star)
    h_star_values = support_f[median_idx]
    diffs = np.abs(support_f[None, :] - h_star_values[:, None])
    aleatoric = (p_star * diffs).sum(axis=1)
    if support.dtype.kind in {"i", "u"}:
        h_star_out: np.ndarray = support[median_idx].astype(np.int64, copy=False)
    else:
        h_star_out = h_star_values.astype(np.float32, copy=False)
    return {
        "H_star": h_star_out,
        "A_star": aleatoric.astype(np.float32, copy=False),
        "E_star": np.zeros(p_star.shape[0], dtype=np.float32),
    }


def compute_oracle(
    p_star: np.ndarray,
    loss: LossName,
    support: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute ``(H*, A*, E*)`` per test point under the chosen loss.

    See the module docstring for the definitions. In particular,
    ``E*`` is identically zero for every loss, since ``H*`` is
    Bayes-optimal under ``p*``.

    Args:
        p_star: ``(N, K)`` array whose rows are the annotator
            distributions (or non-negative counts). Coerced to
            ``float64`` and normalized by row sum. Negative entries
            or zero-mass rows raise ``ValueError``.
        loss: One of ``"cross_entropy"``, ``"zero_one"``, ``"squared"``,
            ``"absolute"``.
        support: Per-loss interpretation:

                cross_entropy: ignored (must be ``None`` or a finite
                               1-D array of length ``K``).
                zero_one:      ignored (same).
                squared:       required ``(K,)`` real labels.
                absolute:      required ``(K,)`` real labels.

            For squared and absolute loss, the support carries the
            real-valued meaning of each column (e.g. integer ages on
            APPA-REAL).

    Returns:
        Dict with keys ``H_star``, ``A_star``, ``E_star``.

        ::

            Loss          | H_star shape | dtype
            cross_entropy | (N, K)       | float32 -- the soft predictor itself
            zero_one      | (N,)         | int64   -- the argmax label
            squared       | (N,)         | float32 -- the mean predictor
            absolute      | (N,)         | int64 if support is int; float32 otherwise

        ``A_star`` is always ``(N,)`` float32. ``E_star`` is always
        ``(N,)`` float32 and identically zero.

    Raises:
        TypeError: If ``loss`` is not a string or ``support`` has the
            wrong dtype.
        ValueError: If ``loss`` is unknown, ``p_star`` is malformed
            (wrong shape, non-finite, negative, zero-row), or
            ``support`` length mismatches ``K`` for losses that need it.
    """
    loss_validated = _check_loss_string(loss)
    p = _normalise_p_star(p_star)
    k = int(p.shape[1])

    if loss_validated == "cross_entropy":
        if support is not None:
            _validate_support(support, k)
        return _oracle_cross_entropy(p)
    if loss_validated == "zero_one":
        if support is not None:
            _validate_support(support, k)
        return _oracle_zero_one(p)
    if support is None:
        msg = f"loss '{loss_validated}' requires a `support` array of length {k}."
        raise ValueError(msg)
    support_arr = _validate_support(support, k)
    if loss_validated == "squared":
        return _oracle_squared(p, support_arr)
    return _oracle_absolute(p, support_arr)


def dense_from_sparse(
    p_star_sparse: list[dict[int, float]],
    support: np.ndarray,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Convert a per-row sparse vote dict to a dense ``(N, K)`` matrix.

    Helper for data that comes as per-row vote dicts such as
    ``[{age: count}, ...]``; :func:`compute_oracle` takes a dense
    ``(N, K)`` matrix.

    Args:
        p_star_sparse: List of length ``N`` of dicts mapping a label
            (taken from ``support``) to a non-negative count or
            probability mass. Keys not in ``support`` raise
            ``ValueError``.
        support: ``(K,)`` array of labels in the column order of the
            output. Must contain every key used by every row's dict.
        normalize: If ``True``, divide each row by its row sum to turn
            counts into a probability vector. Default ``True``.

    Returns:
        ``(N, K)`` ``float64`` array.

    Raises:
        TypeError: If ``p_star_sparse`` is not a list or an entry is
            not a dict. Keys and values are converted with ``int()`` or
            ``float()``, which raise for non-numeric input.
        ValueError: If ``p_star_sparse`` is empty, a row's key is not
            present in ``support``, a row's count is negative, or
            (with ``normalize=True``) a row's sum is zero.
    """
    if not isinstance(p_star_sparse, list):
        msg = f"`p_star_sparse` must be a list of dicts, got {type(p_star_sparse).__name__}."
        raise TypeError(msg)
    support_arr = _check_1d_finite_real(support, name="support")
    label_to_index: dict[float | int, int] = {
        (int(v) if support_arr.dtype.kind in {"i", "u"} else float(v)): i for i, v in enumerate(support_arr.tolist())
    }
    n = len(p_star_sparse)
    k = int(support_arr.shape[0])
    if n == 0:
        msg = "`p_star_sparse` must be non-empty."
        raise ValueError(msg)
    out = np.zeros((n, k), dtype=np.float64)
    for i, row in enumerate(p_star_sparse):
        if not isinstance(row, dict):
            msg = f"`p_star_sparse[{i}]` must be a dict mapping label -> count, got {type(row).__name__}."
            raise TypeError(msg)
        for label, count in row.items():
            key = int(label) if support_arr.dtype.kind in {"i", "u"} else float(label)
            if key not in label_to_index:
                msg = f"`p_star_sparse[{i}]` references label {label!r} which is not in `support`."
                raise ValueError(msg)
            value = float(count)
            if value < 0:
                msg = f"`p_star_sparse[{i}]` has a negative count for label {label!r}."
                raise ValueError(msg)
            out[i, label_to_index[key]] += value
    if normalize:
        row_sums = out.sum(axis=1, keepdims=True)
        if np.any(row_sums == 0):
            msg = "every row of `p_star_sparse` must have a strictly positive total mass."
            raise ValueError(msg)
        out = out / row_sums
    return out


__all__ = [
    "_ORACLE_VERSION",
    "LossName",
    "compute_oracle",
    "dense_from_sparse",
]
