"""Regret-coverage and risk-coverage curves with their area-under-curve summaries.

Loss-agnostic implementations of the regret-coverage curve and its area
(AuReC, with the normalized n-AuReC), and of the risk-coverage curve and
its area (AuRC), as defined in the paper.

The functions consume per-point arrays only:

* ``score`` is an uncertainty score; lower scores are accepted first.
* ``regret`` is the per-point realized regret ``E*(x)`` (the expected
  loss of the predictor under p* minus the Bayes risk).
* ``risk`` is the per-point realized risk ``T*(x)`` (the expected loss
  of the predictor under p*).

The loss enters only through these arrays, which the caller computes
(see :mod:`probly.quantification.realized_regret`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from probly.evaluation._validation import (
    _check_1d_finite_real,
    _check_matching_lengths,
)

_AUREC_VERSION: int = 1
"""Module-level version of the AuReC implementation. Bumped on math
changes; read by ``compute_metrics.py`` and written into
``metrics_<loss>.json`` as ``_aurec_version`` for cache invalidation
across formula updates."""


def _coverage_curve(score: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build the rejection / coverage curve underlying both AuReC and AuRC.

    Sort by ``score`` ascending (stable sort, so ties preserve input
    order) and return the cumulative sum of ``value`` divided by ``N``
    at each accepted prefix length ``k = 0, 1, ..., N``.

    Args:
        score: Uncertainty score, shape ``(N,)``. Lower scores are
            accepted first.
        value: Per-point quantity to integrate (regret or risk),
            shape ``(N,)``.

    Returns:
        A tuple ``(rho, curve)``:
            * ``rho`` of shape ``(N + 1,)`` equals ``[0, 1/N, ..., 1]``.
            * ``curve[k]`` equals ``(1/N) * sum_{i in accepted}
              value[i]``, where the accepted set is the ``k`` lowest-
              score points (by stable sort).

    """
    n = score.shape[0]
    order = np.argsort(score, kind="stable")
    sorted_value = value[order].astype(np.float64, copy=False)
    cum = np.empty(n + 1, dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(sorted_value, out=cum[1:])
    cum /= float(n)
    rho = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    return rho, cum


def regret_coverage_curve(
    score: Any,
    regret: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the regret-coverage curve.

    Sorts points by ``score`` ascending (stable sort: ties keep input
    order) and accumulates regret over the accepted prefix.

    Concretely, with ``N = len(score)`` and ``rho_k = k / N``,

    .. math::

        \\mathrm{Re}(\\rho_k)
        = \\frac{1}{N} \\sum_{i \\in \\mathrm{accepted}_k} \\mathrm{regret}[i],

    where ``accepted_k`` is the set of the ``k`` lowest-score points.
    This matches the paper's definition

    .. math::

        \\mathrm{Re}(C) = \\mathbb{E}_{x \\sim p^{*}} \\bigl[ C(x) \\cdot E^{*}(x) \\bigr],

    i.e. the sum over accepted points is divided by the size of the
    full test set, not by the number of accepted points.

    Args:
        score: Uncertainty score, shape ``(N,)``. The lowest-score
            points are accepted first.
        regret: Per-point regret ``E*(x)``, shape ``(N,)``.

    Returns:
        A tuple ``(rho, regret_curve)``:
            * ``rho``: array of shape ``(N + 1,)`` equal to
              ``[0, 1/N, ..., 1]``.
            * ``regret_curve``: array of shape ``(N + 1,)``;
              ``regret_curve[k]`` is ``Re(rho_k)`` as defined above.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    score_arr = _check_1d_finite_real(score, name="score")
    regret_arr = _check_1d_finite_real(regret, name="regret")
    _check_matching_lengths(score_arr, regret_arr, name_a="score", name_b="regret")
    return _coverage_curve(score_arr, regret_arr)


def aurec(score: Any, regret: Any) -> float:
    """Compute the area under the regret-coverage curve (AuReC).

    Lower is better. The integral is taken with the trapezoidal rule
    over ``rho in [0, 1]`` on the ``(N + 1)``-point grid produced by
    :func:`regret_coverage_curve`. By construction ``Re(rho=0) = 0``
    and ``Re(rho=1) = mean(regret)``.

    For a single point ``aurec([s], [r])`` reduces to the area under
    the line from ``(0, 0)`` to ``(1, r)``, i.e. ``r / 2``.

    Args:
        score: Uncertainty score, shape ``(N,)``.
        regret: Per-point regret ``E*(x)``, shape ``(N,)``.

    Returns:
        The trapezoidal AuReC as a Python ``float``.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    rho, curve = regret_coverage_curve(score, regret)
    return float(np.trapezoid(curve, rho))


def excess_aurec(score: Any, regret: Any) -> float:
    """Compute the excess area under the regret-coverage curve (E-AuReC).

    Subtracts the oracle AuReC (the minimum, attained by sorting
    points ascending by their ground-truth ``regret``) from the
    measured AuReC. Lower is better; ``0.0`` indicates an oracle
    ranking.

    Excess AuReC is expressed in the units of the underlying loss.
    :func:`n_aurec` divides it by the gap between the random-score
    baseline and the oracle and is unitless, which makes it comparable
    across losses and datasets. On a fixed ``regret`` vector the two
    order methods identically
    (``excess_aurec / (0.5 * mean(regret) - oracle_aurec) == n_aurec``
    whenever the denominator is positive).

    The construction follows the excess AURC of Geifman, Uziel &
    El-Yaniv (2019, "Bias-Reduced Uncertainty Estimation for Deep
    Neural Classifiers"), applied to the regret-coverage curve instead
    of the risk-coverage curve.

    The result is non-negative in exact arithmetic. Floating-point
    rounding can produce values of order ``-1e-16`` when the score is
    the oracle ranking and ``regret`` has many ties, so callers should
    not assert strict non-negativity.

    Args:
        score: Uncertainty score, shape ``(N,)``. Lower means accept
            first (same convention as :func:`aurec`).
        regret: Per-point ground-truth regret ``E*(x)``, shape
            ``(N,)``.

    Returns:
        The excess AuReC as a Python ``float``.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    measured = aurec(score, regret)
    # Sorting ``regret`` ascending against itself is the oracle order:
    # it minimizes every prefix sum on the (N + 1)-point grid and hence
    # the trapezoidal area.
    oracle = aurec(score=regret, regret=regret)
    return float(measured - oracle)


def n_aurec(score: Any, regret: Any) -> float:
    """Compute the normalized area under the regret-coverage curve (n-AuReC).

    Min-max normalization of :func:`aurec` between the oracle and
    random-score baselines. As for raw AuReC, lower is better:

    * ``0.0``: the ranking is as good as the oracle (sorting by
      ground-truth ``regret``), the smallest AuReC achievable on this
      regret vector.
    * ``1.0``: the ranking is no better than a uniformly random score
      (in expectation).
    * ``> 1.0``: the ranking is worse than random (e.g. an
      anti-correlated score rejects the low-regret points first).

    Raw AuReC depends on two factors: the predictor's regret on the
    dataset, which sets the scale of ``regret``, and how well the
    uncertainty score ranks those regrets. A predictor with lower mean
    regret can attain a lower raw AuReC even with a worse ranking. The
    normalization isolates the ranking quality.

    The denominator uses the *expected* random-score AuReC,
    ``0.5 * mean(regret)`` (the area of the triangle from ``(0, 0)``
    to ``(1, mean(regret))``), as in the excess-AURC baseline of
    Geifman, Uziel & El-Yaniv (2019); this avoids Monte Carlo noise
    from sampling random permutations.

    Since :func:`_coverage_curve` divides cumulative regret by the
    full set size ``N`` rather than by the number of accepted points
    ``k``, the curve and its area are the generalized
    (joint-expectation) risk-coverage quantities of Traub et al.
    (2024, "Overcoming Common Flaws in the Evaluation of Selective
    Classification Systems"), here applied to regret.

    If the denominator is not positive (e.g. every point has the same
    regret, so ``oracle == random == measured``), no ordering is
    better than another and the function returns ``0.0``. Callers that
    need to distinguish this case from an oracle ranking can inspect
    the variance of ``regret``.

    Args:
        score: Uncertainty score, shape ``(N,)``. Lower means accept
            first (same convention as :func:`aurec`).
        regret: Per-point regret ``E*(x)``, shape ``(N,)``; expected
            to be non-negative (not checked).

    Returns:
        The normalized AuReC as a Python ``float``.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    score_arr = _check_1d_finite_real(score, name="score")
    regret_arr = _check_1d_finite_real(regret, name="regret")
    _check_matching_lengths(score_arr, regret_arr, name_a="score", name_b="regret")

    rho_meas, curve_meas = _coverage_curve(score_arr, regret_arr)
    measured = float(np.trapezoid(curve_meas, rho_meas))

    # Oracle: sorting by regret (same direction as score) minimizes
    # every prefix sum, hence the trapezoidal area.
    rho_oracle, curve_oracle = _coverage_curve(regret_arr, regret_arr)
    oracle = float(np.trapezoid(curve_oracle, rho_oracle))

    # Random baseline (expectation): area of the triangle from (0, 0)
    # to (1, mean(regret)).
    random_baseline = 0.5 * float(np.mean(regret_arr))

    denominator = random_baseline - oracle
    if denominator <= 0.0:
        return 0.0
    return float((measured - oracle) / denominator)


def risk_coverage_curve(
    score: Any,
    risk: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the risk-coverage curve.

    The construction mirrors :func:`regret_coverage_curve` but with
    the per-point risk ``T*(x)`` instead of the per-point regret.

    Args:
        score: Uncertainty score, shape ``(N,)``.
        risk: Per-point risk ``T*(x)``, shape ``(N,)``.

    Returns:
        A tuple ``(rho, risk_curve)`` of shapes ``(N + 1,)``.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    score_arr = _check_1d_finite_real(score, name="score")
    risk_arr = _check_1d_finite_real(risk, name="risk")
    _check_matching_lengths(score_arr, risk_arr, name_a="score", name_b="risk")
    return _coverage_curve(score_arr, risk_arr)


def aurc(score: Any, risk: Any) -> float:
    """Compute the area under the risk-coverage curve (AuRC).

    Lower is better. Trapezoidal integration over ``rho in [0, 1]``
    on the ``(N + 1)``-point grid.

    Args:
        score: Uncertainty score, shape ``(N,)``.
        risk: Per-point risk ``T*(x)``, shape ``(N,)``.

    Returns:
        The trapezoidal AuRC as a Python ``float``.

    Raises:
        TypeError: If either argument has a non-real dtype.
        ValueError: If shapes are wrong, lengths mismatch, or the
            arrays contain non-finite entries.

    """
    rho, curve = risk_coverage_curve(score, risk)
    return float(np.trapezoid(curve, rho))
