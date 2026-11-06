"""Closed-form unit tests for IGD+ and the Pareto-gap diagnostic.

The IGD+ tests are exact: they cover identity, the direction of the
clipped distance ``d^+``, and a single-point translation. The
end-to-end :func:`pareto_gap` tests use small fixtures to verify
self-consistency (``A_hat = A_star``, ``E_hat = E_star``) and
positive-scale invariance (``A_hat = alpha A_star`` etc.) up to
grid spacing.
"""

from __future__ import annotations

import numpy as np
import pytest

from probly.evaluation.pareto_gap import igd_plus, pareto_gap
from probly.evaluation.selectors import (
    sweep_empirical_surface,
    sweep_oracle_surface,
)

# ---------------------------------------------------------------------------
# IGD+ closed-form tests
# ---------------------------------------------------------------------------


def test_igd_plus_single_point_translation() -> None:
    # One reference point and one achievable point shifted by 0.1 on
    # the first axis: d+ = sqrt(0.1**2) = 0.1, so IGD+ = 0.1.
    s_star = np.array([[0.0, 0.0, 0.0]])
    s = np.array([[0.1, 0.0, 0.0]])
    np.testing.assert_allclose(igd_plus(s_star, s), 0.1, rtol=1e-12, atol=1e-12)


def test_igd_plus_identity() -> None:
    # IGD+ of a set against itself is zero.
    s = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    np.testing.assert_allclose(igd_plus(s, s), 0.0, rtol=1e-12, atol=1e-12)


def test_igd_plus_dominated_achievable_set_is_zero() -> None:
    # The achievable point dominates the reference on every axis
    # (lower is better), so d+ is zero.
    s_star = np.array([[1.0, 1.0, 1.0]])
    s = np.array([[0.5, 0.5, 0.5]])
    np.testing.assert_allclose(igd_plus(s_star, s), 0.0, rtol=1e-12, atol=1e-12)


def test_igd_plus_dominating_reference_gives_known_distance() -> None:
    # The achievable point is worse than the reference by 0.5 on each
    # axis, so d+ = sqrt(3 * 0.25).
    s_star = np.array([[0.0, 0.0, 0.0]])
    s = np.array([[0.5, 0.5, 0.5]])
    expected = float(np.sqrt(3.0 * 0.25))
    np.testing.assert_allclose(igd_plus(s_star, s), expected, rtol=1e-12, atol=1e-12)


def test_igd_plus_uses_min_over_achievable_set() -> None:
    # If at least one achievable point dominates a reference point,
    # d+ for that reference is zero; the per-reference contribution
    # to the mean must be exactly zero, not the average distance to
    # the rest of the set.
    s_star = np.array([[1.0, 1.0, 1.0]])
    s = np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(igd_plus(s_star, s), 0.0, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_igd_plus_empty_reference_raises() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        igd_plus(np.empty((0, 3)), np.array([[0.1, 0.2, 0.3]]))


def test_igd_plus_empty_achievable_raises() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        igd_plus(np.array([[0.1, 0.2, 0.3]]), np.empty((0, 3)))


def test_igd_plus_wrong_column_count_raises() -> None:
    with pytest.raises(ValueError, match="exactly 3 columns"):
        igd_plus(np.zeros((2, 4)), np.zeros((2, 3)))


def test_igd_plus_one_d_input_raises() -> None:
    with pytest.raises(ValueError, match=r"2-D"):
        igd_plus(np.zeros(3), np.zeros((1, 3)))


def test_igd_plus_nan_raises() -> None:
    bad = np.array([[float("nan"), 0.0, 0.0]])
    good = np.array([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        igd_plus(bad, good)


def test_pareto_gap_empty_inputs_raise() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        pareto_gap([], [], [], [])


def test_pareto_gap_nan_in_inputs_raises() -> None:
    a_hat = [0.1, 0.2, 0.3]
    e_hat = [0.4, 0.5, 0.6]
    a_star = [0.1, 0.2, 0.3]
    e_star = [0.4, float("nan"), 0.6]
    with pytest.raises(ValueError, match="finite"):
        pareto_gap(a_hat, e_hat, a_star, e_star)


def test_pareto_gap_too_small_grid_raises() -> None:
    a_star = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    e_star = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    with pytest.raises(ValueError, match="n_lambda.*>= 2"):
        pareto_gap(a_star, e_star, a_star, e_star, n_lambda=1)
    with pytest.raises(ValueError, match="n_directions.*>= 2"):
        pareto_gap(a_star, e_star, a_star, e_star, n_directions=1)


# ---------------------------------------------------------------------------
# Pareto-gap end-to-end tests
# ---------------------------------------------------------------------------

# Anti-correlated 5-point fixture used by the self-consistency and
# scale-invariance tests.
_A_STAR = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
_E_STAR = np.array([0.5, 0.4, 0.3, 0.2, 0.1])


def test_pareto_gap_self_consistency() -> None:
    # With (A_hat, E_hat) = (A_star, E_star), the empirical sweep over
    # theta in [0, 2 pi) covers every line orientation in
    # (A_star, E_star) space, including the oracle directions
    # (1 - lambda, lambda) for lambda in [1/2, 1]. The achievable
    # surface therefore contains the oracle surface up to the
    # alignment of the two finite grids (angular spacing
    # 2 pi / n_directions ~ 6.9e-2 rad at the default n_directions=91).
    # The test allows a gap of at most 1e-3.
    gap = pareto_gap(_A_STAR, _E_STAR, _A_STAR, _E_STAR)
    assert gap < 1e-3


def test_pareto_gap_positive_scale_invariance() -> None:
    # Scaling the empirical components by positive constants does not
    # change the set of selectors enumerated by the empirical sweep:
    # as theta ranges over [0, 2 pi), the effective weights
    # (alpha * cos theta, beta * sin theta) trace out a full ellipse
    # that hits every line orientation in
    # (A_star, E_star) space (twice, once per half). The achievable
    # surface in operating-point space is therefore identical (up to
    # grid alignment) to the (A_hat = A_star, E_hat = E_star) case.
    alpha = 2.0
    beta = 3.0
    a_hat = alpha * _A_STAR
    e_hat = beta * _E_STAR
    gap = pareto_gap(a_hat, e_hat, _A_STAR, _E_STAR)
    assert gap < 1e-3


def test_pareto_gap_handles_sign_flipped_estimates() -> None:
    """Sign-flipped epistemic estimates reach the same gap as exact ones.

    When ``E_hat = -E_star`` (estimates are exact up to a sign on
    the epistemic axis), a method has the correct ranking
    information, encoded with the opposite sign on E. The
    paper's selector family
    ``S(A_hat, E_hat) = {1{w1 A_hat + w2 E_hat <= tau}}`` over
    ``(w1, w2, tau) in R^3`` recovers the correct ranking via
    ``(w1, w2) = (1, -1)``, i.e. direction
    ``theta = -pi/4 ~= 7 pi / 4``, which is in ``[0, 2 pi)``.

    ``sweep_empirical_surface`` therefore sweeps the full circle; a
    half-circle sweep ``theta in [0, pi]`` would miss this direction
    and inflate the Pareto gap. With the full-circle sweep, the gap is
    bounded by the grid spacing, as in the self-consistency case.
    """
    a_star = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    e_star = np.array([0.3, 0.1, 0.5, 0.2, 0.4])
    a_hat = a_star.copy()
    e_hat = -e_star
    gap = pareto_gap(a_hat, e_hat, a_star, e_star)
    assert gap < 1e-3


def test_pareto_gap_matches_explicit_pipeline() -> None:
    # ``pareto_gap`` must match the explicit pipeline
    # ``sweep_oracle_surface`` -> ``sweep_empirical_surface`` ->
    # coverage flip -> Pareto-front filter on the achievable surface
    # only -> ``igd_plus``. The achievable-side Pareto-front filter
    # is lossless for IGD+ (``min_{s in S} d+(r, s)`` depends only on
    # ``S``'s Pareto front), so the value equals IGD+ on the full
    # surfaces.
    from probly.evaluation.pareto_gap import pareto_front

    rng = np.random.default_rng(1)
    n = 6
    a_star = rng.uniform(0.0, 1.0, size=n)
    e_star = rng.uniform(0.0, 1.0, size=n)
    a_hat = rng.uniform(0.0, 1.0, size=n)
    e_hat = rng.uniform(0.0, 1.0, size=n)

    n_lambda = 11
    n_directions = 9

    s_star = sweep_oracle_surface(a_star, e_star, n_lambda=n_lambda)
    s = sweep_empirical_surface(
        a_hat,
        e_hat,
        a_star,
        e_star,
        n_directions=n_directions,
    )
    s_star_flipped = s_star.copy()
    s_flipped = s.copy()
    s_star_flipped[:, 0] = 1.0 - s_star_flipped[:, 0]
    s_flipped[:, 0] = 1.0 - s_flipped[:, 0]
    expected = igd_plus(s_star_flipped, pareto_front(s_flipped))

    actual = pareto_gap(
        a_hat,
        e_hat,
        a_star,
        e_star,
        n_lambda=n_lambda,
        n_directions=n_directions,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_pareto_gap_returns_float() -> None:
    gap = pareto_gap(_A_STAR, _E_STAR, _A_STAR, _E_STAR)
    assert isinstance(gap, float)


def test_pareto_front_2d_correctness() -> None:
    """Hand-computed 2-D Pareto front: 5 points where 2 are dominated."""
    from probly.evaluation.pareto_gap import pareto_front

    points = np.array(
        [
            [1.0, 5.0],  # non-dominated
            [2.0, 3.0],  # non-dominated
            [3.0, 1.0],  # non-dominated
            [4.0, 2.0],  # dominated by (3, 1)
            [2.0, 6.0],  # dominated by (1, 5) and (2, 3)
        ]
    )
    front = pareto_front(points)
    expected = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 1.0]])
    np.testing.assert_array_equal(
        np.sort(front, axis=0),
        np.sort(expected, axis=0),
    )


def test_pareto_front_3d_naive_agreement() -> None:
    """``pareto_front`` for ``d=3`` matches a naive O(N^2) reference.

    The reference implementation is a literal pairwise dominance
    check; ``pareto_front`` delegates to :func:`paretoset.paretoset`.
    """
    from probly.evaluation.pareto_gap import pareto_front

    rng = np.random.default_rng(2026)
    points = rng.uniform(0.0, 1.0, size=(200, 3))

    def _naive(pts: np.ndarray) -> np.ndarray:
        n = len(pts)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if np.all(pts[j] <= pts[i]) and np.any(pts[j] < pts[i]):
                    keep[i] = False
                    break
        return pts[keep]

    actual = pareto_front(points)
    expected = _naive(points)
    np.testing.assert_array_equal(
        np.sort(actual, axis=0),
        np.sort(expected, axis=0),
    )


def test_pareto_gap_exact_matches_brute_force_on_large_fixture() -> None:
    """``pareto_gap`` equals brute-force IGD+ on the *full* sweep surfaces.

    The achievable-side Pareto-front filter in ``pareto_gap`` is
    lossless for IGD+: ``min_{s in S} d+(r, s)`` depends only on
    ``S``'s Pareto front, since any dominated ``s`` in ``S`` has a
    dominator ``s* <= s`` with ``d+(r, s*) <= d+(r, s)``. Therefore
    the output equals IGD+ on the full ``(S^{*}, S)`` surfaces.

    Fixture: N=1000 synthetic points, n_lambda=11, n_directions=13,
    so the surfaces are ``(11_011, 3)`` and ``(13_013, 3)``. The
    baseline runs ``igd_plus`` on the full unfiltered surfaces (no
    Pareto filter); ``pareto_gap`` must agree to ``atol=1e-10``.
    The fixture size keeps the baseline fast while still running the
    ``paretoset`` filter on sweep surfaces; the property under test
    does not depend on the fixture size.
    """
    rng = np.random.default_rng(7)
    n = 1_000
    a_star = rng.uniform(0.0, 1.0, size=n)
    e_star = rng.uniform(0.0, 1.0, size=n)
    a_hat = a_star + rng.normal(0.0, 0.05, size=n)
    e_hat = e_star + rng.normal(0.0, 0.05, size=n)

    n_lambda = 11
    n_directions = 13

    s_star = sweep_oracle_surface(a_star, e_star, n_lambda=n_lambda)
    s = sweep_empirical_surface(
        a_hat, e_hat, a_star, e_star, n_directions=n_directions
    )
    s_star_flipped = s_star.copy()
    s_flipped = s.copy()
    s_star_flipped[:, 0] = 1.0 - s_star_flipped[:, 0]
    s_flipped[:, 0] = 1.0 - s_flipped[:, 0]

    # Brute force: run igd_plus on the full, unfiltered surfaces. This
    # is feasible at this fixture size (11_011 reference x 13_013
    # achievable points, chunked by igd_plus's 256 MiB cap) but not at
    # N=10000 with the default grids.
    expected = igd_plus(s_star_flipped, s_flipped)

    actual = pareto_gap(
        a_hat,
        e_hat,
        a_star,
        e_star,
        n_lambda=n_lambda,
        n_directions=n_directions,
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)


def test_pareto_gap_version_bumped() -> None:
    """``_PARETO_GAP_VERSION`` has its current value.

    The implementation version is part of the cache key of
    ``metrics_<loss>.json`` in ``compute_metrics``, so cached metrics
    computed with a different version are recomputed. Change the
    constant and this test together.
    """
    from probly.evaluation.pareto_gap import _PARETO_GAP_VERSION

    assert _PARETO_GAP_VERSION == 3
