import importlib.util

import numpy as np
import pytest

from eueval import components as C
from eueval.evaluate import evaluate
from eueval import family as F

HAVE_REF = importlib.util.find_spec("numba") is not None and importlib.util.find_spec("paretoset") is not None


def toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(3) * 0.7, n)
    q = 0.7 * p + 0.3 * rng.dirichlet(np.ones(3), n)
    a_star, e_star = C.true_components(p, q, "log")
    a_hat = a_star + 0.3 * rng.standard_normal(n) * a_star.std()
    e_hat = e_star + 0.6 * rng.standard_normal(n) * e_star.std()
    return p, q, a_hat, e_hat, a_star, e_star


def test_nondominated_fallback_matches_brute_force():
    rng = np.random.default_rng(3)
    pts = np.round(rng.random((400, 3)), 2)
    mask = F.nondominated_mask(pts)
    dom = np.array([np.any(np.all(pts <= x, 1) & np.any(pts < x, 1)) for x in pts])
    assert np.array_equal(np.unique(pts[mask], axis=0), np.unique(pts[~dom], axis=0))


def test_igd_plus_numpy_matches_definition():
    rng = np.random.default_rng(4)
    ref, ach = rng.random((50, 3)), rng.random((30, 3))
    d = F._igd_plus_numpy(ref, ach, chunk=7)
    brute = [min(np.sqrt((np.maximum(a - r, 0) ** 2).sum()) for a in ach) for r in ref]
    assert d == pytest.approx(brute)


def test_true_components_attain_the_surface():
    _, _, _, _, a_star, e_star = toy()
    # the pair of the true components spans every member of the family up to the resolution of the angle grid
    g = F.pareto_gaps(a_star, e_star, a_star, e_star)
    assert g["pareto_gap_pair"] < 0.03 < g["pareto_gap_E"]


def test_gaps_are_normalized_and_pair_helps():
    _, _, a_hat, e_hat, a_star, e_star = toy()
    g = F.pareto_gaps(a_hat, e_hat, a_star, e_star)
    for k in ("E", "A", "T", "pair"):
        assert 0 <= g[f"pareto_gap_{k}"] <= 1.5
    best = min(g["pareto_gap_E"], g["pareto_gap_A"], g["pareto_gap_T"])
    assert g["pareto_gap_pair"] <= best + 1e-12
    assert g["pareto_pair_reduction"] == pytest.approx((best - g["pareto_gap_pair"]) / best)


def test_standardization_matters_for_scale_mismatch():
    # an epistemic estimate on a scale 1e4 times larger than the aleatoric one
    _, _, a_hat, e_hat, a_star, e_star = toy(250, 1)
    t_star = a_star + e_star
    scale = np.array([1.0, 1.0 / t_star.mean(), 1.0 / e_star.mean()])
    ref = F.optimal_surface(a_star, e_star) * scale

    def gap(e, standardize):
        return F.igd_plus(ref, F.pair_front(a_hat, e, t_star, e_star, standardize=standardize) * scale)

    # with standardization, the weighted sums do not depend on the scales of the estimates
    assert gap(1e4 * e_hat, True) == pytest.approx(gap(e_hat, True), rel=1e-6)
    # without it, the grid of angles holds almost no mixture of the two and the pair falls behind
    assert gap(1e4 * e_hat, False) > gap(1e4 * e_hat, True)


def test_chunking_does_not_change_the_front():
    _, _, a_hat, e_hat, a_star, e_star = toy(200, 2)
    t_star = a_star + e_star
    f1 = F.pair_front(a_hat, e_hat, t_star, e_star, chunk=91)
    f2 = F.pair_front(a_hat, e_hat, t_star, e_star, chunk=361)
    assert np.array_equal(np.unique(f1, axis=0), np.unique(f2, axis=0))


def test_evaluate_runs():
    p, q, a_hat, e_hat, _, _ = toy()
    v = evaluate(q, a_hat, e_hat, p, "cross_entropy", family=True)
    assert v["naurec_sel_E_star"] == pytest.approx(0.0) and v["naurc_sel_T_star"] == pytest.approx(0.0)
    assert 0 <= v["regret_share"] <= 1 and "pareto_gap_pair" in v


@pytest.mark.skipif(not HAVE_REF, reason="the reference implementation needs numba and paretoset")
def test_equals_paper_implementation():
    from tests.reference import pareto_paper as REF  # noqa: PLC0415

    for seed in range(3):
        _, _, a_hat, e_hat, a_star, e_star = toy(250, seed)
        mine = F.pareto_gaps(a_hat, e_hat, a_star, e_star)
        ref = REF.scaled_gaps(a_hat, e_hat, a_star, e_star)
        for k in ("E", "A", "T"):
            assert mine[f"pareto_gap_{k}"] == pytest.approx(ref[f"nsgap_{k}"], rel=1e-12, abs=1e-15), k
        assert mine["pareto_gap_pair"] == pytest.approx(ref["nsgap_pairaug"], rel=1e-12, abs=1e-15)


@pytest.mark.skipif(not HAVE_REF, reason="the reference implementation needs numba and paretoset")
def test_numpy_fallback_equals_paper_implementation(monkeypatch):
    from tests.reference import pareto_paper as REF  # noqa: PLC0415

    monkeypatch.setattr(F, "_numba", None)
    monkeypatch.setattr(F, "_paretoset", None)
    _, _, a_hat, e_hat, a_star, e_star = toy(200, 7)
    mine = F.pareto_gaps(a_hat, e_hat, a_star, e_star)
    ref = REF.scaled_gaps(a_hat, e_hat, a_star, e_star)
    for k in ("E", "A", "T"):
        assert mine[f"pareto_gap_{k}"] == pytest.approx(ref[f"nsgap_{k}"], rel=1e-12, abs=1e-15), k
    assert mine["pareto_gap_pair"] == pytest.approx(ref["nsgap_pairaug"], rel=1e-12, abs=1e-15)
