import numpy as np
import pytest

from eueval import selective as S
from eueval import tasks as T
from tests.reference import selective_areas_paper as REF


def test_oracle_random_and_ties():
    rng = np.random.default_rng(0)
    v = rng.random(1000)
    assert S.area(v, v) == pytest.approx(S.oracle_area(v))
    assert S.normalized_area(v, v) == pytest.approx(0.0)
    assert S.area(np.zeros(1000), v) == pytest.approx(v.mean())          # all tied: the random ordering
    assert S.normalized_area(np.zeros(1000), v) == pytest.approx(1.0)
    s = rng.integers(0, 5, 1000).astype(float)                             # ties averaged = mean over tie orders
    mc = np.mean([S.area(s + 1e-9 * rng.random(1000), v, "stable") for _ in range(2000)])
    assert S.area(s, v) == pytest.approx(mc, abs=2e-3)


def test_equals_paper_implementation():
    rng = np.random.default_rng(1)
    for _ in range(20):
        v = rng.gamma(0.5, size=500)
        s = np.round(rng.random(500) * 50)                                  # with ties
        for ties in ("average", "stable"):
            assert S.area(s, v, ties) == REF.area(s, v, ties)
        assert S.normalized_area(s, v) == REF.normalised_area(s, v)
        assert S.generalized_area(s, v) == REF.generalised_area(s, v)


def test_generalized_normalization():
    rng = np.random.default_rng(2)
    v = rng.random(400)
    assert S.normalized_generalized_area(v, v) == pytest.approx(0.0)
    rnd = np.mean([S.normalized_generalized_area(rng.random(400), v) for _ in range(300)])
    assert rnd == pytest.approx(1.0, abs=0.03)


def test_auroc_and_ood():
    assert S.auroc([0, 1], [2, 3]) == 1.0 and S.auroc([2, 3], [0, 1]) == 0.0 and S.auroc([1], [1]) == 0.5
    assert T.ood_auroc([0.1, 0.2], [0.9, 0.8]) == 1.0
    assert S.selective_prediction_auroc([0.9, 0.1, 0.8], [False, True, False]) == 1.0


def test_round_average_and_agreement():
    assert T.nauc([0.5, 0.6, 0.8]) == pytest.approx(0.7)                  # round 0 excluded
    assert T.nauc({0: 0.1, 1: 0.6, 2: 0.8}) == pytest.approx(0.7)
    a = {"m1": 0.1, "m2": 0.2, "m3": 0.3, "m4": 0.4}
    b = {"m1": 0.9, "m2": 0.8, "m3": 0.7, "m4": 0.6}
    assert T.rank_agreement(a, b) == pytest.approx(-1.0)
    assert T.rank_agreement(a, b, a_higher_is_better=False) == pytest.approx(1.0)
    assert T.seed_agreement({1: a, 2: a, 3: a}) == pytest.approx(1.0)
    assert T.spearman_threshold(15) == pytest.approx(0.51, abs=0.01)
