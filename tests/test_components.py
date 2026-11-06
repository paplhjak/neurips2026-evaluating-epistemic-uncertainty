import numpy as np
import pytest

from eueval import components as C


def test_appendix_a_example():
    # Appendix A: p puts 0.9 on cat, the model predicts cat with 0.55
    p, q = np.array([[0.9, 0.1]]), np.array([[0.55, 0.45]])
    _, e_log = C.true_components(p, q, "log")
    _, e_br = C.true_components(p, q, "brier")
    _, e_01 = C.true_components(p, q, "zero_one")
    assert e_log[0] == pytest.approx(0.2929, abs=1e-4)      # "0.29 nats"
    assert e_br[0] == pytest.approx(0.245, abs=1e-12)
    assert e_01[0] == 0.0


def test_appendix_d_example():
    # Appendix D.2: an image split evenly and predicted evenly; a certain cat predicted with 0.55
    p = np.array([[0.5, 0.5], [1.0, 0.0]])
    q = np.array([[0.5, 0.5], [0.55, 0.45]])
    a, e = C.true_components(p, q, "log")
    assert (a + e) == pytest.approx([np.log(2), -np.log(0.55)])   # risks 0.69 and 0.60 nats
    assert e == pytest.approx([0.0, -np.log(0.55)])
    a, e = C.true_components(p, q, "zero_one")
    assert (a + e) == pytest.approx([0.5, 0.0]) and e == pytest.approx([0.0, 0.0])


def test_risk_is_expected_loss():
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(5), 200), rng.dirichlet(np.ones(5), 200)
    a, e = C.true_components(p, q, "log")
    assert a + e == pytest.approx(-(p * np.log(q)).sum(1))
    a, e = C.true_components(p, q, "brier")
    onehot = np.eye(5)
    exp_loss = np.array([sum(p[i, y] * ((q[i] - onehot[y]) ** 2).sum() for y in range(5)) for i in range(200)])
    assert a + e == pytest.approx(exp_loss)
    a, e = C.true_components(p, q, "zero_one")
    assert a + e == pytest.approx(1 - p[np.arange(200), q.argmax(1)])
    assert np.all(e >= 0)


def test_regression_components():
    rng = np.random.default_rng(1)
    support = np.arange(101.0)
    p, q = rng.dirichlet(np.ones(101) * 0.3, 50), rng.dirichlet(np.ones(101) * 0.3, 50)
    a, e = C.true_components(p, q, "squared", support)
    mu_p, mu_q = p @ support, q @ support
    assert a + e == pytest.approx((p * (mu_q[:, None] - support) ** 2).sum(1))
    a, e = C.true_components(p, q, "absolute", support)
    m_q = support[C.lower_median_index(q)]
    assert a + e == pytest.approx((p * np.abs(m_q[:, None] - support)).sum(1))
    # E* equals the integral of 2 F_p - 1 between the medians (Appendix C)
    F = np.cumsum(p, axis=1)
    m_p = C.lower_median_index(p)
    mq = C.lower_median_index(q)
    integral = np.array([np.sum(2 * F[i, min(m_p[i], mq[i]):max(m_p[i], mq[i])] - 1) * np.sign(mq[i] - m_p[i])
                         for i in range(50)])
    assert e == pytest.approx(integral, abs=1e-9)
    assert np.all(e >= 0)


def test_sample_components_log_is_mutual_information():
    rng = np.random.default_rng(2)
    samples = rng.dirichlet(np.ones(4), (100, 8))
    a, e, q = C.sample_components(samples, "log")
    h = lambda x: -(x * np.log(x)).sum(-1)  # noqa: E731
    assert a == pytest.approx(h(samples).mean(1))
    assert e == pytest.approx(h(q) - h(samples).mean(1))            # mutual information
    a, e, q = C.sample_components(samples, "brier")
    assert e == pytest.approx(((samples - q[:, None]) ** 2).sum(-1).mean(1))   # total variance


def test_aliases_and_validation():
    assert C.canonical_loss("cross_entropy") == "log" and C.canonical_loss("0/1") == "zero_one"
    with pytest.raises(ValueError):
        C.canonical_loss("hinge")
    with pytest.raises(ValueError):
        C.true_components(np.ones((2, 3)), np.ones((2, 4)), "log")
