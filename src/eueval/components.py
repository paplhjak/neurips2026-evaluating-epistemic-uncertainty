"""Realized components of a predictor against a reference distribution, and expected components of sampled predictions.

Paper: Section 3 and Appendix A (the realized components and their closed forms). At an input x, with the reference
distribution p (the empirical annotator distribution) and the model's predictive distribution q, the model predicts
the action that is optimal under q and the Bayes-optimal predictor the action that is optimal under p:

    T*(x) = E_{y ~ p}[loss(action of q, y)]      risk of the model
    A*(x) = E_{y ~ p}[loss(action of p, y)]      Bayes risk
    E*(x) = T*(x) - A*(x)                         regret

Closed forms (Section 3 and Appendix A):

    log        A* = H(p)                E* = KL(p || q)
    brier      A* = 1 - ||p||^2         E* = ||q - p||^2
    zero_one   A* = 1 - max_y p(y)      E* = p(y*) - p(argmax q)
    squared    A* = Var_p(y)            E* = (mu_q - mu_p)^2
    absolute   A* = E_p|y - m_p|        E* = E_p[|y - m_q| - |y - m_p|]      (m: lower median)

The regression losses take p and q as distributions over a finite ordered support (APPA-REAL: the integer ages
0..100). Numerical conventions follow the code that produced the paper's numbers: q is clipped at 1e-12 and
renormalized under the log loss, 0 log 0 = 0, ties of argmax q go to the lowest class, the lower median is the first
support point at which the cumulative distribution reaches 1/2, and regrets are clipped at 0 against rounding.
"""
from __future__ import annotations

import numpy as np

CLASSIFICATION_LOSSES = ("log", "brier", "zero_one")
REGRESSION_LOSSES = ("squared", "absolute")
LOSSES = CLASSIFICATION_LOSSES + REGRESSION_LOSSES
_ALIASES = {"cross_entropy": "log", "ce": "log", "nll": "log", "0/1": "zero_one", "01": "zero_one",
            "mse": "squared", "mae": "absolute"}


def canonical_loss(loss: str) -> str:
    """Canonical loss name ('cross_entropy' -> 'log', '0/1' -> 'zero_one', ...)."""
    name = _ALIASES.get(loss.lower(), loss.lower())
    if name not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES} or an alias {sorted(_ALIASES)}")
    return name


def as_distribution(x, name: str = "distribution") -> np.ndarray:
    """(N, K) float64 array of non-negative rows with positive mass, normalized to sum to one."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D (N, K); got shape {a.shape}")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    mass = a.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError(f"{name} has a row without mass")
    return a / mass


def lower_median_index(p: np.ndarray) -> np.ndarray:
    """Index of the lower median of each row: the first support point with cumulative probability >= 1/2."""
    return (np.cumsum(p, axis=1) >= 0.5).argmax(axis=1)


def _support(support, k: int) -> np.ndarray:
    s = np.arange(k, dtype=np.float64) if support is None else np.asarray(support, dtype=np.float64).ravel()
    if s.shape != (k,):
        raise ValueError(f"support must have length {k}; got {s.shape}")
    if np.any(np.diff(s) <= 0):
        raise ValueError("support must be strictly increasing")
    return s


def true_components(p, q, loss: str, support=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-input Bayes risk A* and regret E* of the predictive distributions q against the reference p.

    Args:
        p: (N, K) reference distributions (annotator vote histograms are normalized).
        q: (N, K) predictive distributions of the model (the mean over samples for an ensemble or MC method).
        loss: 'log', 'brier', 'zero_one', 'squared' or 'absolute' (aliases: 'cross_entropy', '0/1', ...).
        support: the K ordered target values of a regression loss; default 0..K-1.

    Returns:
        (A*, E*) as (N,) float64 arrays; the risk is T* = A* + E*.
    """
    loss = canonical_loss(loss)
    p = as_distribution(p, "p")
    q = as_distribution(q, "q")
    if p.shape != q.shape:
        raise ValueError(f"p and q must have the same shape; got {p.shape} and {q.shape}")
    if loss == "log":
        qc = np.clip(q, 1e-12, None)
        qc = qc / qc.sum(axis=1, keepdims=True)
        a_star = -np.where(p > 0, p * np.log(np.clip(p, 1e-300, None)), 0.0).sum(axis=1)
        risk = -(p * np.log(qc)).sum(axis=1)
        return a_star, np.maximum(risk - a_star, 0.0)
    if loss == "brier":
        a_star = np.maximum(1.0 - (p * p).sum(axis=1), 0.0)
        return a_star, ((q - p) ** 2).sum(axis=1)
    if loss == "zero_one":
        pred = q.argmax(axis=1)
        p_max = p.max(axis=1)
        return 1.0 - p_max, p_max - p[np.arange(len(p)), pred]
    s = _support(support, p.shape[1])[None, :]
    if loss == "squared":
        mu_p = (p * s).sum(axis=1)
        mu_q = (q * s).sum(axis=1)
        return (p * (s - mu_p[:, None]) ** 2).sum(axis=1), (mu_q - mu_p) ** 2
    med_p = s[0, lower_median_index(p)]
    med_q = s[0, lower_median_index(q)]
    a_star = (p * np.abs(s - med_p[:, None])).sum(axis=1)
    regret = (p * (np.abs(s - med_q[:, None]) - np.abs(s - med_p[:, None]))).sum(axis=1)
    return a_star, np.maximum(regret, 0.0)


def sample_components(samples, loss: str, support=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expected components (Definition 1) of a predictive distribution represented by samples.

    For an ensemble, MC-Dropout or any method that provides S distributions p_s(. | x) (posterior samples), the
    predictive distribution is their mean q, and the expected components average the components of each sample:
    A_hat = mean_s A(p_s), E_hat = mean_s E(p_s; q), where E(p_s; q) is the regret of the action of q when p_s is the
    true conditional. Under the log loss E_hat is the mutual information of label and parameters; under the Brier
    loss the total variance of the samples.

    Methods with other representations (Dirichlet outputs, density-based scores) use their own decompositions; the
    evaluation functions of this package take the estimates A_hat and E_hat as inputs either way.

    Args:
        samples: (N, S, K) distributions over the K classes or support points.
        loss, support: as in true_components.

    Returns:
        (A_hat, E_hat, q) with q the (N, K) predictive mean.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"samples must be 3-D (N, S, K); got shape {x.shape}")
    n, s, k = x.shape
    flat = as_distribution(x.reshape(n * s, k), "samples").reshape(n, s, k)
    q = flat.mean(axis=1)
    a_hat = np.zeros(n)
    e_hat = np.zeros(n)
    for j in range(s):
        a_j, e_j = true_components(flat[:, j, :], q, loss, support)
        a_hat += a_j
        e_hat += e_j
    return a_hat / s, e_hat / s, q
