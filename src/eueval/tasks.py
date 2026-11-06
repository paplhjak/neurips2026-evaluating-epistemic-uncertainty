"""The proxy tasks' measures and the agreement between method rankings (Sections 4 and 5 of the paper).

* OOD detection: AUROC of the method's epistemic estimate separating out-of-distribution inputs (positives, higher
  score) from in-distribution test inputs.
* Active learning: the average over the acquisition rounds of a performance measure of the retrained model (test
  accuracy in classification, whose average is the NAUC; the test risk in regression), round 0 excluded.
* Agreement between two tasks: Spearman correlation between the method rankings, each oriented so that larger means
  better; the agreement of two seeds of one task is the mean over the seed pairs.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import spearmanr

from .selective import auroc


def ood_auroc(score_in, score_out) -> float:
    """AUROC of the score separating the OOD inputs (score_out, positives) from the in-distribution ones."""
    return auroc(score_in, score_out)


def round_average(performance, rounds=None, first_round: int = 1) -> float:
    """Mean performance over the acquisition rounds first_round.. (round 0, the initial labeled set, excluded).

    Args:
        performance: per-round values in round order, or a mapping round -> value.
        rounds: the round numbers of a sequence (default 0, 1, ...).
    """
    if isinstance(performance, dict):
        items = sorted(performance.items())
    else:
        vals = list(performance)
        items = list(zip(rounds if rounds is not None else range(len(vals)), vals))
    sel = [float(v) for r, v in items if r >= first_round and np.isfinite(v)]
    if not sel:
        raise ValueError("no rounds at or after first_round")
    return float(np.mean(sel))


def nauc(accuracy_per_round, rounds=None) -> float:
    """Normalized area under the accuracy-budget curve: the mean test accuracy over rounds 1.. (round 0 excluded)."""
    return round_average(accuracy_per_round, rounds)


def rank_agreement(a: dict, b: dict, a_higher_is_better: bool = True, b_higher_is_better: bool = True) -> float:
    """Spearman correlation of two method rankings over the methods both contain.

    Args:
        a, b: mapping method -> value of a task (e.g. a normalized regret area, an AUROC, a NAUC).
        *_higher_is_better: orientation of each task, so that +1 means the same ranking from best to worst.
    """
    ms = sorted(set(a) & set(b))
    if len(ms) < 3:
        return float("nan")
    x = np.array([a[m] for m in ms], np.float64) * (1 if a_higher_is_better else -1)
    y = np.array([b[m] for m in ms], np.float64) * (1 if b_higher_is_better else -1)
    return float(spearmanr(x, y).statistic)


def seed_agreement(per_seed: dict) -> float:
    """Mean over the pairs of seeds of the Spearman correlation of their method rankings.

    Args:
        per_seed: mapping seed -> (mapping method -> value) for one task.
    """
    vals = [rank_agreement(per_seed[s1], per_seed[s2]) for s1, s2 in itertools.combinations(sorted(per_seed), 2)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def spearman_threshold(n_methods: int, alpha: float = 0.05) -> float:
    """|rho| above which a Spearman correlation of n methods differs from 0 at level alpha (two-sided, t approx.)."""
    from scipy.stats import t  # noqa: PLC0415

    tc = t.ppf(1 - alpha / 2, n_methods - 2)
    return float(tc / np.sqrt(n_methods - 2 + tc ** 2))
