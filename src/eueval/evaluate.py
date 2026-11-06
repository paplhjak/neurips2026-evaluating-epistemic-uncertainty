"""Evaluate one trained method on one test set with repeated labels: every per-run quantity of the paper.

Inputs per test input x: the method's predictive distribution q(. | x), its aleatoric and epistemic estimates
A_hat(x) and E_hat(x) (its total estimate T_hat defaults to A_hat + E_hat), and the reference distribution p(. | x),
the normalized annotator votes. Output: a flat dict with the realized components, the selective areas of each score
(E, A, T and the true scores E*, A*, T*), the selective-prediction AUROC, the true-component statistics of Table 2, and
optionally the Pareto gaps of Appendix D.1.

Command line:
    python -m eueval.evaluate --pred run.npz --ref reference.npz --loss log [--family] [--out views.json]
run.npz holds q (N, K) and a_hat, e_hat (N,) [, t_hat (N,)], or samples (N, S, K) from which q, a_hat and e_hat are
formed (components.sample_components); reference.npz holds p (N, K) in the same input order [, support (K,)].
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy.stats import spearmanr

from . import components as C
from . import family as F
from . import selective as S


def _spearman(x, y) -> float:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def evaluate(q, a_hat, e_hat, p, loss: str, t_hat=None, support=None, family: bool = False,
             ties: str = "average") -> dict:
    """Per-run views of one method on one test set.

    Returns keys (the column names of the paper's result files):
        n, mean_risk, mean_regret, mean_astar, regret_share (mean regret / mean risk), accuracy (classification),
        rho_AE, rho_TE (Spearman of A* and E*, of T* and E*, over the inputs), sep_naurec_Tstar (n-AuReC of T*),
        sep_naurc_Estar (n-AuRC of E*), rho_Ahat_Ehat, and for each score X in E, A, T, E_star, A_star, T_star:
        aurec_sel_X, aurc_sel_X, naurec_sel_X, naurc_sel_X (selective areas, normalized), naurec_gen_X, naurc_gen_X
        (generalized areas, normalized), sp_auroc_X (classification); with family=True the Pareto gaps
        pareto_gap_E, pareto_gap_A, pareto_gap_T, pareto_gap_pair and pareto_pair_reduction (family.pareto_gaps).
    """
    loss = C.canonical_loss(loss)
    a_star, e_star = C.true_components(p, q, loss, support)
    t_star = a_star + e_star
    a_hat = np.asarray(a_hat, np.float64).ravel()
    e_hat = np.asarray(e_hat, np.float64).ravel()
    t_hat = a_hat + e_hat if t_hat is None else np.asarray(t_hat, np.float64).ravel()
    if not (len(a_hat) == len(e_hat) == len(t_hat) == len(a_star)):
        raise ValueError("estimates and distributions must cover the same inputs")
    out = {"n": int(len(a_star)), "loss": loss, "mean_risk": float(t_star.mean()), "mean_regret": float(e_star.mean()),
           "mean_astar": float(a_star.mean())}
    out["regret_share"] = out["mean_regret"] / out["mean_risk"] if out["mean_risk"] > 0 else float("nan")
    correct = None
    if loss in C.CLASSIFICATION_LOSSES:
        pp, qq = C.as_distribution(p), C.as_distribution(q)
        correct = qq.argmax(axis=1) == pp.argmax(axis=1)
        out["accuracy"] = float(correct.mean())
    out |= {"rho_AE": _spearman(a_star, e_star), "rho_TE": _spearman(t_star, e_star),
            "sep_naurec_Tstar": S.normalized_area(t_star, e_star, ties),
            "sep_naurc_Estar": S.normalized_area(e_star, t_star, ties),
            "rho_Ahat_Ehat": _spearman(a_hat, e_hat)}
    o_reg, o_risk = S.oracle_area(e_star), S.oracle_area(t_star)
    scores = {"E": e_hat, "A": a_hat, "T": t_hat, "E_star": e_star, "A_star": a_star, "T_star": t_star}
    for name, s in scores.items():
        rec, rc = S.area(s, e_star, ties), S.area(s, t_star, ties)
        out[f"aurec_sel_{name}"], out[f"aurc_sel_{name}"] = rec, rc
        out[f"naurec_sel_{name}"] = S.normalize(rec, o_reg, out["mean_regret"])
        out[f"naurc_sel_{name}"] = S.normalize(rc, o_risk, out["mean_risk"])
        out[f"naurec_gen_{name}"] = S.normalized_generalized_area(s, e_star)
        out[f"naurc_gen_{name}"] = S.normalized_generalized_area(s, t_star)
        if correct is not None:
            out[f"sp_auroc_{name}"] = S.selective_prediction_auroc(s, correct)
    if family:
        out |= F.pareto_gaps(a_hat, e_hat, a_star, e_star, t_hat=t_hat)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="npz with q, a_hat, e_hat [, t_hat] or samples")
    ap.add_argument("--ref", required=True, help="npz with p [, support]")
    ap.add_argument("--loss", required=True)
    ap.add_argument("--family", action="store_true", help="also the Pareto gaps (slow without numba/paretoset)")
    ap.add_argument("--out", help="write the views as JSON here (default: stdout)")
    a = ap.parse_args(argv)
    pred, ref = np.load(a.pred), np.load(a.ref)
    support = ref["support"] if "support" in ref.files else None
    if "samples" in pred.files:
        a_hat, e_hat, q = C.sample_components(pred["samples"], a.loss, support)
        t_hat = None
    else:
        q, a_hat, e_hat = pred["q"], pred["a_hat"], pred["e_hat"]
        t_hat = pred["t_hat"] if "t_hat" in pred.files else None
    views = evaluate(q, a_hat, e_hat, ref["p"], a.loss, t_hat=t_hat, support=support, family=a.family)
    text = json.dumps(views, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
