"""Per-run views of the APPA-REAL runs under the squared and absolute losses (notion_views_v2.py for ages).

Per run directory (<date>_<tag>_<method>_appa_real_seed<s>: predictions.npz, decomposition_<loss>.npz) and loss in
{squared, absolute}:
  estimates  A_hat, E_hat from the run's decomposition_<loss>.npz (the decomposition of the fork of record)
  truth      p*: the rows of the oracle run's p_star.npz, annotator distributions over the integer ages 0..100
             A*  squared: Var_{p*}[y];  absolute: E_{p*}|y - lower median of p*|   (as the fork's oracle.py)
             E*  regret of the Bayes act of the predictive mean q (BMA), as the fork's realized_regret.py:
                 squared (mean_q - mean_p*)^2;  absolute E_{p*}|y - lmed(q)| - E_{p*}|y - lmed(p*)|, clipped at 0
             T* = A* + E*
  views      notion_views_v2.views_from: selective (ties averaged) and generalized areas and their normalized forms
             for the selectors E, A, T (estimates) and E*, A*, T* (oracles). The classification columns (accuracy,
             sp_auroc_*) do not apply to ages and are dropped.
A* and E* are computed here in float64. A* must match the oracle run's A_star; --check also compares E* with the
fork's float32 realized_regret (needs probly on the path). Output: one CSV row per (run, loss); --out must be absolute.
The functions bma and truth are also used by true_components_pareto.py and the APPA-REAL active-learning scripts.
Run (CPU, fork-of-record environment):
  python appa_views.py --runs <run dirs> --oracle-run <oracle run dir> --out /abs/views.csv [--check]
"""
from __future__ import annotations
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import argparse
import csv
import pathlib
import re
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
for p in (str(_HERE), str(eueval_paths.WORKDIR / "bridge")):  # this directory and the installed scripts
    if pathlib.Path(p).exists() and p not in sys.path:
        sys.path.append(p)

import notion_views_v2 as NV  # noqa: E402

LOSSES = ("squared", "absolute")
SUPPORT = np.arange(101, dtype=np.float64)
# run names: date (optionally followed by one or two letters), tag, method (with the Evidential loss variants), seed
RUN_RE = re.compile(r"^(\d{8}[a-z]{0,2})_([a-z0-9]+)_(mc_dropout|ensemble|evidential|ddu|laplace|mc_dropout_p05|dropconnect_p05|bayesian|batchensemble|subensemble|sngp|het_net|postnet|natpn|swag|evidential_ce|evidential_kl0|evidential_ce_kl0|evidential_kl10k|evidential_kl001)_appa_real_seed(\d+)$")
DROP = ("accuracy",) + tuple(f"sp_auroc_{s}" for s in NV.SELECTORS)  # columns that do not apply to ages


def lower_median_index(p: np.ndarray) -> np.ndarray:
    """Index of the lower median of each row of p: the first support point with cumulative mass >= 1/2."""
    return (np.cumsum(p, axis=1) >= 0.5).argmax(axis=1)


def bma(blob, schema: str) -> np.ndarray:
    """Predictive mean over the 101 ages from predictions.npz: the mean softmax of the samples, the Dirichlet mean, or
    the normalized DDU probabilities."""
    if schema == "logits_nks":
        lg = np.asarray(blob["logits"], np.float64)
        ex = np.exp(lg - lg.max(axis=1, keepdims=True))
        return (ex / ex.sum(axis=1, keepdims=True)).mean(axis=2)
    if schema == "evidential_alpha":
        a = np.asarray(blob["alpha"], np.float64)
        return a / a.sum(axis=1, keepdims=True)
    if schema == "ddu_probs_density":
        p = np.asarray(blob["probs"], np.float64)
        return p / p.sum(axis=1, keepdims=True)
    raise ValueError(schema)


def truth(loss: str, p_star: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A*, E*) per image for the predictive mean q."""
    s = SUPPORT[None, :]
    if loss == "squared":
        mu = (p_star * s).sum(1)
        a_star = (p_star * (s - mu[:, None]) ** 2).sum(1)
        regret = ((q * s).sum(1) - mu) ** 2
        return a_star, regret
    med_star = SUPPORT[lower_median_index(p_star)]
    med_q = SUPPORT[lower_median_index(q)]
    a_star = (p_star * np.abs(s - med_star[:, None])).sum(1)
    regret = (p_star * (np.abs(s - med_q[:, None]) - np.abs(s - med_star[:, None]))).sum(1)
    return a_star, np.maximum(regret, 0.0)


def run_rows(run: pathlib.Path, oracle: pathlib.Path, check: bool) -> list[dict]:
    """One row per loss of a run, with the run's tag, method, seed, prediction schema and index alignment."""
    m = RUN_RE.match(run.name)
    if not m:
        raise SystemExit(f"unexpected run name {run.name}")
    pz = np.load(oracle / "p_star.npz")
    p_star = np.asarray(pz["p_star"], np.float64)
    p_star = p_star / p_star.sum(1, keepdims=True)
    if not np.array_equal(np.asarray(pz["support"]), np.arange(101)):
        raise SystemExit(f"{oracle}: support is not 0..100")
    blob = np.load(run / "predictions.npz", allow_pickle=False)
    schema = NV.schema_of(blob.files)
    q = bma(blob, schema)
    if q.shape != p_star.shape:
        raise SystemExit(f"{run.name}: predictions {q.shape} vs p_star {p_star.shape}")
    rows = []
    for loss in LOSSES:
        dec = np.load(run / f"decomposition_{loss}.npz")
        orc = np.load(oracle / f"oracle_{loss}.npz")
        align = NV.alignment(dec["indices"], orc["indices"], pz["indices"])
        if not np.array_equal(np.asarray(blob["indices"]), np.asarray(dec["indices"])):
            raise SystemExit(f"{run.name}/{loss}: predictions and decomposition indices differ")
        a_star, regret = truth(loss, p_star, q)
        if not np.allclose(a_star, np.asarray(orc["A_star"], np.float64), rtol=1e-4, atol=1e-4):
            raise SystemExit(f"{run.name}/{loss}: A* differs from the oracle run's A_star")
        if check:
            from probly.quantification import realized_regret as RR  # noqa: PLC0415
            fork = (RR._squared_regret if loss == "squared" else RR._absolute_regret)(
                np.asarray(pz["p_star"], np.float64) / np.asarray(pz["p_star"], np.float64).sum(1, keepdims=True),
                q, np.arange(101))
            if not np.allclose(regret, fork, rtol=1e-4, atol=1e-3):
                raise SystemExit(f"{run.name}/{loss}: regret differs from the fork's realized_regret")
        v = NV.views_from(dec["A_hat"], dec["E_hat"], q, a_star, regret, p_star)
        for k in DROP:
            v.pop(k, None)
        rows.append({"family": "appa", "run": run.name, "tag": m.group(2), "method": m.group(3),
                     "dataset": "appa_real", "seed": int(m.group(4)), "loss": loss, "schema": schema,
                     "align": align, **v})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True, help="run dirs")
    ap.add_argument("--oracle-run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--check", action="store_true", help="compare E* with the fork's realized_regret")
    a = ap.parse_args()
    if not a.out.is_absolute():
        raise SystemExit("--out must be absolute")
    rows = []
    for run in sorted(r for r in a.runs if "_oracle_" not in r.name):   # a glob may also match the oracle run
        rows += run_rows(run, a.oracle_run, a.check)
        print(f"  {run.name}: {rows[-1]['schema']}", flush=True)
    keys = list(rows[0])
    for r in rows:
        keys += [k for k in r if k not in keys]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} rows from {len(rows) // len(LOSSES)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
