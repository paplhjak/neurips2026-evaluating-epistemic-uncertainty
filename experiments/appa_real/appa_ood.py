"""OOD detection on APPA-REAL for runs with a saved method handle of the fork-of-record; also the AUROC helper.

For every run dir and every OOD set (feature caches written by appa_ood_prep.py), the fork's own CLI stages score the
OOD features with the run's saved handle: a scratch run dir per (run, set) holds a copy of config.yaml and method.pth;
extract_uncertainties.main(--run scratch --feature-cache-dir <set>) writes predictions.npz and
compute_decomposition.main(--run scratch) the squared and absolute decompositions. The run itself is never written.
Gate: the same procedure on the APPA-REAL test features ("id" set) must reproduce the run's own decomposition (max |diff|
of E_hat and A_hat <= 1e-6 x scale, else the run is reported as failed), so the OOD scores are the estimates the regret
views use. AUROC separates the OOD set (positive) from the APPA-REAL test images (negative) by E_hat, A_hat and
T_hat = A_hat + E_hat, per loss. Writes <out>/<run>.json and <out>/<run>_scores.npz. appa_bench_ood.py, which scores
the paper's runs, imports LOSSES, auroc and this output format.
Run inside the APPA venv, CWD = clone, PYTHONPATH=<clone>/src:<clone>.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import numpy as np
from scipy.stats import rankdata

LOSSES = ("squared", "absolute")


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """AUROC of pos (positive) against neg (negative) from the rank-sum statistic; tied scores get average ranks."""
    x = np.concatenate([neg, pos]).astype(np.float64)
    r = rankdata(x)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score(run: pathlib.Path, feat_dir: pathlib.Path, scratch: pathlib.Path) -> dict:
    from experiments.epistemic_eval.scripts import compute_decomposition as CD  # noqa: PLC0415
    from experiments.epistemic_eval.scripts import extract_uncertainties as EU  # noqa: PLC0415
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for f in ("config.yaml", "method.pth"):
        shutil.copy2(run / f, scratch / f)
    if EU.main(["--run", str(scratch), "--feature-cache-dir", str(feat_dir)]) != 0:
        raise RuntimeError(f"extract_uncertainties failed for {scratch}")
    if CD.main(["--run", str(scratch)]) != 0:
        raise RuntimeError(f"compute_decomposition failed for {scratch}")
    out = {}
    for loss in LOSSES:
        d = np.load(scratch / f"decomposition_{loss}.npz")
        out[loss] = {"E": np.asarray(d["E_hat"], np.float64), "A": np.asarray(d["A_hat"], np.float64)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--id-feat", type=pathlib.Path, required=True, help="APPA-REAL feature cache (test.npz)")
    ap.add_argument("--ood-feat", type=pathlib.Path, nargs="+", required=True, help="<feat_ood>/<set> dirs")
    ap.add_argument("--scratch", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fails = 0
    for run in [r for r in a.runs if "_oracle_" not in r.name]:   # a glob may also match the oracle run
        rec = {"run": run.name, "gate": {}, "ood": {}}
        try:
            idv = score(run, a.id_feat, a.scratch / run.name / "id")
            for loss in LOSSES:
                own = np.load(run / f"decomposition_{loss}.npz")
                for k, key in (("E", "E_hat"), ("A", "A_hat")):
                    ref = np.asarray(own[key], np.float64)
                    diff = float(np.max(np.abs(idv[loss][k] - ref)))
                    tol = 1e-6 * max(1.0, float(np.max(np.abs(ref))))
                    rec["gate"][f"{loss}_{k}_max_abs_diff"] = diff
                    if not diff <= tol:
                        raise RuntimeError(f"{loss} {key}: rescored test differs from the run (max |diff| {diff:.3g})")
            scored = {}
            for fd in a.ood_feat:
                ov = score(run, fd, a.scratch / run.name / fd.name)
                scored[fd] = ov
                rec["ood"][fd.name] = {"n": int(len(ov["squared"]["E"]))}
                for loss in LOSSES:
                    for k in ("E", "A", "T"):
                        neg = idv[loss]["E"] + idv[loss]["A"] if k == "T" else idv[loss][k]
                        pos = ov[loss]["E"] + ov[loss]["A"] if k == "T" else ov[loss][k]
                        rec["ood"][fd.name][f"auroc_{k}_{loss}"] = auroc(neg, pos)
            arrays = {f"id_{k}_{loss}": idv[loss][k] for loss in LOSSES for k in ("E", "A")}
            arrays |= {f"{fd.name}_{k}_{loss}": sc[loss][k] for fd, sc in scored.items() for loss in LOSSES for k in ("E", "A")}
            np.savez_compressed(a.out / f"{run.name}_scores.npz", **arrays)   # per-image scores, any pair of sets
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["ok"], rec["error"] = False, f"{type(e).__name__}: {e}"
            fails += 1
        (a.out / f"{run.name}.json").write_text(json.dumps(rec, indent=1))
        print(f"[ood] {run.name}: " + (json.dumps({s: round(v['auroc_E_squared'], 4) for s, v in rec['ood'].items()})
                                       if rec["ok"] else rec["error"]), flush=True)
        shutil.rmtree(a.scratch / run.name, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
