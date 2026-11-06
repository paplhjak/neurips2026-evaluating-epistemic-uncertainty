"""Decompositions and OOD AUROCs of the runs of appa_bench2.py (and appa_bench.py), in the fork-of-record env.

The counterpart of appa_ood.py for runs whose predictions were written by the upstream-probly process, which cannot be
re-extracted through a method module of the fork. For every run dir:
  1. the fork's compute_decomposition (3abe49c4, unchanged) on the run itself -> decomposition_{squared,absolute}.npz;
  2. the same on each OOD prediction dir appa/ood_pred_<tag>/<run>/<set> (written by the training script with the same
     model and seeding scheme);
  3. AUROC of the OOD set (positive) against the APPA-REAL test images (negative) by E_hat, A_hat and T_hat, per loss,
     with appa_ood.auroc; <out>/<run>.json and <run>_scores.npz (per-image scores) in appa_ood.py's format. The gate
     recorded is the repeat-prediction gate of the training script, copied from the run's meta.json.
Run inside the APPA venv, CWD = clone, PYTHONPATH=<clone>/src:<clone>.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from appa_ood import LOSSES, auroc  # noqa: E402


def decompose(d: pathlib.Path) -> dict:
    from experiments.epistemic_eval.scripts import compute_decomposition as CD  # noqa: PLC0415
    if CD.main(["--run", str(d)]) != 0:
        raise RuntimeError(f"compute_decomposition failed for {d}")
    out = {}
    for loss in LOSSES:
        z = np.load(d / f"decomposition_{loss}.npz")
        out[loss] = {"E": np.asarray(z["E_hat"], np.float64), "A": np.asarray(z["A_hat"], np.float64)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--ood-pred", type=pathlib.Path, required=True, help="appa/ood_pred_<tag>")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fails = 0
    for run in a.runs:
        rec = {"run": run.name, "gate": {}, "ood": {}}
        try:
            meta = json.loads((run / "meta.json").read_text())
            rec["gate"]["repeat_predict_max_abs_diff"] = meta["gate_repeat_predict_max_abs_diff"]
            idv = decompose(run)
            scored = {}
            for sd in sorted((a.ood_pred / run.name).iterdir()):
                ov = decompose(sd)
                scored[sd.name] = ov
                rec["ood"][sd.name] = {"n": int(len(ov["squared"]["E"]))}
                for loss in LOSSES:
                    for k in ("E", "A", "T"):
                        neg = idv[loss]["E"] + idv[loss]["A"] if k == "T" else idv[loss][k]
                        pos = ov[loss]["E"] + ov[loss]["A"] if k == "T" else ov[loss][k]
                        rec["ood"][sd.name][f"auroc_{k}_{loss}"] = auroc(neg, pos)
            arrays = {f"id_{k}_{loss}": idv[loss][k] for loss in LOSSES for k in ("E", "A")}
            arrays |= {f"{s}_{k}_{loss}": sc[loss][k] for s, sc in scored.items() for loss in LOSSES for k in ("E", "A")}
            np.savez_compressed(a.out / f"{run.name}_scores.npz", **arrays)
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["ok"], rec["error"] = False, f"{type(e).__name__}: {e}"
            fails += 1
        (a.out / f"{run.name}.json").write_text(json.dumps(rec, indent=1))
        print(f"[ood] {run.name}: " + (json.dumps({s: round(v['auroc_E_squared'], 4) for s, v in rec['ood'].items()})
                                       if rec["ok"] else rec["error"]), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
