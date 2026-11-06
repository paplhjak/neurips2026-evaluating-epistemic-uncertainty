"""Far-OOD detection on the DCIC datasets for the archived runs of the epistemic-eval fork.

Every DCIC dataset is a different domain (pig, mouse bone, plankton, benthic, turkey, tree species, MRI quality,
synthetic), so for a model trained on dataset D the test images of every other DCIC dataset are far OOD. For each
archived run (method x dataset x seed: MC-Dropout, Deep Ensemble, DDU, Evidential) the script scores the run's own
test fold (in distribution) and the seed-matched test fold of every other dataset (OOD) with the method's epistemic
estimate and reports the AUROC (OOD = positive). The OOD view thus uses the same checkpoints as the regret view.

Scoring goes through the fork's own ``method_module.extract`` on a DataLoader-backed provider, the code path that
produced the archived predictions.npz and decomposition files. Per run, the in-distribution epistemic score is
compared with E_hat of the archived cross-entropy decomposition (Spearman correlation, expected near 1, stored as
id_gate_spearman_vs_archived_e_hat), which checks that the OOD scores use the same estimate as the regret view.

Epistemic score by schema (paper conventions, decomposition/*.py):
  logits_nks       (mc_dropout, ensemble): mutual information of the sample probs
  evidential_alpha (evidential):           K / alpha_0
  ddu_probs_density (ddu):                 -log q(z)
Total uncertainty is scored too (entropy of the mean; for DDU H(probs) + EU).

Runs in a uv venv of the epistemic-eval fork ($EUEVAL_PROBLY_RECORD), from any directory:
    python dcic_ood.py --dataset pig [--smoke]
Writes $EUEVAL_WORKDIR/ood_dcic/<run_id>.json per run, and ood_dcic/summary.{json,md} with --aggregate (per dataset
and method: the mean OOD AUROC over seeds next to the archived regret AuReC under the log loss).
"""

from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import argparse
import importlib
import json
import pathlib
import sys
import time
import traceback

import numpy as np
import torch
import yaml

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
RUNS = ARCHIVE / "experiments/epistemic_eval/runs"
DATA_ROOT = ARCHIVE / "data"
OUT_ROOT = REB / "ood_dcic"
for _p in (str(ARCHIVE), str(ARCHIVE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.epistemic_eval.datasets.dcic import (  # noqa: E402
    _build_loader,
    _DataLoaderProvider,
    build_transform,
    make_resnet18_factory,
    split_test_train_indices,
)

DATASETS = ("benthic", "dcic_synthetic", "mice_bone", "pig", "plankton", "quality_mri",
            "treeversity_1", "treeversity_6", "turkey")
METHODS = ("mc_dropout", "ensemble", "ddu", "evidential")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_cfg_cache: dict[str, dict] = {}
_loader_cache: dict[str, object] = {}


def dataset_cfg(key: str) -> dict:
    if key not in _cfg_cache:
        _cfg_cache[key] = yaml.safe_load(
            (ARCHIVE / f"experiments/epistemic_eval/configs/datasets/{key}.yaml").read_text())
    return json.loads(json.dumps(_cfg_cache[key]))


def dcic_name(key: str) -> str:
    return str(dataset_cfg(key)["loader"]["dcic_name"])


def base_loader(key: str):
    if key not in _loader_cache:
        _loader_cache[key] = _build_loader(dcic_name(key), DATA_ROOT, transform=None)
    return _loader_cache[key]


def test_fold(key: str, seed: int) -> np.ndarray:
    _fold, _train, test_idx = split_test_train_indices(base_loader(key), seed)
    return np.asarray(test_idx, dtype=np.int64)


def provider_over(key: str, idx: np.ndarray, n_classes_model: int, batch_size: int = 32):
    """Test-style provider over rows ``idx`` of dataset ``key``.

    Built like dcic._make_provider (eval transform, no shuffle) but with
    ``n_classes`` set to the model's K, since extract() shapes its output by
    the provider's n_classes and the OOD images come from a dataset with a
    different label space.
    """
    loader = _build_loader(dcic_name(key), DATA_ROOT, transform=build_transform(train=False))
    subset = torch.utils.data.Subset(loader, [int(i) for i in idx])
    dl = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False,
                                     num_workers=0, pin_memory=bool(torch.cuda.is_available()))
    return _DataLoaderProvider(dataloader=dl, n_classes=int(n_classes_model),
                               indices=np.asarray(idx, dtype=np.int64), mode="full_network",
                               feature_dim=None)


def newest_run(method: str, key: str, seed: int) -> pathlib.Path | None:
    cands = sorted(RUNS.glob(f"*_main_{method}_{key}_seed{seed}"))
    cands = [c for c in cands if (c / "method.pth").exists()]
    return cands[-1] if cands else None


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def scores(out: dict, schema: str) -> tuple[np.ndarray, np.ndarray]:
    """(eu, tu) from an extract() payload."""
    if schema == "logits_nks":
        logp = out["logits"].astype(np.float64)
        logp = logp - logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)
        mean = p.mean(axis=2)
        h_each = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean(axis=1)
        tu = _entropy(mean)
        return tu - h_each, tu
    if schema == "evidential_alpha":
        alpha = out["alpha"].astype(np.float64)
        alpha0 = alpha.sum(axis=1)
        return alpha.shape[1] / alpha0, _entropy(alpha / alpha0[:, None])
    if schema == "ddu_probs_density":
        eu = -out["density"].astype(np.float64)
        return eu, _entropy(out["probs"].astype(np.float64)) + eu
    raise ValueError(schema)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """AUROC with ``pos`` (OOD) scored higher = better; rank-based, ties averaged."""
    from scipy.stats import rankdata  # noqa: PLC0415
    x = np.concatenate([neg, pos])
    r = rankdata(x)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def archived_e_hat(run_dir: pathlib.Path) -> np.ndarray | None:
    f = run_dir / "decomposition_cross_entropy.npz"
    if not f.exists():
        return None
    blob = np.load(f)
    for k in blob.files:
        if k.lower() in ("e_hat", "epistemic", "e") or "epist" in k.lower():
            return np.asarray(blob[k], dtype=np.float64)
    return None


def run_one(method: str, key: str, seed: int, out_dir: pathlib.Path, smoke: bool) -> dict | None:
    run_dir = newest_run(method, key, seed)
    if run_dir is None:
        print(f"  {method:11s} {key:14s} seed{seed}: no archived run", flush=True)
        return None
    out_json = out_dir / f"{run_dir.name}.json"
    if out_json.exists() and not smoke:
        print(f"  {method:11s} {key:14s} seed{seed}: exists, skip", flush=True)
        return json.loads(out_json.read_text())
    t0 = time.time()
    merged = yaml.safe_load((run_dir / "config.yaml").read_text())
    mcfg = merged["method"]
    schema = mcfg.get("output_schema", "logits_nks")
    module = importlib.import_module(mcfg["method_module"])
    handle = module.load(run_dir / "method.pth")
    k_model = int(merged["dataset"]["classifier"]["num_classes"])
    factory = make_resnet18_factory(num_classes=k_model, pretrained=False)
    n_samples = int(mcfg.get("n_samples", mcfg.get("n_members", 1)))
    cap = 48 if smoke else None

    def score_fold(ds_key: str) -> tuple[np.ndarray, np.ndarray, int]:
        idx = test_fold(ds_key, seed)
        if cap:
            idx = idx[:cap]
        torch.manual_seed(1000 * seed + 17)
        out = module.extract(handle, provider_over(ds_key, idx, k_model), n_samples=n_samples,
                             model_factory=factory)
        if not np.array_equal(out["indices"], idx):
            raise RuntimeError("extract() row order mismatch")
        eu, tu = scores(out, schema)
        return eu, tu, len(idx)

    eu_id, tu_id, n_id = score_fold(key)
    gate = None
    ref = archived_e_hat(run_dir)
    if ref is not None and not smoke and len(ref) == len(eu_id):
        from scipy.stats import spearmanr  # noqa: PLC0415
        gate = float(spearmanr(ref, eu_id).correlation)
    rec = {"run": run_dir.name, "method": method, "dataset": key, "seed": seed, "schema": schema,
           "n_samples": n_samples, "n_id": int(n_id), "id_gate_spearman_vs_archived_e_hat": gate,
           "eu_id_mean": float(np.mean(eu_id)), "ood": {}}
    for other in DATASETS:
        if other == key:
            continue
        eu_o, tu_o, n_o = score_fold(other)
        rec["ood"][other] = {"n_ood": int(n_o), "auroc_eu": auroc(eu_id, eu_o),
                             "auroc_tu": auroc(tu_id, tu_o), "eu_ood_mean": float(np.mean(eu_o))}
    rec["auroc_eu_mean"] = float(np.mean([v["auroc_eu"] for v in rec["ood"].values()]))
    rec["auroc_tu_mean"] = float(np.mean([v["auroc_tu"] for v in rec["ood"].values()]))
    rec["wall_s"] = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rec, indent=1))
    print(f"  {method:11s} {key:14s} seed{seed}: AUROC eu {rec['auroc_eu_mean']:.3f} "
          f"tu {rec['auroc_tu_mean']:.3f}  gate {gate}  ({time.time() - t0:.0f}s)", flush=True)
    return rec


def aggregate(out_dir: pathlib.Path) -> None:
    recs = [json.loads(f.read_text()) for f in sorted(out_dir.glob("*_main_*.json"))]
    by = {}
    for r in recs:
        by.setdefault((r["dataset"], r["method"]), []).append(r)
    summary = {"per_dataset": {}, "n_runs": len(recs)}
    lines = ["# DCIC as far-OOD benchmark: AUROC of the epistemic score, in-distribution test fold vs",
             "# every other DCIC dataset's test fold (mean over the 8 OOD sets, then over seeds)", ""]
    for key in DATASETS:
        row = {}
        for m in METHODS:
            rs = by.get((key, m), [])
            if not rs:
                continue
            row[m] = {"auroc_eu": float(np.mean([r["auroc_eu_mean"] for r in rs])),
                      "auroc_eu_sd": float(np.std([r["auroc_eu_mean"] for r in rs], ddof=1)) if len(rs) > 1 else None,
                      "auroc_tu": float(np.mean([r["auroc_tu_mean"] for r in rs])),
                      "n_seeds": len(rs),
                      "gate_min": min((r["id_gate_spearman_vs_archived_e_hat"] or 1.0) for r in rs)}
        # regret view on the same runs (archived cross-entropy AuReC), for the rank comparison
        for m in row:
            aurecs = []
            for r in by[(key, m)]:
                f = RUNS / r["run"] / "metrics_cross_entropy.json"
                if f.exists():
                    aurecs.append(json.load(open(f))["aurec"])
            row[m]["aurec_ce"] = float(np.mean(aurecs)) if aurecs else None
        summary["per_dataset"][key] = row
        if row:
            lines.append(f"## {key}")
            lines.append("| method | OOD AUROC (EU) | sd | OOD AUROC (TU) | regret AuReC (CE) | seeds | ID gate min rho |")
            lines.append("|---|---|---|---|---|---|---|")
            for m in sorted(row, key=lambda m: -row[m]["auroc_eu"]):
                v = row[m]
                sd = f"{v['auroc_eu_sd']:.3f}" if v["auroc_eu_sd"] is not None else "-"
                au = f"{v['aurec_ce']:.4f}" if v["aurec_ce"] is not None else "-"
                lines.append(f"| {m} | {v['auroc_eu']:.3f} | {sd} | {v['auroc_tu']:.3f} | {au} | {v['n_seeds']} | {v['gate_min']:.3f} |")
            lines.append("")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=DATASETS + ("all",), default="all")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_ROOT)
    ap.add_argument("--smoke", action="store_true", help="48 images per fold, no gate, no cache")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args.out_dir)
        return 0
    keys = DATASETS if args.dataset == "all" else (args.dataset,)
    failures = []
    for key in keys:
        print(f"=== trained on {key} ===", flush=True)
        for m in args.methods:
            for s in args.seeds:
                try:
                    run_one(m, key, s, args.out_dir, args.smoke)
                except Exception as exc:  # noqa: BLE001
                    failures.append((m, key, s, repr(exc)))
                    print(f"  FAILED {m} {key} seed{s}: {exc!r}", flush=True)
                    traceback.print_exc()
                if args.smoke:
                    break
            if args.smoke and m == args.methods[-1]:
                break
    if failures:
        print("FAILURES:", json.dumps(failures, indent=1))
    print("DCIC OOD COMPLETE", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
