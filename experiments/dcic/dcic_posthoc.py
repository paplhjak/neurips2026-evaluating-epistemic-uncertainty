"""Post-hoc last-layer Laplace and DropConnect (p = 0.1) on the archived DCIC base networks; export predictions and views.

For every dataset and seed 1-3, the base network of the epistemic-eval fork (the newest
``*_main_basecls_<ds>_seed<s>/classifier.pth``, trained on the annotator distribution with the DCIC recipe) becomes

  laplace      last-layer Laplace approximation with a Kronecker-factored Hessian, fitted on the seed's non-test folds
               with argmax targets, prior precision by marginal likelihood, 20 GLM predictive samples
  dropconnect  probly dropconnect(p=0.1) applied to the network, 20 stochastic passes

(the constructions of the corresponding active-learning arms of al_dcic.py). Both are evaluated on the seed's test
fold (fork schema logits_nks, log probabilities) and on the seed-matched test fold of every other dataset (far OOD),
with the selective-prediction AUROC. Outputs follow dcic_bench.py: runs_dcic/20260906_bench_<label>_<ds>_seed<s>/
{predictions.npz, config.yaml, meta.json, views.json} under $EUEVAL_WORKDIR; the fork's decomposition and metrics
run in the job's second stage (dcic_posthoc.sbatch).

Runs in a uv venv of the epistemic-eval fork with laplace-torch, from the fork root:
    python bridge/dcic_posthoc.py --dataset pig [--seeds 1 2 3] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import al_dcic  # noqa: E402  (fork imports; DCIC loaders, recipe, injections)
from al_dcic import ARCHIVE, DEVICE, REB, dseed  # noqa: E402

DATASETS = ("benthic", "dcic_synthetic", "mice_bone", "pig", "plankton", "quality_mri",
            "treeversity_1", "treeversity_6", "turkey")
RUNS = ARCHIVE / "experiments/epistemic_eval/runs"
DATE = "20260906"
S = 20
al_dcic.DATASETS = tuple(sorted(set(al_dcic.DATASETS) | set(DATASETS)))  # allow all nine keys


def newest_basecls(key: str, seed: int) -> pathlib.Path:
    cands = [c for c in sorted(RUNS.glob(f"*_main_basecls_{key}_seed{seed}")) if (c / "classifier.pth").exists()]
    if not cands:
        raise FileNotFoundError(f"no basecls run for {key} seed{seed}")
    return cands[-1]


def load_basecls(key: str, path: pathlib.Path):
    """The fork's basecls classifier.pth is a raw state_dict (no {"state_dict": ...} wrapper)."""
    from experiments.epistemic_eval.datasets.dcic import make_resnet18_factory  # noqa: PLC0415
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model = make_resnet18_factory(num_classes=al_dcic.num_classes(key), pretrained=False)()
    model.load_state_dict(sd)
    return model.to(DEVICE).eval()


def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def scores_nks(probs: np.ndarray):
    """(eu, au, tu, mean) from (n, K, S) probability samples."""
    mean = probs.mean(axis=2)
    tu = _entropy(mean)
    au = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1).mean(axis=1)
    return tu - au, au, tu, mean


def auroc(neg, pos):
    from scipy.stats import rankdata  # noqa: PLC0415
    x = np.concatenate([neg, pos]).astype(np.float64)
    r = rankdata(x)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def dropconnect_probs(model, loader, key_model: str, seed: int, tag) -> np.ndarray:
    from probly.method.dropconnect import dropconnect  # noqa: PLC0415
    from experiments.epistemic_eval.datasets.dcic import make_resnet18_factory  # noqa: PLC0415
    k = al_dcic.num_classes(key_model)
    dc = dropconnect(make_resnet18_factory(num_classes=k, pretrained=False)(), p=0.1)
    al_dcic._load_into_transformed(dc, model.state_dict())
    dc.to(DEVICE).eval()
    for mod in dc.modules():
        if type(mod).__name__.lower().startswith("dropconnect"):
            mod.train()
    n = len(loader.dataset)
    out = np.zeros((n, k, S), dtype=np.float32)
    torch.manual_seed(dseed("posthoc-dropconnect", key_model, seed, tag))
    for s in range(S):
        off = 0
        for x, _ in loader:
            pr = F.softmax(dc(x.to(DEVICE, non_blocking=True)), dim=1)
            out[off:off + pr.shape[0], :, s] = pr.cpu().numpy()
            off += pr.shape[0]
    return out


def laplace_fit(model, key: str, train_idx: np.ndarray):
    from laplace import Laplace  # noqa: PLC0415
    lab_loader = al_dcic._subset_loader(key, np.sort(np.asarray(train_idx)), augment=False, shuffle=False,
                                        batch_size=64, hard=True)
    la = Laplace(model, "classification", subset_of_weights="last_layer", hessian_structure="kron")
    la.fit(lab_loader)
    la.optimize_prior_precision(method="marglik")
    return la


@torch.no_grad()
def laplace_probs(la, loader, seed: int, tag) -> np.ndarray:
    torch.manual_seed(dseed("posthoc-laplace", seed, tag))
    chunks = []
    for x, _ in loader:
        s = la.predictive_samples(x.to(DEVICE, non_blocking=True), pred_type="glm", n_samples=S)
        chunks.append(s.permute(1, 2, 0).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def run_cell(label: str, key: str, seed: int, smoke: bool, out_root: pathlib.Path) -> None:
    rd = out_root / f"{DATE}_bench_{label}_{key}_seed{seed}"
    if (rd / "views.json").exists() and not smoke:
        print(f"  exists, skip {rd.name}", flush=True)
        return
    t0 = time.time()
    base = newest_basecls(key, seed)
    model = load_basecls(key, base / "classifier.pth")
    _fold, train_idx, test_idx = al_dcic.splits(key, seed)
    if smoke:
        train_idx = train_idx[:256]
    loaders = {k: al_dcic._subset_loader(k, (al_dcic.splits(k, seed)[2] if k != key else test_idx)[: (64 if smoke else None)],
                                         augment=False, shuffle=False, batch_size=64) for k in DATASETS}
    if label == "laplace":
        la = laplace_fit(model, key, train_idx)
        probs = {k: laplace_probs(la, ld, seed, f"{key}->{k}") for k, ld in loaders.items()}
    else:
        probs = {k: dropconnect_probs(model, ld, key, seed, f"{key}->{k}") for k, ld in loaders.items()}
    eu, au, tu, mean = scores_nks(probs[key])
    idx = test_idx[: len(mean)]
    hard = al_dcic.hard_labels(key, idx)
    correct = mean.argmax(axis=1) == hard
    acc = float(correct.mean())
    rd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rd / "predictions.npz", logits=np.log(np.clip(probs[key], np.finfo(np.float32).tiny, None)).astype(np.float32),
                        indices=np.arange(len(idx), dtype=np.int64))
    (rd / "config.yaml").write_text(yaml.safe_dump({
        "dataset": al_dcic.load_dataset_cfg(key),
        "method": {"name": label, "output_schema": "logits_nks", "n_samples": S,
                   "method_module": "experiments.epistemic_eval.methods.mc_dropout", "posthoc_on_basecls": True},
        "seed": int(seed)}, sort_keys=True))
    views = {"label": label, "dataset": key, "seed": seed, "n_test": int(len(idx)), "accuracy": acc,
             "sp_auroc_eu": auroc(eu[correct], eu[~correct]) if 0 < correct.sum() < len(idx) else None,
             "sp_auroc_tu": auroc(tu[correct], tu[~correct]) if 0 < correct.sum() < len(idx) else None,
             "sp_auroc_au": auroc(au[correct], au[~correct]) if 0 < correct.sum() < len(idx) else None,
             "eu_mean": float(eu.mean()), "tu_mean": float(tu.mean()), "ood": {}}
    for other in DATASETS:
        if other == key:
            continue
        eu_o, au_o, tu_o, _ = scores_nks(probs[other])
        views["ood"][other] = {"n_ood": int(len(eu_o)), "auroc_eu": auroc(eu, eu_o), "auroc_tu": auroc(tu, tu_o),
                               "auroc_au": auroc(au, au_o), "eu_ood_mean": float(eu_o.mean())}
    views["ood_auroc_eu_mean"] = float(np.mean([v["auroc_eu"] for v in views["ood"].values()]))
    views["ood_auroc_tu_mean"] = float(np.mean([v["auroc_tu"] for v in views["ood"].values()]))
    (rd / "views.json").write_text(json.dumps(views, indent=1))
    (rd / "meta.json").write_text(json.dumps({"built_by": "bridge/dcic_posthoc.py", "label": label, "dataset": key,
                                              "seed": seed, "basecls_run": base.name, "smoke": bool(smoke),
                                              "test_accuracy": acc, "samples": S, "wall_s": time.time() - t0}, indent=1))
    print(f"  DONE {rd.name}: acc {acc:.4f} sp_eu {views['sp_auroc_eu']} ood_eu {views['ood_auroc_eu_mean']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--labels", nargs="*", default=["laplace", "dropconnect"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "runs_dcic")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    failures = []
    for label in args.labels:
        for seed in args.seeds:
            try:
                run_cell(label, args.dataset, seed, args.smoke, args.out_root)
            except Exception as exc:  # noqa: BLE001
                import traceback  # noqa: PLC0415
                traceback.print_exc()
                failures.append((label, seed, repr(exc)))
    if failures:
        print("FAILURES:", failures)
    print(f"DCIC POSTHOC {args.dataset} COMPLETE")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
