"""CIFAR-10H SubEnsemble with MLP heads: upstream's retrained checkpoints, evaluated like the rest of the pool.

With a linear head on frozen features every member solves the same convex problem, so the members agree; upstream's
SubEnsemble head mlp_small avoids this. Upstream retrained the CIFAR-10 benchmark SubEnsemble with it (W&B
probly/cifar10-benchmark/subensemble_resnet18_cifar10_{1,2,3}:v2, manifests/artifacts_se_mlp_manifest.json). The
checkpoints are stored in $EUEVAL_WORKDIR/artifacts_se_mlp/ rather than artifacts/, because al_bench.py and other
drivers read the newest SubEnsemble version in artifacts/ as their pool config. They are rebuilt with the fork checkout
($EUEVAL_PROBLY_FORK, which provides mlp_small) and evaluated exactly as the other W&B checkpoints:
  * test predictions as extended_bridge.py (CIFAR-10 test set in native order, logits of the 10 heads, accuracy within
    0.02 of upstream's logged accuracy), run dirs runs_cifar_se_mlp/20261022_wandb_subensemble_cifar10h_seed<s>;
  * OOD AUROC of the epistemic, aleatoric and total scores as ood_notions.py (the benchmark's leakage-free pairs of
    probly_benchmark.data.get_data_ood, identical in the fork and in the benchmark checkout), rows written to
    reports/ood_notions_se_mlp_seed<s>.json in the format of ood_notions_seed<s>.json.
The fork-of-record's decomposition and metrics follow in cifar_se_mlp.sbatch.
Run (GPU): PYTHONPATH=$EUEVAL_PROBLY_FORK/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python bridge/cifar_se_mlp.py --seed S
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import json
import pathlib
import sys
import time

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
FORK = eueval_paths.PROBLY_FORK
for p in (str(REB / "bridge"), str(FORK / "src")):   # the fork first: probly and probly_benchmark load from it
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import torchvision.transforms.v2 as T  # noqa: E402
import yaml  # noqa: E402

import probly  # noqa: E402
import probly_benchmark  # noqa: E402
from probly.evaluation.ood import out_of_distribution_detection_auroc  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly_benchmark import data as _bench_data  # noqa: E402, F401  (bound to the fork before ood_fill runs)
from probly_benchmark import utils as bench_utils  # noqa: E402

import ood_fill as of  # noqa: E402  (inserts $EUEVAL_PROBLY_BENCH/src on sys.path, but probly is already the fork's)
import ood_notions as on  # noqa: E402  (collect_all_notions; NOTIONS)

ARCHIVE = eueval_paths.PROBLY_RECORD
ART = REB / "artifacts_se_mlp"
OUT_RUNS = REB / "runs_cifar_se_mlp"
DATE = "20261022"
DATASET_CFG = yaml.safe_load((ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())
TRANSFORM = T.Compose([T.Resize((32, 32), antialias=True), T.ToImage(), T.ToDtype(torch.float32, scale=True),
                       T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
LOG_EPS = float(np.finfo(np.float32).tiny)


def assert_fork() -> None:
    for mod in (probly, probly_benchmark, bench_utils):
        if "probly_fork_cr" not in str(pathlib.Path(mod.__file__).resolve()):
            raise SystemExit(f"{mod.__name__} imported from {mod.__file__}, not the fork")


def to_nks(out, batch_size: int) -> np.ndarray:
    """extended_bridge.to_nks for a deterministic ensemble: the heads' logits as (B, K, S)."""
    tensor = out.tensor if hasattr(out, "tensor") else out
    arr = tensor.logits if hasattr(tensor, "logits") else tensor
    arr = arr.detach().float()
    sample_dim = getattr(out, "sample_dim", getattr(out, "sample_axis", 2))
    if sample_dim == 1:
        arr = arr.movedim(1, 2)
    if arr.shape[0] != batch_size or arr.shape[1] != 10:
        raise RuntimeError(f"unexpected shape {tuple(arr.shape)} (sample_dim {sample_dim})")
    return arr.cpu().numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--skip-ood", action="store_true")
    a = ap.parse_args()
    assert_fork()
    seed, device = a.seed, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = {m["seed"]: m for m in json.load(open(ART / "manifest.json"))}[seed]
    art = ART / f"subensemble_resnet18_cifar10_{seed}_v2"
    model, cfg = of.build_model_from_artifact(art, device)
    model.eval()
    head = ((cfg.get("method") or {}).get("params") or {}).get("head")
    if head != "mlp_small":
        raise SystemExit(f"checkpoint head {head!r}, expected mlp_small")

    # ---- test predictions (extended_bridge.py)
    run_dir = OUT_RUNS / f"{DATE}_wandb_subensemble_cifar10h_seed{seed}"
    if not (run_dir / "predictions.npz").exists():
        test = torchvision.datasets.CIFAR10(root=str(eueval_paths.DATA), train=False, download=False, transform=TRANSFORM)
        labels = np.asarray(test.targets)
        guard = json.load(open(REB / "reports/verify_checkpoints_report.json"))["sample_guard"]
        assert labels[:100].tolist() == guard["labels_sha_first100"], "CIFAR-10 test order mismatch"
        loader = torch.utils.data.DataLoader(test, batch_size=500, shuffle=False, num_workers=8, pin_memory=True)
        bench_utils.set_seed(seed)
        rep = representer(model)
        with torch.no_grad():
            arr = np.concatenate([to_nks(rep.predict(x.to(device, non_blocking=True)), x.shape[0]) for x, _ in loader])
        probs = np.exp(arr.astype(np.float64) - arr.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        acc = float((probs.mean(axis=2).argmax(1) == labels).mean())
        golden = man["summary"].get("accuracy")
        print(f"subensemble (mlp_small) seed{seed}: acc {acc:.4f}, upstream logged {golden}", flush=True)
        if golden is not None and abs(acc - golden) > 0.02:
            raise SystemExit(f"accuracy parity failed: {acc} vs {golden}")
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / "predictions.npz", logits=arr, indices=np.arange(len(labels), dtype=np.int64))
        method_cfg = {"name": "subensemble", "output_schema": "logits_nks", "n_samples": int(arr.shape[2]),
                      "method_module": "experiments.epistemic_eval.methods.mc_dropout", "wandb_native_extraction": True}
        (run_dir / "config.yaml").write_text(yaml.safe_dump({"dataset": DATASET_CFG, "method": method_cfg, "seed": seed},
                                                            sort_keys=True))
        (run_dir / "meta.json").write_text(json.dumps({
            "built_by": "bridge/cifar_se_mlp.py (upstream's 9 Oct SubEnsemble with MLP heads, rebuilt with our fork)",
            "wandb_artifact": man["artifact"], "wandb_digest": man["digest"], "wandb_run": man["run_id"],
            "head": head, "accuracy_check": acc, "golden_accuracy": golden,
            "probly_src": str(pathlib.Path(probly.__file__).parent)}, indent=1))

    # ---- OOD notions (ood_notions.native_method)
    if not a.skip_ood:
        out_path = REB / "reports" / f"ood_notions_se_mlp_seed{seed}.json"
        results = of.load_results(out_path) if out_path.exists() else {"rows": []}
        mcfg = cfg.get("method", {})
        ns = next((int((mcfg.get(k) or {}).get("num_samples")) for k in ("ood_detection", "selective_prediction",
                   "active_learning") if (mcfg.get(k) or {}).get("num_samples")), None)
        rep_kwargs = {"num_samples": ns} if ns else {}
        for ood_set in of.OOD_SETS:
            if all(any(r["seed"] == seed and r["ood_set"] == ood_set and r["notion"] == n for r in results["rows"])
                   for n in on.NOTIONS):
                continue
            t0 = time.time()
            bench_utils.set_seed(seed)
            rep = representer(model, **rep_kwargs)
            id_loader, ood_loader = of.make_ood_pair(ood_set, seed)
            id_u, used = on.collect_all_notions(rep, id_loader, device, True)
            ood_u, _ = on.collect_all_notions(rep, ood_loader, device, True)
            for n in on.NOTIONS:
                of.append_row(results, out_path, method="subensemble", seed=seed, ood_set=ood_set, notion=n,
                              notion_used=used[n], auroc=float(out_of_distribution_detection_auroc(id_u[n], ood_u[n])),
                              n_id=int(len(id_u[n])), n_ood=int(len(ood_u[n])), rep_kwargs=rep_kwargs,
                              artifact=art.name, head=head)
            print(f"subensemble seed{seed} {ood_set}: " + "  ".join(
                f"{n[:4]} {float(out_of_distribution_detection_auroc(id_u[n], ood_u[n])):.3f}" for n in on.NOTIONS)
                + f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"CIFAR SE MLP seed{seed} COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
