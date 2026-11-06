"""Benchmark-native Laplace bridge: the KRON last-layer Laplace of the W&B pool -> predictions.npz in the fork's schema.

The fork's laplace wrapper supports only the linear-probe setting (APPA-REAL), so the predictions are extracted in the
benchmark environment ($EUEVAL_PROBLY_BENCH/.venv, the laplace-torch stack that fitted the posterior), following the
fork's extraction convention exactly (methods/laplace.py:370-412): GLM predictive_samples -> (S, B, K) softmax
probabilities -> log(clamp_min(float32 tiny)) -> permute to (B, K, S); S = 20. Writes
runs/20260724_wandb_laplace_cifar10h_seed<s>/ with predictions.npz and config.yaml, then checks the accuracy against
the value logged on W&B.

Run inside a GPU job:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python bridge/laplace_bridge.py
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import json
import pathlib
import sys

import numpy as np
import torch
import yaml

from probly_benchmark import utils as bench_utils

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
ARCHIVE = eueval_paths.PROBLY_RECORD
DATE = "20260724"
N_SAMPLES = 20  # as the fork's laplace and mc_dropout configs

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Matmul precision stays at the torch default ("highest"): the benchmark's evaluation scripts do not import train.py,
# so the values logged on W&B were computed at the default precision.

MANIFEST = {(e["method"], e["seed"]): e
            for e in json.load(open(REB / "manifests/wandb_base_probe.json"))["entries"]}
DATASET_CFG = yaml.safe_load(
    (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())

# Exact evaluation transform of the benchmark and the fork (identical constants in both).
import torchvision  # noqa: E402
import torchvision.transforms.v2 as T  # noqa: E402

TRANSFORM = T.Compose([
    T.Resize((32, 32), antialias=True),
    T.ToImage(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
test_set = torchvision.datasets.CIFAR10(root=str(eueval_paths.DATA), train=False,
                                        download=False, transform=TRANSFORM)
loader = torch.utils.data.DataLoader(test_set, batch_size=500, shuffle=False,
                                     num_workers=8, pin_memory=True)
labels = torch.tensor(test_set.targets)

# Sample-order guard against the guard recorded by scripts/verify_checkpoints.py.
guard = json.load(open(REB / "reports/verify_checkpoints_report.json"))["sample_guard"]
assert labels[:100].tolist() == guard["labels_sha_first100"], "CIFAR-10 test order mismatch!"

parity_failures = []
for seed in (1, 2, 3):
    e = MANIFEST[("laplace", seed)]
    path = REB / "artifacts" / e["artifact"].split("/")[-1].replace(":", "_") / e["file"]
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert set(blob["model_state_dict"]) == {"laplace", "inner_model"}, sorted(blob["model_state_dict"])

    # Canonical benchmark reconstruction (probly_benchmark/utils.py:446-513):
    # builds Laplace via _laplace_builder, loads inner_model then laplace
    # state in the required order, re-triggers prior_precision, and moves
    # the Hessian factors to the device. This is the exact reload path the
    # benchmark's own eval scripts use.
    built = bench_utils._build_uncalibrated_model_from_checkpoint(blob, torch.device(DEVICE))
    la = built[0] if isinstance(built, tuple) else built

    torch.manual_seed(seed)
    n, k = len(test_set), 10
    out = np.zeros((n, k, N_SAMPLES), dtype=np.float32)
    log_eps = float(np.finfo(np.float32).tiny)
    offset = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE, non_blocking=True)
            samples = la.predictive_samples(x, pred_type="glm", n_samples=N_SAMPLES)
            log_samples = torch.log(samples.clamp_min(log_eps)).permute(1, 2, 0)
            bsz = log_samples.shape[0]
            out[offset:offset + bsz] = log_samples.detach().cpu().numpy().astype(np.float32)
            offset += bsz

    if offset != n:
        raise RuntimeError(f"seed {seed}: incomplete extraction ({offset}/{n})")
    mean_probs = np.exp(out.astype(np.float64)).mean(axis=2)
    acc = float((mean_probs.argmax(1) == labels.numpy()).mean())
    golden = e["golden"]["accuracy"]
    print(f"seed {seed}: predictive acc {acc:.4f} (golden {golden:.4f})", flush=True)

    # Write first, gate after: a marginal seed does not discard the array.
    run_dir = REB / "runs" / f"{DATE}_wandb_laplace_cifar10h_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "predictions.npz",
                        logits=out, indices=np.arange(n, dtype=np.int64))
    if abs(acc - golden) >= 0.005:
        parity_failures.append((seed, acc, golden))
    method_cfg = {"name": "laplace", "output_schema": "logits_nks",
                  "n_samples": N_SAMPLES, "pred_type": "glm",
                  "hessian_structure": "kron", "subset_of_weights": "last_layer",
                  "method_module": "experiments.epistemic_eval.methods.laplace"}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(
        {"dataset": DATASET_CFG, "method": method_cfg, "seed": seed}, sort_keys=True))
    (run_dir / "meta.json").write_text(json.dumps({
        "built_by": "bridge/laplace_bridge.py (benchmark-native extraction)",
        "wandb_artifact": e["artifact"], "wandb_digest": e["digest"],
        "wandb_run": e["run_id"], "predictive_acc_check": acc}, indent=1))
    print("wrote", run_dir / "predictions.npz", flush=True)

if parity_failures:
    raise SystemExit(f"LAPLACE BRIDGE: accuracy parity FAILED for {parity_failures}")
print("LAPLACE BRIDGE COMPLETE")
