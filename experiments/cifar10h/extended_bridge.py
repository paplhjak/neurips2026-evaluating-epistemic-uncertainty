"""Benchmark-native extraction of the W&B checkpoints of eight methods into the fork's prediction schema.

For each W&B checkpoint (seeds 1-3) of sngp, batchensemble, het_net, bayesian (MFVI), dropconnect (p = 0.5) and
subensemble -> logits_nks (N, K, S); and of posterior_network and natural_posterior_network -> evidential_alpha
(alpha (N, K) and evidence (N,) = alpha.sum(1) - K). Writes runs/20260724_wandb_<label>_cifar10h_seed<s>/ with
predictions.npz, config.yaml and meta.json. The subensemble checkpoints of the pool have linear heads; SubEnsemble with MLP heads
is evaluated by cifar_se_mlp.py.

Reconstruction uses the benchmark's canonical checkpoint reload
(probly_benchmark.utils._build_uncalibrated_model_from_checkpoint) and probly's representer API; the fork's
decomposition and metrics stages then run unchanged on the written predictions.npz (extended.sbatch).

Protocol:
- S = 20 stochastic samples for sngp, het_net, bayesian and dropconnect, as for the fork's mc_dropout and laplace (the
  benchmark's logged metrics use S = 100). batchensemble and subensemble use their fixed member or head count (10,
  deterministic).
- Sample order: the full CIFAR-10 test set in its native order (shuffle=False), checked against the sample guard of
  reports/verify_checkpoints_report.json.
- Gate: the accuracy of the predictive mean, or the per-sample accuracy for stochastic methods, must be within 0.02
  of the value logged on W&B.

Run inside a GPU job:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python bridge/extended_bridge.py
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import json
import pathlib

import numpy as np
import torch
import torchvision
import torchvision.transforms.v2 as T
import yaml

from probly.representer import representer
from probly_benchmark import utils as bench_utils

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
ARCHIVE = eueval_paths.PROBLY_RECORD
DATE = "20260724"
S_STOCH = 20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#: method -> (schema, representer kwargs, run label)
PANEL = {
    "sngp": ("logits_nks", {"num_samples": S_STOCH}, "sngp"),
    "batchensemble": ("logits_nks", {}, "batchensemble"),
    "het_net": ("logits_nks", {"num_samples": S_STOCH}, "het_net"),
    "bayesian": ("logits_nks", {"num_samples": S_STOCH}, "bayesian"),
    "dropconnect": ("logits_nks", {"num_samples": S_STOCH}, "dropconnect"),
    "subensemble": ("logits_nks", {}, "subensemble"),
    "posterior_network": ("evidential_alpha", {}, "postnet"),
    "natural_posterior_network": ("evidential_alpha", {}, "natpn"),
}

# Dedupe by (method, seed): NatPN has two runs/artifact versions per seed;
# prefer the run with complete golden metrics (v0 per the W&B inventory).
_raw = [e for e in json.load(open(REB / "manifests/wandb_bridge_manifest.json"))["entries"]
        if e["method"] in PANEL]
_best = {}
for _e in _raw:
    key = (_e["method"], _e["seed"])
    score = ("accuracy" in (_e.get("golden") or {}), -int(_e["artifact"].rsplit(":v", 1)[1]))
    if key not in _best or score > _best[key][0]:
        _best[key] = (score, _e)
MANIFEST = [v[1] for v in _best.values()]
DATASET_CFG = yaml.safe_load(
    (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())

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
labels = np.asarray(test_set.targets)
guard = json.load(open(REB / "reports/verify_checkpoints_report.json"))["sample_guard"]
assert labels[:100].tolist() == guard["labels_sha_first100"], "CIFAR-10 test order mismatch!"

LOG_EPS = float(np.finfo(np.float32).tiny)


def to_nks(out, batch_size: int) -> np.ndarray:
    """Normalize a representer output to (B, K, S) float32 log-space."""
    tensor = out.tensor if hasattr(out, "tensor") else out
    if hasattr(tensor, "logits"):
        arr = tensor.logits
    elif hasattr(tensor, "log_probabilities"):
        arr = tensor.log_probabilities
    elif hasattr(tensor, "probabilities"):
        arr = torch.log(tensor.probabilities.clamp_min(LOG_EPS))
    elif torch.is_tensor(tensor):
        arr = tensor  # raw logits (subensemble)
    else:
        raise TypeError(f"cannot extract array from {type(tensor)}")
    arr = arr.detach().float()
    if arr.shape[0] != batch_size:
        raise RuntimeError(f"batch axis mismatch: {tuple(arr.shape)} vs B={batch_size}")
    sample_dim = getattr(out, "sample_dim", None)
    if sample_dim is None:
        sample_dim = getattr(out, "sample_axis", 2)
    if sample_dim in (1,):          # (B, S, K) -> (B, K, S)
        arr = arr.movedim(1, 2)
    elif sample_dim in (2, -1):     # already (B, K, S)
        pass
    else:
        raise RuntimeError(f"unexpected sample_dim {sample_dim} shape {tuple(arr.shape)}")
    if arr.shape[1] != 10:
        raise RuntimeError(f"class axis mismatch after normalize: {tuple(arr.shape)}")
    return arr.cpu().numpy().astype(np.float32)


results = []
for e in sorted(MANIFEST, key=lambda x: (x["method"], x["seed"])):
    method, seed = e["method"], e["seed"]
    schema, rep_kwargs, label = PANEL[method]
    run_dir = REB / "runs" / f"{DATE}_wandb_{label}_cifar10h_seed{seed}"
    if (run_dir / "predictions.npz").exists():
        print(f"SKIP {method} seed{seed} (exists)", flush=True)
        continue
    path = REB / "artifacts" / e["artifact"].split("/")[-1].replace(":", "_") / e["file"]
    blob = torch.load(path, map_location="cpu", weights_only=False)
    built = bench_utils._build_uncalibrated_model_from_checkpoint(blob, DEVICE)
    model = built[0] if isinstance(built, tuple) else built
    bench_utils.set_seed(seed)
    rep = representer(model, **rep_kwargs)

    n, k = len(test_set), 10
    if schema == "logits_nks":
        chunks = []
        with torch.no_grad():
            for x, _ in loader:
                out = rep.predict(x.to(DEVICE, non_blocking=True))
                chunks.append(to_nks(out, x.shape[0]))
        arr = np.concatenate(chunks, axis=0)
        payload = {"logits": arr, "indices": np.arange(n, dtype=np.int64)}
        mean_probs = np.exp(arr.astype(np.float64))
        mean_probs /= mean_probs.sum(axis=1, keepdims=True)
        acc = float((mean_probs.mean(axis=2).argmax(1) == labels).mean())
        # The benchmark's 'accuracy' for stochastic methods (e.g. MFVI with train.samples=1) is a single-forward
        # estimate, and the S-sample posterior-mean predictive can be higher. The per-sample accuracy is compared as
        # well, and the gate passes if either matches the logged value.
        per_sample_acc = float(np.mean([
            (arr[:, :, s].argmax(1) == labels).mean() for s in range(arr.shape[2])]))
        method_cfg = {"name": label, "output_schema": "logits_nks",
                      "n_samples": int(arr.shape[2]),
                      "method_module": "experiments.epistemic_eval.methods.mc_dropout",
                      "wandb_native_extraction": True}
    else:  # evidential_alpha
        alphas = []
        with torch.no_grad():
            for x, _ in loader:
                out = rep.predict(x.to(DEVICE, non_blocking=True))
                a = out.alphas if hasattr(out, "alphas") else out.tensor.alphas
                alphas.append(a.detach().float().cpu().numpy())
        alpha = np.concatenate(alphas, axis=0).astype(np.float32)
        payload = {"alpha": alpha, "evidence": (alpha.sum(axis=1) - k).astype(np.float32),
                   "indices": np.arange(n, dtype=np.int64)}
        acc = float(((alpha / alpha.sum(axis=1, keepdims=True)).argmax(1) == labels).mean())
        method_cfg = {"name": label, "output_schema": "evidential_alpha",
                      "method_module": "experiments.epistemic_eval.methods.evidential_classification",
                      "wandb_native_extraction": True}

    golden = e["golden"].get("accuracy")
    psa = per_sample_acc if schema == "logits_nks" else None
    print(f"{method} seed{seed}: acc {acc:.4f} per_sample {psa} (golden {golden})", flush=True)
    if golden is not None:
        candidates = [acc] + ([psa] if psa is not None else [])
        if min(abs(c - golden) for c in candidates) > 0.02:
            raise RuntimeError(
                f"{method} seed{seed}: accuracy parity failed "
                f"(mean {acc}, per-sample {psa} vs golden {golden})")

    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "predictions.npz", **payload)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(
        {"dataset": DATASET_CFG, "method": method_cfg, "seed": seed}, sort_keys=True))
    (run_dir / "meta.json").write_text(json.dumps({
        "built_by": "bridge/extended_bridge.py (benchmark-native extraction)",
        "wandb_artifact": e["artifact"], "wandb_digest": e["digest"],
        "wandb_run": e["run_id"], "accuracy_check": acc, "golden_accuracy": golden}, indent=1))
    results.append((label, seed, acc))

print("EXTENDED BRIDGE COMPLETE:", results)
