"""Strict-load the W&B probly checkpoints of the probe and check their CIFAR-10 test metrics against the logged values.

For every entry of manifests/wandb_base_probe.json: strict state-dict load into the benchmark's ResNet-18 (trying the
known wrapper prefixes), test logits with the benchmark's exact test transform, and accuracy and NLL compared with the
values logged on W&B (tolerances 0.0015 and 0.003). Writes the test logits to predictions/<artifact>_cifar10_test_logits.npy
and reports/verify_checkpoints_report.json, whose sample_guard (test-set size and the first 100 labels) the bridge
scripts check before they predict.

Run in a SLURM GPU job:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/verify_checkpoints.py
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2 as T

from probly_benchmark.models import get_base_model

HOME = pathlib.Path.home()
BASE = eueval_paths.WORKDIR
MANIFEST = json.load(open(BASE / "manifests/wandb_base_probe.json"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")  # matches probly_benchmark.train runtime

# Exact test transform from probly_benchmark.data.TRANSFORMS_TEST["cifar10"]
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
LABELS = torch.tensor(test_set.targets)

ACC_TOL = 0.0015
NLL_TOL = 0.003

PREFIXES = ["", "model.", "module.", "_orig_mod."]


def strict_load(model: torch.nn.Module, state: dict) -> str:
    """Strict-load `state`, trying known wrapper prefixes. Returns the prefix used."""
    last_err = None
    for prefix in PREFIXES:
        candidate = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)} if prefix else state
        if len(candidate) != len(state):
            continue
        try:
            model.load_state_dict(candidate, strict=True)
            return prefix or "(none)"
        except RuntimeError as err:  # noqa: PERF203
            last_err = err
    raise RuntimeError(f"strict load failed under all prefixes: {last_err}")


@torch.no_grad()
def eval_logits(model: torch.nn.Module) -> torch.Tensor:
    model.eval().to(DEVICE)
    chunks = [model(x.to(DEVICE, non_blocking=True)).float().cpu() for x, _ in loader]
    return torch.cat(chunks)


def metrics(logits: torch.Tensor) -> dict:
    probs = F.softmax(logits, dim=1)
    acc = (probs.argmax(1) == LABELS).float().mean().item()
    nll = F.cross_entropy(logits, LABELS).item()
    conf, pred = probs.max(1)
    correct = (pred == LABELS).float()
    edges = torch.linspace(0, 1, 16)
    ece = 0.0
    for i in range(15):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece += mask.float().mean().item() * abs(correct[mask].mean().item() - conf[mask].mean().item())
    return {"accuracy": acc, "nll": nll, "ece_15bin": ece}


def load_checkpoint(path: pathlib.Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True), True
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False), False


results = []
for e in MANIFEST["entries"]:
    art_dir = BASE / "artifacts" / e["artifact"].split("/")[-1].replace(":", "_")
    ckpt_path = art_dir / e["file"]
    entry = {"artifact": e["artifact"], "digest": e["digest"], "method": e["method"],
             "seed": e["seed"], "file": str(ckpt_path), "golden": e["golden"]}
    try:
        obj, safe = load_checkpoint(ckpt_path)
        entry["weights_only_load"] = safe
        # Checkpoints are {"model_state_dict": ..., "config": ..., "metrics": ...}
        # (probly_benchmark.train._save_checkpoint_artifact); tolerate bare state dicts.
        if isinstance(obj, dict) and "model_state_dict" in obj:
            entry["ckpt_metrics"] = obj.get("metrics")
            container = obj["model_state_dict"]
        else:
            container = obj
        if e["method"] == "laplace":
            entry["ckpt_keys"] = sorted(container.keys()) if isinstance(container, dict) else str(type(container))
            state = container["inner_model"]
            lap = container["laplace"]
            entry["laplace_state_keys"] = sorted(k for k in lap)[:15]
            pp = lap.get("prior_precision")
            entry["laplace_prior_precision"] = (pp.tolist() if torch.is_tensor(pp) else pp)
        else:
            state = container
            entry["sample_state_keys"] = list(state)[:3]
        model = get_base_model("resnet18", num_classes=10)
        entry["prefix_used"] = strict_load(model, state)
        logits = eval_logits(model)
        m = metrics(logits)
        entry["recomputed"] = m
        entry["delta"] = {"accuracy": m["accuracy"] - e["golden"]["accuracy"],
                          "nll": m["nll"] - e["golden"]["nll"]}
        entry["pass"] = (abs(entry["delta"]["accuracy"]) <= ACC_TOL
                         and abs(entry["delta"]["nll"]) <= NLL_TOL)
        tag = e["artifact"].split("/")[-1].replace(":", "_")
        np.save(BASE / "predictions" / f"{tag}_cifar10_test_logits.npy",
                logits.numpy().astype(np.float32))
        print(f"{'PASS' if entry['pass'] else 'FAIL'} {e['artifact']} "
              f"acc {m['accuracy']:.4f} (golden {e['golden']['accuracy']:.4f}) "
              f"nll {m['nll']:.5f} (golden {e['golden']['nll']:.5f}) "
              f"prefix={entry['prefix_used']}", flush=True)
    except Exception as err:  # noqa: BLE001
        entry["error"] = repr(err)
        entry["pass"] = False
        print("ERROR", e["artifact"], repr(err), flush=True)
    results.append(entry)

# Sample-ID guard: the torchvision CIFAR-10 test order is fixed; the first 100 labels are stored as a check.
sample_guard = {"n": len(LABELS), "labels_sha_first100": LABELS[:100].tolist()}

out = {"device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
       "torch": torch.__version__, "tolerances": {"acc": ACC_TOL, "nll": NLL_TOL},
       "sample_guard": sample_guard, "results": results,
       "all_pass": all(r.get("pass") for r in results)}
json.dump(out, open(BASE / "reports/verify_checkpoints_report.json", "w"), indent=1)
print("ALL PASS" if out["all_pass"] else "SOME FAILED")
