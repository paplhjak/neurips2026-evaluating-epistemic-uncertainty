"""Structural compatibility of the fork-of-record's method wrappers with the W&B benchmark checkpoints.

Builds each method architecture with the probly wrappers of the fork-of-record (its venv, probly 0.3.1) and compares
the state-dict key sets and shapes with those of the W&B checkpoints in $EUEVAL_WORKDIR/artifacts: plain ResNet-18
against ensemble member 0, dropout, evidential and DDU. An exact match for every pair means that the checkpoints load
strictly into the fork's wrappers (build_handles.py). Prints MATCH or MISMATCH per pair; CPU only.
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import pathlib
import sys

import torch

sys.path.insert(0, str(eueval_paths.PROBLY_RECORD / "src"))

from probly.method.ddu import ddu
from probly.method.dropout import dropout
from probly.method.evidential.classification import evidential_classification
from probly.predictor import LogitClassifier  # noqa: F401  (registration side effects)
from probly_benchmark.resnet import ResNet18

ART = eueval_paths.WORKDIR / "artifacts"


def load_sd(art_dir: str, fname: str) -> dict:
    blob = torch.load(ART / art_dir / fname, map_location="meta", weights_only=False)
    return blob["model_state_dict"]


def compare(name: str, fork_model: torch.nn.Module, wandb_sd: dict) -> None:
    fork_sd = fork_model.state_dict()
    fk, wk = set(fork_sd), set(wandb_sd)
    only_fork = sorted(fk - wk)
    only_wandb = sorted(wk - fk)
    shape_mismatch = [
        (k, tuple(fork_sd[k].shape), tuple(wandb_sd[k].shape))
        for k in sorted(fk & wk)
        if tuple(fork_sd[k].shape) != tuple(wandb_sd[k].shape)
    ]
    verdict = "MATCH" if not (only_fork or only_wandb or shape_mismatch) else "MISMATCH"
    print(f"### {name}: {verdict}  (fork {len(fk)} keys, wandb {len(wk)} keys)")
    if only_fork:
        print("  only in fork:", only_fork[:8], "..." if len(only_fork) > 8 else "")
    if only_wandb:
        print("  only in wandb:", only_wandb[:8], "..." if len(only_wandb) > 8 else "")
    if shape_mismatch:
        print("  shape mismatches:", shape_mismatch[:8])
    print()


# 1. Plain ResNet-18 vs ensemble member 0 (strip "0." prefix)
ens = load_sd("ensemble_resnet18_cifar10_1_v0", "ensemble_resnet18_cifar10_1.pt")
member0 = {k[len("0."):]: v for k, v in ens.items() if k.startswith("0.")}
compare("ensemble member (plain ResNet18)", ResNet18(), member0)

# 2. Dropout-injected ResNet18 (p irrelevant for structure) vs W&B dropout (p=0.5)
compare("dropout (fork dropout() on ResNet18)", dropout(ResNet18(), p=0.5),
        load_sd("dropout_resnet18_cifar10_1_v0", "dropout_resnet18_cifar10_1.pt"))

# 3. Evidential wrapper vs W&B evidential
compare("evidential (fork wrapper)", evidential_classification(ResNet18()),
        load_sd("evidential_classification_resnet18_cifar10_1_v1",
                "evidential_classification_resnet18_cifar10_1.pt"))

# 4. DDU wrapper vs W&B ddu
try:
    ddu_model = ddu(ResNet18(), 3.0)
except TypeError:
    ddu_model = ddu(ResNet18(), sn_coeff=3.0)
compare("ddu (fork wrapper, sn_coeff=3)", ddu_model,
        load_sd("ddu_resnet18_cifar10_1_v0", "ddu_resnet18_cifar10_1.pt"))
