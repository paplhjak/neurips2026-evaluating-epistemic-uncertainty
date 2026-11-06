"""Build method handles and ensemble member files of the fork-of-record from the W&B checkpoints.

The fork's wrappers match the W&B checkpoints key for key and shape for shape (scripts/keycompat_test.py: ensemble
members, dropout, evidential, ddu). For each W&B seed 1-3 the script builds:

- evidential, ddu, mc_dropout_p05: run dirs runs/20260724_wandb_<method>_cifar10h_seed<s>/ with method.pth (the fork's
  handle dataclass, saved with the fork module's save()), the merged config.yaml, and meta.json with the W&B artifact,
  digest and run id; the extract, decomposition and metrics stages then run unmodified (bridge_core.sbatch).
- ensemble: 5 member state-dict files classifiers/ensemble_wandb_seed<s>/member_<i>.pth (members 0-4 of the 10-member
  W&B bundle; the fork's ensemble config has n_members = 5) and a dataset config variant
  bridge/cifar10h_wandb_ensemble_seed<s>.yaml with ensemble_classifier_paths, from which fit_uncertainty loads the
  members without training.

Run with the venv of the fork-of-record; no GPU needed:
    $EUEVAL_PROBLY_RECORD/.venv/bin/python bridge/build_handles.py
Existing outputs are overwritten deterministically.
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import dataclasses
import json
import pathlib
import subprocess
import sys

import torch
import yaml

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
ART = REB / "artifacts"
RUNS = REB / "runs"
DATE = "20260724"

sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(ARCHIVE / "src"))

from experiments.epistemic_eval.methods import ddu as ddu_mod  # noqa: E402
from experiments.epistemic_eval.methods import evidential_classification as evid_mod  # noqa: E402
from experiments.epistemic_eval.methods import mc_dropout as mcd_mod  # noqa: E402

ARCHIVE_COMMIT = subprocess.run(
    ["git", "-C", str(ARCHIVE), "rev-parse", "HEAD"],
    capture_output=True, text=True, check=True).stdout.strip()

MANIFEST = {(e["method"], e["seed"]): e
            for e in json.load(open(REB / "manifests/wandb_bridge_manifest.json"))["entries"]}

DATASET_CFG = yaml.safe_load((ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())


def method_cfg(name: str) -> dict:
    return yaml.safe_load(
        (ARCHIVE / f"experiments/epistemic_eval/configs/methods/{name}.yaml").read_text())


def load_wandb_sd(method: str, seed: int) -> tuple[dict, dict, dict]:
    e = MANIFEST[(method, seed)]
    path = ART / e["artifact"].split("/")[-1].replace(":", "_") / e["file"]
    blob = torch.load(path, map_location="cpu", weights_only=False)
    wandb_method_cfg = (blob.get("config") or {}).get("method") or {}
    return blob["model_state_dict"], e, wandb_method_cfg


EXPECTED_FIELDS = {"state_dict", "head_factory_args", "method_config", "dataset_config", "seed"}


def build_handle_run(module, handle_cls, run_name: str, sd: dict,
                     mcfg: dict, seed: int, provenance: dict) -> None:
    fields = {f.name for f in dataclasses.fields(handle_cls)}
    if fields != EXPECTED_FIELDS:
        raise RuntimeError(f"{handle_cls.__name__} fields {fields} != expected {EXPECTED_FIELDS}")
    run_dir = RUNS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    handle = handle_cls(state_dict=sd, head_factory_args=None,
                        method_config=dict(mcfg), dataset_config=dict(DATASET_CFG),
                        seed=int(seed))
    module.save(handle, run_dir / "method.pth")
    merged = {"dataset": DATASET_CFG, "method": mcfg, "seed": int(seed)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(merged, sort_keys=True))
    (run_dir / "meta.json").write_text(json.dumps({
        "git_commit": ARCHIVE_COMMIT[:8],
        "built_by": "bridge/build_handles.py",
        "wandb_artifact": provenance["artifact"],
        "wandb_digest": provenance["digest"],
        "wandb_run": provenance["run_id"],
    }, indent=1))
    print("built", run_dir)


# --- evidential ------------------------------------------------------------
for seed in (1, 2, 3):
    sd, prov, _wcfg = load_wandb_sd("evidential_classification", seed)
    build_handle_run(evid_mod, evid_mod.EvidentialClassificationHandle,
                     f"{DATE}_wandb_evidential_cifar10h_seed{seed}",
                     sd, method_cfg("evidential"), seed, prov)

# --- ddu -------------------------------------------------------------------
# sn_coeff is a plain module attribute (not in the state dict) and rescales the weights at every forward pass; a
# mismatch would load cleanly but change every output, so it is checked against the W&B training config.
for seed in (1, 2, 3):
    sd, prov, wcfg = load_wandb_sd("ddu", seed)
    mcfg = method_cfg("ddu")
    wandb_sn = float((wcfg.get("params") or {}).get("sn_coeff"))
    fork_sn = float(mcfg["sn_coeff"])
    if wandb_sn != fork_sn:
        raise RuntimeError(f"ddu seed{seed}: sn_coeff mismatch wandb={wandb_sn} fork={fork_sn}")
    build_handle_run(ddu_mod, ddu_mod.DDUHandle,
                     f"{DATE}_wandb_ddu_cifar10h_seed{seed}",
                     sd, mcfg, seed, prov)

# --- dropout p=0.5 (trained-with-dropout W&B model) ------------------------
# Same attribute-not-state concern for dropout probability: take p from the
# W&B training config rather than hard-coding it.
for seed in (1, 2, 3):
    sd, prov, wcfg = load_wandb_sd("dropout", seed)
    wandb_p = float((wcfg.get("params") or {}).get("p"))
    mcfg = method_cfg("mc_dropout")
    mcfg["classifier_dropout_p"] = wandb_p
    mcfg["name"] = "mc_dropout_p05"
    if wandb_p != 0.5:
        raise RuntimeError(f"dropout seed{seed}: unexpected p={wandb_p} (naming assumes 0.5)")
    build_handle_run(mcd_mod, mcd_mod.McDropoutHandle,
                     f"{DATE}_wandb_mc_dropout_p05_cifar10h_seed{seed}",
                     sd, mcfg, seed, prov)

# --- ensemble: split members + dataset config variant ----------------------
N_MEMBERS = int(method_cfg("ensemble")["n_members"])  # 5 in the fork's ensemble config
for seed in (1, 2, 3):
    sd, prov, _wcfg = load_wandb_sd("ensemble", seed)
    mem_dir = REB / "classifiers" / f"ensemble_wandb_seed{seed}"
    mem_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(N_MEMBERS):
        prefix = f"{i}."
        member = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if len(member) != 122:
            raise RuntimeError(f"ensemble seed{seed} member{i}: {len(member)} keys, expected 122")
        p = mem_dir / f"member_{i}.pth"
        torch.save({"state_dict": member,
                    "wandb_source": prov["artifact"], "member_index": i}, p)
        paths.append(str(p))
    variant = dict(DATASET_CFG)
    variant["ensemble_classifier_paths"] = paths
    cfg_path = REB / "bridge" / f"cifar10h_wandb_ensemble_seed{seed}.yaml"
    cfg_path.parent.mkdir(exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(variant, sort_keys=True))
    print("built", cfg_path, f"({N_MEMBERS} members of 10)")

print("HANDLE BUILD COMPLETE")
