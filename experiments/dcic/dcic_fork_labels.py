#!/usr/bin/env python3
"""Retrain the epistemic-eval fork's DCIC methods with one label per image.

The epistemic-eval fork ($EUEVAL_PROBLY_RECORD, used read-only) trained Deep Ensemble, Evidential, DDU and the plain
base network ``basecls`` (the base of MC-Dropout p=0.1, last-layer Laplace and DropConnect p=0.1, all post hoc) on the
annotator distribution of each image; dcic_bench.py trains the nine benchmark-native methods on one label per image.
This script runs the fork's own stage code in-process and unmodified, with one change in hard mode: every DCIC loader
built in the training process yields one-hot(argmax of the vote counts), ties going to the first maximum in the fork's
str-sorted class order, for the training and the validation split. These are the labels that
dcic_bench.py::_parse_annotations gives the native methods; the equality is asserted row by row. Soft mode keeps the
annotator-distribution targets and reproduces the archived runs; it serves as a control of the label patch.

Everything else is taken from the archived annotator-distribution run of the same (method, dataset, seed). Its
config.yaml is passed to the fork's scripts as is, and before training starts the effective hyperparameters are
asserted equal to the archived run's: config.yaml plus classifier.config_hash and training_log.csv (basecls), or
config.yaml plus the saved handle's effective method_config and the archived SLURM training log (the other methods).
Seeds, folds, the 90/10 train/validation split, initialization, batch order and flip draws are unchanged: the label
patch consumes no random numbers, and training keeps the archived num_workers (0), because the flips and the shuffle
order depend on num_workers (torch dataloader.py:706 per-iterator base seed, _utils/worker.py:258-260 worker seeding,
sampler.py:162-165, torchvision RandomHorizontalFlip). Evaluation-only loaders (OOD scoring, post-hoc sampling) have
no random transforms and a sequential sampler, so --eval-workers changes only their speed; the OOD gate checks this
per run.

Run directories (TAG is the run-name tag, default 20261001):
  <ROOT>/<TAG>_lbl_<method>_<hard|soft>_<dataset>_seed<s>  method: ensemble evidential ddu mc_dropout laplace dropconnect
  <ROOT>/<TAG>_lbl_basecls_<hard|soft>_<dataset>_seed<s>   base network of the three post-hoc methods (no views row)
  ROOT = $EUEVAL_WORKDIR/runs_dcic_labels (hard), $EUEVAL_WORKDIR/runs_dcic_labels_control (soft), or
         $EUEVAL_WORKDIR/runs_dcic_labels_smoke (either mode; a test root)
Each evaluated run directory ends up holding predictions.npz (fork schema), config.yaml (+ train_labels, val_labels,
built_by), decomposition_{cross_entropy,zero_one}.npz and metrics_{cross_entropy,zero_one}.json (computed against the
per-seed oracle run 20260504_main_oracle_<ds>_seed<s>), views.json (label, train_labels, dataset, seed, ood{the 8 other
DCIC datasets incl. dcic_synthetic: auroc_eu}, id_gate_spearman_vs_e_hat), labels.json (label rule, hyperparameter
checks, environment) and check.json.

Subcommands (fork environment on a GPU node, see dcic_fork_labels.sbatch; status and plan need only python3):
  train    --method basecls|ensemble|evidential|ddu|mc_dropout     fork train_classifier / fit_uncertainty
  posthoc  Laplace + DropConnect p=0.1 on the new basecls via dcic_posthoc.py run_cell (unmodified)
  stages   extract_uncertainties (if missing), compute_decomposition, compute_metrics (fork code, in-process)
  views    views.json: OOD via dcic_ood.py run_one (unmodified) for the fork methods, gate for the post-hoc methods
  compare  differences to the archived annotator-distribution run (regret views, OOD, training log)
           -> compare_archived.json
  check    validate a run directory against what the view inventory reads (non-zero exit on any failure)
  status   progress of a task list        plan   names, comparators and archive files of a task list
"""

from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from environment variables (experiments/common/paths.py)

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import os
import pathlib
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time

HOME = pathlib.Path.home()
ARCHIVE = pathlib.Path(os.environ.get("FORK_ARCHIVE", str(eueval_paths.PROBLY_RECORD))).expanduser().resolve()
REB = pathlib.Path(os.environ.get("REB", str(eueval_paths.WORKDIR))).expanduser().resolve()
RUNS_ARCHIVE = ARCHIVE / "experiments/epistemic_eval/runs"
LOGS_ARCHIVE = ARCHIVE / "logs"
FORK_CFG = ARCHIVE / "experiments/epistemic_eval/configs"
BRIDGE = pathlib.Path(__file__).resolve().parent
for _p in (str(BRIDGE), str(ARCHIVE / "src"), str(ARCHIVE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BUILT_BY = "bridge/dcic_fork_labels.py"
DEFAULT_TAG = "20261001"
DATASETS = ("benthic", "dcic_synthetic", "mice_bone", "pig", "plankton", "quality_mri",
            "treeversity_1", "treeversity_6", "turkey")
REAL = tuple(d for d in DATASETS if d != "dcic_synthetic")
SEEDS = (1, 2, 3)
MODES = ("hard", "soft")
TRAINED = ("basecls", "ensemble", "evidential", "ddu", "mc_dropout")
FROM_SCRATCH = ("ensemble", "evidential", "ddu")
POSTHOC = ("laplace", "dropconnect")
VIEWED = ("ensemble", "evidential", "ddu", "mc_dropout", "laplace", "dropconnect")
TASK_METHODS = ("basecls", "ensemble", "evidential", "ddu")
CHECKABLE = ("basecls",) + VIEWED
LOSSES = ("cross_entropy", "zero_one")
NAME_RE = re.compile(r"^(\d{8})_lbl_(" + "|".join(sorted(CHECKABLE, key=len, reverse=True)) + r")_(hard|soft)_("
                     + "|".join(DATASETS) + r")_seed(\d+)$")
# hard runs only in runs_dcic_labels or the test root, soft runs only in the control root or the test root; soft runs
# never sit next to the annotator-distribution runs of the native methods in runs_dcic_labels (dcic_bench.py
# --train-labels soft), which the view inventory would read as runs of these methods
ROOT_POLICY = {"hard": ("runs_dcic_labels", "runs_dcic_labels_smoke"),
               "soft": ("runs_dcic_labels_control", "runs_dcic_labels_smoke")}
# the script refuses to write inside these: the epistemic-eval fork, the probly benchmark checkout and the run and OOD
# directories of the archived panel
PROTECTED = (ARCHIVE, eueval_paths.PROBLY_BENCH, REB / "runs_dcic", REB / "ood_dcic")
STAGING = ".staging_posthoc"  # inside the root; no '_lbl_' and dot-prefixed, so no glob of the view inventory sees it
RULE = {
    "hard": "one-hot(argmax of the annotator vote counts), ties to the first maximum in the fork's str-sorted class "
            "order (= numpy argmax of bridge/dcic_bench.py::_parse_annotations vote fractions); train AND val splits",
    "soft": "annotator vote distributions, the fork's own _DeterministicDCIC targets (dcic.py:186-198); train AND "
            "val splits (reproduction control)",
}
# OOD gate: Spearman correlation between the in-distribution E_hat of the OOD pass and the E_hat of the run's
# decomposition; `check` rejects a views.json with id_gate_spearman_vs_e_hat < gate_min(method)
GATE_MIN = 0.999
# MC-Dropout's separate OOD pass draws its own dropout masks (dcic_ood.py seeds them per fold), so its gate also
# measures Monte Carlo noise; the archived MC-Dropout OOD runs (ood_dcic) have gates as low as 0.9911 (dcic_synthetic,
# seed 2), and 20261001_lbl_mc_dropout_hard_quality_mri_seed2 (62 test images, two classes) has 0.9958.
GATE_MIN_RESAMPLED = 0.99


def gate_min(method: str) -> float:
    return GATE_MIN_RESAMPLED if method == "mc_dropout" else GATE_MIN
N_HASHED_BATCHES = 3

# Archived annotator-distribution runs that the paper reports for the fork methods, one line per cell:
# "method dataset seed regret_date ood_date job-task".
#   regret run = newest *_main_<m>_<ds>_seed<s> with decomposition_cross_entropy.npz (the rule of notion_views_v2.py);
#   ood run    = newest with method.pth (dcic_ood.newest_run); its config, handle and code are what this script matches;
#   job-task   = the SLURM array job and task of the archived training log
#                $EUEVAL_PROBLY_RECORD/logs/neurips2026_dcic_<job>-<task>.log, whose fit_uncertainty wrote the ood
#                run's method.pth (fit_uncertainty.py:664); the array job id is given as <job>.
#   For Evidential on Treeversity#1, seeds 2-3, the regret run is the 20260504 run (trained without validation
#   tracking) and the ood run is the 20260506 run.
# basecls: 20260504_main_basecls_<ds>_seed<s> for every cell (newest with classifier.pth, run_grid_dcic.sh:189-209,
#   dcic_posthoc.newest_basecls); Benthic seeds 1-3 were trained with epochs 200 / patience 100.
_COMPARATOR_LINES = """
mc_dropout benthic 1 20260505 20260505 <job>-1
mc_dropout benthic 2 20260505 20260505 <job>-2
mc_dropout benthic 3 20260505 20260505 <job>-3
mc_dropout mice_bone 1 20260505 20260505 <job>-6
mc_dropout mice_bone 2 20260505 20260505 <job>-7
mc_dropout mice_bone 3 20260505 20260505 <job>-8
mc_dropout pig 1 20260505 20260505 <job>-11
mc_dropout pig 2 20260505 20260505 <job>-12
mc_dropout pig 3 20260505 20260505 <job>-13
mc_dropout plankton 1 20260505 20260505 <job>-16
mc_dropout plankton 2 20260505 20260505 <job>-17
mc_dropout plankton 3 20260505 20260505 <job>-18
mc_dropout quality_mri 1 20260505 20260505 <job>-21
mc_dropout quality_mri 2 20260505 20260505 <job>-22
mc_dropout quality_mri 3 20260505 20260505 <job>-23
mc_dropout treeversity_1 1 20260505 20260505 <job>-31
mc_dropout treeversity_1 2 20260505 20260505 <job>-32
mc_dropout treeversity_1 3 20260505 20260505 <job>-33
mc_dropout treeversity_6 1 20260505 20260505 <job>-36
mc_dropout treeversity_6 2 20260505 20260505 <job>-37
mc_dropout treeversity_6 3 20260505 20260505 <job>-38
mc_dropout turkey 1 20260505 20260505 <job>-41
mc_dropout turkey 2 20260505 20260505 <job>-42
mc_dropout turkey 3 20260505 20260505 <job>-43
ensemble benthic 1 20260506 20260506 <job>-136
ensemble benthic 2 20260506 20260506 <job>-137
ensemble benthic 3 20260506 20260506 <job>-138
ensemble mice_bone 1 20260506 20260506 <job>-141
ensemble mice_bone 2 20260506 20260506 <job>-142
ensemble mice_bone 3 20260506 20260506 <job>-143
ensemble pig 1 20260506 20260506 <job>-146
ensemble pig 2 20260506 20260506 <job>-147
ensemble pig 3 20260506 20260506 <job>-148
ensemble plankton 1 20260506 20260506 <job>-151
ensemble plankton 2 20260506 20260506 <job>-152
ensemble plankton 3 20260506 20260506 <job>-153
ensemble quality_mri 1 20260506 20260506 <job>-156
ensemble quality_mri 2 20260506 20260506 <job>-157
ensemble quality_mri 3 20260506 20260506 <job>-158
ensemble treeversity_1 1 20260506 20260506 <job>-166
ensemble treeversity_1 2 20260506 20260506 <job>-167
ensemble treeversity_1 3 20260506 20260506 <job>-168
ensemble treeversity_6 1 20260506 20260506 <job>-171
ensemble treeversity_6 2 20260506 20260506 <job>-172
ensemble treeversity_6 3 20260507 20260507 <job>-173
ensemble turkey 1 20260507 20260507 <job>-176
ensemble turkey 2 20260507 20260507 <job>-177
ensemble turkey 3 20260507 20260507 <job>-178
evidential benthic 1 20260505 20260505 <job>-46
evidential benthic 2 20260505 20260505 <job>-47
evidential benthic 3 20260505 20260505 <job>-48
evidential mice_bone 1 20260505 20260505 <job>-51
evidential mice_bone 2 20260505 20260505 <job>-52
evidential mice_bone 3 20260505 20260505 <job>-53
evidential pig 1 20260505 20260505 <job>-56
evidential pig 2 20260505 20260505 <job>-57
evidential pig 3 20260505 20260505 <job>-58
evidential plankton 1 20260505 20260505 <job>-61
evidential plankton 2 20260505 20260505 <job>-62
evidential plankton 3 20260505 20260505 <job>-63
evidential quality_mri 1 20260505 20260505 <job>-66
evidential quality_mri 2 20260505 20260505 <job>-67
evidential quality_mri 3 20260505 20260505 <job>-68
evidential treeversity_1 1 20260505 20260505 <job>-76
evidential treeversity_1 2 20260504 20260506 <job>-77
evidential treeversity_1 3 20260504 20260506 <job>-78
evidential treeversity_6 1 20260506 20260506 <job>-81
evidential treeversity_6 2 20260506 20260506 <job>-82
evidential treeversity_6 3 20260506 20260506 <job>-83
evidential turkey 1 20260506 20260506 <job>-86
evidential turkey 2 20260506 20260506 <job>-87
evidential turkey 3 20260506 20260506 <job>-88
ddu benthic 1 20260506 20260506 <job>-91
ddu benthic 2 20260506 20260506 <job>-92
ddu benthic 3 20260506 20260506 <job>-93
ddu mice_bone 1 20260506 20260506 <job>-96
ddu mice_bone 2 20260506 20260506 <job>-97
ddu mice_bone 3 20260506 20260506 <job>-98
ddu pig 1 20260506 20260506 <job>-101
ddu pig 2 20260506 20260506 <job>-102
ddu pig 3 20260506 20260506 <job>-103
ddu plankton 1 20260506 20260506 <job>-106
ddu plankton 2 20260506 20260506 <job>-107
ddu plankton 3 20260506 20260506 <job>-108
ddu quality_mri 1 20260506 20260506 <job>-111
ddu quality_mri 2 20260506 20260506 <job>-112
ddu quality_mri 3 20260506 20260506 <job>-113
ddu treeversity_1 1 20260506 20260506 <job>-121
ddu treeversity_1 2 20260506 20260506 <job>-122
ddu treeversity_1 3 20260506 20260506 <job>-123
ddu treeversity_6 1 20260506 20260506 <job>-126
ddu treeversity_6 2 20260506 20260506 <job>-127
ddu treeversity_6 3 20260506 20260506 <job>-128
ddu turkey 1 20260506 20260506 <job>-131
ddu turkey 2 20260506 20260506 <job>-132
ddu turkey 3 20260506 20260506 <job>-133
"""
COMPARATOR_TABLE = {tuple(ln.split()[:3]): tuple(ln.split()[3:]) for ln in _COMPARATOR_LINES.split("\n") if ln.strip()}


# ================================================================================================ naming + guards
def check_tag(tag: str) -> str:
    if not re.fullmatch(r"\d{8}", str(tag)):
        raise SystemExit(f"--tag must be YYYYMMDD, got {tag!r}")
    return str(tag)


def run_name(tag: str, method: str, mode: str, ds: str, seed: int) -> str:
    """<TAG>_lbl_<method>_<hard|soft>_<dataset>_seed<s>, the pattern the view inventory reads."""
    if method not in CHECKABLE or mode not in MODES or ds not in DATASETS:
        raise SystemExit(f"bad run-name parts: {method} {mode} {ds}")
    name = f"{check_tag(tag)}_lbl_{method}_{mode}_{ds}_seed{int(seed)}"
    if not NAME_RE.match(name):
        raise AssertionError(name)
    return name


def parse_name(name: str) -> dict | None:
    m = NAME_RE.match(name)
    if not m:
        return None
    return {"tag": m.group(1), "method": m.group(2), "mode": m.group(3), "dataset": m.group(4), "seed": int(m.group(5))}


def _within(path: pathlib.Path, base: pathlib.Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def safe_path(p: str | pathlib.Path) -> pathlib.Path:
    """Absolute path that resolves outside every PROTECTED directory (the fork, $EUEVAL_PROBLY_BENCH, runs_dcic, ood_dcic)."""
    p = pathlib.Path(p)
    if not p.is_absolute():
        raise SystemExit(f"refusing relative path {p}: absolute paths only (the fork's default run dirs live inside "
                         "the read-only archive and are named after the UTC date)")
    r = p.resolve()
    for prot in PROTECTED:
        pr = prot.resolve()
        if r == pr or _within(r, pr):
            raise SystemExit(f"refusing to write inside {pr}: {r}")
    return r


def check_root(root: str | pathlib.Path, mode: str) -> pathlib.Path:
    r = safe_path(root)
    if r.parent != REB:
        raise SystemExit(f"--root must be a directory directly under {REB}, got {r}")
    if r.name not in ROOT_POLICY[mode]:
        raise SystemExit(f"--labels {mode} may only write to {ROOT_POLICY[mode]}, got {r.name}")
    return r


def check_cell(ds: str, seed: int) -> None:
    if ds not in REAL or int(seed) not in SEEDS:
        raise SystemExit(f"D2 covers the 8 real DCIC datasets x seeds 1-3, got {ds} seed {seed}")


def require_env() -> None:
    """The fork must stay read-only: no __pycache__ written into it, no git index refresh."""
    if not sys.dont_write_bytecode:
        raise SystemExit("set PYTHONDONTWRITEBYTECODE=1: importing the fork must not write __pycache__ into it")
    if os.environ.get("GIT_OPTIONAL_LOCKS") != "0":
        raise SystemExit("set GIT_OPTIONAL_LOCKS=0: the fork's git calls must not refresh its index")


def fp32_only() -> None:
    """FP32 convolutions and matmuls: the archived runs ran on V100 GPUs, which have no TF32, while A100 GPUs use it."""
    import torch  # noqa: PLC0415
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


def fork_commit() -> str:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ARCHIVE), "rev-parse", "--short", "HEAD"],  # noqa: S603, S607
                       capture_output=True, text=True, check=False, env=env)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def env_info() -> dict:
    info = {"python": platform.python_version(), "host": socket.gethostname(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "fork_archive": str(ARCHIVE),
            "fork_commit": fork_commit(), "wrapper_sha256": sha256_file(pathlib.Path(__file__)),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with contextlib.suppress(Exception):
        import torch  # noqa: PLC0415
        info.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                     "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                     "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)})
    return info


def write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def write_yaml(path: pathlib.Path, obj) -> None:
    import yaml  # noqa: PLC0415
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(obj, sort_keys=True))
    os.replace(tmp, path)


def dict_diff(a, b, prefix: str = "") -> dict:
    """Leaf-level differences between two nested dicts: {dotted.key: (a, b)}."""
    out = {}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            out.update(dict_diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{prefix}.{k}" if prefix else str(k)))
    elif a != b or type(a) is not type(b):
        out[prefix or "<root>"] = (a, b)
    return out


def assert_same(what: str, got, want) -> None:
    d = dict_diff(got, want)
    if d:
        raise SystemExit(f"HYPERPARAMETER MISMATCH ({what}) vs the archived soft run: "
                         + "; ".join(f"{k}: run {v[0]!r} != archived {v[1]!r}" for k, v in list(d.items())[:12]))


# ================================================================================================ comparators
def oracle_dir(ds: str, seed: int) -> pathlib.Path:
    return RUNS_ARCHIVE / f"20260504_main_oracle_{ds}_seed{seed}"


def paper_posthoc_dir(label: str, ds: str, seed: int) -> pathlib.Path:
    return REB / "runs_dcic" / f"20260906_bench_{label}_{ds}_seed{seed}"


def _newest(method: str, ds: str, seed: int, required: str) -> str | None:
    cands = [c.name for c in sorted(RUNS_ARCHIVE.glob(f"*_main_{method}_{ds}_seed{seed}")) if (c / required).exists()]
    return cands[-1] if cands else None


def comparators(method: str, ds: str, seed: int) -> dict:
    """The archived annotator-distribution runs a (method, dataset, seed) cell is paired with, re-derived with the
    selection rules of the paper's views (COMPARATOR_TABLE)."""
    check_cell(ds, seed)
    if method == "basecls":
        want = f"20260504_main_basecls_{ds}_seed{seed}"
        got = _newest("basecls", ds, seed, "classifier.pth")
        if got != want:
            raise SystemExit(f"archive changed: newest basecls with classifier.pth is {got}, expected {want}")
        return {"hparams": want, "regret_paper": None, "ood_paper": None, "log": None, "code_matched_regret": None}
    if method in POSTHOC:
        base = comparators("basecls", ds, seed)["hparams"]
        p = paper_posthoc_dir(method, ds, seed)
        return {"hparams": None, "basecls": base, "regret_paper": str(p), "ood_paper": str(p / "views.json"),
                "log": None, "code_matched_regret": True}
    if method not in ("mc_dropout",) + FROM_SCRATCH:
        raise SystemExit(f"no comparator rule for {method}")
    reg_date, ood_date, jt = COMPARATOR_TABLE[(method, ds, str(seed))]
    regret, hp = f"{reg_date}_main_{method}_{ds}_seed{seed}", f"{ood_date}_main_{method}_{ds}_seed{seed}"
    got_reg, got_hp = _newest(method, ds, seed, "decomposition_cross_entropy.npz"), _newest(method, ds, seed, "method.pth")
    if (got_reg, got_hp) != (regret, hp):
        raise SystemExit(f"archive changed for {method} {ds} seed{seed}: regret {got_reg} (expected {regret}), "
                         f"method.pth {got_hp} (expected {hp})")
    return {"hparams": hp, "regret_paper": regret, "ood_paper": str(REB / "ood_dcic" / f"{hp}.json"),
            "log": f"neurips2026_dcic_{jt}.log", "code_matched_regret": regret == hp}


# ================================================================================================ archived logs
EPOCH_RE = re.compile(r"^(?:member (\d+)/(\d+) )?epoch (\d+)/(\d+): train_loss=(\S+)(?: val_loss=(\S+))?"
                      r"(?: train_acc=\S+ val_acc=\S+)? lr=([0-9.]+)$")


def parse_epoch_lines(lines) -> list[dict]:
    out = []
    for ln in lines:
        m = EPOCH_RE.match(ln.strip())
        if m:
            out.append({"member": int(m.group(1) or 1), "members": int(m.group(2) or 1), "epoch": int(m.group(3)),
                        "epochs": int(m.group(4)), "train_loss": float(m.group(5)),
                        "val_loss": float(m.group(6)) if m.group(6) is not None else None, "lr": m.group(7)})
    return out


def epoch_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n_lines": 0}
    members = sorted({r["members"] for r in rows})
    epochs = sorted({r["epochs"] for r in rows})
    first = [r for r in rows if r["epoch"] == 1]
    return {"n_lines": len(rows), "members": members, "epochs": epochs,
            "lr_epoch1": sorted({r["lr"] for r in first}), "val_tracking": all(r["val_loss"] is not None for r in rows),
            "epoch1": [(r["member"], r["train_loss"], r["val_loss"]) for r in first],
            "best_val": {m: min((r["val_loss"] for r in rows if r["member"] == m and r["val_loss"] is not None),
                                default=None) for m in sorted({r["member"] for r in rows})}}


def archived_fit_log(log_path: pathlib.Path, run: str) -> dict:
    """Epoch lines of the fit that wrote <run>/method.pth, from the archived SLURM training log."""
    lines = log_path.read_text(errors="replace").splitlines()
    ends = [i for i, ln in enumerate(lines)
            if "method handle written to" in ln and ln.rstrip().endswith(f"/{run}/method.pth")]
    if len(ends) != 1:
        raise SystemExit(f"{log_path.name}: expected exactly one 'method handle written to .../{run}/method.pth', "
                         f"found {len(ends)}")
    starts = [i for i, ln in enumerate(lines[:ends[0]]) if ln.strip() == "===== fit_uncertainty ====="]
    rows = parse_epoch_lines(lines[(starts[-1] if starts else 0):ends[0]])
    return {"log": str(log_path), **epoch_stats(rows), "_rows": rows}


def training_log_stats(path: pathlib.Path) -> dict:
    rows = list(csv.DictReader(path.open()))
    if not rows:
        return {"rows": 0}
    val = [float(r["val_loss"]) for r in rows]
    best = val.index(min(val))  # first minimum = the fork's strict '<' bookkeeping (train_classifier.py:625)
    return {"rows": len(rows), "best_epoch": best, "best_val_loss": val[best],
            "epoch0_train_loss": float(rows[0]["train_loss"]), "epoch0_val_loss": val[0], "_val": val}


def load_handle_meta(path: pathlib.Path) -> dict:
    """Configs saved inside an archived handle (asdict(handle), e.g. ensemble.py:344-351); weights are not kept."""
    import torch  # noqa: PLC0415
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001  (non-zip legacy files cannot be mmapped)
        blob = torch.load(path, map_location="cpu", weights_only=False)
    meta = {k: blob.get(k) for k in ("method_config", "dataset_config", "seed", "member_seeds", "head_factory_args")}
    del blob
    return meta


# ================================================================================================ label patch
_BENCH: dict = {}


def bench_parse(dcic_name: str, data_root: pathlib.Path):
    """The native methods' labels, the same logic as dcic_bench.py::_parse_annotations: image paths in
    first-appearance order, float64 vote fractions over str-sorted classes, argmax."""
    import numpy as np  # noqa: PLC0415
    key = (dcic_name, str(pathlib.Path(data_root).resolve()))
    if key not in _BENCH:
        with (pathlib.Path(data_root) / dcic_name / "annotations.json").open() as f:
            annotations = json.load(f)
        image_labels: dict[str, list] = {}
        for entry in annotations:
            for a in entry["annotations"]:
                image_labels.setdefault(a["image_path"], []).append(a["class_label"])
        paths = list(image_labels)
        uniq = sorted({lab for labs in image_labels.values() for lab in labs}, key=str)
        mapping = {lab: i for i, lab in enumerate(uniq)}
        targets = np.zeros((len(paths), len(uniq)), dtype=np.float64)
        for i, p in enumerate(paths):
            for lab in image_labels[p]:
                targets[i, mapping[lab]] += 1
        targets /= targets.sum(axis=1, keepdims=True)
        _BENCH[key] = (paths, targets, targets.argmax(axis=1).astype(np.int64), uniq)
    return _BENCH[key]


class _FirstBatchHasher:
    """Stands in for a train DataLoader: same iterator, same timing; records sha1 of the first batches of epoch 1.

    Reading tensor bytes consumes no random numbers, so batch order and flip draws are untouched. The digests let a hard run
    be checked against the soft control of the same cell (identical inputs, different targets)."""

    def __init__(self, loader, sink: dict, k: int = N_HASHED_BATCHES) -> None:
        self._loader, self._sink, self._k, self._used = loader, sink, k, False

    def __iter__(self):
        it = iter(self._loader)
        if self._used:
            return it
        self._used = True
        return self._hashing(it)

    def _hashing(self, it):
        for j, batch in enumerate(it):
            if j < self._k:
                x, y = batch
                self._sink["x"].append(hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest()[:16])  # noqa: S324
                self._sink["y"].append(hashlib.sha1(y.detach().cpu().numpy().tobytes()).hexdigest()[:16])  # noqa: S324
            yield batch

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class LabelLedger:
    """Applies the label mode to every _DeterministicDCIC built in this process and records what it did."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.datasets: dict[str, dict] = {}
        self.providers: list[dict] = []
        self.batch_hashes = {"x": [], "y": []}
        self.n_loaders = 0

    def apply(self, loader, dcic_name: str, data_root) -> None:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        paths, frac, hard, classes = bench_parse(dcic_name, pathlib.Path(data_root))
        if list(loader.image_paths) != paths:
            raise AssertionError(f"{dcic_name}: the fork loader's row order differs from the benchmark's parse")
        fork_classes = [lab for lab, _ in sorted(loader.label_mappings.items(), key=lambda kv: kv[1])]
        if fork_classes != classes or int(loader.num_classes) != len(classes):
            raise AssertionError(f"{dcic_name}: class order differs: fork {fork_classes} vs benchmark {classes}")
        k, n = len(classes), len(paths)
        changed, tied = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        new = []
        for i, path in enumerate(paths):
            votes = loader._wrapped.image_labels[path]  # noqa: SLF001  (dcic.py:188-190)
            counts = np.bincount(np.asarray([loader.label_mappings[v] for v in votes], dtype=np.int64), minlength=k)
            top = int(np.argmax(counts))  # first maximum
            soft = loader.targets[i]
            s = soft.detach().cpu().numpy().astype(np.float64)
            if top != int(np.argmax(soft.detach().cpu().numpy())) or top != int(hard[i]):
                raise AssertionError(f"{dcic_name} row {i}: argmax of counts {top}, of the fork's soft row "
                                     f"{int(np.argmax(s))}, benchmark {int(hard[i])}")
            if not (np.allclose(frac[i], counts / counts.sum(), rtol=0.0, atol=1e-12)
                    and np.allclose(s, counts / counts.sum(), rtol=0.0, atol=1e-6)):
                raise AssertionError(f"{dcic_name} row {i}: vote histogram mismatch")
            changed[i] = counts[top] != counts.sum()          # not unanimous: one-hot differs from the soft row
            tied[i] = int((counts == counts[top]).sum()) > 1  # several classes share the top count
            if self.mode == "hard":
                onehot = torch.zeros_like(soft)
                onehot[top] = 1.0
                new.append(onehot)
        if self.mode == "hard":
            loader.targets = new  # _DeterministicDCIC.__getitem__ returns self.targets[index] (dcic.py:212-216)
            for i in range(n):
                t = loader.targets[i]
                if int(torch.count_nonzero(t)) != 1 or int(torch.argmax(t)) != int(hard[i]) or float(t.max()) != 1.0:
                    raise AssertionError(f"{dcic_name} row {i}: target is not one-hot at the majority class")
        loader._lbl_mode = self.mode  # noqa: SLF001
        self.datasets[dcic_name] = {"changed": changed, "tied": tied, "hard": hard, "n": n, "classes": classes}
        self.n_loaders += 1

    def record_provider(self, prov, dcic_name: str, indices, *, train: bool, augment: bool, batch_size: int,
                        num_workers: int) -> None:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        sub = prov.dataloader.dataset  # torch Subset (dcic.py:396)
        base = sub.dataset
        if getattr(base, "_lbl_mode", None) != self.mode:
            raise AssertionError("a provider was built from a loader the label patch did not see")
        idx = np.asarray(list(indices), dtype=np.int64)
        if not np.array_equal(np.asarray(sub.indices, dtype=np.int64), idx):
            raise AssertionError("provider indices differ from the requested slice")
        d = self.datasets[dcic_name]
        for i in idx:  # the targets this provider will yield, row by row
            t = base.targets[int(i)]
            if self.mode == "hard":
                if int(torch.count_nonzero(t)) != 1 or int(torch.argmax(t)) != int(d["hard"][i]):
                    raise AssertionError(f"provider row {int(i)} is not the one-hot majority label")
            elif d["changed"][i] and int(torch.count_nonzero(t)) == 1:
                raise AssertionError(f"soft mode: provider row {int(i)} lost its vote distribution")
        split = "train" if (train and augment) else ("val" if not augment else "train_noaug")
        self.providers.append({
            "dataset": dcic_name, "split": split, "train": bool(train), "augment": bool(augment),
            "shuffle": bool(train and augment), "n": int(len(idx)), "batch_size": int(batch_size),
            "num_workers": int(num_workers), "indices_sha1": hashlib.sha1(idx.tobytes()).hexdigest()[:16],  # noqa: S324
            "n_target_changed": int(d["changed"][idx].sum()), "n_tied_majority": int(d["tied"][idx].sum()),
            "n_tied_and_changed": int((d["changed"] & d["tied"])[idx].sum())})
        if train and augment and not isinstance(prov.dataloader, _FirstBatchHasher):
            prov.dataloader = _FirstBatchHasher(prov.dataloader, self.batch_hashes)

    def assert_fired(self, dcic_name: str) -> None:
        splits = sorted(p["split"] for p in self.providers if p["dataset"] == dcic_name)
        if splits != ["train", "val"] or any(p["n"] == 0 for p in self.providers):
            raise SystemExit(f"label patch saw providers {splits} for {dcic_name}; expected exactly train + val")

    def summary(self) -> dict:
        tot = {name: {"n_images": int(d["n"]), "n_target_changed": int(d["changed"].sum()),
                      "n_tied_majority": int(d["tied"].sum()), "classes": [str(c) for c in d["classes"]]}
               for name, d in self.datasets.items()}
        return {"providers": self.providers, "dataset_totals": tot, "n_loaders_patched": self.n_loaders,
                "first_train_batches_sha1": self.batch_hashes}


def install_label_patch(mode: str) -> LabelLedger:
    """Wraps dcic._build_loader / dcic._make_provider (module globals resolved at call time: dcic.py:388, :442, :471,
    :500, :505-522; train_classifier.py:505-508 and fit_uncertainty.py:577-579 import the builders at call time)."""
    from experiments.epistemic_eval.datasets import dcic  # noqa: PLC0415
    ledger = LabelLedger(mode)
    orig_build, orig_make = dcic._build_loader, dcic._make_provider  # noqa: SLF001

    def _build_loader(dataset_name, data_root, transform):
        loader = orig_build(dataset_name, data_root, transform)
        ledger.apply(loader, dataset_name, data_root)
        return loader

    def _make_provider(dataset_name, data_root, indices, *, train, augment, batch_size, num_workers):
        prov = orig_make(dataset_name, data_root, indices, train=train, augment=augment, batch_size=batch_size,
                         num_workers=num_workers)
        ledger.record_provider(prov, dataset_name, indices, train=train, augment=augment, batch_size=batch_size,
                               num_workers=num_workers)
        return prov

    dcic._build_loader = _build_loader  # noqa: SLF001
    dcic._make_provider = _make_provider  # noqa: SLF001
    return ledger


class _Tee:
    def __init__(self, a, b) -> None:
        self.a, self.b = a, b

    def write(self, s: str) -> int:
        self.a.write(s)
        self.b.write(s)
        return len(s)

    def flush(self) -> None:
        self.a.flush()
        self.b.flush()

    def __getattr__(self, name):
        return getattr(self.a, name)


@contextlib.contextmanager
def tee_stdout(path: pathlib.Path):
    with path.open("a") as f, contextlib.redirect_stdout(_Tee(sys.stdout, f)):
        yield


# ================================================================================================ hyperparameter guards
class BaseclsGuard:
    """basecls: the archived config.yaml is passed as --config; train_classifier's own parser is checked against it."""

    def __init__(self, ds: str, seed: int, nw_override: int | None) -> None:
        import yaml  # noqa: PLC0415
        from experiments.epistemic_eval.methods._base import hash_config  # noqa: PLC0415
        self.comp = comparators("basecls", ds, seed)
        self.dir = RUNS_ARCHIVE / self.comp["hparams"]
        if int(self.dir.name.rsplit("seed", 1)[1]) != int(seed):
            raise SystemExit("seed mismatch with the archived basecls")
        self.archived = yaml.safe_load((self.dir / "config.yaml").read_text())
        self.archived_hash = (self.dir / "classifier.config_hash").read_text().strip()
        if hash_config(self.archived) != self.archived_hash:  # train_classifier.py:512, :663
            raise SystemExit(f"{self.dir.name}/config.yaml does not hash to its classifier.config_hash")
        tr = self.archived["training"]
        if str(tr["optimizer"]) != "adamw" or str(tr.get("schedule", "cosine")) != "cosine":
            raise SystemExit("archived basecls recipe is not adamw + cosine")
        self.log = training_log_stats(self.dir / "training_log.csv")
        epochs, patience = int(tr["epochs"]), int(tr.get("patience", 10))
        if not (self.log["rows"] == epochs or self.log["rows"] - 1 - self.log["best_epoch"] == patience):
            raise SystemExit(f"{self.dir.name}/training_log.csv ({self.log['rows']} epochs, best {self.log['best_epoch']}) "
                             f"is inconsistent with epochs={epochs}, patience={patience}")
        self.archived_nw = int(tr.get("num_workers", 0))
        self.nw = self.archived_nw if nw_override is None else int(nw_override)
        self.expected = copy.deepcopy(self.archived)
        if self.nw != self.archived_nw:
            self.expected["training"]["num_workers"] = self.nw
        # train_classifier._read_dcic_training_hparams (:465-475), derived independently from the archived block
        self.want = {"lr": float(tr["lr"]), "weight_decay": float(tr["weight_decay"]),
                     "batch_size": int(tr["batch_size"]), "epochs": epochs, "patience": patience,
                     "val_fraction": float(tr.get("val_fraction", 0.1)), "num_workers": self.nw,
                     "schedule": str(tr.get("schedule", "cosine")),
                     "horizontal_flip": bool(tr.get("augmentation", {}).get("horizontal_flip", True))}
        self.calls: list[dict] = []
        head = FORK_CFG / "datasets" / f"{ds}.yaml"
        self.head_diff = dict_diff(self.archived, yaml.safe_load(head.read_text())) if head.exists() else None

    def prepare(self, inputs: pathlib.Path) -> pathlib.Path:
        import yaml  # noqa: PLC0415
        f = inputs / "dataset.yaml"
        f.write_text(yaml.safe_dump(self.expected, sort_keys=True))
        assert_same("dataset.yaml round trip", yaml.safe_load(f.read_text()), self.expected)
        return f

    def install(self, tc) -> None:
        orig = tc._read_dcic_training_hparams  # noqa: SLF001

        def guarded(config):
            hp = orig(config)
            assert_same("basecls dataset config", config, self.expected)
            assert_same("basecls training hparams", hp, self.want)
            self.calls.append(dict(hp))
            print(f"[dcic_fork_labels] basecls hyperparameters equal {self.dir.name}: {hp}", flush=True)
            return hp

        tc._read_dcic_training_hparams = guarded  # noqa: SLF001  (looked up at call time, train_classifier.py:522)

    def assert_ran(self) -> None:
        if len(self.calls) != 1:
            raise SystemExit(f"basecls hyperparameter guard ran {len(self.calls)} times (expected 1)")

    def record(self) -> dict:
        return {"comparator": self.comp, "archived_dir": str(self.dir), "archived_config_hash": self.archived_hash,
                "effective": self.calls[-1] if self.calls else None, "expected": self.want,
                "archived_training_log": {k: v for k, v in self.log.items() if not k.startswith("_")},
                "num_workers": {"used": self.nw, "archived": self.archived_nw},
                "archived_vs_head_yaml": {k: list(v) for k, v in (self.head_diff or {}).items()}}


class FitGuard:
    """ensemble / evidential / ddu / mc_dropout: the archived method + dataset blocks are passed as YAMLs; the
    method module's fit() is checked against the archived handle's effective method_config before it trains."""

    def __init__(self, method: str, ds: str, seed: int, nw_override: int | None) -> None:
        import yaml  # noqa: PLC0415
        from experiments.epistemic_eval.methods._base import derive_member_seed  # noqa: PLC0415
        self.method, self.seed = method, int(seed)
        self.comp = comparators(method, ds, seed)
        self.dir = RUNS_ARCHIVE / self.comp["hparams"]
        merged = yaml.safe_load((self.dir / "config.yaml").read_text())  # fit_uncertainty.py:661-662
        self.M, self.D = merged["method"], merged["dataset"]
        if (int(merged["seed"]), self.M["name"], self.D["name"]) != (self.seed, method, ds):
            raise SystemExit(f"{self.dir.name}/config.yaml is not {method} {ds} seed{seed}")
        self.eff = dict(self.M)  # fit_uncertainty.py:502-517 (+ :638-639 for mc_dropout)
        self.eff.update(dict(self.D.get("training", {}).get("method_overrides", {}) or {}))
        if method == "mc_dropout":
            self.eff["epochs"] = 0
        h = load_handle_meta(self.dir / "method.pth")
        assert_same("archived handle method_config vs its config.yaml", h["method_config"], self.eff)
        assert_same("archived handle dataset_config vs its config.yaml", h["dataset_config"], self.D)
        if int(h["seed"]) != self.seed:
            raise SystemExit("archived handle seed differs")
        if method == "ensemble":
            want_seeds = [derive_member_seed(self.seed, i) for i in range(int(self.eff["n_members"]))]
            if list(h["member_seeds"]) != want_seeds:
                raise SystemExit(f"archived member seeds {h['member_seeds']} != derived {want_seeds}")
        self.log = None
        if method != "mc_dropout":
            self.log = archived_fit_log(LOGS_ARCHIVE / self.comp["log"], self.dir.name)
            members = int(self.eff.get("n_members", 1)) if method == "ensemble" else 1
            want = {"epochs": [int(self.eff["epochs"])], "members": [members],
                    "lr_epoch1": [f"{float(self.eff['lr']):.4f}"], "val_tracking": True,
                    "n_lines": int(self.eff["epochs"]) * members}
            assert_same(f"archived training log {self.comp['log']}", {k: self.log[k] for k in want}, want)
        tr = self.D.get("training", {}) or {}
        self.archived_nw = int(tr.get("num_workers", 0))
        self.nw = self.archived_nw if nw_override is None else int(nw_override)
        self.expD = copy.deepcopy(self.D)
        if self.nw != self.archived_nw:
            self.expD["training"]["num_workers"] = self.nw
        self.calls: list[dict] = []
        heads = {"method": FORK_CFG / "methods" / f"{method}.yaml", "dataset": FORK_CFG / "datasets" / f"{ds}.yaml"}
        self.head_diff = {}
        for k, p in heads.items():
            if p.exists():
                self.head_diff.update({f"{k}.{kk}": list(v) for kk, v in
                                       dict_diff(self.M if k == "method" else self.D, yaml.safe_load(p.read_text())).items()})

    def prepare(self, inputs: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
        import yaml  # noqa: PLC0415
        fm, fd = inputs / "method.yaml", inputs / "dataset.yaml"
        fm.write_text(yaml.safe_dump(self.M, sort_keys=True))
        fd.write_text(yaml.safe_dump(self.expD, sort_keys=True))
        assert_same("method.yaml round trip", yaml.safe_load(fm.read_text()), self.M)
        assert_same("dataset.yaml round trip", yaml.safe_load(fd.read_text()), self.expD)
        return fm, fd

    def install(self) -> None:
        import importlib  # noqa: PLC0415
        mod = importlib.import_module(self.M["method_module"])  # the object fit_uncertainty.py:499 gets back
        orig = mod.fit

        def guarded(**kw):
            assert_same(f"{self.method} effective method_config", kw["method_config"], self.eff)
            assert_same(f"{self.method} dataset_config", kw["dataset_config"], self.expD)
            if int(kw["seed"]) != self.seed:
                raise SystemExit(f"seed {kw['seed']} != archived {self.seed}")
            if self.method in FROM_SCRATCH and kw.get("val_data_provider") is None:
                raise SystemExit("no validation provider: best-val-loss selection would be off (archived runs had it)")
            self.calls.append({"method_config": dict(kw["method_config"]), "seed": int(kw["seed"])})
            print(f"[dcic_fork_labels] {self.method} hyperparameters equal {self.dir.name}", flush=True)
            return orig(**kw)

        mod.fit = guarded  # fit_uncertainty.py:652 calls method_module.fit(**fit_kwargs)

    def assert_ran(self) -> None:
        if len(self.calls) != 1:
            raise SystemExit(f"{self.method} hyperparameter guard ran {len(self.calls)} times (expected 1)")

    def record(self) -> dict:
        keys = ("epochs", "lr", "momentum", "nesterov", "weight_decay", "optimizer", "n_members", "seed_strategy",
                "head_dropout_p", "classifier_dropout_p", "sn_coeff", "kl_lambda", "n_samples", "output_schema")
        tr = self.expD.get("training", {}) or {}
        return {"comparator": self.comp, "archived_dir": str(self.dir),
                "effective_method_config": {k: self.eff.get(k, "<absent>") for k in keys},
                "optimizer_effective": str(self.eff.get("optimizer", "sgd")),
                "data": {"batch_size": tr.get("batch_size"), "val_fraction": tr.get("val_fraction", 0.1),
                         "num_workers": self.nw, "archived_num_workers": self.archived_nw},
                "archived_training_log": {k: v for k, v in (self.log or {}).items() if not k.startswith("_")},
                "archived_vs_head_yaml": self.head_diff}


# ================================================================================================ run-dir helpers
def view_dir(a, method: str | None = None) -> tuple[pathlib.Path, pathlib.Path]:
    root = check_root(a.root, a.labels)
    check_cell(a.dataset, a.seed)
    return root, root / run_name(a.tag, method or a.method, a.labels, a.dataset, a.seed)


def read_labels(rd: pathlib.Path) -> dict | None:
    f = rd / "labels.json"
    return json.loads(f.read_text()) if f.exists() else None


def require_trained_base(root: pathlib.Path, a) -> pathlib.Path:
    base = root / run_name(a.tag, "basecls", a.labels, a.dataset, a.seed)
    lab = read_labels(base)
    if not (lab and lab.get("stage") == "trained" and lab.get("train_labels") == a.labels
            and (base / "classifier.pth").exists()):
        raise SystemExit(f"no trained {a.labels} basecls at {base}")
    return base


def augment_config(path: pathlib.Path, mode: str, extra: dict) -> None:
    """Top-level keys only: the fork's stages read 'method', 'dataset' and 'seed' (compute_decomposition.py:149-168,
    compute_metrics.py:180-195, extract_uncertainties.py:236-264); the view inventory reads train_labels."""
    import yaml  # noqa: PLC0415
    cfg = yaml.safe_load(path.read_text())
    cfg.update({"train_labels": mode, "val_labels": mode, "built_by": BUILT_BY, **extra})
    write_yaml(path, cfg)


# ================================================================================================ train
def cmd_train(a) -> int:
    require_env()
    check_tag(a.tag)
    root, rd = view_dir(a)
    method, mode, ds, seed = a.method, a.labels, a.dataset, int(a.seed)
    weights = rd / ("classifier.pth" if method == "basecls" else "method.pth")
    lab = read_labels(rd)
    if lab is not None:
        if lab.get("stage") == "trained" and lab.get("train_labels") == mode and weights.exists():
            print(f"[train] {rd.name}: already trained, skip", flush=True)
            return 0
        raise SystemExit(f"{rd}: labels.json exists but is not a finished {mode} training; inspect it")
    if weights.exists() or (rd / "predictions.npz").exists():
        raise SystemExit(f"{rd}: weights or predictions exist without labels.json (an earlier attempt died after "
                         "training); inspect it and delete the directory to retrain")
    if method == "mc_dropout" and a.num_workers is not None:
        raise SystemExit("--num-workers has no effect on mc_dropout (no training data is loaded)")
    base = require_trained_base(root, a) if method == "mc_dropout" else None
    root.mkdir(exist_ok=True)
    rd.mkdir(exist_ok=True)
    old_log = rd / "train_stdout.log"
    if old_log.exists():  # an earlier attempt died before labels.json: keep its log aside, compare reads only this one
        n = 1 + len(list(rd.glob("train_stdout.attempt*.log")))
        os.rename(old_log, rd / f"train_stdout.attempt{n}.log")
    inputs = rd / "archived_inputs"
    inputs.mkdir(exist_ok=True)
    os.chdir(ARCHIVE)  # dataset YAMLs: loader_kwargs.root = 'data', relative to the fork root
    fp32_only()
    t0 = time.time()
    ledger = install_label_patch(mode) if method != "mc_dropout" else None
    with tee_stdout(rd / "train_stdout.log"):
        print(f"[dcic_fork_labels] train {method} {ds} seed{seed} labels={mode} -> {rd}", flush=True)
        if method == "basecls":
            guard = BaseclsGuard(ds, seed, a.num_workers)
            fd = guard.prepare(inputs)
            from experiments.epistemic_eval.scripts import train_classifier as stage  # noqa: PLC0415
            guard.install(stage)
            rc = int(stage.main(["--config", str(fd), "--seed", str(seed), "--run-dir", str(rd)]))
        else:
            guard = FitGuard(method, ds, seed, a.num_workers)
            fm, fd = guard.prepare(inputs)
            from experiments.epistemic_eval.scripts import fit_uncertainty as stage  # noqa: PLC0415
            guard.install()
            argv = ["--method-config", str(fm), "--dataset-config", str(fd), "--seed", str(seed), "--run-dir", str(rd)]
            if method == "mc_dropout":
                argv += ["--classifier-state-dict-path", str(base / "classifier.pth")]
            rc = int(stage.main(argv))
    if rc != 0 or not weights.exists():
        raise SystemExit(f"fork stage returned {rc}; {weights.name} exists: {weights.exists()}")
    guard.assert_ran()
    dcic_name = None
    if ledger is not None:
        dcic_name = guard.expected["loader"]["dcic_name"] if method == "basecls" else guard.D["loader"]["dcic_name"]
        ledger.assert_fired(dcic_name)
    comp = guard.comp
    augment_config(rd / "config.yaml", mode, {"label_rule": RULE[mode], "archived_comparator": comp["hparams"]})
    payload = {"built_by": BUILT_BY, "stage": "trained", "tag": a.tag, "method": method, "dataset": ds, "seed": seed,
               "train_labels": mode, "val_labels": mode, "rule": RULE[mode], "hparams": guard.record(),
               "env": env_info(), "wall_s": round(time.time() - t0, 1)}
    if ledger is not None:
        payload["labels"] = ledger.summary()
    if base is not None:
        payload["basecls_run"] = base.name
        payload["basecls_labels"] = read_labels(base).get("labels")
    write_json(rd / "labels.json", payload)  # the completion marker of this stage, written last
    if ledger is not None:
        tr = [p for p in ledger.providers if p["split"] == "train"][0]
        va = [p for p in ledger.providers if p["split"] == "val"][0]
        print(f"[train] {rd.name}: done in {time.time() - t0:.0f}s; train n={tr['n']} changed={tr['n_target_changed']} "
              f"tied={tr['n_tied_majority']}; val n={va['n']} changed={va['n_target_changed']} "
              f"tied={va['n_tied_majority']}", flush=True)
    return 0


# ================================================================================================ posthoc
def _eval_subset_loader(ad, workers: int):
    orig = ad._subset_loader  # noqa: SLF001

    def subset_loader(dataset_key, idx, *, augment, shuffle, batch_size, generator=None, num_workers=0, hard=False):
        # evaluation loaders only (eval transform, sequential sampler): identical batches for any worker count
        if not augment and not shuffle and generator is None and not hard and int(num_workers) == 0:
            num_workers = int(workers)
        return orig(dataset_key, idx, augment=augment, shuffle=shuffle, batch_size=batch_size, generator=generator,
                    num_workers=num_workers, hard=hard)

    ad._subset_loader = subset_loader  # noqa: SLF001  (dcic_posthoc.py calls al_dcic._subset_loader)


def cmd_posthoc(a) -> int:
    require_env()
    check_tag(a.tag)
    root = check_root(a.root, a.labels)
    check_cell(a.dataset, a.seed)
    mode, ds, seed = a.labels, a.dataset, int(a.seed)
    base = require_trained_base(root, a)
    finals = {lab: root / run_name(a.tag, lab, mode, ds, seed) for lab in POSTHOC}
    todo = []
    for lab, fd in finals.items():
        got = read_labels(fd)
        if got is not None and got.get("stage") == "posthoc" and got.get("train_labels") == mode:
            print(f"[posthoc] {fd.name}: exists, skip", flush=True)
        elif fd.exists():
            raise SystemExit(f"{fd} exists but is not a finished post-hoc run; inspect it")
        else:
            todo.append(lab)
    if not todo:
        return 0
    os.chdir(ARCHIVE)
    fp32_only()
    import numpy as np  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    import al_dcic as AD  # noqa: PLC0415, N812
    import dcic_posthoc as P  # noqa: PLC0415, N812
    if P.RUNS.resolve() != RUNS_ARCHIVE or P.S != 20 or set(P.DATASETS) != set(DATASETS):
        raise SystemExit("bridge/dcic_posthoc.py differs from the paper's post-hoc protocol (RUNS, S=20, 9 datasets)")
    want_base = comparators("basecls", ds, seed)["hparams"]
    paper_meta = {}
    for lab in POSTHOC:
        pm = paper_posthoc_dir(lab, ds, seed) / "meta.json"
        if pm.exists():
            paper_meta[lab] = json.loads(pm.read_text())
            if paper_meta[lab].get("basecls_run") != want_base or int(paper_meta[lab].get("samples", -1)) != P.S:
                raise SystemExit(f"paper post-hoc run {pm.parent.name} used {paper_meta[lab].get('basecls_run')} / "
                                 f"{paper_meta[lab].get('samples')} samples, expected {want_base} / {P.S}")
    if a.eval_workers:
        _eval_subset_loader(AD, a.eval_workers)

    def newest_basecls(key: str, s: int) -> pathlib.Path:  # replaces dcic_posthoc.newest_basecls (looked up at call time)
        if (key, int(s)) != (ds, seed):
            raise AssertionError(f"post-hoc asked for basecls {key} seed{s}")
        return base

    P.newest_basecls = newest_basecls
    P.DATE = f"{a.tag}_{mode}"  # run_cell names its directory {DATE}_bench_{label}_{key}_seed{seed}
    checks: dict = {}
    if a.verify_eval_workers:
        import torch  # noqa: PLC0415
        orig_dc, orig_lp = P.dropconnect_probs, P.laplace_probs

        def zero_workers(loader):
            return torch.utils.data.DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False,
                                               num_workers=0, pin_memory=loader.pin_memory)

        def dc(model, loader, key_model, s, tag):
            out = orig_dc(model, loader, key_model, s, tag)
            if tag == f"{ds}->{ds}":
                ref = orig_dc(model, zero_workers(loader), key_model, s, tag)
                checks["dropconnect"] = {"workers": loader.num_workers, "max_abs_diff": float(np.max(np.abs(out - ref)))}
            return out

        def lp(la, loader, s, tag):
            out = orig_lp(la, loader, s, tag)
            if tag == f"{ds}->{ds}":
                ref = orig_lp(la, zero_workers(loader), s, tag)
                checks["laplace"] = {"workers": loader.num_workers, "max_abs_diff": float(np.max(np.abs(out - ref)))}
            return out

        P.dropconnect_probs, P.laplace_probs = dc, lp
    staging = root / STAGING
    staging.mkdir(exist_ok=True)
    base_labels = read_labels(base)
    base_mtime = (base / "classifier.pth").stat().st_mtime
    for lab in todo:
        t0 = time.time()
        stg = staging / f"{P.DATE}_bench_{lab}_{ds}_seed{seed}"
        if stg.exists() and any(f.stat().st_mtime < base_mtime for f in stg.iterdir()):
            raise SystemExit(f"{stg} holds files older than {base.name}/classifier.pth (a retrained base network); "
                             "delete the staging dir and resubmit")
        P.run_cell(lab, ds, seed, False, staging)  # run_cell skips the cell if stg/views.json exists
        if lab in checks:
            if checks[lab]["max_abs_diff"] > 1e-5:
                raise SystemExit(f"{lab}: eval loaders with {a.eval_workers} workers changed the samples "
                                 f"(max |diff| {checks[lab]['max_abs_diff']:.3g}); rerun with --eval-workers 0")
            print(f"[posthoc] {lab}: {a.eval_workers} vs 0 eval workers, max |diff| {checks[lab]['max_abs_diff']:.3g}",
                  flush=True)
        cfgp, vp, mp = stg / "config.yaml", stg / "views.json", stg / "meta.json"
        cfg = yaml.safe_load(cfgp.read_text())
        if (cfg["method"]["name"], cfg["dataset"]["name"], int(cfg["seed"])) != (lab, ds, seed):
            raise SystemExit(f"{stg}: config.yaml is not {lab} {ds} seed{seed}")
        augment_config(cfgp, mode, {"label_rule": RULE[mode], "basecls_run": base.name,
                                    "archived_comparator": str(paper_posthoc_dir(lab, ds, seed).name)})
        views = json.loads(vp.read_text())
        if (views.get("label"), views.get("dataset"), int(views.get("seed", -1))) != (lab, ds, seed):
            raise SystemExit(f"{vp}: label/dataset/seed differ")
        views.update({"train_labels": mode, "built_by": "bridge/dcic_posthoc.py run_cell, wrapped by " + BUILT_BY})
        write_json(vp, views)
        meta = json.loads(mp.read_text())
        if meta.get("basecls_run") != base.name:
            raise SystemExit(f"{mp}: basecls_run {meta.get('basecls_run')} != {base.name}")
        meta.update({"wrapped_by": BUILT_BY, "train_labels": mode})
        write_json(mp, meta)
        write_json(stg / "labels.json", {
            "built_by": BUILT_BY, "stage": "posthoc", "tag": a.tag, "method": lab, "dataset": ds, "seed": seed,
            "train_labels": mode, "val_labels": mode, "rule": RULE[mode], "basecls_run": base.name,
            "basecls_labels": base_labels.get("labels"), "basecls_hparams": base_labels.get("hparams"),
            "posthoc": {"code": "bridge/dcic_posthoc.py run_cell (unmodified)", "samples": P.S,
                        "laplace": "last-layer KRON, marglik prior precision, hard targets (dcic_posthoc.py:111-118)",
                        "dropconnect_p": 0.1, "eval_workers": int(a.eval_workers or 0),
                        "eval_workers_check": checks.get(lab), "paper_run": str(paper_posthoc_dir(lab, ds, seed)),
                        "paper_meta": paper_meta.get(lab)},
            "env": env_info(), "wall_s": round(time.time() - t0, 1)})
        os.rename(stg, finals[lab])  # same directory tree: atomic, and the final name appears only when complete
        print(f"[posthoc] {finals[lab].name}: done in {time.time() - t0:.0f}s", flush=True)
    return 0


# ================================================================================================ stages
def cmd_stages(a) -> int:
    require_env()
    check_tag(a.tag)
    _root, rd = view_dir(a)
    lab = read_labels(rd)
    if lab is None or lab.get("train_labels") != a.labels:
        raise SystemExit(f"{rd}: not a finished {a.labels} run (labels.json)")
    orc = oracle_dir(a.dataset, int(a.seed))
    for f in ("p_star.npz", "oracle_cross_entropy.npz", "oracle_zero_one.npz"):
        if not (orc / f).exists():
            raise SystemExit(f"oracle file missing: {orc / f}")
    os.chdir(ARCHIVE)
    fp32_only()
    from experiments.epistemic_eval.scripts import compute_decomposition, compute_metrics, extract_uncertainties  # noqa: PLC0415
    pred = rd / "predictions.npz"
    if pred.exists() and a.method not in POSTHOC:
        import numpy as np  # noqa: PLC0415
        try:
            with np.load(pred) as z:
                for k in z.files:
                    z[k]  # noqa: B018  (reads every array: a truncated zip fails here)
        except Exception as exc:  # noqa: BLE001
            bad = rd / f"predictions.corrupt{int(time.time())}.npz"
            os.rename(pred, bad)
            print(f"[stages] {rd.name}: unreadable predictions.npz ({exc!r}) moved to {bad.name}; re-extracting",
                  flush=True)
            for f in rd.glob("decomposition_*"):
                f.unlink()
    if not (rd / "predictions.npz").exists():
        if a.method in POSTHOC:
            raise SystemExit(f"{rd}: post-hoc run without predictions.npz")
        t0 = time.time()
        if int(extract_uncertainties.main(["--run", str(rd)])) != 0 or not (rd / "predictions.npz").exists():
            raise SystemExit("extract_uncertainties failed")
        print(f"[stages] {rd.name}: extracted in {time.time() - t0:.0f}s", flush=True)
    if int(compute_decomposition.main(["--run", str(rd)])) != 0:
        raise SystemExit("compute_decomposition failed")
    for loss in LOSSES:
        if int(compute_metrics.main(["--run", str(rd), "--loss", loss, "--oracle-run", str(orc)])) != 0:
            raise SystemExit(f"compute_metrics {loss} failed")
    return 0


# ================================================================================================ views
def _provider_over_factory(o, workers: int):
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    def provider_over(key, idx, n_classes_model, batch_size=32):
        """dcic_ood.provider_over unchanged except num_workers (eval transform, no shuffle: identical batches)."""
        loader = o._build_loader(o.dcic_name(key), o.DATA_ROOT, transform=o.build_transform(train=False))  # noqa: SLF001
        subset = torch.utils.data.Subset(loader, [int(i) for i in idx])
        dl = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=int(workers),
                                         pin_memory=bool(torch.cuda.is_available()))
        return o._DataLoaderProvider(dataloader=dl, n_classes=int(n_classes_model),  # noqa: SLF001
                                     indices=np.asarray(idx, dtype=np.int64), mode="full_network", feature_dim=None)

    return provider_over


def same_pass_gate(rd: pathlib.Path) -> float:
    """Post hoc: OOD and regret scores come from one forward pass (dcic_posthoc.run_cell); Spearman between the
    decomposition's E_hat and the mutual information recomputed from predictions.npz (expected 1)."""
    import numpy as np  # noqa: PLC0415
    from scipy.stats import spearmanr  # noqa: PLC0415
    e_hat = np.asarray(np.load(rd / "decomposition_cross_entropy.npz")["E_hat"], dtype=np.float64)
    lg = np.asarray(np.load(rd / "predictions.npz")["logits"], dtype=np.float64)
    lg = lg - lg.max(axis=1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(axis=1, keepdims=True)
    mean = p.mean(axis=2)
    h = lambda q: -(q * np.log(np.clip(q, 1e-12, None))).sum(axis=1)  # noqa: E731
    mi = h(mean) - np.stack([h(p[:, :, s]) for s in range(p.shape[2])], axis=1).mean(axis=1)
    return float(spearmanr(e_hat, mi).correlation)


def check_ood_protocol(ood: dict, paper: dict, ds: str) -> None:
    want = set(DATASETS) - {ds}
    if set(ood) != want:
        raise SystemExit(f"OOD sets {sorted(ood)} != the 8 other DCIC datasets {sorted(want)}")
    for k in want:
        if paper and k in paper.get("ood", {}) and int(ood[k]["n_ood"]) != int(paper["ood"][k]["n_ood"]):
            raise SystemExit(f"OOD set {k}: n_ood {ood[k]['n_ood']} != paper {paper['ood'][k]['n_ood']}")


def cmd_views(a) -> int:
    require_env()
    check_tag(a.tag)
    _root, rd = view_dir(a)
    method, mode, ds, seed = a.method, a.labels, a.dataset, int(a.seed)
    if method not in VIEWED:
        raise SystemExit(f"no views for {method}")
    lab = read_labels(rd)
    if lab is None or lab.get("train_labels") != mode or not (rd / "decomposition_cross_entropy.npz").exists():
        raise SystemExit(f"{rd}: run 'stages' first")
    vf = rd / "views.json"
    comp = comparators(method, ds, seed)
    paper_file = pathlib.Path(comp["ood_paper"])
    paper = json.loads(paper_file.read_text()) if paper_file.exists() else None
    if method in POSTHOC:
        views = json.loads(vf.read_text())  # written by dcic_posthoc.run_cell
        check_ood_protocol(views["ood"], paper, ds)
        gate = same_pass_gate(rd)
        if not gate >= GATE_MIN:
            raise SystemExit(f"{rd.name}: E_hat vs the run's own MI: Spearman {gate:.6f} < {GATE_MIN}")
        views.update({"label": method, "train_labels": mode, "dataset": ds, "seed": seed,
                      "id_gate_spearman_vs_e_hat": gate,
                      "id_gate_kind": "same forward pass: decomposition E_hat vs MI of predictions.npz",
                      "paper_views": str(paper_file) if paper else None})
        write_json(vf, views)
        print(f"[views] {rd.name}: post hoc, gate {gate:.6f}, OOD AUROC(EU) {views['ood_auroc_eu_mean']:.4f}", flush=True)
        return 0
    if vf.exists():
        v = json.loads(vf.read_text())
        if v.get("train_labels") == mode and (v.get("id_gate_spearman_vs_e_hat") or 0) >= gate_min(method):
            print(f"[views] {rd.name}: views.json exists, skip", flush=True)
            return 0
    os.chdir(ARCHIVE)
    fp32_only()
    import dcic_ood as O  # noqa: PLC0415, N812
    if O.ARCHIVE.resolve() != ARCHIVE or O.DATASETS != DATASETS:
        raise SystemExit("bridge/dcic_ood.py points at another archive or dataset list")

    def newest_run(m: str, key: str, s: int):  # replaces dcic_ood.newest_run (looked up at call time by run_one)
        return rd if (m, key, int(s)) == (method, ds, seed) and (rd / "method.pth").exists() else None

    O.newest_run = newest_run
    if a.eval_workers:
        O.provider_over = _provider_over_factory(O, a.eval_workers)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="dcicfl_ood_") as tmp:  # run_one writes <out_dir>/<run>.json; never ood_dcic/
        rec = O.run_one(method, ds, seed, pathlib.Path(tmp), False)
    if rec is None or rec.get("run") != rd.name:
        raise SystemExit(f"dcic_ood.run_one did not score {rd.name}")
    gate = rec.get("id_gate_spearman_vs_archived_e_hat")
    if gate is None or not gate >= gate_min(method):
        raise SystemExit(f"{rd.name}: OOD pass vs the run's own decomposition E_hat: Spearman {gate} < {gate_min(method)}")
    check_ood_protocol(rec["ood"], paper, ds)
    if paper and (int(paper["n_id"]), int(paper["n_samples"])) != (int(rec["n_id"]), int(rec["n_samples"])):
        raise SystemExit(f"n_id/n_samples {rec['n_id']}/{rec['n_samples']} != paper {paper['n_id']}/{paper['n_samples']}")
    views = {"label": method, "train_labels": mode, "dataset": ds, "seed": seed, "run": rd.name,
             "ood": rec["ood"], "ood_auroc_eu_mean": rec["auroc_eu_mean"], "ood_auroc_tu_mean": rec["auroc_tu_mean"],
             "id_gate_spearman_vs_e_hat": gate, "id_gate_kind": "separate OOD pass vs the regret view's E_hat",
             "n_id": rec["n_id"], "n_samples": rec["n_samples"], "schema": rec["schema"], "eu_id_mean": rec["eu_id_mean"],
             "ood_protocol": "bridge/dcic_ood.py run_one (unmodified): full seed-matched test folds of the other 8 DCIC "
                             "datasets incl. dcic_synthetic, torch.manual_seed(1000*seed+17) per fold",
             "eval_workers": int(a.eval_workers or 0), "paper_ood": str(paper_file) if paper else None,
             "built_by": BUILT_BY, "wall_s": round(time.time() - t0, 1)}
    write_json(vf, views)
    print(f"[views] {rd.name}: gate {gate:.6f}, OOD AUROC(EU) {views['ood_auroc_eu_mean']:.4f} "
          f"(paper soft run {paper['auroc_eu_mean'] if paper else float('nan'):.4f}), {time.time() - t0:.0f}s", flush=True)
    return 0


# ================================================================================================ compare
def _log_rows_of_run(rd: pathlib.Path) -> list[dict]:
    f = rd / "train_stdout.log"
    return parse_epoch_lines(f.read_text().splitlines()) if f.exists() else []


def cmd_compare(a) -> int:
    """Differences of this run to the archived annotator-distribution run (and, for hard runs, the first training
    batches compared with those of the soft control). Informational; the SLURM script does not fail on it."""
    require_env()
    check_tag(a.tag)
    root, rd = view_dir(a)
    method, mode, ds, seed = a.method, a.labels, a.dataset, int(a.seed)
    comp = comparators(method, ds, seed)
    orc = oracle_dir(ds, seed)
    os.chdir(ARCHIVE)
    import notion_views_v2 as NV  # noqa: PLC0415, N812
    out: dict = {"run": rd.name, "train_labels": mode, "comparator": comp, "regret": {}, "notes": []}
    old_dir = pathlib.Path(comp["regret_paper"]) if method in POSTHOC else RUNS_ARCHIVE / comp["regret_paper"]
    new_v, old_v = NV.run_views(rd, orc), NV.run_views(old_dir, orc)
    for loss in ("cross_entropy", "zero_one", "brier"):
        out["regret"][loss] = {c: {"run": new_v[loss][c], "archived": old_v[loss][c], "diff": new_v[loss][c] - old_v[loss][c]}
                               for c in ("naurec_sel_E", "aurec_sel_E", "mean_regret", "accuracy")
                               if c in new_v.get(loss, {}) and c in old_v.get(loss, {})}
    if not comp.get("code_matched_regret", True):
        out["notes"].append(f"regret comparator {comp['regret_paper']} predates the val-tracking fix; the code-matched "
                            f"soft run is {comp['hparams']} (OOD only)")
    views = json.loads((rd / "views.json").read_text())
    paper_file = pathlib.Path(comp["ood_paper"])
    if paper_file.exists():
        p = json.loads(paper_file.read_text())
        old_ood = p.get("auroc_eu_mean", p.get("ood_auroc_eu_mean"))
        out["ood_auroc_eu_mean"] = {"run": views["ood_auroc_eu_mean"], "archived": old_ood,
                                    "diff": views["ood_auroc_eu_mean"] - old_ood}
    lab = read_labels(rd) or {}
    if method in FROM_SCRATCH:
        arch = archived_fit_log(LOGS_ARCHIVE / comp["log"], comp["hparams"])["_rows"]
        new = _log_rows_of_run(rd)
        pair = {(r["member"], r["epoch"]): r for r in arch}
        d_val = [abs(r["val_loss"] - pair[(r["member"], r["epoch"])]["val_loss"]) for r in new
                 if (r["member"], r["epoch"]) in pair and r["val_loss"] is not None]
        out["training_log"] = {"epochs_compared": len(d_val), "max_abs_diff_val_loss": max(d_val, default=None),
                               "epoch1_run": [(r["member"], r["train_loss"], r["val_loss"]) for r in new if r["epoch"] == 1],
                               "epoch1_archived": [(r["member"], r["train_loss"], r["val_loss"]) for r in arch if r["epoch"] == 1]}
    if method in ("mc_dropout",) + POSTHOC:
        bdir = root / run_name(a.tag, "basecls", mode, ds, seed)
        new_t = training_log_stats(bdir / "training_log.csv")
        old_t = training_log_stats(RUNS_ARCHIVE / comparators("basecls", ds, seed)["hparams"] / "training_log.csv")
        n = min(len(new_t["_val"]), len(old_t["_val"]))
        out["basecls_training_log"] = {
            "run": {k: v for k, v in new_t.items() if not k.startswith("_")},
            "archived": {k: v for k, v in old_t.items() if not k.startswith("_")},
            "max_abs_diff_val_loss_common_epochs": max((abs(new_t["_val"][i] - old_t["_val"][i]) for i in range(n)), default=None)}
        lab = read_labels(bdir) or {}
    if mode == "hard":  # pairing evidence: the soft control of the same cell saw the same first input batches
        ctl = REB / "runs_dcic_labels_control" / run_name(a.tag, "basecls" if method in ("mc_dropout",) + POSTHOC
                                                          else method, "soft", ds, seed)
        ctl_lab = read_labels(ctl)
        if ctl_lab and lab.get("labels"):
            hx = lab["labels"]["first_train_batches_sha1"]["x"]
            cx = ctl_lab["labels"]["first_train_batches_sha1"]["x"]
            out["pairing_with_soft_control"] = {"control": ctl.name, "same_first_input_batches": hx == cx and bool(hx)}
    write_json(rd / "compare_archived.json", out)
    for loss, cols in out["regret"].items():
        c = cols.get("naurec_sel_E")
        if c:
            print(f"[compare] {rd.name} {loss:13s} n-AuReC {c['run']:.4f} vs archived soft {c['archived']:.4f} "
                  f"(diff {c['diff']:+.4f}); accuracy {cols['accuracy']['run']:.4f} vs {cols['accuracy']['archived']:.4f}",
                  flush=True)
    if "ood_auroc_eu_mean" in out:
        o = out["ood_auroc_eu_mean"]
        print(f"[compare] {rd.name} OOD AUROC(EU) {o['run']:.4f} vs archived {o['archived']:.4f} ({o['diff']:+.4f})", flush=True)
    for k in ("training_log", "basecls_training_log", "pairing_with_soft_control"):
        if k in out:
            print(f"[compare] {rd.name} {k}: {json.dumps(out[k], default=str)[:400]}", flush=True)
    return 0


# ================================================================================================ check
def _fail(errors: list, msg: str) -> None:
    errors.append(msg)


def check_run(rd: pathlib.Path) -> list[str]:
    """Checks one run directory against what the view inventory (notion_views_v2_labels.inv_dcic_labels) and the
    table generators read; returns the list of failures."""
    import numpy as np  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    errors: list[str] = []
    info = parse_name(rd.name)
    if info is None:
        return [f"{rd.name}: name does not match <tag>_lbl_<method>_<hard|soft>_<dataset>_seed<s>"]
    method, mode, ds, seed = info["method"], info["mode"], info["dataset"], info["seed"]
    lab = read_labels(rd)
    if lab is None:
        return [f"{rd.name}: labels.json missing"]
    if (lab.get("method"), lab.get("train_labels"), lab.get("val_labels"), lab.get("dataset"), lab.get("seed")) != \
            (method, mode, mode, ds, seed):
        _fail(errors, f"labels.json identity {lab.get('method'), lab.get('train_labels'), lab.get('dataset'), lab.get('seed')}")
    cfgp = rd / "config.yaml"
    cfg = yaml.safe_load(cfgp.read_text()) if cfgp.exists() else None
    if cfg is None:
        return errors + ["config.yaml missing"]
    if (cfg.get("train_labels"), cfg.get("val_labels"), cfg.get("built_by")) != (mode, mode, BUILT_BY):
        _fail(errors, f"config.yaml train_labels/val_labels/built_by = {cfg.get('train_labels')}/{cfg.get('val_labels')}/"
                      f"{cfg.get('built_by')}")
    if method in TRAINED and method != "mc_dropout":
        lb = lab.get("labels") or {}
        splits = sorted(p["split"] for p in lb.get("providers", []))
        if splits != ["train", "val"]:
            _fail(errors, f"labels.json providers {splits}")
        if mode == "hard" and not any(p["n_target_changed"] > 0 for p in lb.get("providers", [])):
            _fail(errors, "hard mode but no target changed")
    if method == "basecls":
        for f in ("classifier.pth", "classifier.config_hash", "training_log.csv", "meta.json"):
            if not (rd / f).exists():
                _fail(errors, f"{f} missing")
        if cfg.get("name") != ds:
            _fail(errors, f"config.yaml name {cfg.get('name')} != {ds}")
        return errors
    if (cfg.get("method", {}).get("name"), cfg.get("dataset", {}).get("name"), int(cfg.get("seed", -1))) != (method, ds, seed):
        _fail(errors, "config.yaml method/dataset/seed differ from the name")
    orc = oracle_dir(ds, seed)
    pz = np.load(orc / "p_star.npz")
    n = int(pz["p_star"].shape[0])
    pred = rd / "predictions.npz"
    if not pred.exists():
        return errors + ["predictions.npz missing"]
    blob = np.load(pred)
    keys = set(blob.files)
    schema = {"logits": "logits_nks", "alpha": "evidential_alpha", "probs": "ddu_probs_density"}
    hit = [schema[k] for k in schema if k in keys]
    want_schema = cfg["method"].get("output_schema", "logits_nks")
    if hit != [want_schema] or "indices" not in keys:
        _fail(errors, f"predictions.npz keys {sorted(keys)} vs schema {want_schema}")
    idx = np.asarray(blob["indices"])
    positional = np.array_equal(idx, np.arange(n))
    if len(idx) != n or not (positional or np.array_equal(idx, np.asarray(pz["indices"]))):
        _fail(errors, f"predictions indices neither the oracle's nor 0..{n - 1}")
    for loss in LOSSES:
        f = rd / f"decomposition_{loss}.npz"
        if not f.exists():
            _fail(errors, f"{f.name} missing")
            continue
        d = np.load(f)
        if not {"A_hat", "E_hat", "H_hat", "indices"} <= set(d.files) or len(d["E_hat"]) != n \
                or not np.all(np.isfinite(d["E_hat"])):
            _fail(errors, f"{f.name} malformed")
        mf = rd / f"metrics_{loss}.json"
        if not mf.exists():
            _fail(errors, f"{mf.name} missing")
            continue
        mj = json.loads(mf.read_text())
        if (mj.get("method"), mj.get("dataset"), int(mj.get("seed", -1)), int(mj.get("n_test_points", -1))) != \
                (method, ds, seed, n):
            _fail(errors, f"{mf.name} identity {mj.get('method'), mj.get('dataset'), mj.get('seed'), mj.get('n_test_points')}")
    vf = rd / "views.json"
    if not vf.exists():
        return errors + ["views.json missing"]
    v = json.loads(vf.read_text())
    if (v.get("label"), v.get("train_labels"), v.get("dataset"), int(v.get("seed", -1))) != (method, mode, ds, seed):
        _fail(errors, f"views.json identity {v.get('label'), v.get('train_labels'), v.get('dataset'), v.get('seed')}")
    if set(v.get("ood", {})) != set(DATASETS) - {ds}:
        _fail(errors, f"views.json OOD sets {sorted(v.get('ood', {}))}")
    for k, o in v.get("ood", {}).items():
        x = o.get("auroc_eu")
        if x is None or not (0.0 <= float(x) <= 1.0) or int(o.get("n_ood", 0)) <= 0:
            _fail(errors, f"views.json ood[{k}] = {o}")
    g = v.get("id_gate_spearman_vs_e_hat")
    if g is None or not float(g) >= gate_min(str(v.get("label"))):
        _fail(errors, f"id_gate_spearman_vs_e_hat {g}")
    return errors


def cmd_check(a) -> int:
    check_tag(a.tag)
    root = check_root(a.root, a.labels)
    check_cell(a.dataset, a.seed)
    rd = root / run_name(a.tag, a.method, a.labels, a.dataset, a.seed)
    errors = check_run(rd) if rd.exists() else [f"{rd} missing"]
    marker = rd / "check.json"
    if errors:
        if marker.exists():
            marker.unlink()
        print(f"[check] {rd.name}: FAIL\n  " + "\n  ".join(errors), flush=True)
        return 1
    write_json(marker, {"ok": True, "built_by": BUILT_BY, "wrapper_sha256": sha256_file(pathlib.Path(__file__)),
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[check] {rd.name}: OK", flush=True)
    return 0


# ================================================================================================ status / plan
def read_tasks(path: pathlib.Path) -> list[tuple[str, str, int]]:
    out = []
    for i, ln in enumerate(pathlib.Path(path).read_text().splitlines(), 1):
        if not ln.strip():
            continue
        parts = ln.split()
        if len(parts) != 3 or parts[0] not in TASK_METHODS or parts[1] not in REAL or int(parts[2]) not in SEEDS:
            raise SystemExit(f"{path}:{i}: bad task line {ln!r}")
        out.append((parts[0], parts[1], int(parts[2])))
    return out


def task_runs(method: str) -> tuple[str, ...]:
    return ("basecls", "mc_dropout", "laplace", "dropconnect") if method == "basecls" else (method,)


def cmd_status(a) -> int:
    root = REB / a.root_name
    n_done = n_all = 0
    for method, ds, seed in read_tasks(pathlib.Path(a.taskfile)):
        for m in task_runs(method):
            rd = root / run_name(a.tag, m, a.labels, ds, seed)
            files = {"labels": (rd / "labels.json").exists(), "pred": (rd / "predictions.npz").exists(),
                     "dec": all((rd / f"decomposition_{x}.npz").exists() for x in LOSSES),
                     "met": all((rd / f"metrics_{x}.json").exists() for x in LOSSES),
                     "views": (rd / "views.json").exists(), "check": (rd / "check.json").exists()}
            done = files["check"]
            n_all += 1
            n_done += done
            print(f"{'DONE' if done else '....'} {rd.name:58s} " + " ".join(k for k, v in files.items() if v))
    print(f"{n_done}/{n_all} run dirs complete under {root}")
    return 0


def cmd_plan(a) -> int:
    """Dry run (stdlib only): names, comparators and the archive files each task will read."""
    root = REB / a.root_name
    ok = True
    for method, ds, seed in read_tasks(pathlib.Path(a.taskfile)):
        print(f"== task {method} {ds} seed{seed} -> {root}")
        for m in task_runs(method):
            comp = comparators(m, ds, seed)
            need = []
            if m == "basecls":
                d = RUNS_ARCHIVE / comp["hparams"]
                need = [d / "config.yaml", d / "classifier.config_hash", d / "training_log.csv"]
            elif m in POSTHOC:
                need = [pathlib.Path(comp["regret_paper"]) / "meta.json", pathlib.Path(comp["ood_paper"])]
            else:
                d = RUNS_ARCHIVE / comp["hparams"]
                need = [d / "config.yaml", d / "method.pth", pathlib.Path(comp["ood_paper"])]
                if m != "mc_dropout":
                    need.append(LOGS_ARCHIVE / comp["log"])
            need.append(oracle_dir(ds, seed) / "p_star.npz")
            missing = [str(p) for p in need if not p.exists()]
            ok &= not missing
            print(f"   {run_name(a.tag, m, a.labels, ds, seed):58s} hparams={comp.get('hparams')} "
                  f"regret={comp.get('regret_paper')} log={comp.get('log')}" + (f"  MISSING {missing}" if missing else ""))
    print("plan OK" if ok else "plan: missing archive files")
    return 0 if ok else 1


# ================================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cell(p, methods):
        p.add_argument("--tag", default=DEFAULT_TAG)
        p.add_argument("--labels", required=True, choices=MODES)
        p.add_argument("--root", required=True, help="absolute run root directly under $REB")
        p.add_argument("--dataset", required=True, choices=REAL)
        p.add_argument("--seed", required=True, type=int, choices=SEEDS)
        if methods:
            p.add_argument("--method", required=True, choices=methods)

    t = sub.add_parser("train")
    cell(t, TRAINED)
    t.add_argument("--num-workers", type=int, default=None,
                   help="training DataLoader workers; default = the archived run's value (0). Any other value changes "
                        "flip draws and batch order, so the run is no longer paired with the archived soft run")
    p = sub.add_parser("posthoc")
    cell(p, None)
    p.add_argument("--eval-workers", type=int, default=0, help="workers for evaluation-only loaders (no effect on values)")
    p.add_argument("--verify-eval-workers", action="store_true",
                   help="recompute the in-distribution samples with 0 workers and require equality (test and control roots)")
    s = sub.add_parser("stages")
    cell(s, VIEWED)
    v = sub.add_parser("views")
    cell(v, VIEWED)
    v.add_argument("--eval-workers", type=int, default=0, help="workers for the OOD scoring loaders (gated per run)")
    c = sub.add_parser("compare")
    cell(c, VIEWED)
    k = sub.add_parser("check")
    cell(k, CHECKABLE)
    for name in ("status", "plan"):
        q = sub.add_parser(name)
        q.add_argument("--tag", default=DEFAULT_TAG)
        q.add_argument("--labels", required=True, choices=MODES)
        q.add_argument("--root-name", required=True, choices=sorted({r for rs in ROOT_POLICY.values() for r in rs}))
        q.add_argument("--taskfile", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd in ("status", "plan") and a.root_name not in ROOT_POLICY[a.labels]:
        raise SystemExit(f"--labels {a.labels} does not go with {a.root_name}")
    if getattr(a, "eval_workers", 0) and int(a.eval_workers) < 0:
        raise SystemExit("--eval-workers must be >= 0")
    return {"train": cmd_train, "posthoc": cmd_posthoc, "stages": cmd_stages, "views": cmd_views,
            "compare": cmd_compare, "check": cmd_check, "status": cmd_status, "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
