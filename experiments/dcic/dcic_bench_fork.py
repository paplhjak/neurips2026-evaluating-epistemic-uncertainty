"""DCIC runs of MFVI and SubEnsemble on the rerun branch of probly: a wrapper of dcic_bench_up.py.

The rerun branch ($EUEVAL_PROBLY_FORK) is upstream probly 9b35ae48 plus two later upstream commits that change
methods used here:
  85e4fa19  (upstream 1913590) MFVI: KL penalty kl_scale / N (tempered posterior), default kl_scale 0.01
  55007c6c  (upstream fda32b5) SubEnsemble: mlp_small head (FC-128 + output) by default, the warm-up head has the
            member architecture and seeds member 0, the subensemble clones its backbone
dcic_bench_up.py and dcic_bench.py run unchanged; this wrapper only
  - imports probly from the rerun branch (PYTHONPATH=$EUEVAL_PROBLY_FORK/src) and records its commit,
  - sets the MFVI settings (--kl-scale, --prior-std, --posterior-std) and the SubEnsemble head (--se-head) in
    the method config of dcic_bench.make_cfg,
  - mirrors fda32b5's warm-up change in dcic_bench.train_subensemble_cached (our cached-feature trainer),
  - adds the predictive on the 10% validation split (accuracy, NLL of the majority label, cross-entropy to the
    annotator distribution, mean epistemic estimate) to meta.json; these are the criteria by which the settings
    are chosen on validation data (tasks/dcic_fk_sweep.txt: MFVI kl_scale in {1, 0.1, 0.01, 0.001} x prior std
    {0.5, 0.05 with posterior std 0.001}, SubEnsemble head in {linear, mlp_small}; MiceBone and Benthic, seed 1,
    one label per image; chosen: kl_scale 1, prior std 0.05, posterior std 0.001, and mlp_small),
  - names runs <DATE>_fk_<label>[-<variant>]_<hard|soft>_<ds>_seed<s> under $EUEVAL_WORKDIR/runs_dcic_fork/.

Usage (rerun branch, with the interpreter of the upstream environment):
    PYTHONPATH=$EUEVAL_PROBLY_FORK/src \
      $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python dcic_bench_fork.py --label bayesian \
      --dataset mice_bone --seed 1 --train-labels soft --kl-scale 1 --prior-std 0.05 --posterior-std 0.001
"""

from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import dcic_bench_up as UP  # noqa: E402
from dcic_bench_up import DB, DEVICE, al_bench, bench_train, dseed  # noqa: E402

import probly  # noqa: E402
from probly_benchmark import models as bench_models  # noqa: E402

FORK = eueval_paths.PROBLY_FORK
BRANCH = "reruns"
DATE = "20261021"

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--variant", default="")
ap.add_argument("--kl-scale", type=float, default=None)
ap.add_argument("--prior-std", type=float, default=None)
ap.add_argument("--posterior-std", type=float, default=None)
ap.add_argument("--se-head", default=None)
A, rest = ap.parse_known_args()
sys.argv = [sys.argv[0], *rest]


def fork_commit() -> str:
    return subprocess.run(["git", "-C", str(FORK), "rev-parse", "--short=8", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def assert_fork() -> None:
    src = pathlib.Path(probly.__file__).resolve()
    if FORK.name not in str(src):
        raise SystemExit(f"probly imported from {src}, not the fork clone {FORK}")


def run_name(label: str, key: str, seed: int, train_labels: str) -> str:
    variant = f"-{A.variant}" if A.variant else ""
    return f"{DATE}_fk_{label}{variant}_{UP.KIND[train_labels]}_{key}_seed{seed}"


_make_cfg = DB.make_cfg


def make_cfg(label, key, seed, epochs, workers, train_labels="majority"):
    cfg = _make_cfg(label, key, seed, epochs, workers, train_labels=train_labels)
    bench_name = al_bench.METHODS[label][0]
    if bench_name == "bayesian":
        for path, value in (("method.train.kl_scale", A.kl_scale), ("method.params.prior_std", A.prior_std),
                            ("method.params.posterior_std", A.posterior_std)):
            if value is not None:
                OmegaConf.update(cfg, path, value, force_add=True)
    if bench_name == "subensemble" and A.se_head:
        OmegaConf.update(cfg, "method.params.head", A.se_head, force_add=True)
    return cfg


def train_subensemble_cached(model, key, K, train_rows, val_rows, cfg, run, train_kwargs, workers, seed,
                             soft_targets: bool = False):
    """dcic_bench.train_subensemble_cached with upstream fda32b5's warm-up: the warm-up head has the member
    architecture and seeds member 0 (Algorithm 1 of Valdenegro-Toro, arXiv:1910.08168)."""
    train_loader = DB.make_loader(key, train_rows, train=True, batch_size=int(cfg.batch_size), workers=workers,
                                  seed=dseed("dcic-bench-shuffle", key, seed, "warmup"), soft_targets=soft_targets)
    val_loader = DB.make_loader(key, val_rows, train=False, batch_size=64, workers=workers, soft_targets=soft_targets)
    encoder = bench_models.get_base_model("tv_resnet18_encoder", K, pretrained=False).to(DEVICE)
    head_name = (cfg.method.get("params") or {}).get("head", "linear")
    warm_head = bench_models.get_encoder_head(head_name, 512, K).to(DEVICE)
    warm = nn.Sequential(encoder, warm_head)
    bench_train._training_loop(warm, train_loader, val_loader, cfg, DEVICE, run, train_kwargs,
                               train_fn=DB.train_epoch_cross_entropy, val_fn=DB.validate_cross_entropy,
                               log_prefix="phase1/")
    frozen = next(model[0].children())
    frozen.module.load_state_dict(encoder.state_dict())
    frozen.module.to(DEVICE).eval()
    model[0][1].load_state_dict(warm_head.state_dict())

    @torch.no_grad()
    def feats(rows):
        xs, ys = [], []
        for x, y in DB.make_loader(key, rows, train=False, batch_size=128, workers=workers, soft_targets=soft_targets):
            xs.append(frozen.module(x.to(DEVICE, non_blocking=True)).float().cpu())
            ys.append(y)
        return torch.cat(xs), torch.cat(ys)

    ftr, ytr = feats(train_rows)
    fva, yva = feats(val_rows)
    print(f"    [subensemble {head_name}] cached features train {tuple(ftr.shape)} val {tuple(fva.shape)}", flush=True)
    for i, member in enumerate(model):
        head = member[1]
        gen = torch.Generator().manual_seed(dseed("dcic-bench-shuffle", key, seed, f"head{i}"))
        tl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(ftr, ytr), batch_size=int(cfg.batch_size),
                                         shuffle=True, generator=gen)
        vl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(fva, yva), batch_size=256)
        bench_train._training_loop(head, tl, vl, cfg, DEVICE, run, train_kwargs,
                                   train_fn=DB.train_epoch_cross_entropy, val_fn=DB.validate_cross_entropy,
                                   log_prefix=f"member_{i}/", param_groups=[{"params": list(head.parameters())}])


_fit = DB.fit


def fit(label, key, seed, epochs, workers, smoke, train_labels="majority"):
    """dcic_bench.fit plus the predictive on the validation split of the same cell."""
    model, cfg, test_idx, info = _fit(label, key, seed, epochs, workers, smoke, train_labels=train_labels)
    _fold, train_idx, _ = DB.fold_split(key, seed)
    _train_rows, val_rows = DB.train_val_split(train_idx, seed)
    if smoke:
        val_rows = val_rows[:64]
    K = DB._parse_annotations(key)[3]
    payload = DB.predict_rows(label, model, key, val_rows, K, seed, "val", workers)
    eu, _tu, mean = al_bench.scores_from_payload(payload)
    p_val = DB._parse_annotations(key)[1][val_rows]
    y = p_val.argmax(1)
    logm = np.log(np.clip(mean, 1e-12, None))
    info["val_predictive"] = {"n_val": int(len(val_rows)), "acc": float((mean.argmax(1) == y).mean()),
                              "nll": float(-logm[np.arange(len(y)), y].mean()),
                              "ce_pstar": float(-(p_val * logm).sum(1).mean()), "eu_mean": float(eu.mean()),
                              "eu_median": float(np.median(eu))}
    print(f"    [val] {info['val_predictive']}", flush=True)
    return model, cfg, test_idx, info


def main() -> int:
    UP.DATE = DATE
    UP.OUT_ROOT = UP.REB / "runs_dcic_fork"
    UP.PROBLY_REPO = f"github.com/paplhjak/probly ({BRANCH}: upstream 9b35ae48 + upstream commits 1913590, fda32b5)"
    UP.PROBLY_COMMIT = fork_commit()
    UP.assert_upstream = assert_fork
    UP.run_name = run_name
    DB.make_cfg = make_cfg
    DB.fit = fit
    DB.train_subensemble_cached = train_subensemble_cached
    rc = UP.main()
    pa = argparse.ArgumentParser(add_help=False)
    for flag, kw in (("--label", {}), ("--dataset", {}), ("--seed", {"type": int}),
                     ("--train-labels", {"default": "majority"}), ("--out-root", {"type": pathlib.Path})):
        pa.add_argument(flag, **kw)
    a, _ = pa.parse_known_args(sys.argv[1:])
    run_dir = (a.out_root or UP.OUT_ROOT) / run_name(a.label, a.dataset, a.seed, a.train_labels)
    meta_path = run_dir / "meta.json"
    if rc == 0 and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["built_by"] = "bridge/dcic_bench_fork.py (wrapper of dcic_bench_up.py; DCIC panel on our probly fork)"
        meta["fork"] = {"branch": BRANCH, "commit": UP.PROBLY_COMMIT, "variant": A.variant, "kl_scale": A.kl_scale,
                        "prior_std": A.prior_std, "posterior_std": A.posterior_std, "se_head": A.se_head,
                        "slurm_job": os.environ.get("SLURM_JOB_ID")}
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
