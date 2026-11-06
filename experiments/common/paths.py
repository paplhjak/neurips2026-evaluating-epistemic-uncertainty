"""Paths of the experiment pipelines, read from environment variables.

Every script of experiments/ that reads or writes outside its own directory takes the location from this module
(Python) or from paths.sh (SLURM and shell scripts); the variable names are the same in both. A script imports it as

    import paths as eueval_paths
    RUNS = eueval_paths.WORKDIR / "runs"

Each attribute is a pathlib.Path, read from its environment variable when it is accessed. A variable without a default
must be set before a script that uses it runs; accessing it unset raises RuntimeError with the variable's description.
The scripts find this module on PYTHONPATH (experiments/common) or, after experiments/install_workdir.sh, next to
themselves in $EUEVAL_WORKDIR/bridge/.

Attribute (variable EUEVAL_<attribute>), default, meaning:
  WORKDIR          required; the working directory: bridge/ (the installed scripts), logs/, runs*/, al*/, appa/,
                   reports/, artifacts*/, manifests/, classifiers/, vendor/
  PROBLY_RECORD    required; the probly fork of record (branch epistemic-eval, commit 3abe49c4) with its uv
                   environment .venv/ and data/ (CIFAR-10H, DCIC); it computes the decompositions, oracles and in-job
                   metrics of every run
  PROBLY_UPSTREAM  $EUEVAL_WORKDIR/vendor/probly_9b35ae48; upstream probly at commit 9b35ae48 with .venv/
  PROBLY_FORK      $EUEVAL_WORKDIR/vendor/probly_fork_cr; the probly fork at commit 55007c6c, run with the
                   interpreter of PROBLY_UPSTREAM
  PROBLY_BENCH     required; the probly benchmark checkout with .venv/ (the "benchmark env")
  DATA             required; datasets directory holding Places365 val_256/
  SCRATCH          required; large storage: neurips2026_al/ (active-learning roots), dcic_up_swag/ (SWAG statistics),
                   neurips2026_scratch/{wandb,uv_cache}
  FACEBASE         $EUEVAL_SCRATCH/facebase/benchmarks/databases_aligned; aligned face databases (MORPH)
  FACES            required; face-crop collections LAION_OOD/ and LAION_ID/
  IMAGENET_SHARDS  required; ImageNet validation shards (far OOD for APPA-REAL)
  APPA_REAL_SRC    required; the APPA-REAL release (images and vote files)
  LOCAL            required when accessed; a local project directory (no script of this repository reads it)
  MIRROR           a subdirectory of $EUEVAL_LOCAL; a local copy of the results (no script of this repository reads it)

Three further variables are read directly by the scripts that need them: EUEVAL_CLUSTER_HOST (ssh login user@host of
the machine that holds the runs; the optional real-data self-test of brier.py) and EUEVAL_PARTITION_GPU and
EUEVAL_PARTITION_GPULONG (SLURM partitions of the submit scripts that choose a partition per job).
"""
from __future__ import annotations

import os
import pathlib

_VARS = {  # attribute: (environment variable, default as a function of this module or None, description)
    "WORKDIR": ("EUEVAL_WORKDIR", None, "the working directory of the pipelines (experiments/README.md)"),
    "PROBLY_RECORD": ("EUEVAL_PROBLY_RECORD", None,
                      "checkout of the fork-of-record (probly fork, branch epistemic-eval, commit 3abe49c4) with .venv/ and data/"),
    "PROBLY_UPSTREAM": ("EUEVAL_PROBLY_UPSTREAM", lambda: _get("WORKDIR") / "vendor" / "probly_9b35ae48",
                        "checkout of upstream probly at commit 9b35ae48 with .venv/"),
    "PROBLY_FORK": ("EUEVAL_PROBLY_FORK", lambda: _get("WORKDIR") / "vendor" / "probly_fork_cr",
                    "checkout of the rerun branch of probly (upstream 9b35ae48 + upstream commits 1913590, fda32b5)"),
    "PROBLY_BENCH": ("EUEVAL_PROBLY_BENCH", None, "checkout of the probly benchmark (the 'benchmark env') with .venv/"),
    "DATA": ("EUEVAL_DATA", None, "datasets directory holding Places365 val_256/"),
    "SCRATCH": ("EUEVAL_SCRATCH", None, "large scratch storage (active-learning roots, SWAG statistics, W&B and uv caches)"),
    "FACEBASE": ("EUEVAL_FACEBASE", lambda: _get("SCRATCH") / "facebase" / "benchmarks" / "databases_aligned",
                 "aligned face databases (MORPH)"),
    "FACES": ("EUEVAL_FACES", None, "face-crop collections LAION_OOD/ and LAION_ID/"),
    "IMAGENET_SHARDS": ("EUEVAL_IMAGENET_SHARDS", None, "ImageNet validation shards"),
    "APPA_REAL_SRC": ("EUEVAL_APPA_REAL_SRC", None, "the APPA-REAL release directory"),
    "LOCAL": ("EUEVAL_LOCAL", None, "the local project directory (local scripts only)"),
    "MIRROR": ("EUEVAL_MIRROR", lambda: _get("LOCAL") / "mirror", "the local mirror of the cluster's results"),
}


def _get(name: str) -> pathlib.Path:
    env, default, doc = _VARS[name]
    value = os.environ.get(env)
    if value:
        return pathlib.Path(value).expanduser()
    if default is None:
        raise RuntimeError(f"set the environment variable {env}: {doc} (see experiments/README.md)")
    return default()


def __getattr__(name: str) -> pathlib.Path:
    if name in _VARS:
        return _get(name)
    raise AttributeError(f"module 'paths' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_VARS)
