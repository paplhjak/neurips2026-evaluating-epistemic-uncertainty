"""DCIC active learning of the own-code arms with one label per image.

Runs al_dcic_experiment.py unchanged, but every DCIC loader that feeds a training or evaluation DataLoader yields the
one-hot majority label (argmax of the annotator votes, ties to the first maximum) instead of the vote histogram. This
applies the one-label protocol of the static runs to all eighteen acquisition arms; al_dcic_experiment.py on its own
trains on the annotator distribution.

Mechanism: the fork's ``dcic._build_loader`` is wrapped before ``al_dcic`` is imported (al_dcic binds the name at
import, so the wrapper must be in place first). Only loaders built with a transform are converted: those are the
training and evaluation loaders of every arm (``al_dcic._train_loader``, ``dcic._make_provider`` for the native arms
and the fork's own fit code). The transform-free loader that ``al_dcic.base_loader`` caches is left untouched, since it
is the source of the true p* for the oracle arms, the accuracy bookkeeping and the acquisition diagnostics.
The conversion itself is ``LabelLedger`` of dcic_fork_labels.py, which asserts row order, class order and vote
histograms against an independent parse and checks every converted target. A JSON ledger of what was converted,
label_ledger_<dataset>_<strategy>_seed<s>.json, is written to --out-root, next to the trajectory directories.
Runs in a uv venv of the epistemic-eval fork (al_dcic_majority.sbatch); FORK_ARCHIVE overrides $EUEVAL_PROBLY_RECORD
and AL_DCIC_REB the working directory.
Usage: python al_dcic_majority.py <al_dcic_experiment.py arguments>
"""
from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import json
import os
import pathlib
import runpy
import sys

HOME = pathlib.Path.home()
ARCHIVE = pathlib.Path(os.environ.get("FORK_ARCHIVE", str(eueval_paths.PROBLY_RECORD))).resolve()
BRIDGE = pathlib.Path(__file__).resolve().parent
for p in (str(ARCHIVE), str(ARCHIVE / "src"), str(BRIDGE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.epistemic_eval.datasets import dcic  # noqa: E402

import dcic_fork_labels as DFL  # noqa: E402  (LabelLedger; the module's CLI is not run)

_ledger = DFL.LabelLedger("hard")
_orig_build = dcic._build_loader  # noqa: SLF001
_stats = {"converted_loaders": 0, "untouched_transform_free_loaders": 0}


def _build_loader(dataset_name, data_root, transform):
    loader = _orig_build(dataset_name, data_root, transform)
    if transform is None:            # the p* / index loader (al_dcic.base_loader): keep the vote histograms
        _stats["untouched_transform_free_loaders"] += 1
        return loader
    _ledger.apply(loader, dataset_name, data_root)   # one-hot majority targets, asserted row by row
    _stats["converted_loaders"] += 1
    return loader


dcic._build_loader = _build_loader  # noqa: SLF001  (dcic._make_provider resolves the name at call time)


def _write_ledger(out_root: pathlib.Path, argv: list[str]) -> None:
    rec = {"label_mode": "hard", "argv": argv, **_stats,
           "datasets": {k: {"n": int(v["n"]), "n_changed": int(v["changed"].sum()), "n_tied": int(v["tied"].sum()),
                            "classes": [str(c) for c in v["classes"]]} for k, v in _ledger.datasets.items()}}
    try:
        i = argv.index("--out-root")
        root = pathlib.Path(argv[i + 1])
    except ValueError:
        root = out_root
    root.mkdir(parents=True, exist_ok=True)
    def opt(name, default=""):
        return argv[argv.index(name) + 1] if name in argv else default
    tag = f"{opt('--dataset')}_{opt('--strategy')}_seed{opt('--seed')}"   # one ledger per trajectory
    (root / f"label_ledger_{tag}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.argv = [str(BRIDGE / "al_dcic_experiment.py")] + argv
    try:
        runpy.run_path(str(BRIDGE / "al_dcic_experiment.py"), run_name="__main__")
    finally:
        if _stats["converted_loaders"] == 0:
            print("ERROR: no loader was converted to majority labels", file=sys.stderr)
            sys.exit(3)
        _write_ledger(pathlib.Path(os.environ.get("AL_DCIC_REB", str(eueval_paths.WORKDIR))) / "al_dcic_majority/prod", argv)
        print(f"[majority] converted {_stats['converted_loaders']} transformed loaders; "
              f"left {_stats['untouched_transform_free_loaders']} transform-free (p*) loaders untouched", flush=True)
