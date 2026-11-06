"""Benthic in the DCIC active learning of the own-code arms with one label per image, with a scaled budget.

Benthic's pool (3,520 non-test images per seed) cannot hold the standard 500 + 8 x 500 = 4,500 labels, so it runs
with 250 + 8 x 250 = 2,250 labels (64% of the pool; the other datasets acquire 51-87% of theirs). Everything else is
the majority-label own-code protocol: bridge/al_dcic_majority.py (one-hot majority targets for every training and
evaluation loader, asserted row by row) driving bridge/al_dcic_experiment.py unchanged (same learner and recipe,
cold retraining per round, test fold = the seed's fork rotation). The only additions: 'benthic' is appended to
al_dcic.DATASETS in-process (its YAML carries the identical locked training block, checked below, and its per-seed
oracle runs exist), and the outputs go to their own root, $EUEVAL_WORKDIR/al_dcic_majority_benthic/{prod,regret}
(regret tag 20261020_aldcicmaj_benthic, read by common/al_dcic_aggregate_majority_benthic.py). The SLURM wrapper of
this driver is not part of the release; it is a variant of al_dcic_majority.sbatch with this driver, that root and
tag, and INIT=ACQ=250.

Order matters: al_dcic_majority must wrap dcic._build_loader before al_dcic is imported (al_dcic binds the name at
import), so it is imported first; its own __main__ block is replicated below.
Usage: python al_dcic_majority_benthic.py <al_dcic_experiment.py arguments>
"""
from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import os
import pathlib
import runpy
import sys

BRIDGE = pathlib.Path(__file__).resolve().parent
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import al_dcic_majority as MAJ  # noqa: E402  (installs the majority-label loader wrapper)
import al_dcic  # noqa: E402  (imported after the wrapper, as in al_dcic_majority's own flow)

if "benthic" not in al_dcic.DATASETS:
    al_dcic.DATASETS = (*al_dcic.DATASETS, "benthic")   # first: load_dataset_cfg checks membership
if al_dcic.load_dataset_cfg("benthic")["training"] != al_dcic.load_dataset_cfg("pig")["training"]:
    raise SystemExit("benthic.yaml training block differs from the locked DCIC recipe")

if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.argv = [str(BRIDGE / "al_dcic_experiment.py")] + argv
    try:
        runpy.run_path(str(BRIDGE / "al_dcic_experiment.py"), run_name="__main__")
    finally:
        if MAJ._stats["converted_loaders"] == 0:
            print("ERROR: no loader was converted to majority labels", file=sys.stderr)
            sys.exit(3)
        root = pathlib.Path(os.environ.get("AL_DCIC_REB", str(eueval_paths.WORKDIR)))
        MAJ._write_ledger(root / "al_dcic_majority_benthic/prod", argv)
        print(f"[majority] converted {MAJ._stats['converted_loaders']} transformed loaders; "
              f"left {MAJ._stats['untouched_transform_free_loaders']} transform-free (p*) loaders untouched", flush=True)
