"""Benthic in the DCIC active learning of the own-code arms on the annotator distribution, with a scaled budget.

al_dcic_experiment.py runs unchanged with the vote distributions as targets (as for every other dataset of
al_dcic_soft.sbatch); 'benthic' is appended to al_dcic.DATASETS in-process and its locked training block is checked,
as al_dcic_majority_benthic.py does for one label per image. Budget 250 + 8 x 250, passed by al_dcic_soft.sbatch as
INIT=ACQ=250 (Benthic's pool of 3,520 images cannot hold 4,500 labels).
Usage: python al_dcic_soft_benthic.py <al_dcic_experiment.py arguments>
"""
from __future__ import annotations

import pathlib
import runpy
import sys

BRIDGE = pathlib.Path(__file__).resolve().parent
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import al_dcic  # noqa: E402

if "benthic" not in al_dcic.DATASETS:
    al_dcic.DATASETS = (*al_dcic.DATASETS, "benthic")   # first: load_dataset_cfg checks membership
if al_dcic.load_dataset_cfg("benthic")["training"] != al_dcic.load_dataset_cfg("pig")["training"]:
    raise SystemExit("benthic.yaml training block differs from the locked DCIC recipe")

if __name__ == "__main__":
    sys.argv = [str(BRIDGE / "al_dcic_experiment.py")] + sys.argv[1:]
    runpy.run_path(str(BRIDGE / "al_dcic_experiment.py"), run_name="__main__")
