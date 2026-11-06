"""Per-run views (notion_views_v2.py, unchanged) for the CIFAR-10H SubEnsemble with MLP heads.

Registers the inventory cifar_se_mlp: runs_cifar_se_mlp/20261022_wandb_subensemble_cifar10h_seed<s> (built by
../cifar10h/cifar_se_mlp.py with the probly fork at 55007c6c), family cifar_static_se_mlp, with the CIFAR-10H oracle
run. Environment and arguments as notion_views_v2.py, e.g.
  python notion_views_cifar_se.py --families cifar_se_mlp --out /abs/notion_views_cifar_se_mlp.csv
"""
from __future__ import annotations

import pathlib
import re
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import notion_views_v2 as NV  # noqa: E402


def inv_cifar_se_mlp():
    orc = NV.RUNS_ARCHIVE / "20260505_main_oracle_cifar10h_seed0"
    for d in sorted((NV.REB / "runs_cifar_se_mlp").glob("20261022_wandb_subensemble_cifar10h_seed*")):
        m = re.match(r"^20261022_wandb_subensemble_cifar10h_seed(\d+)$", d.name)
        if not m or not (d / "decomposition_cross_entropy.npz").exists():
            continue
        yield {"family": "cifar_static_se_mlp", "run": d.name, "method": "subensemble", "dataset": "cifar10h",
               "seed": int(m.group(1)), "round": None, "dir": d, "oracle": orc}


NV.INVENTORIES["cifar_se_mlp"] = inv_cifar_se_mlp

if __name__ == "__main__":
    raise SystemExit(NV.main())
