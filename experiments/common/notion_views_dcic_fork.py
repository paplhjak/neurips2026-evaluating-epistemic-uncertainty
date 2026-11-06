"""Per-run views (notion_views_v2_labels.py, unchanged) for the DCIC runs on the probly fork at 55007c6c.

Registers the inventory dcic_fork: runs_dcic_fork/20261021_fk_<method>_<hard|soft>_<dataset>_seed<s> (built by
../dcic/dcic_bench_fork.py: MFVI with prior 0.05, posterior 0.001 and kl_scale 1; SubEnsemble with MLP heads), with
the oracle run of the (dataset, seed) and the column label_mode; each run's config.yaml must state the training labels
of its name. Importing notion_views_dcic_up also registers its inventory dcic_up (SWAG on upstream probly).
Environment and arguments as notion_views_v2_labels.py; see notion_views_dcic_fork.sbatch.
"""
from __future__ import annotations

import pathlib
import re
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import notion_views_dcic_up as UPV  # noqa: E402  (registers dcic_up)
import yaml  # noqa: E402

NV = UPV.NV
FK_LABELS = ("bayesian", "subensemble")


def inv_dcic_fork():
    root = NV.REB / "runs_dcic_fork"
    if not root.exists():
        return
    pat = re.compile(r"^20261021_fk_(" + "|".join(FK_LABELS) + r")_(soft|hard)_(" + "|".join(NV.DCIC) + r")_seed(\d+)$")
    for d in sorted(root.glob("20261021_fk_*")):
        m = pat.match(d.name)
        if not m or not (d / "decomposition_cross_entropy.npz").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg.get("train_labels") != m.group(2):
            raise SystemExit(f"{d.name}: config.yaml train_labels={cfg.get('train_labels')!r}, name says {m.group(2)}")
        yield {"family": "dcic_fork", "run": d.name, "method": m.group(1), "label_mode": m.group(2),
               "dataset": m.group(3), "seed": int(m.group(4)), "round": None, "dir": d,
               "oracle": NV.RUNS_ARCHIVE / f"20260504_main_oracle_{m.group(3)}_seed{m.group(4)}"}


NV.INVENTORIES["dcic_fork"] = inv_dcic_fork

if __name__ == "__main__":
    raise SystemExit(NV.main())
