"""Per-run views (notion_views_v2_labels.py, unchanged) for the DCIC runs on upstream probly 9b35ae48.

Registers the inventory dcic_up: runs_dcic_up/20261020_up_<method>_<hard|soft>_<dataset>_seed<s> (built by
../dcic/dcic_bench_up.py), with the oracle run of the (dataset, seed) and the column label_mode; each run's
config.yaml must state the training labels of its name. Environment and arguments as notion_views_v2_labels.py; see
notion_views_dcic_up.sbatch.
"""
from __future__ import annotations

import pathlib
import re
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import notion_views_v2_labels as NV  # noqa: E402
import yaml  # noqa: E402

UP_LABELS = ("sngp", "het_net_up", "het_net", "bayesian", "postnet", "natpn", "mc_dropout_p05", "dropconnect_p05",
             "subensemble", "batchensemble", "swag")


def inv_dcic_up():
    root = NV.REB / "runs_dcic_up"
    if not root.exists():
        return
    pat = re.compile(r"^20261020_up_(" + "|".join(sorted(UP_LABELS, key=len, reverse=True)) + r")_(soft|hard)_("
                     + "|".join(NV.DCIC) + r")_seed(\d+)$")
    for d in sorted(root.glob("20261020_up_*")):
        m = pat.match(d.name)
        if not m or not (d / "decomposition_cross_entropy.npz").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if cfg.get("train_labels") != m.group(2):
            raise SystemExit(f"{d.name}: config.yaml train_labels={cfg.get('train_labels')!r}, name says {m.group(2)}")
        yield {"family": "dcic_up", "run": d.name, "method": m.group(1), "label_mode": m.group(2),
               "dataset": m.group(3), "seed": int(m.group(4)), "round": None, "dir": d,
               "oracle": NV.RUNS_ARCHIVE / f"20260504_main_oracle_{m.group(3)}_seed{m.group(4)}"}


NV.INVENTORIES["dcic_up"] = inv_dcic_up

if __name__ == "__main__":
    raise SystemExit(NV.main())
