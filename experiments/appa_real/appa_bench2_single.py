"""APPA-REAL with one label per image: appa_bench2.py with one-hot training and validation targets (run tag 20261021md).

The training and validation targets are replaced by the one-hot lower median of each image's apparent-age votes (the
first age at which the cumulative vote distribution over 0..100 reaches 1/2). The lower median is the Bayes action of
the absolute loss under which APPA-REAL is evaluated. The test targets stay the annotator distributions (the
reference); every other step is appa_bench2.py unchanged. SubEnsemble runs with probly from the fork checkout (env
APPA_FORK=1, MLP heads, as appa_bench2_fork.py); the script checks that APPA_FORK matches the imported probly. The
conversion is recorded in the run's meta.json.
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import appa_bench as AB  # noqa: E402

if os.environ.get("APPA_FORK") == "1":
    AB.VENDOR = eueval_paths.PROBLY_FORK
_load_feat = AB.load_feat
CONVERTED: list[str] = []


def load_feat(path):
    x, y = _load_feat(path)
    path = pathlib.Path(path)
    if path.parent.name == "feat" and path.name in ("train.npz", "valid.npz") and y is not None:
        med = (np.cumsum(y, axis=1) >= 0.5 - 1e-6).argmax(axis=1)
        one = np.zeros_like(y)
        one[np.arange(len(y)), med] = 1.0
        CONVERTED.append(f"{path.name}: {len(y)} rows, median age mean {med.mean():.2f}")
        y = one
    return x, y


AB.load_feat = load_feat
import appa_bench2 as B2  # noqa: E402
import probly  # noqa: E402

if __name__ == "__main__":
    fork = "probly_fork_cr" in str(pathlib.Path(probly.__file__).resolve())
    if fork != (os.environ.get("APPA_FORK") == "1"):
        raise SystemExit(f"probly from {probly.__file__} but APPA_FORK={os.environ.get('APPA_FORK')}")
    rc = B2.main()
    if len(CONVERTED) != 2:
        raise SystemExit(f"expected the train and valid targets converted, got {CONVERTED}")
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    run = AB.A / "runs" / f"{a.get('--tag', '20261021')}_main_{a['--label']}_appa_real_seed{a['--seed']}{a.get('--suffix', '')}"
    meta = json.loads((run / "meta.json").read_text())
    meta.update({"train_labels": "one label per image: one-hot lower median of the votes (train and valid)",
                 "converted": CONVERTED, "built_by": "bridge/appa_bench2_single.py -> bridge/appa_bench2.py",
                 "probly_fork": fork})
    (run / "meta.json").write_text(json.dumps(meta, indent=1))
    raise SystemExit(rc)
