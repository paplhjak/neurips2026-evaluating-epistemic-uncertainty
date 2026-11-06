"""Decomposition and views server of appa_al2.py, run in the fork-of-record env (appa/venv, clone appa/fork).

Reads one JSON request per line on stdin: {"test": run dir, "pool": run dir, "oracle": oracle run}; each run dir holds
predictions.npz and config.yaml as appa_bench2.py writes them. Runs the fork's compute_decomposition on both (as
appa_bench_ood.py does for the static runs), computes the test views of the absolute loss with appa_views.run_rows (the
rows of appa/views_*.csv), and answers with one JSON line: {"ok", "views", "pool_E", "pool_A"}. Everything the fork
prints goes to stderr; the answers go to the original stdout.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

_ANSWER = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import appa_views as AV  # noqa: E402
from experiments.epistemic_eval.scripts import compute_decomposition as CD  # noqa: E402


def handle(req: dict) -> dict:
    test, pool, oracle = (pathlib.Path(req[k]) for k in ("test", "pool", "oracle"))
    for d in (test, pool):
        if CD.main(["--run", str(d)]) != 0:
            raise RuntimeError(f"compute_decomposition failed for {d}")
    rows = [r for r in AV.run_rows(test, oracle, check=False) if r["loss"] == "absolute"]
    if len(rows) != 1:
        raise RuntimeError(f"expected one absolute-loss row, got {len(rows)}")
    z = np.load(pool / "decomposition_absolute.npz")
    return {"ok": True, "views": rows[0], "pool_E": np.asarray(z["E_hat"], np.float64).tolist(),
            "pool_A": np.asarray(z["A_hat"], np.float64).tolist()}


for line in sys.stdin:
    try:
        ans = handle(json.loads(line))
    except Exception as exc:  # noqa: BLE001
        ans = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _ANSWER.write(json.dumps(ans, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
