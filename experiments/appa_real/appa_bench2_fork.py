"""APPA-REAL SubEnsemble with MLP heads: appa_bench2.py with probly taken from the fork checkout (run tag 20261021fk).

The fork checkout ($EUEVAL_PROBLY_FORK, on PYTHONPATH, run with the upstream interpreter) is upstream probly 9b35ae48
with upstream's later SubEnsemble change: the head mlp_small on the shared encoder, and the warm-up head of the member
architecture initializes member 0. appa_bench.VENDOR points to the fork, so the method configs come from it as well.
Everything else is appa_bench2.py unchanged (recipe, early stopping, outputs). The script stops unless probly is
imported from a path containing probly_fork_cr.
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import appa_bench as AB  # noqa: E402

AB.VENDOR = eueval_paths.PROBLY_FORK
import appa_bench2 as B2  # noqa: E402
import probly  # noqa: E402

if __name__ == "__main__":
    if "probly_fork_cr" not in str(pathlib.Path(probly.__file__).resolve()):
        raise SystemExit(f"probly imported from {probly.__file__}, not the fork clone")
    raise SystemExit(B2.main())
