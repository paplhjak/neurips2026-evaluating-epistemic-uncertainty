#!/usr/bin/env python3
"""Build the CIFAR-10H annotator distribution ``p_star.npz`` from the human label counts.

Reads ``data/cifar10h/cifar-10h-master/data/cifar10h-counts.npy`` (shape
``(10000, 10)``; per-image label counts over the 10 CIFAR-10 classes for
the CIFAR-10 test set, as obtained by :mod:`download_cifar10h`), divides
each row by its total and writes ``data/cifar10h/p_star.npz`` with::

    p_star:  (10000, 10) float32  -- annotator distribution p*(y | x), rows sum to 1.
    support: (10,)       int64    -- arange(10), the class indices.
    indices: (10000,)    int64    -- arange(10000), the test-set index of each row.

The file is the ``--p-star-path`` input of :mod:`compute_oracle`. It does
not depend on the method or the seed, so it is built once.

The counts must be a non-empty 2-D array of finite, non-negative values
without zero-sum rows, and the rows of ``p_star`` must sum to 1 within
``1e-6``; otherwise ``ValueError`` is raised. If the output file already
holds the same ``support`` and ``indices`` and a ``p_star`` equal within
``atol=1e-12``, the script prints ``skipped: <path> exists`` and exits
with 0; ``--force`` rewrites it.

Usage::

    python -m experiments.epistemic_eval.scripts.prepare_cifar10h_p_star [--force]

``--counts-path`` and ``--output-path`` override the default paths above.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent

# Default input and output paths; --counts-path and --output-path
# override them (e.g. in tests on synthetic data).
_DEFAULT_COUNTS_PATH = (
    _REPO_ROOT / "data" / "cifar10h" / "cifar-10h-master" / "data" / "cifar10h-counts.npy"
)
_DEFAULT_OUTPUT_PATH = _REPO_ROOT / "data" / "cifar10h" / "p_star.npz"

_ROW_SUM_ATOL = 1e-6


def build_p_star(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Convert per-image vote counts to a row-stochastic ``p_star`` triple.

    Args:
        counts: ``(N, K)`` integer (or any non-negative real) array of
            per-image label counts. Every row must have at least one
            non-zero entry, which holds for CIFAR-10H (about 51 human
            labels per image).

    Returns:
        Dict with ``p_star``, ``support``, ``indices`` (see module
        docstring for shapes / dtypes / contracts).

    Raises:
        ValueError: If ``counts`` is not 2-D, contains negative
            entries, has a zero-sum row, or contains non-finite
            values.
    """
    arr = np.asarray(counts)
    if arr.ndim != 2:
        msg = f"`counts` must be 2-D with shape (N, K), got ndim={arr.ndim} shape={arr.shape}."
        raise ValueError(msg)
    if arr.size == 0:
        msg = f"`counts` must be non-empty, got shape={arr.shape}."
        raise ValueError(msg)
    arr_float = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr_float)):
        msg = "`counts` must contain only finite values (no NaN or inf)."
        raise ValueError(msg)
    if np.any(arr_float < 0):
        msg = "`counts` must be non-negative."
        raise ValueError(msg)
    row_totals = arr_float.sum(axis=1)
    if np.any(row_totals == 0):
        msg = "`counts` has a zero-sum row; cannot normalise to a probability distribution."
        raise ValueError(msg)
    p_star = (arr_float / row_totals[:, None]).astype(np.float32, copy=False)
    n, k = p_star.shape

    # Rows must sum to 1 within _ROW_SUM_ATOL; the float32 cast is the
    # main source of deviation.
    new_sums = p_star.sum(axis=1, dtype=np.float64)
    drift = float(np.max(np.abs(new_sums - 1.0)))
    if drift > _ROW_SUM_ATOL:
        msg = (
            f"row sums deviate from 1.0 by {drift:.3e}, exceeds atol={_ROW_SUM_ATOL:.0e}; "
            f"check input counts."
        )
        raise ValueError(msg)
    return {
        "p_star": p_star,
        "support": np.arange(k, dtype=np.int64),
        "indices": np.arange(n, dtype=np.int64),
    }


def _matches_existing(output_path: Path, candidate: dict[str, np.ndarray]) -> bool:
    """Return True iff ``output_path`` exists and its arrays match ``candidate``.

    Uses ``np.array_equal`` for ``indices`` and ``support`` and
    ``np.allclose`` (``atol=1e-12``, ``rtol=0``) for ``p_star``, so any
    larger difference (e.g. ``1e-6`` from a different accumulation
    order) causes a rewrite.
    """
    if not output_path.is_file():
        return False
    try:
        cached = np.load(output_path, allow_pickle=False)
    except (OSError, ValueError):
        return False
    required = {"p_star", "support", "indices"}
    if not required.issubset(cached.files):
        return False
    if cached["p_star"].shape != candidate["p_star"].shape:
        return False
    if not np.array_equal(cached["support"], candidate["support"]):
        return False
    if not np.array_equal(cached["indices"], candidate["indices"]):
        return False
    return bool(np.allclose(cached["p_star"], candidate["p_star"], atol=1e-12, rtol=0.0))


def main(argv: list[str] | None = None) -> int:
    """Entry point. See module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts-path",
        type=Path,
        default=_DEFAULT_COUNTS_PATH,
        help=(
            "Path to cifar10h-counts.npy. Default: "
            "data/cifar10h/cifar-10h-master/data/cifar10h-counts.npy."
        ),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=_DEFAULT_OUTPUT_PATH,
        help="Path to write p_star.npz. Default: data/cifar10h/p_star.npz.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite p_star.npz unconditionally (skip the idempotence check).",
    )
    args = parser.parse_args(argv)

    counts_path: Path = args.counts_path
    output_path: Path = args.output_path

    if not counts_path.is_file():
        msg = (
            f"counts file not found at {counts_path}; "
            f"run download_cifar10h.py first or pass --counts-path."
        )
        print(msg, file=sys.stderr)
        return 1

    counts = np.load(counts_path, allow_pickle=False)
    candidate = build_p_star(counts)

    if not args.force and _matches_existing(output_path, candidate):
        print(f"skipped: {output_path} exists")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        p_star=candidate["p_star"],
        support=candidate["support"],
        indices=candidate["indices"],
    )
    n, k = candidate["p_star"].shape
    print(f"wrote {output_path} (n={n}, k={k}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
