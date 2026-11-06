"""Align the CIFAR-10 PNG test set with the CIFAR-10H ordering.

The CIFAR-10H annotator counts
(``data/cifar10h/cifar-10h-master/data/cifar10h-counts.npy``) are
indexed in the official CIFAR-10 test order (the order of the images
in the official pickled ``test_batch``). The PNG test set
(``data/cifar10-raw-images/images/test/<ClassName>/*.png``) is
organized by class instead.

The CIFAR-10H raw CSV (``cifar10h-raw.csv`` inside
``data/cifar10h/cifar-10h-master/data/cifar10h-raw.zip``) provides the
cross-reference: every annotation row has both ``image_filename`` (the
PNG basename) and ``cifar10_test_test_idx`` (the official test index in
``[0, 10000)``). :func:`build_canonical_permutation` parses that CSV
and returns the permutation that reorders the PNG set into the official
order.

:func:`load_p_star_from_counts` builds the annotator distribution
``p*``: row ``i`` of ``cifar10h-counts.npy`` is the vote histogram of
the image at official index ``i``, normalized to probabilities.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile

import numpy as np

from experiments.epistemic_eval.datasets.cifar10_from_pngs import CIFAR10FromPNGs

CANONICAL_TEST_SIZE = 10_000


def _build_filename_to_canonical_idx(raw_zip: Path) -> dict[str, int]:
    """Parse cifar10h-raw.csv inside ``raw_zip`` into ``{filename: canonical_idx}``.

    The CSV has one row per annotation (about 50 per image); the first
    index seen for each filename is kept, and later rows must agree
    with it. Rows with an empty index are skipped.
    """
    if not raw_zip.is_file():
        msg = f"cifar10h-raw.zip not found at {raw_zip}."
        raise FileNotFoundError(msg)
    mapping: dict[str, int] = {}
    with zipfile.ZipFile(raw_zip) as zf:
        with zf.open("cifar10h-raw.csv") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
            for row in reader:
                fname = row["image_filename"]
                idx_str = row["cifar10_test_test_idx"]
                if not idx_str:
                    continue
                idx = int(idx_str)
                if not (0 <= idx < CANONICAL_TEST_SIZE):
                    msg = f"canonical index {idx} for {fname!r} out of [0, {CANONICAL_TEST_SIZE})."
                    raise ValueError(msg)
                if fname in mapping:
                    if mapping[fname] != idx:
                        msg = (
                            f"filename {fname!r} maps to multiple canonical indices "
                            f"({mapping[fname]} and {idx}); CSV is inconsistent."
                        )
                        raise ValueError(msg)
                else:
                    mapping[fname] = idx
    return mapping


def build_canonical_permutation(
    png_root: Path,
    raw_zip: Path,
) -> np.ndarray:
    """Return the permutation that reorders ``CIFAR10FromPNGs(test)`` into the official order.

    ``perm[i]`` is the index into ``CIFAR10FromPNGs(test)`` of the
    item whose official CIFAR-10 test index is ``i``:

        perm = build_canonical_permutation(...)
        ds = CIFAR10FromPNGs(png_root, train=False)
        # ds[perm[0]] is the canonical-index-0 image, etc.

    Args:
        png_root: Root containing ``test/<ClassName>/*.png``.
        raw_zip: Path to ``cifar10h-raw.zip``.

    Returns:
        Length-10000 ``int64`` permutation array.

    Raises:
        FileNotFoundError: If either input is missing.
        ValueError: If alignment fails (size mismatch, missing
            filenames, or duplicate canonical indices).
    """
    fname_to_canonical = _build_filename_to_canonical_idx(raw_zip)

    ds = CIFAR10FromPNGs(root=png_root, train=False)
    if len(ds) != CANONICAL_TEST_SIZE:
        msg = (
            f"PNG test set has {len(ds)} images; expected {CANONICAL_TEST_SIZE} "
            f"to match canonical CIFAR-10 test ordering."
        )
        raise ValueError(msg)

    canonical_to_png_idx = np.full(CANONICAL_TEST_SIZE, -1, dtype=np.int64)
    for png_idx, (path, _label) in enumerate(ds._items):  # noqa: SLF001
        fname = path.name
        canonical_idx = fname_to_canonical.get(fname)
        if canonical_idx is None:
            msg = (
                f"PNG basename {fname!r} not found in cifar10h-raw.csv; "
                f"cannot align to canonical order."
            )
            raise ValueError(msg)
        if canonical_to_png_idx[canonical_idx] != -1:
            msg = (
                f"two PNG files claim canonical index {canonical_idx}: "
                f"{ds._items[canonical_to_png_idx[canonical_idx]][0].name!r} "  # noqa: SLF001
                f"and {fname!r}."
            )
            raise ValueError(msg)
        canonical_to_png_idx[canonical_idx] = png_idx

    if (canonical_to_png_idx == -1).any():
        missing = int((canonical_to_png_idx == -1).sum())
        msg = f"{missing} canonical indices have no PNG match."
        raise ValueError(msg)

    return canonical_to_png_idx


def load_p_star_from_counts(counts_path: Path) -> np.ndarray:
    """Load the CIFAR-10H counts and normalize them to a row-stochastic ``p*``.

    Args:
        counts_path: Path to ``cifar10h-counts.npy``.

    Returns:
        Float32 ``(10000, 10)`` array; each row sums to 1.

    Raises:
        ValueError: If the array does not have shape ``(10000, 10)`` or
            a row sums to 0.
    """
    counts = np.load(counts_path)
    if counts.shape != (CANONICAL_TEST_SIZE, 10):
        msg = f"cifar10h-counts.npy has shape {counts.shape}; expected (10000, 10)."
        raise ValueError(msg)
    counts = counts.astype(np.float32)
    rowsum = counts.sum(axis=1, keepdims=True)
    if (rowsum == 0).any():
        msg = "cifar10h-counts.npy contains a row that sums to 0; cannot normalise."
        raise ValueError(msg)
    return counts / rowsum
