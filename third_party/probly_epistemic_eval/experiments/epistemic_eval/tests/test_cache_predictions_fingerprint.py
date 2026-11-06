"""Tests that the per-loss cache hashes change when predictions.npz changes.

``compute_decomposition._per_loss_hash`` and
``compute_metrics._config_hash`` include a fingerprint of the run's
``predictions.npz`` in addition to the (dataset, loss, support, schema,
method, seed) metadata. If ``predictions.npz`` is overwritten in place,
the metadata alone is unchanged, so without the fingerprint the
sidecar would still match and the cached decomposition and metrics
would be kept although they no longer belong to the predictions.

These tests run each script twice, change ``predictions.npz`` between
the runs while keeping every other input fixed, and check that the
output and its sidecar are rewritten on the second run.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DECOMP_SCRIPT = (
    _REPO_ROOT
    / "experiments"
    / "epistemic_eval"
    / "scripts"
    / "compute_decomposition.py"
)
_METRICS_SCRIPT = (
    _REPO_ROOT
    / "experiments"
    / "epistemic_eval"
    / "scripts"
    / "compute_metrics.py"
)


def _write_decomposition_inputs(
    tmp_path: Path,
    rng_seed: int,
) -> tuple[Path, Path]:
    """Create a synthetic run dir and dataset config for compute_decomposition."""
    rng = np.random.default_rng(rng_seed)
    logits = rng.standard_normal(size=(8, 4, 3)).astype(np.float32)
    indices = np.arange(8, dtype=np.int64)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "predictions.npz", logits=logits, indices=indices)

    dataset_cfg = {
        "name": "synthetic_fingerprint",
        "loader_kwargs": {"age_support": [20, 30, 40, 50]},
        "supported_losses": ["squared"],
        "extraction_mode": "linear_probe",
        "metadata": {"num_classes": 4},
    }
    cfg_path = tmp_path / "dataset.yaml"
    cfg_path.write_text(yaml.safe_dump(dataset_cfg))
    return run_dir, cfg_path


def _run_decomp(run_dir: Path, dataset_cfg: Path) -> None:
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(_DECOMP_SCRIPT),
            "--run",
            str(run_dir),
            "--dataset-config",
            str(dataset_cfg),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_compute_decomposition_invalidates_cache_when_predictions_change(
    tmp_path: Path,
) -> None:
    """Overwriting predictions.npz with new content rewrites the cache.

    Without the predictions fingerprint in the per-loss hash, the
    second run would skip the computation on a sidecar match and keep
    the outdated ``decomposition_squared.npz``. With the fingerprint,
    the hash changes and the file is rewritten with the new contents.
    """
    run_dir, dataset_cfg = _write_decomposition_inputs(tmp_path, rng_seed=1)
    _run_decomp(run_dir, dataset_cfg)
    cache_file = run_dir / "decomposition_squared.npz"
    sidecar = run_dir / "decomposition_squared.config_hash"
    assert cache_file.exists()
    first_hash = sidecar.read_text().strip()
    first_blob = np.load(cache_file)
    first_a_hat = first_blob["A_hat"].copy()

    # Overwrite predictions.npz with different content. Shape, schema
    # and dataset config are unchanged; only the values differ.
    rng2 = np.random.default_rng(99999)
    new_logits = rng2.standard_normal(size=(8, 4, 3)).astype(np.float32)
    np.savez_compressed(
        run_dir / "predictions.npz",
        logits=new_logits,
        indices=np.arange(8, dtype=np.int64),
    )

    # mtime resolution: ensure the next write registers as later.
    time.sleep(0.01)
    _run_decomp(run_dir, dataset_cfg)
    second_hash = sidecar.read_text().strip()
    second_blob = np.load(cache_file)
    second_a_hat = second_blob["A_hat"]

    assert second_hash != first_hash, (
        "_per_loss_hash should depend on predictions.npz contents; "
        "got identical hashes for two different prediction blobs."
    )
    # The decomposition is a deterministic function of predictions, so
    # changed predictions must produce a changed A_hat.
    assert not np.array_equal(first_a_hat, second_a_hat), (
        "decomposition cache appears stale after predictions changed."
    )


def _write_metrics_inputs(
    tmp_path: Path,
    loss: str,
    rng_seed: int,
) -> tuple[Path, Path]:
    """Create a synthetic run dir and oracle dir for compute_metrics."""
    rng = np.random.default_rng(rng_seed)
    n, k, s = 10, 4, 3
    run_dir = tmp_path / f"run_{loss}"
    oracle_dir = tmp_path / f"oracle_{loss}"
    run_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)

    logits = rng.standard_normal(size=(n, k, s)).astype(np.float32)
    indices = np.arange(n, dtype=np.int64)
    np.savez_compressed(
        run_dir / "predictions.npz", logits=logits, indices=indices
    )
    a_hat = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    e_hat = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    np.savez_compressed(
        run_dir / f"decomposition_{loss}.npz",
        A_hat=a_hat,
        E_hat=e_hat,
        H_hat=np.zeros(n, dtype=np.float32),
        indices=indices,
    )
    a_star = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    np.savez_compressed(
        oracle_dir / f"oracle_{loss}.npz",
        H_star=np.zeros(n, dtype=np.float32),
        A_star=a_star,
        E_star=np.zeros(n, dtype=np.float32),
        indices=indices,
    )
    p_star = rng.dirichlet(np.ones(k), size=n).astype(np.float32)
    np.savez_compressed(
        oracle_dir / "p_star.npz",
        p_star=p_star,
        support=np.arange(k, dtype=np.int64),
        indices=indices,
    )
    config = {
        "method": {"name": "synthetic_method"},
        "dataset": {"name": "synthetic_dataset"},
        "seed": 0,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    return run_dir, oracle_dir


def _run_metrics(run_dir: Path, oracle_dir: Path, loss: str) -> None:
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(_METRICS_SCRIPT),
            "--run",
            str(run_dir),
            "--loss",
            loss,
            "--oracle-run",
            str(oracle_dir),
            "--p-star-path",
            str(oracle_dir / "p_star.npz"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_compute_metrics_invalidates_cache_when_predictions_change(
    tmp_path: Path,
) -> None:
    """Overwriting predictions.npz with new content rewrites metrics_<loss>.json.

    Without the predictions fingerprint in the metrics ``_config_hash``,
    the second run would skip the rewrite on a sidecar match and keep
    an outdated ``metrics_cross_entropy.json`` next to the new
    predictions.npz.
    """
    loss = "cross_entropy"
    run_dir, oracle_dir = _write_metrics_inputs(tmp_path, loss, rng_seed=1)
    _run_metrics(run_dir, oracle_dir, loss)
    sidecar = run_dir / f"metrics_{loss}.config_hash"
    metrics_path = run_dir / f"metrics_{loss}.json"
    assert metrics_path.exists()
    first_hash = sidecar.read_text().strip()
    mtime_before = metrics_path.stat().st_mtime_ns

    # Overwrite predictions.npz with new content; everything else
    # (decomposition, oracle, p_star, config, seed, schema) is unchanged.
    rng2 = np.random.default_rng(8675309)
    n, k, s = 10, 4, 3
    new_logits = rng2.standard_normal(size=(n, k, s)).astype(np.float32)
    np.savez_compressed(
        run_dir / "predictions.npz",
        logits=new_logits,
        indices=np.arange(n, dtype=np.int64),
    )

    time.sleep(0.01)
    _run_metrics(run_dir, oracle_dir, loss)
    second_hash = sidecar.read_text().strip()
    mtime_after = metrics_path.stat().st_mtime_ns

    assert second_hash != first_hash, (
        "_config_hash should depend on predictions.npz contents; "
        "got identical hashes for two different prediction blobs."
    )
    assert mtime_after > mtime_before, (
        "metrics JSON was not rewritten after predictions.npz changed; "
        "the cache is poisoned."
    )
