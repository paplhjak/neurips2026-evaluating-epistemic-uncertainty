#!/usr/bin/env python3
"""Compute the regret-task and selective-prediction metrics of one run for one loss.

Reads ``<run>/predictions.npz`` (from :mod:`extract_uncertainties`),
``<run>/decomposition_<loss>.npz`` (from :mod:`compute_decomposition`),
``<oracle-run>/oracle_<loss>.npz`` and the annotator distribution p* in
``<oracle-run>/p_star.npz`` (both from :mod:`compute_oracle`). Method,
dataset, seed and output schema are read from ``<run>/config.yaml``. The
predictor is the mean class distribution of the cached predictions
(``_bma_from_predictions``). Its per-point realized regret E* against p*
is computed with
:func:`probly.quantification.realized_regret.compute_realized_regret`, and
its per-point realized total T* = A* + E* adds the Bayes risk A* of the
oracle file. The epistemic estimate ``E_hat`` is the selector score:
points with lower scores are accepted first.

Writes ``<run>/metrics_<loss>.json`` and the sidecar
``<run>/metrics_<loss>.config_hash`` (16 hex characters)::

    {
        "run_id":         "<run dir basename>",
        "method":         <method name>,
        "dataset":        <dataset name>,
        "loss":           <one of cross_entropy, zero_one, squared, absolute>,
        "seed":           <int>,
        "aurec":          <float>,
        "excess_aurec":   <float>,
        "n_aurec":        <float>,
        "aurc":           <float>,
        "pareto_gap":     <float>,
        "rho_Ahat_Ehat":     <float>,
        "rho_Ahat_Astar":    <float>,
        "rho_Ahat_regret":   <float>,
        "rho_Ehat_Astar":    <float>,
        "rho_Ehat_regret":   <float>,
        "rho_Astar_regret":  <float>,
        "n_test_points":  <int>,
        "config_hash":    "<16-char hex>",
        "_metrics_version":      <int>,
        "_aurec_version":        <int>,
        "_pareto_gap_version":   <int>,
        "git_commit":     "<hex>",
        "timestamp_utc":  "<ISO 8601 UTC>"
    }

``aurec`` is the area under the regret-coverage curve (AuReC) of
``E_hat`` against the realized regret E* (regret task). ``excess_aurec``
subtracts the AuReC of the oracle ordering by E*, and ``n_aurec`` is the
normalized n-AuReC (0 for the oracle ordering, 1 for a random ordering in
expectation). ``aurc`` is the area under the risk-coverage curve (AuRC) of
``E_hat`` against the realized total T* (selective prediction).
``pareto_gap`` is the Pareto gap between the oracle surface of (A*, E*)
and the surface reachable by selectors built from (``A_hat``,
``E_hat``). The ``rho_*`` entries are Spearman correlations between
``A_hat``, ``E_hat``, A* and the realized regret E* (``regret`` in the
key names); a correlation is NaN when either input is constant.

The JSON is left unchanged when ``metrics_<loss>.config_hash`` matches the
current hash, unless ``--force-recompute`` is given. The hash covers the
method, dataset, loss, seed, output schema, the bytes of
``predictions.npz``, ``_METRICS_VERSION``, ``_AUREC_VERSION`` and
``_PARETO_GAP_VERSION``.

Usage::

    python -m experiments.epistemic_eval.scripts.compute_metrics --run <run> --loss <loss> --oracle-run <oracle_run>

``--p-star-path`` overrides the default ``<oracle-run>/p_star.npz``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import typing
from typing import Any, cast

import numpy as np
import yaml

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.epistemic_eval.methods._base import hash_config  # noqa: E402
from probly.evaluation.pareto_gap import _PARETO_GAP_VERSION, pareto_gap  # noqa: E402
from probly.evaluation.regret_coverage import (  # noqa: E402
    _AUREC_VERSION,
    aurec,
    aurc,
    excess_aurec,
    n_aurec,
)
from probly.quantification.decomposition import OutputSchema  # noqa: E402
from probly.quantification.realized_regret import (  # noqa: E402
    LossName,
    compute_realized_regret,
)
from scipy.stats import spearmanr  # noqa: E402


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation, NaN if either input has zero variance.

    The correlations are stored in ``metrics_<loss>.json`` so that
    aggregation does not need to reload the per-run ``.npz`` files.
    """
    if a.std() <= 0 or b.std() <= 0:
        return float("nan")
    rho = spearmanr(a, b).statistic
    return float(rho) if rho is not None else float("nan")

#: Implementation version of this script (how the predictor, the risk and
#: the metric inputs are derived); written into the metrics files and the
#: cache hash so that cached results computed with a different version are
#: recomputed. Independent of ``_AUREC_VERSION`` and ``_PARETO_GAP_VERSION``.
_METRICS_VERSION: int = 4


def _git_commit() -> str:
    """Return the current git HEAD SHA, or ``"unknown"`` on failure."""
    result = subprocess.run(  # noqa: S603
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _predictions_fingerprint(predictions_path: Path) -> str:
    """Return a short hex digest of ``predictions.npz``'s file bytes.

    Same helper as in :mod:`compute_decomposition`. The digest changes
    when a run directory receives a new ``predictions.npz`` while
    ``method``, ``dataset``, ``loss``, ``seed`` and ``output_schema``
    stay the same, which invalidates the cached metrics.
    """
    return hashlib.blake2b(predictions_path.read_bytes(), digest_size=8).hexdigest()


def _config_hash(
    method: str,
    dataset: str,
    loss: str,
    seed: int,
    output_schema: str,
    predictions_path: Path,
) -> str:
    """Stable hash covering the fields that decide cache validity.

    ``output_schema`` is included so that metrics computed from a
    different cache layout are not reused. The predictions fingerprint is
    included so that a new ``predictions.npz`` with the same metadata
    invalidates the cache.
    """
    payload = {
        "method": method,
        "dataset": dataset,
        "loss": loss,
        "seed": int(seed),
        "output_schema": output_schema,
        "predictions_fingerprint": _predictions_fingerprint(predictions_path),
        "_metrics_version": int(_METRICS_VERSION),
        "_aurec_version": int(_AUREC_VERSION),
        "_pareto_gap_version": int(_PARETO_GAP_VERSION),
    }
    return hash_config(payload)


def _load_run_config(run_dir: Path) -> dict[str, Any]:
    """Read the ``config.yaml`` written by ``fit_uncertainty.py``."""
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        msg = f"config.yaml not found at {config_path}; was fit_uncertainty.py run?"
        raise FileNotFoundError(msg)
    return yaml.safe_load(config_path.read_text())


def _resolve_method_dataset_seed(run_dir: Path) -> tuple[str, str, int]:
    """Pull (method_name, dataset_name, seed) from the run's resolved config."""
    cfg = _load_run_config(run_dir)
    method_block = cfg.get("method") or {}
    dataset_block = cfg.get("dataset") or {}
    method = str(method_block.get("name") or "")
    dataset = str(dataset_block.get("name") or "")
    seed_val = cfg.get("seed")
    if not method or not dataset or seed_val is None:
        msg = (
            f"resolved config at {run_dir / 'config.yaml'} is missing method.name, "
            f"dataset.name or seed; got method={method!r}, dataset={dataset!r}, "
            f"seed={seed_val!r}."
        )
        raise KeyError(msg)
    return method, dataset, int(seed_val)


def _resolve_output_schema(run_dir: Path) -> str:
    """Read ``output_schema`` from the run's method config.

    Defaults to ``"logits_nks"`` when the field is absent. Raises
    ``TypeError`` if the field is not a string and ``ValueError`` if it
    is not a known schema.
    """
    cfg = _load_run_config(run_dir)
    method_block = cfg.get("method") or {}
    raw = method_block.get("output_schema")
    if raw is None:
        return "logits_nks"
    if not isinstance(raw, str):
        msg = (
            f"method config 'output_schema' must be a string, got "
            f"{type(raw).__name__}: {raw!r}."
        )
        raise TypeError(msg)
    valid = OutputSchema.__args__  # type: ignore[attr-defined]
    if raw not in valid:
        msg = (
            f"unknown output_schema {raw!r} in method config at "
            f"{run_dir / 'config.yaml'}; expected one of {valid!r}."
        )
        raise ValueError(msg)
    return raw


def _bma_from_predictions(
    predictions: dict[str, np.ndarray],
    schema: str,
) -> np.ndarray:
    """Return the categorical predictor implied by the cached arrays.

    Each schema collapses the cache to an ``(N, K)`` row-stochastic
    predictor, which :func:`compute_realized_regret` evaluates:

    * ``"logits_nks"``       -- ``softmax(logits, axis=1).mean(axis=2)``;
                                 the per-sample softmax averaged over
                                 the ``S`` axis (Bayesian model
                                 average over posterior samples). The
                                 softmax subtracts the per-sample
                                 maximum for numerical stability.
    * ``"evidential_alpha"`` -- ``alpha / alpha.sum(axis=1, keepdims=True)``;
                                 the mean of the Dirichlet predicted by
                                 a single forward pass (no ``S`` axis).
    * ``"ddu_probs_density"`` -- ``probs``, the cached softmax output of
                                 the DDU classifier head. The feature
                                 density is not part of the predictor.

    Args:
        predictions: Dict of cached arrays from ``predictions.npz``.
            The required keys depend on ``schema``.
        schema: One of the entries in
            :data:`probly.quantification.decomposition.OutputSchema`.

    Returns:
        ``(N, K) float64`` row-stochastic categorical predictor.

    Raises:
        ValueError: If ``schema`` is unknown, the schema-required
            keys are missing, or the cached arrays have the wrong
            shape.
    """
    if schema == "logits_nks":
        if "logits" not in predictions:
            msg = (
                f"schema={schema!r} requires `predictions['logits']`; "
                f"got keys {sorted(predictions)}."
            )
            raise ValueError(msg)
        logits = predictions["logits"]
        if logits.ndim != 3:
            msg = f"logits must be 3-D (N, K, S); got shape={logits.shape}."
            raise ValueError(msg)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        softmax = exp / exp.sum(axis=1, keepdims=True)
        return np.asarray(softmax.mean(axis=2), dtype=np.float64)
    if schema == "evidential_alpha":
        if "alpha" not in predictions:
            msg = (
                f"schema={schema!r} requires `predictions['alpha']`; "
                f"got keys {sorted(predictions)}."
            )
            raise ValueError(msg)
        alpha = np.asarray(predictions["alpha"], dtype=np.float64)
        if alpha.ndim != 2:
            msg = f"alpha must be 2-D (N, K); got shape={alpha.shape}."
            raise ValueError(msg)
        alpha0 = alpha.sum(axis=1, keepdims=True)
        return alpha / alpha0
    if schema == "ddu_probs_density":
        if "probs" not in predictions:
            msg = (
                f"schema={schema!r} requires `predictions['probs']`; "
                f"got keys {sorted(predictions)}."
            )
            raise ValueError(msg)
        probs = np.asarray(predictions["probs"], dtype=np.float64)
        if probs.ndim != 2:
            msg = f"probs must be 2-D (N, K); got shape={probs.shape}."
            raise ValueError(msg)
        return probs
    msg = (
        f"unknown output_schema: {schema!r}; expected one of "
        f"{OutputSchema.__args__!r}."  # type: ignore[attr-defined]
    )
    raise ValueError(msg)


def _load_decomposition(run_dir: Path, loss: str) -> tuple[np.ndarray, np.ndarray]:
    """Load only ``A_hat`` and ``E_hat`` from the per-loss decomposition cache."""
    path = run_dir / f"decomposition_{loss}.npz"
    if not path.exists():
        msg = (
            f"decomposition cache not found at {path}; run "
            f"compute_decomposition.py first."
        )
        raise FileNotFoundError(msg)
    blob = np.load(path, allow_pickle=False)
    return np.asarray(blob["A_hat"]), np.asarray(blob["E_hat"])


def _load_oracle(run_dir: Path, loss: str) -> tuple[np.ndarray, np.ndarray]:
    """Load only ``A_star`` and ``E_star`` from the per-loss oracle cache."""
    path = run_dir / f"oracle_{loss}.npz"
    if not path.exists():
        msg = f"oracle cache not found at {path}; run compute_oracle.py first."
        raise FileNotFoundError(msg)
    blob = np.load(path, allow_pickle=False)
    return np.asarray(blob["A_star"]), np.asarray(blob["E_star"])


def _load_p_star(p_star_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``p_star`` and ``support`` from a sidecar emitted by ``compute_oracle.py``."""
    if not p_star_path.exists():
        msg = f"p_star sidecar not found at {p_star_path}."
        raise FileNotFoundError(msg)
    blob = np.load(p_star_path, allow_pickle=False)
    if "p_star" not in blob.files or "support" not in blob.files:
        msg = (
            f"p_star sidecar at {p_star_path} is missing required keys; "
            f"got {blob.files}."
        )
        raise KeyError(msg)
    return np.asarray(blob["p_star"]), np.asarray(blob["support"])


def main(argv: list[str] | None = None) -> int:
    """Entry point. See module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run directory.")
    parser.add_argument(
        "--loss",
        type=str,
        required=True,
        # The choices are the values of the LossName Literal.
        choices=tuple(typing.get_args(LossName)),
    )
    parser.add_argument(
        "--oracle-run",
        type=Path,
        required=True,
        help="Directory holding oracle_<loss>.npz and (optionally) p_star.npz.",
    )
    parser.add_argument(
        "--p-star-path",
        type=Path,
        default=None,
        help=(
            "Override; defaults to <oracle-run>/p_star.npz. Useful for tests "
            "that build the sidecar at a non-standard location."
        ),
    )
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args(argv)

    run_dir: Path = args.run
    if not run_dir.exists():
        msg = f"run directory not found at {run_dir}."
        raise FileNotFoundError(msg)
    oracle_run: Path = args.oracle_run
    if not oracle_run.exists():
        msg = f"oracle run directory not found at {oracle_run}."
        raise FileNotFoundError(msg)
    p_star_path = args.p_star_path or (oracle_run / "p_star.npz")

    method, dataset, seed = _resolve_method_dataset_seed(run_dir)
    output_schema = _resolve_output_schema(run_dir)
    loss_str = str(args.loss)
    # The predictions fingerprint is part of the cache hash, so the
    # existence check comes before the cache-hit check; a sidecar left
    # from an earlier run cannot mask a missing predictions file.
    predictions_path = run_dir / "predictions.npz"
    if not predictions_path.exists():
        msg = (
            f"predictions.npz not found at {predictions_path}; run "
            f"extract_uncertainties.py first."
        )
        raise FileNotFoundError(msg)
    cfg_hash = _config_hash(
        method, dataset, loss_str, seed, output_schema, predictions_path
    )
    metrics_path = run_dir / f"metrics_{loss_str}.json"
    hash_path = run_dir / f"metrics_{loss_str}.config_hash"

    if (
        metrics_path.exists()
        and hash_path.exists()
        and hash_path.read_text().strip() == cfg_hash
        and not args.force_recompute
    ):
        print(
            f"cache hit for run={run_dir.name} loss={loss_str}; "
            f"skipping (sidecar matches)."
        )
        return 0

    pred_blob = np.load(predictions_path, allow_pickle=False)
    # Each output schema has its own keys (logits / alpha+evidence /
    # probs+density); "indices" is present for every schema and is kept
    # separate.
    if "indices" not in pred_blob.files:
        msg = (
            f"predictions.npz at {predictions_path} is missing the "
            f"required 'indices' key; got {list(pred_blob.files)}."
        )
        raise KeyError(msg)
    predictions: dict[str, np.ndarray] = {
        key: np.asarray(pred_blob[key])
        for key in pred_blob.files
        if key != "indices"
    }
    indices = np.asarray(pred_blob["indices"])

    a_hat, e_hat = _load_decomposition(run_dir, loss_str)
    a_star, e_star = _load_oracle(oracle_run, loss_str)
    p_star, support = _load_p_star(p_star_path)

    bma = _bma_from_predictions(predictions, output_schema)

    # The predictor, oracle, decomposition and p_star arrays must all
    # have one row per entry of ``indices``. The predictor stands in for
    # the schema-specific cached arrays, whose shapes
    # ``_bma_from_predictions`` has already validated.
    n = int(indices.shape[0])
    for arr_name, arr in [
        ("bma", bma),
        ("a_hat", a_hat),
        ("e_hat", e_hat),
        ("a_star", a_star),
        ("e_star", e_star),
        ("p_star", p_star),
    ]:
        if int(arr.shape[0]) != n:
            msg = (
                f"row-count mismatch on {arr_name}: got {arr.shape[0]}, "
                f"expected {n}."
            )
            raise ValueError(msg)

    regret = compute_realized_regret(
        p_star,
        bma,
        cast("LossName", loss_str),
        support,
    )

    # The selector score of both curves is the epistemic estimate E_hat.
    # AuRC's per-point risk is the realized total T* = E_y[ell(H_hat, y)]
    # with y ~ p* and H_hat the predictor above, computed as
    # regret + A_star since
    #   regret = E_y[ell(H_hat, y) - ell(H_star, y)]
    #   A_star = E_y[ell(H_star, y)]
    risk = regret.astype(np.float64) + a_star.astype(np.float64)
    aurec_value = aurec(e_hat, regret)
    excess_aurec_value = excess_aurec(e_hat, regret)
    n_aurec_value = n_aurec(e_hat, regret)
    aurc_value = aurc(e_hat, risk)
    # Pareto gap. In the paper's evaluation, E* is the per-point realized
    # regret of the trained predictor. The ``E_star`` stored in
    # oracle_<loss>.npz is zero by construction (the Bayes-optimal
    # predictor has no regret against itself; see
    # ``probly.quantification.oracle.compute_oracle``), and with it the
    # oracle-surface score ``(1-lambda) A* + lambda E*`` would rank by
    # ``a_star`` alone. The per-point ``regret`` is therefore passed as
    # E*, so the risk coordinate ``a + e`` of the surfaces is the
    # realized total T* = A* + E* and the regret coordinate ``e`` is the
    # realized regret E*.
    pareto_gap_value = pareto_gap(a_hat, e_hat, a_star, regret)

    # Spearman correlations between the estimates, the Bayes risk A* and
    # the realized regret E*, stored in the JSON so that aggregation
    # does not reload the per-run arrays. NaN when either input is
    # constant.
    a_hat_1d = np.asarray(a_hat, dtype=np.float64)
    e_hat_1d = np.asarray(e_hat, dtype=np.float64)
    a_star_1d = np.asarray(a_star, dtype=np.float64)
    regret_1d = np.asarray(regret, dtype=np.float64)
    rho_Ahat_Ehat = _spearman(a_hat_1d, e_hat_1d)
    rho_Ahat_Astar = _spearman(a_hat_1d, a_star_1d)
    rho_Ahat_regret = _spearman(a_hat_1d, regret_1d)
    rho_Ehat_Astar = _spearman(e_hat_1d, a_star_1d)
    rho_Ehat_regret = _spearman(e_hat_1d, regret_1d)
    rho_Astar_regret = _spearman(a_star_1d, regret_1d)

    payload: dict[str, Any] = {
        "run_id": run_dir.name,
        "method": method,
        "dataset": dataset,
        "loss": loss_str,
        "seed": int(seed),
        "aurec": float(aurec_value),
        "excess_aurec": float(excess_aurec_value),
        "n_aurec": float(n_aurec_value),
        "aurc": float(aurc_value),
        "pareto_gap": float(pareto_gap_value),
        "rho_Ahat_Ehat": rho_Ahat_Ehat,
        "rho_Ahat_Astar": rho_Ahat_Astar,
        "rho_Ahat_regret": rho_Ahat_regret,
        "rho_Ehat_Astar": rho_Ehat_Astar,
        "rho_Ehat_regret": rho_Ehat_regret,
        "rho_Astar_regret": rho_Astar_regret,
        "n_test_points": int(n),
        "config_hash": cfg_hash,
        "_metrics_version": int(_METRICS_VERSION),
        "_aurec_version": int(_AUREC_VERSION),
        "_pareto_gap_version": int(_PARETO_GAP_VERSION),
        "git_commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    metrics_path.write_text(json.dumps(payload, indent=2))
    hash_path.write_text(cfg_hash)
    print(f"wrote {metrics_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
