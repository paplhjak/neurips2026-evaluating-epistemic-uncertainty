#!/usr/bin/env python3
"""Extract and cache frozen-backbone features for the linear_probe mode (APPA-REAL).

Runs before ``fit_uncertainty`` for datasets with
``extraction_mode: linear_probe``. Builds ``backbone.architecture`` from
the dataset config (``torchvision.models.resnet101`` for APPA-REAL),
replaces its classification head with :class:`torch.nn.Identity`, loads
``backbone.weights_path`` and runs the backbone once over every image of
each split. Writes ``<cache-dir>/<split>.npz`` (default cache directory
``data/appa_real_features`` under the repository root) with
``features`` (float32 ``(N, feature_dim)``, 2048 for ResNet-101),
``filenames`` (object array) and, when the loader yields vote vectors,
``targets`` (float32 ``(N, K)``, the row-normalized annotator
distribution). A sidecar ``<split>.config_hash`` holds the hash of the
dataset config; a split whose cache and matching sidecar exist is
skipped unless ``--force-recompute`` is given.

Exits with code 1 if the config has no ``backbone`` section, if the
weights file is missing, or if a ``backbone_meta.yaml`` next to it
records a ``weights_sha256`` that differs from the file's sha256.

Usage::

    python -m experiments.epistemic_eval.scripts.extract_features \\
        --config experiments/epistemic_eval/configs/datasets/appa_real.yaml \\
        [--splits train valid test] [--cache-dir <dir>] [--force-recompute]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
import yaml

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.epistemic_eval.methods._base import hash_config  # noqa: E402


_DEFAULT_FEATURE_CACHE = _REPO_ROOT / "data" / "appa_real_features"


def _file_sha256(path: Path) -> str:
    """Return the sha256 hex digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_callable(dotted: str) -> Any:  # noqa: ANN401
    """Resolve a dotted path like ``a.b:c`` or ``a.b.c`` to a callable."""
    if ":" in dotted:
        module_path, attr = dotted.split(":", 1)
    else:
        module_path, _, attr = dotted.rpartition(".")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


def _build_backbone(arch: str, weights_path: Path) -> nn.Module:
    """Instantiate the backbone and load weights into it.

    Replaces the classification head (``fc`` or ``classifier``) with
    :class:`torch.nn.Identity` before loading, drops any ``fc.*`` and
    ``classifier.*`` entries from the checkpoint, and loads the rest
    with ``strict=True``. Head-stripped checkpoints (the APPA-REAL
    backbone has no ``fc.*`` keys) and full checkpoints both load, as
    long as the encoder keys match exactly. Accepts a raw state dict or
    a ``{"state_dict": ...}`` checkpoint. Works for
    ``torchvision.models.resnet101`` and for the small test models with
    an ``fc`` attribute.
    """
    factory = _resolve_callable(arch)
    backbone = factory()
    if hasattr(backbone, "fc") and isinstance(backbone.fc, nn.Module):
        backbone.fc = nn.Identity()
    elif hasattr(backbone, "classifier") and isinstance(backbone.classifier, nn.Module):
        backbone.classifier = nn.Identity()
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    # Drop any ``fc.*`` / ``classifier.*`` rows the saved file might still
    # carry: ``Identity`` has no parameters, so ``strict=True`` would
    # otherwise flag them as "unexpected keys". The encoder rows must
    # still match exactly.
    head_prefixes = ("fc.", "classifier.")
    state_dict = {
        k: v for k, v in state_dict.items() if not any(k.startswith(p) for p in head_prefixes)
    }
    backbone.load_state_dict(state_dict, strict=True)
    backbone.eval()
    return backbone


def _split_dataloader(dataset_config: dict[str, Any], split: str) -> Any:  # noqa: ANN401
    """Instantiate the dataset of the given split.

    Imports ``loader.module``, takes its class ``loader.class`` and
    calls it with ``loader_kwargs`` and ``split=<split>``.
    """
    loader_module = importlib.import_module(dataset_config["loader"]["module"])
    loader_cls = getattr(loader_module, dataset_config["loader"]["class"])
    kwargs = dict(dataset_config.get("loader_kwargs", {}))
    kwargs["split"] = split
    return loader_cls(**kwargs)


def _extract_features_for_split(
    backbone: nn.Module,
    dataset: Any,  # noqa: ANN401
    feature_dim: int,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Run ``backbone`` over every dataset item.

    Runs on GPU when one is available; falls back to CPU otherwise.
    The backbone is moved to the selected device once before the
    loop (it is frozen during feature extraction); per-batch tensors
    are then transferred just-in-time.

    Returns ``(features, filenames, targets)``. ``filenames`` is the
    dataset's own per-item filename when exposed; otherwise the
    integer index cast to string. ``targets`` is a ``(N, K)``
    row-stochastic float32 array when the dataset's ``__getitem__``
    yields ``(image, label_vector)`` tuples (``AppaReal`` yields vote
    counts, which are normalized per row); ``None`` when the dataset
    yields no label vectors (the synthetic fixtures in
    test_extract_features). :mod:`fit_uncertainty` trains the
    linear-probe head on ``targets`` and falls back to uniform labels
    when the cache lacks them.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(dataset)
    features = np.zeros((n, feature_dim), dtype=np.float32)
    filenames: list[str] = []
    targets: np.ndarray | None = None
    backbone = backbone.to(device)
    backbone.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            xs = []
            ys: list[torch.Tensor] = []
            for i in range(start, stop):
                item = dataset[i]
                if isinstance(item, tuple):
                    image = item[0]
                    if len(item) >= 2:
                        target = item[1]
                        if not torch.is_tensor(target):
                            target = torch.as_tensor(target)
                        # Treat the second element as a label vector
                        # only when it is at least 1-D. Scalar integer
                        # labels (e.g. ``(image, 0)`` from a test
                        # fixture) are ignored, which avoids a
                        # degenerate ``(N,)`` target array.
                        if target.ndim >= 1:
                            ys.append(target.to(torch.float32))
                else:
                    image = item
                if not torch.is_tensor(image):
                    image = torch.as_tensor(image)
                xs.append(image)
                fname = getattr(dataset, "filenames", None)
                if fname is not None:
                    filenames.append(str(fname[i]))
                else:
                    filenames.append(str(i))
            batch = torch.stack(xs, dim=0).to(device, dtype=torch.float32, non_blocking=True)
            out = backbone(batch)
            if out.ndim > 2:
                out = out.flatten(1)
            features[start:stop] = out.detach().cpu().numpy().astype(np.float32, copy=False)
            if ys:
                if targets is None:
                    k = int(ys[0].shape[-1]) if ys[0].ndim >= 1 else 1
                    targets = np.zeros((n, k), dtype=np.float32)
                stacked = torch.stack(ys, dim=0).cpu().numpy().astype(np.float32, copy=False)
                # Normalize each row to a probability vector. AppaReal
                # yields integer vote counts; the wrappers' soft-label
                # cross-entropy expects row-stochastic targets. Rows
                # that are already normalized stay unchanged up to
                # float32 rounding; all-zero rows stay zero.
                row_sums = stacked.sum(axis=1, keepdims=True)
                row_sums = np.where(row_sums == 0, 1.0, row_sums)
                targets[start:stop] = stacked / row_sums
    return features, np.asarray(filenames, dtype=object), targets


def main(argv: list[str] | None = None) -> int:
    """Entry point. See module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Dataset YAML config.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override the feature-cache directory (mainly for tests).",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "valid", "test"],
        help="Splits to extract.",
    )
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args(argv)

    dataset_config = yaml.safe_load(args.config.read_text())
    backbone_cfg = dataset_config.get("backbone")
    if backbone_cfg is None:
        print("dataset config has no 'backbone' section; nothing to extract.", file=sys.stderr)
        return 1
    weights_path = Path(backbone_cfg["weights_path"])
    feature_dim = int(backbone_cfg["feature_dim"])
    arch = str(backbone_cfg["architecture"])

    # Missing or mismatching weights: print the remedy to stderr and
    # exit with code 1 instead of raising a traceback.
    if not weights_path.exists():
        print(
            f"APPA-REAL backbone weights not found at {weights_path}.\n"
            f"Place the resnet101_CSFD16_weights.pth file at this path\n"
            f"(or update the dataset config to point elsewhere). See\n"
            f"assets/appa_real_backbone/backbone_meta.yaml for its provenance.",
            file=sys.stderr,
        )
        return 1
    meta_path = weights_path.parent / "backbone_meta.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(meta_path.read_text()) or {}
        expected_sha = meta.get("weights_sha256")
        if expected_sha is not None:
            actual_sha = _file_sha256(weights_path)
            if actual_sha.lower() != str(expected_sha).lower():
                print(
                    f"Backbone weights at {weights_path} do not match recorded sha256 in\n"
                    f"backbone_meta.yaml. Refusing to proceed.",
                    file=sys.stderr,
                )
                return 1

    cache_dir = args.cache_dir or _DEFAULT_FEATURE_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = hash_config(dataset_config)

    backbone = _build_backbone(arch, weights_path)

    for split in args.splits:
        cache_file = cache_dir / f"{split}.npz"
        sidecar = cache_dir / f"{split}.config_hash"
        if cache_file.exists() and sidecar.exists() and not args.force_recompute:
            if sidecar.read_text().strip() == cfg_hash:
                print(f"cache hit for split={split}; skipping (sidecar matches).")
                continue
        dataset = _split_dataloader(dataset_config, split)
        features, filenames, targets = _extract_features_for_split(
            backbone, dataset, feature_dim
        )
        if targets is not None:
            np.savez_compressed(
                cache_file,
                features=features,
                filenames=filenames,
                targets=targets,
            )
        else:
            np.savez_compressed(cache_file, features=features, filenames=filenames)
        sidecar.write_text(cfg_hash)
        print(
            f"wrote {cache_file} ({features.shape[0]} samples"
            f"{', with targets' if targets is not None else ''})."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
