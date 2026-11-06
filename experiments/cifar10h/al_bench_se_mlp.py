"""CIFAR-10 active learning of SubEnsemble with MLP heads: al_bench.py run with probly from the fork checkout.

The arm subensemble_eu (acquisition by the epistemic estimate under the log loss), seeds 1-3. al_bench.py runs
unchanged with probly from the fork checkout ($EUEVAL_PROBLY_FORK, whose training code includes upstream's SubEnsemble
warm-up for mlp_small heads) and with the method config of upstream's retrained seed-1 checkpoint
(artifacts_se_mlp/subensemble_resnet18_cifar10_1_v2, head mlp_small) instead of the newest version in artifacts/.
Outputs go to al_se_mlp/{prod,regret} with the regret-run prefix 20261022.
Run (GPU): PYTHONPATH=$EUEVAL_PROBLY_FORK/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python bridge/al_bench_se_mlp.py --arm subensemble_eu --seed S
"""
from __future__ import annotations

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import torch  # noqa: E402

import al_bench as AB  # noqa: E402
import probly  # noqa: E402

ART = AB.REB / "artifacts_se_mlp" / "subensemble_resnet18_cifar10_1_v2"
_load_pool_config = AB.load_pool_config


def load_pool_config(bench_name: str) -> dict:
    if bench_name != "subensemble":
        return _load_pool_config(bench_name)
    pts = sorted(ART.glob("*.pt"))
    if len(pts) != 1:
        raise SystemExit(f"expected one checkpoint in {ART}")
    cfg = dict(torch.load(pts[0], map_location="cpu", weights_only=False)["config"])
    head = ((cfg.get("method") or {}).get("params") or {}).get("head")
    if head != "mlp_small":
        raise SystemExit(f"{pts[0]}: head {head!r}, expected mlp_small")
    return cfg


_build_train_kwargs = AB.bench_train._build_train_kwargs


def build_train_kwargs(cfg):
    """The defaults upstream's train.main sets (train.py: setdefault num_classes, base_model_name), which the fork's
    SubEnsemble warm-up reads and al_bench.py, which calls train_model directly, does not pass."""
    kw = _build_train_kwargs(cfg)
    kw.setdefault("num_classes", 10)
    kw.setdefault("base_model_name", cfg.base_model)
    return kw


def main() -> int:
    if "probly_fork_cr" not in str(pathlib.Path(probly.__file__).resolve()):
        raise SystemExit(f"probly imported from {probly.__file__}, not the fork clone")
    AB.load_pool_config = load_pool_config
    AB.bench_train._build_train_kwargs = build_train_kwargs
    argv = sys.argv[1:]
    for k, v in (("--out-root", str(AB.REB / "al_se_mlp/prod")), ("--regret-root", str(AB.REB / "al_se_mlp/regret")),
                 ("--regret-prefix", "20261022")):
        if k not in argv:
            argv += [k, v]
    sys.argv = [sys.argv[0], *argv]
    return AB.main()


if __name__ == "__main__":
    raise SystemExit(main())
