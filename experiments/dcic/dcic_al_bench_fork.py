"""DCIC active learning on the rerun branch of probly (MFVI and SubEnsemble): a wrapper of dcic_al_bench.py.

The loop of dcic_al_bench.py runs unchanged (500 initial labels plus 500 per round for 8 rounds, the same pools,
seeds and round-0 sharing as the native arms), with probly imported from the rerun branch
(PYTHONPATH=$EUEVAL_PROBLY_FORK/src), the method settings of dcic_bench_fork.py (--kl-scale, --prior-std,
--posterior-std for MFVI, --se-head for SubEnsemble; each applies only to its method) and the SubEnsemble warm-up of
upstream fda32b5 in the cached-feature trainer. Default output roots $EUEVAL_WORKDIR/al_dcic_fork/{prod,regret} and
regret tag 20261021_aldcicfk, so no round-0 cache of the other arms is read or written. The trajectory directory
also receives probly_provenance.json (branch, commit, settings, label mode).
    PYTHONPATH=$EUEVAL_PROBLY_FORK/src \
      $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python dcic_al_bench_fork.py --arm bayesian_eu \
      --dataset pig --seed 1 --kl-scale 1 --prior-std 0.05 --posterior-std 0.001

--al-labels majority (default) trains every round's learner on one label per image; --al-labels soft trains it on the
annotator distributions of the labeled images (dcic_bench.fit_rows with train_labels="soft", the protocol of the
static annotator-distribution runs), so an acquired image reveals its annotator distribution. The benchmark-native
learners, unchanged on this branch, run through the same wrapper (the annotator-distribution task lists
tasks/alsoft_fk500.txt and tasks/alsoft_fk250.txt hold all eight learners). Benthic is added in-process; it runs with
the budget 250 + 8 x 250 (--init-size/--acq-size).
"""

from __future__ import annotations

import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import argparse  # noqa: E402

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--al-labels", default="majority", choices=("majority", "soft"))
P, _rest = _pre.parse_known_args()
sys.argv = [sys.argv[0], *_rest]
import dcic_bench_fork as FK  # noqa: E402  (parses and removes the method-setting flags from sys.argv)
import dcic_al_bench as AL  # noqa: E402

REB = AL.REB

def install_al_options(AL, P) -> None:
    """Benthic in the dataset list; annotator-distribution training of every round's learner when P.al_labels == 'soft'."""
    if "benthic" not in AL.AL_DATASETS:
        AL.AL_DATASETS = (*AL.AL_DATASETS, "benthic")
    if P.al_labels == "soft":
        def train_on(label, key, seed, labeled, epochs, workers, tag):
            rows_tr, rows_va = AL.db.train_val_split(labeled, AL.dseed("dcic-al-val", key, label, seed, tag))
            return AL.db.fit_rows(label, key, seed, rows_tr, rows_va, epochs, workers, tag=tag, train_labels="soft")
        AL.train_on = train_on


def mark_label_mode(curve_dir: pathlib.Path, P) -> None:
    f = curve_dir / "curve.json"
    if P.al_labels == "soft" and f.exists():
        c = json.loads(f.read_text())
        c["label_mode"] = "soft"
        c["learner"] = c.get("learner", "").replace("hard labels", "annotator distributions (soft labels)")
        f.write_text(json.dumps(c, indent=1))

DEFAULTS = {"--out-root": str(REB / "al_dcic_fork/prod"), "--regret-root": str(REB / "al_dcic_fork/regret"),
            "--regret-tag": "20261021_aldcicfk"}


def main() -> int:
    FK.assert_fork()
    FK.DB.make_cfg = FK.make_cfg
    FK.DB.train_subensemble_cached = FK.train_subensemble_cached
    install_al_options(AL, P)
    argv = sys.argv[1:]
    for k, v in DEFAULTS.items():
        if k not in argv:
            argv += [k, v]
    sys.argv = [sys.argv[0], *argv]
    rc = AL.main()
    get = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
    out = (pathlib.Path(get("--out-root")) / f"{get('--dataset')}_{get('--arm')}_seed{get('--seed')}_n"
           f"{get('--init-size', 500)}+{get('--acq-size', 500)}x{get('--rounds', 8)}")
    mark_label_mode(out, P)
    if out.exists():
        (out / "probly_provenance.json").write_text(json.dumps(
            {"probly_repo": "github.com/paplhjak/probly", "branch": FK.BRANCH, "probly_commit": FK.fork_commit(),
             "probly_src": str(pathlib.Path(FK.probly.__file__).parent), "kl_scale": FK.A.kl_scale,
             "prior_std": FK.A.prior_std, "posterior_std": FK.A.posterior_std, "se_head": FK.A.se_head, "al_labels": P.al_labels,
             "runner": "bridge/dcic_al_bench_fork.py -> bridge/dcic_al_bench.py", "regret_tag": get("--regret-tag")},
            indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
