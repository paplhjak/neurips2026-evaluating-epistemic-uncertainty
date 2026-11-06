# DCIC: static runs, far OOD, active learning

The scripts that produced the DCIC results of the paper: the static runs of the 15 methods on the eight real DCIC
datasets under both kinds of training labels, the far-OOD evaluation, and active learning. The variables, the
installation and the flat layout in which the scripts run are described in [`../README.md`](../README.md):
`../install_workdir.sh` copies this directory into `$EUEVAL_WORKDIR/bridge/` and `tasks/` into
`$EUEVAL_WORKDIR/bridge/tasks/`. The scripts import each other by module name, and the SLURM scripts call
`bridge/<script>` relative to the working directory, so they run only from that layout. SLURM scripts are submitted
from `$EUEVAL_WORKDIR` (`#SBATCH --output` is `logs/...`); set the partition with `SBATCH_PARTITION` or
`--partition`.

## Protocol

* **Datasets.** The eight real DCIC datasets, Benthic, MiceBone, Pig, Plankton, QualityMRI, Treeversity#1,
  Treeversity#6 and Turkey (keys `benthic`, `mice_bone`, `pig`, `plankton`, `quality_mri`, `treeversity_1`,
  `treeversity_6`, `turkey`). The synthetic dataset (`dcic_synthetic`) serves only as an OOD set and in one
  active-learning table. The data are the fold directories `$EUEVAL_PROBLY_RECORD/data/<Name>` with the dataset
  configs `experiments/epistemic_eval/configs/datasets/<key>.yaml` of the epistemic-eval fork; they are not
  redistributed here.
* **Model and folds.** torchvision ResNet-18 with ImageNet weights and a fresh K-class head. Five folds; the test
  fold of seed s is `sorted(folds)[s % 5]`, so it rotates with the seed; 10% of the remaining folds is the validation
  split (early stopping). Seeds 1-3. Recipe of the base networks and the benchmark-native methods: AdamW lr 3e-4,
  weight decay 1e-4, batch 32, cosine schedule, 100 epochs, early stopping with patience 20, horizontal flips, 224 px.
  Evidential and DDU use the fork's own training of these methods (SGD lr 3e-3, momentum 0.9, weight decay 1e-4,
  cosine schedule, 100 epochs, the state of the best validation loss).
* **Training labels.** Two kinds: the annotator distribution of each image (normalized vote histogram; main text;
  `soft` in the code) and one label per image (the argmax of the votes; appendix; `majority` or `hard` in the code).
* **Methods.** 15. DropConnect with p = 0.1 is added on DCIC. MC-Dropout and DropConnect with p = 0.1 and the
  last-layer Laplace approximation are post hoc on one trained base network. The runs come from these scripts:

  | Methods | Annotator distribution | One label per image |
  |---|---|---|
  | Deep Ensemble, Evidential, DDU, MC-Dropout p = 0.1 | archived runs of the epistemic-eval fork | `dcic_fork_labels.py` |
  | Laplace (last layer), DropConnect p = 0.1 | `dcic_posthoc.py` on the archived base network | `dcic_fork_labels.py` (`basecls`, then `dcic_posthoc.run_cell`) |
  | SNGP, PostNet, NatPN, MC-Dropout p = 0.5, DropConnect p = 0.5, BatchEnsemble | `dcic_bench.py --train-labels soft` | `dcic_bench.py` |
  | MFVI, SubEnsemble | `dcic_bench_fork.py`, soft | `dcic_bench_fork.py`, majority |
  | SWAG | `dcic_bench_up.py`, soft | `dcic_bench_up.py`, majority |

  `dcic_bench.py` and its task lists cover all nine methods of `al_bench.METHODS`; MFVI and SubEnsemble enter the
  tables from `dcic_bench_fork.py`.
* **Settings chosen on validation data.** The SWAG learning rate and collection window (`dcic_swag_select.py`: lr
  1e-2, all 40 epochs), the MFVI prior and KL scale, and the SubEnsemble multi-layer heads (`tasks/dcic_fk_sweep.txt`
  with `dcic_bench_fork.py`: prior std 0.05, posterior std 0.001, `kl_scale` 1; head `mlp_small`).
* **Evaluation.** Every run, whichever checkout trained it, is evaluated in a second stage by the epistemic-eval fork:
  `compute_decomposition.py` and `compute_metrics.py` (log and 0/1 loss) of
  `$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/scripts/`, against the per-seed oracle run
  `$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260504_main_oracle_<ds>_seed<s>` (written by the fork's
  `prepare_dcic_p_star.py` and `compute_oracle.py`). The views, the Brier loss and the true components are computed
  from these run directories by the scripts of [`../common/`](../common/README.md).
* **OOD.** The OOD sets of each dataset are the test images of the other DCIC datasets (the seed-matched test folds),
  scored with the method's epistemic estimate; AUROC with OOD as the positive class.
* **Active learning.** 7 datasets (not QualityMRI). The pool is the seed's four non-test folds; 500 initial labels
  plus 500 per round for 8 rounds (Benthic 250 plus 250); the learner is retrained after every round. Arms:
  `<method>_eu` and `<method>_tu` (acquisition by the epistemic or the total estimate), the heuristics random,
  margin, entropy and least confidence, and the true quantities of the current model, `oracle_eu` (E\*),
  `oracle_au` (A\*) and `oracle_tu` (T\*). Each trajectory writes `curve.json` (test accuracy per round) and one
  regret run directory per round.

## probly checkouts

| Name | Variable | Checkout | Interpreter |
|---|---|---|---|
| epistemic-eval fork | `EUEVAL_PROBLY_RECORD` | the authors' probly fork, released as the overlay `third_party/probly_epistemic_eval` on upstream probly 5dd45a07; holds the DCIC data, the archived runs and the oracle runs | a uv venv per job (`uv venv --python=3.13`, `uv sync --frozen`); laplace-torch 0.2.2.2 added where Laplace is fitted |
| upstream probly | `EUEVAL_PROBLY_UPSTREAM` | github.com/pwhofman/probly at `9b35ae48` | its `.venv`, `PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src` |
| rerun branch | `EUEVAL_PROBLY_FORK` | upstream `9b35ae48` plus the upstream commits `1913590` (MFVI: KL penalty `kl_scale / N`) and `fda32b5` (SubEnsemble: `mlp_small` head, warm-up head seeds member 0, cloned backbone) | the upstream interpreter with `PYTHONPATH=$EUEVAL_PROBLY_FORK/src` |
| probly benchmark | `EUEVAL_PROBLY_BENCH` | the probly benchmark checkout (`probly_benchmark`) of the benchmark-native methods | its `.venv`, `PYTHONPATH=$EUEVAL_PROBLY_BENCH/src` |

The scripts also read `EUEVAL_WORKDIR` (outputs) and `EUEVAL_SCRATCH` (SWAG statistics and the large
active-learning roots).

## Scripts: static runs

All outputs are under `$EUEVAL_WORKDIR` unless stated. A run directory holds `predictions.npz` (fork schema),
`config.yaml`, `meta.json`, `views.json` (accuracy, selective-prediction AUROC, far-OOD AUROC against every other
DCIC dataset) and, after stage 2, `decomposition_*.npz` and `metrics_{cross_entropy,zero_one}.json`.

| Script | Checkout | What it does | Output |
|---|---|---|---|
| `dcic_bench.py`, `dcic_bench.sbatch` | benchmark, then fork (stage 2) | Trains one benchmark-native method on one dataset and seed with the training loop of the probly benchmark and the DCIC recipe (AMP, gradient clipping 1.0; BatchEnsemble batch 8 x 10 members; SubEnsemble heads on cached backbone features; MFVI with weight decay 0). `TRAIN_LABELS=majority` or `soft`; `TASKFILE`, `OUT_ROOT`, `EXTRA` | `runs_dcic/20260906_bench_<label>_<ds>_seed<s>/` (one label), `runs_dcic_labels/20261001_lbl_<label>_soft_<ds>_seed<s>/` (annotator distribution); also `model.pt` |
| `dcic_soft_labels.py` | benchmark | Imported by `dcic_bench.py` for `--train-labels soft`: rebinds, in the running process, the benchmark functions that need integer targets (accuracy, PostNet loss and class counts, the HetNet and BatchEnsemble epochs) to their generalizations for probability targets | none |
| `dcic_posthoc.py`, `dcic_posthoc.sbatch` | fork + laplace-torch | Last-layer Laplace (Kronecker-factored, prior precision by marginal likelihood, 20 GLM samples) and DropConnect p = 0.1 (20 passes) on the archived base network `*_main_basecls_<ds>_seed<s>`; one array task per dataset (`DATASETS`) | `runs_dcic/20260906_bench_{laplace,dropconnect}_<ds>_seed<s>/` |
| `dcic_fork_labels.py`, `dcic_fork_labels.sbatch` | fork | Runs the fork's own training and stage code in-process with every DCIC training and validation loader patched to one-hot majority targets (`LABELS=hard`), with the seeds, folds, splits, batch order and hyperparameters of the archived run of the same cell asserted equal. Task lines `method dataset seed`, method in `basecls`, `ensemble`, `evidential`, `ddu`; `basecls` also fits MC-Dropout p = 0.1, Laplace and DropConnect p = 0.1 on the new base network. Steps: training, stages, views (far OOD through `dcic_ood.run_one`), comparison with the archived run, check. `LABELS=soft` (root `runs_dcic_labels_control`) keeps the annotator distribution as a control of the label patch. Environment: `LABELS`, `ROOT`, `TASKFILE` (required), `TAG`, `EVAL_WORKERS`, `NUM_WORKERS` | `runs_dcic_labels/<TAG>_lbl_<method>_hard_<ds>_seed<s>/` (default `TAG` 20261001), also `labels.json`, `compare_archived.json`, `check.json` |
| `dcic_bench_up.py`, `dcic_bench_up.sbatch` | upstream, then fork | `dcic_bench.py` on upstream probly; used for SWAG: base network with the DCIC recipe, then 40 epochs of SGD at the constant lr 1e-2 (momentum 0.9, weight decay 1e-4), one SWAG collection per epoch (`max_rank` 20, scale 0.5), 30 posterior draws with BatchNorm re-estimated on the training images. Task lines `label dataset seed majority\|soft [args]` | `runs_dcic_up/20261020_up_swag_<hard\|soft>_<ds>_seed<s>/`; SWAG statistics in `$EUEVAL_SCRATCH/dcic_up_swag/` (about 1 GB per run) |
| `dcic_swag_select.py`, `dcic_swag_select.sbatch` | upstream | SWAG learning rate (3e-3, 1e-2, 3e-2) and collection window (all 40 or the last 20 epochs) by the validation log-loss of the SWAG predictive; Benthic and Pig, seed 1, one label per image | `reports/dcic_up_swag_select/*.json` |
| `dcic_bench_fork.py`, `dcic_bench_fork.sbatch` | rerun branch, then fork | Wrapper of `dcic_bench_up.py` for MFVI (`--kl-scale`, `--prior-std`, `--posterior-std`) and SubEnsemble (`--se-head`, with the warm-up of `fda32b5`); adds the validation predictive to `meta.json`. Task lines `label dataset seed majority\|soft variant\|- [args]`; `STAGE2=0` skips stage 2 | `runs_dcic_fork/20261021_fk_<label>[-<variant>]_<hard\|soft>_<ds>_seed<s>/` |
| `dcic_ood.py`, `dcic_ood.sbatch` | fork | Far OOD of the archived runs (MC-Dropout, Deep Ensemble, DDU, Evidential): each run's test fold against the seed-matched test folds of the other DCIC datasets, scored by the fork's own `extract`; the in-distribution scores are checked against the archived decomposition (Spearman correlation stored in the output). One array task per training dataset; `--aggregate` writes a summary | `ood_dcic/<run>.json`, `ood_dcic/summary.{json,md}` |

Task lists of the static runs:

| File | Lines |
|---|---|
| `dcic_bench_tasks.txt` | 243, `label dataset seed`: nine methods x nine datasets (with `dcic_synthetic`) x three seeds, one label per image |
| `dcic_bench_soft_tasks.txt` | 216: nine methods x the eight real datasets x three seeds, annotator distribution |
| `tasks/dcic_fork_labels_{basecls,ddu,ensemble,evidential}.prod20261002.txt` | 24 each: eight datasets x three seeds |
| `tasks/dcic_swag_select.txt` | 6: `dataset seed lr` |
| `tasks/dcic_up_swag.txt`, `tasks/dcic_up_swag_treeversity.txt` | 36 and 12: SWAG, six datasets and Treeversity#1/#6, both kinds of labels, `--swag-lr 1e-2 --swag-collect-from 1` |
| `tasks/dcic_fk_sweep.txt` | 20: the validation sweep on MiceBone and Benthic, seed 1, one label per image (MFVI `kl_scale` 1, 0.1, 0.01, 0.001 x prior std 0.5 or 0.05 with posterior std 0.001; SubEnsemble head `linear` or `mlp_small`), `--no-ood` |
| `tasks/dcic_fk_bayesian.txt`, `tasks/dcic_fk_subensemble.txt` | 48 each: eight datasets x three seeds x both kinds of labels, with the chosen settings |

## Scripts: active learning

| Script | Checkout | What it does | Output |
|---|---|---|---|
| `al_dcic.py`, `al_dcic_experiment.py` | fork | Library and driver of one trajectory (dataset, strategy, seed) on the annotator distribution: 18 strategies (random, margin, entropy, least confidence; MC-Dropout and DropConnect p = 0.1, Laplace, Deep Ensemble of 5, Evidential, DDU; `oracle_eu`, `oracle_au`, `oracle_tu`). Round-0 models are cached in `<out-root>/shared/` and shared by the strategies. `AL_DCIC_ARCHIVE`, `AL_DCIC_REB`, `AL_DCIC_DATA_ROOT` override the fork, the working directory and the data root | `al_dcic/prod/<ds>_<strategy>_seed<s>_n500+500x8/` (`curve.json`, per-round checkpoints, `round<r>_acquired.npy`) |
| `al_dcic.sbatch`, `submit_dcic_full.sh`, `submit_dcic_tv6.sh` | fork | One trajectory per array task (`DATASETS`, `STRATS`, `SEEDS`, `INIT`, `ACQ`, `ROUNDS`), then the regret evaluation of every round. The submit scripts stage the jobs so that each round-0 cache is written once: random, then the other plain arms; `evidential_eu` and `ddu_eu`, then `evidential_tu`; `ensemble_eu`, then `ensemble_tu` (on `$EUEVAL_PARTITION_GPULONG`). `submit_dcic_full.sh`: Pig, MiceBone, Synthetic; `submit_dcic_tv6.sh`: one dataset (`DATASET`, Treeversity#6 and #1), with `DRY_RUN=1`; its optional check `al_dcic_preflight.py` is not included and is skipped | `al_dcic/regret/20260726_aldcic_<ds>_<strategy>_seed<s>_r<r>/` |
| `al_dcic_soft.sbatch`, `al_dcic_soft_benthic.py` | fork | The same arms on the annotator distribution for Turkey, Plankton and Benthic (Benthic through `al_dcic_soft_benthic.py`, `INIT=ACQ=250`); `TASKFILE`, `ROOT` | `$ROOT/{prod,regret}`, regret tag `20261021_aldcicsoft`; the runs used `ROOT=$EUEVAL_SCRATCH/neurips2026_al/al_dcic_soft` |
| `al_dcic_majority.py`, `al_dcic_majority.sbatch` | fork | The driver with one label per image: every training and evaluation loader yields one-hot majority targets (`LabelLedger` of `dcic_fork_labels.py`), the transform-free loader of p\* is left unchanged; writes `label_ledger_*.json` | `al_dcic_majority/{prod,regret}`, regret tag `20261005_aldcicmaj` |
| `al_dcic_majority_benthic.py` | fork | Benthic with one label per image and the budget 250 + 8 x 250. Its SLURM wrapper is not included: it is a variant of `al_dcic_majority.sbatch` with this driver, `INIT=ACQ=250`, the root `al_dcic_majority_benthic` and the regret tag `20261020_aldcicmaj_benthic` | `al_dcic_majority_benthic/{prod,regret}` |
| `dcic_al_bench.py`, `dcic_al_bench.sbatch`, `submit_dcic_al_native.sh` | benchmark, then fork | The nine benchmark-native methods as learners with one label per image (`<label>_eu`, `<label>_tu`). The submit script writes the task lists and submits a round-0 array (`ROUNDS=0`, caches the shared round-0 model) and the EU and TU arrays (`aftercorr` on it) | the one-label grid `al_dcic_majority/{prod,regret}`, regret tag `20261005_aldcicmaj` |
| `dcic_al_bench_fork.py`, `dcic_al_bench_fork.sbatch` | rerun branch, then fork | `dcic_al_bench.py` with probly from the rerun branch and the MFVI and SubEnsemble settings of the static runs (`EXTRA="--kl-scale 1 --prior-std 0.05 --posterior-std 0.001 --se-head mlp_small"`; each flag applies only to its method). `--al-labels soft` trains every round on the annotator distribution; the annotator-distribution runs use this wrapper for all eight learners | `al_dcic_fork/{prod,regret}`, tag `20261021_aldcicfk` (one label); `al_dcic_fork_soft/` (annotator distribution) |
| `dcic_al_bench_swag.py`, `dcic_al_bench_swag.sbatch` | upstream, then fork | SWAG as a learner with the settings of the static SWAG runs; round-0 models are cached as SWAG state; `--al-labels soft` as above | `al_dcic_swag/{prod,regret}`, tag `20261021_aldcicsw` (one label); `$EUEVAL_SCRATCH/neurips2026_al/al_dcic_swag_soft` (annotator distribution) |

The SLURM scripts of the wrappers take `TASKFILE` (lines `arm dataset seed`), `ROUNDS` (0 for the round-0 job),
`INIT`, `ACQ`, `OUT_ROOT`, `REGRET_ROOT`, `REGRET_TAG` and `EXTRA`. Task lists:

| File | Contents |
|---|---|
| `tasks/aldcic_majority_full.txt` | the one-label grid of the 18 own-code strategies on Synthetic, MiceBone, Pig, Treeversity#1, Treeversity#6 (270 lines `dataset strategy seed`) |
| `tasks/aldcic_majority_prio_20261006.txt` | a reordered subset of that grid (246 lines) |
| `tasks/aldcic_majority_tp_stage{A,B,C}.txt` | Turkey and Plankton in three stages: random (round-0 model), the other arms, then `ensemble_tu` and `evidential_tu` |
| `tasks/aldcic_majority_treeversity_deferred.txt`, `tasks/aldcic_majority_tv_stage{B,C}.txt` | Treeversity#1 and #6, all arms except random and `oracle_eu`, and the same split into two stages |
| `tasks/al_dcic_majority_treeversity_true.txt` | `oracle_au` and `oracle_tu` on Treeversity#1 and #6 |
| `tasks/aldcicben_{A,B,prod}.txt` | Benthic, one label: random, then the three true quantities (`prod` = both) |
| `tasks/dcic_al_nat_mice_bone-pig-turkey-plankton_{r0,eu,tu}.txt` | 108 lines each, written by `submit_dcic_al_native.sh`: nine learners x MiceBone, Pig, Turkey, Plankton x three seeds |
| `tasks/dcic_alfk_{bayesian,subensemble}_{r0,eu,tu}.txt`, `tasks/dcic_alsw_{r0,eu,tu}.txt` | MFVI, SubEnsemble and SWAG with one label per image on MiceBone, Pig, Plankton, Turkey (12 lines each) |
| `tasks/alsoft_fk500.txt`, `tasks/alsoft_fk250.txt` | annotator distribution, `dcic_al_bench_fork.py`: eight learners (`_eu`) on MiceBone, Pig, Plankton, Treeversity#1, Treeversity#6, Turkey (144 lines) and on Benthic (24 lines, `INIT=ACQ=250`) |
| `tasks/alsoft_sw500.txt`, `tasks/alsoft_sw250.txt` | the same for SWAG (18 and 3 lines) |
| `tasks/alsoft_own_r0.txt`, `tasks/alsoft_own.txt`, `tasks/alsoft_own_benthic_r0.txt`, `tasks/alsoft_own_benthic.txt` | annotator distribution, `al_dcic_soft.sbatch`: random with `ROUNDS=0`, then ten arms on Turkey and Plankton, and the same for Benthic |

## Order

1. In the epistemic-eval fork (not part of this directory): the archived runs (Deep Ensemble, Evidential, DDU,
   MC-Dropout p = 0.1 and the base network, trained on the annotator distribution with the fork's
   `train_classifier.py`, `fit_uncertainty.py` and `extract_uncertainties.py`) and the per-seed oracle runs.
2. Far OOD of the archived runs: `dcic_ood.sbatch`.
3. Benchmark-native methods and post-hoc methods: `dcic_bench.sbatch` (`TRAIN_LABELS=majority`, then `soft`),
   `dcic_posthoc.sbatch`.
4. The fork's methods with one label per image: `dcic_fork_labels.sbatch` (`LABELS=hard`, one task list per method).
5. Settings on validation data: `dcic_swag_select.sbatch`; `dcic_bench_fork.sbatch` with `tasks/dcic_fk_sweep.txt`.
6. SWAG, MFVI and SubEnsemble: `dcic_bench_up.sbatch` with `tasks/dcic_up_swag*.txt`; `dcic_bench_fork.sbatch` with
   `tasks/dcic_fk_{bayesian,subensemble}.txt`.
7. Views and true components of all run directories ([`../common/`](../common/README.md)); the `views.json` files of
   the run directories hold the far-OOD AUROCs.
8. Active learning. Annotator distribution: `submit_dcic_full.sh`, `submit_dcic_tv6.sh`, `al_dcic_soft.sbatch`,
   `dcic_al_bench_fork.sbatch` and `dcic_al_bench_swag.sbatch` with `EXTRA` holding `--al-labels soft`. One label per
   image: `al_dcic_majority.sbatch` (and the Benthic driver), `submit_dcic_al_native.sh`, `dcic_al_bench_fork.sbatch`,
   `dcic_al_bench_swag.sbatch`. In every case the round-0 job (`random`, or `ROUNDS=0`) runs before the other arms.
9. Aggregation of the active-learning curves ([`../common/`](../common/README.md)): `al_dcic_aggregate.py`,
   `al_dcic_aggregate_majority.py`, `al_dcic_aggregate_majority_benthic.py`, `al_dcic_collect_curves.py`.

## Compute

Every GPU task uses one GPU (16 GB V100 for the runs of the paper) within the time limit of its `#SBATCH` header:
`dcic_bench` 23 h, `dcic_bench_up` and `dcic_bench_fork` 12 h, `dcic_fork_labels` 9 h, `dcic_posthoc` 6 h,
`dcic_swag_select` 3 h, an active-learning trajectory 23-24 h (48 h for the ensemble stages of `al_dcic.sbatch`).
The own-code active-learning arms on the annotator distribution keep their per-round checkpoints (1.2-1.8 GiB per arm,
about 8 GiB for Deep Ensemble), hence `$EUEVAL_SCRATCH`. Views, true components and aggregation are CPU jobs.
