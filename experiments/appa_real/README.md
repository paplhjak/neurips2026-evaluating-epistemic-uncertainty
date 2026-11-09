# APPA-REAL

The APPA-REAL experiments of the paper. Apparent age is treated as probability estimation over the integer ages 0 to
100 (K = 101), and the annotator distribution of each image is its conditional distribution. Heads with one hidden
layer are trained on a frozen backbone: a ResNet-101 trained for age estimation on CSFD-1.6M, giving 2048-dimensional
features of the face crops. The backbone weights are not distributed with this repository; for more information on them, please
contact the authors. There are fifteen methods and seeds 0-4. The paper reports the absolute loss; the squared
loss is computed alongside and also reported.

The experiments run in four stages:

1. features and OOD sets: backbone features of the APPA-REAL splits, the oracle, and the OOD image sets. The near-OOD
   set consists of LAION-Face crops without an estimable age, labeled with the vision-language model Qwen3-VL and
   checked by hand. The far-OOD sets are ImageNet and Places365 validation images;
2. static evaluation: the fifteen methods with one training recipe, with the annotator distributions or one label per
   image as targets;
3. OOD detection with the epistemic, aleatoric and total estimates of the static runs;
4. active learning: from 100 random labels, each arm acquires 100 images in each of 10 rounds, retraining from scratch
   each round.

Variables, installation and the layout in which the scripts run are described in `../README.md`. Every script runs
from the installed flat layout (`$EUEVAL_WORKDIR/bridge/`, task files in `bridge/tasks/`, the config in
`appa/cfg/appa_real.yaml`). Submit the jobs from `$EUEVAL_WORKDIR`, where `logs/` must exist.

## probly checkouts

| Name | Variable | Checkout | Used by |
|---|---|---|---|
| upstream | `$EUEVAL_PROBLY_UPSTREAM` | upstream probly at `9b35ae48` (github.com/pwhofman/probly), a git checkout with `.venv/`, built by `../common/vendor_probly_setup.sbatch`. `appa_bench2.sbatch` checks the commit and a clean tree; `appa_bench2_single.sbatch` and `appa_al2.sbatch` check the commit | every method of the static runs and every active-learning learner (`appa_bench.py`, `appa_bench2.py`, `appa_bench2_single.py`, `appa_al2.py`) |
| rerun branch | `$EUEVAL_PROBLY_FORK` | upstream `9b35ae48` with the upstream commits `1913590` and `fda32b5`, which add the SubEnsemble head `mlp_small` and its warm-up. It runs with the upstream interpreter and `PYTHONPATH=$EUEVAL_PROBLY_FORK/src`, and its directory name must contain `probly_fork_cr`. `appa_bench2_fork.sbatch`, `appa_bench2_single.sbatch` and `appa_al2.sbatch` check its commit (`55007c6c`); the first two also check for a clean tree | SubEnsemble with MLP heads (`appa_bench2_fork.py`, and `appa_bench2_single.py` and `appa_al2.py` with `APPA_FORK=1`) |
| epistemic-eval fork clone | `$EUEVAL_PROBLY_RECORD`, cloned to `appa/fork` with the venv `appa/venv` | the authors' probly fork: upstream probly at `5dd45a07` with the fork overlay of `third_party/`. `appa_pipeline.sbatch` clones it and checks commit `3abe49c4`. The venv has Python 3.13 and the fork's `uv.lock`, plus `laplace-torch==0.2.2.2`, `curvlinops-for-pytorch==2.0.0`, `backpack-for-pytorch==1.7.1` and `asdfghjkl==0.1a4` | features, p\*, oracle, decompositions and OOD AUROCs (`appa_bench_ood.py`, `appa_ood.py`), the views (`../common/appa_views.py`), the decomposition server of active learning, `appa_ood_prep.py` |
| epistemic-eval fork env | `$EUEVAL_PROBLY_RECORD/.venv` | the same fork | true components and Pareto gaps (`../common/true_components_pareto.py`) |

`appa_vlm_label.py` needs a GPU environment with `transformers`, and `appa_discriminator.py` needs scikit-learn. These
scripts do not depend on probly.

## Environment variables

| Variable | Meaning |
|---|---|
| `EUEVAL_WORKDIR` | working directory. Its subdirectory `appa/` holds `cfg/`, `data/`, `staging/backbone/`, `feat/`, `feat_ood/`, `ood/`, `pstar/`, `runs/`, `ood_pred_<tag>/`, `ood_results/`, `al2_20261022/`, `fork/` and `venv/` |
| `EUEVAL_PROBLY_UPSTREAM`, `EUEVAL_PROBLY_FORK`, `EUEVAL_PROBLY_RECORD` | the checkouts above |
| `EUEVAL_APPA_REAL_SRC` | the APPA-REAL release, copied to `appa/data/appa-real-release` by the setup stage |
| `EUEVAL_FACES` | face-crop collections: `LAION_OOD/` and `LAION_ID/` (LAION-Face crops) and the MORPH images |
| `EUEVAL_FACEBASE` | aligned face annotations: `APPA-REAL_aligned.json`, from which `appa_ood_prep.py` calibrates its crop ratio on every call, and the MORPH annotation (default `$EUEVAL_SCRATCH/facebase/benchmarks/databases_aligned`) |
| `EUEVAL_IMAGENET_SHARDS` | ImageNet validation shards `imagenet-val-*.tar` |
| `EUEVAL_DATA` | holds the Places365 validation images `val_256/` |
| `EUEVAL_SCRATCH` | scratch storage (W&B directory of the jobs; default root of `EUEVAL_FACEBASE`) |

Script-specific variables:

* `appa_pipeline.sbatch`: `STAGE`, `TAG`, `TASKFILE`, `OOD_SETS`, `LAION_FILTER`, `RUNS_GLOB`.
* `appa_bench2*.sbatch`: `TASKFILE`, `TAG`, and `SMOKE=1` for a short test configuration.
* `appa_al2.sbatch`: `TASKFILE`, and `EXTRA` with further arguments of `appa_al2.py`.

The wrappers set `APPA_FORK` themselves.

## Data

| Data | Location | Notes |
|---|---|---|
| APPA-REAL release | `$EUEVAL_APPA_REAL_SRC` | face crops `*_face.jpg`, the apparent-age votes of each image, official splits train / valid / test of 4,113 / 1,500 / 1,978 images |
| backbone | `appa/staging/backbone/weights.pth` with `backbone_meta.yaml` | ResNet-101 with the head removed, 2048-d features, a copy of `experiments/epistemic_eval/assets/appa_real_backbone/` of the epistemic-eval fork; its sha256 is checked before every extraction |
| near-OOD set | `$EUEVAL_FACES/LAION_OOD` | 2,000 LAION-Face crops (281x281 RetinaFace crops) without an estimable age: drawings, dolls or statues, and animals. They were labeled with Qwen3-VL-32B (`appa_vlm_label.py`) and checked by hand. The selection of LAION-Face crops that forms the near-OOD set is not distributed with this repository; for more information on it, please contact the authors |
| control set | `$EUEVAL_FACES/LAION_ID` | LAION-Face crops annotated as a single photographed face; used by `appa_discriminator.py` |
| far-OOD sets | `$EUEVAL_IMAGENET_SHARDS`, `$EUEVAL_DATA/val_256` | 2,000 ImageNet validation images in the standard evaluation view (shorter side 256, center crop 224; set `imagenet224`) and 2,000 Places365 validation images (`places365`) |

## Scripts

### Features and OOD sets

| File | What it does | Output (`$EUEVAL_WORKDIR/appa/...`) |
|---|---|---|
| `cfg/appa_real.yaml` | dataset config of the epistemic-eval fork: age support 0-100, face crops, backbone and head; the training block applies only to the epistemic-eval fork's own method modules. `${EUEVAL_WORKDIR}` is expanded by `install_workdir.sh` | |
| `appa_pipeline.sbatch`, `STAGE=setup` | clones the epistemic-eval fork into `fork/` and builds `venv/`, copies the data, extracts the train/valid/test features (`extract_features.py`), computes p\* of the three splits (`prepare_appa_real_p_star.py`) and the oracle run (`compute_oracle.py`, seed 0; the test split is fixed). One GPU task | `fork/`, `venv/`, `data/`, `feat/{train,valid,test}.npz`, `pstar/`, `runs/20261005_main_oracle_appa_real_seed0/` |
| `appa_vlm_label.py` | labels the LAION-Face crops with a vision-language model into six categories (A: one photographed face; B: several faces; C: drawing; D: doll, statue or mask; E: animal; F: no face). It stores the most probable answer and the six probabilities, and writes contact sheets per category for the manual check. GPU | `<out>.csv`, `<out>_<set>_<label>.jpg` |
| `appa_ood_prep.py` via `appa_pipeline.sbatch`, `STAGE=oodprep` | builds the OOD image sets (2,000 images each, fixed seed) and their backbone features with the APPA-REAL transform | `ood/<set>/`, `feat_ood/<set>/test.npz` |
| `appa_discriminator.py` | separability of the OOD sets from the in-distribution faces in the backbone's feature space: held-out AUROC of a logistic regression and of a one-nearest-neighbor classifier, and of the feature norm alone. CPU | `ood/discriminator/discriminator.json` |

The training scripts write predictions for all six feature caches of `appa_bench.OOD_SETS`, so `STAGE=oodprep` must
build all six: `laion_ood`, `laion_id`, `imagenet224`, `places365`, `imagenet` (whole images) and `morph` (MORPH
mugshots, cropped like the APPA-REAL face crops). The paper's OOD sets are `laion_ood` (near), `imagenet224` and
`places365` (far).

### Static evaluation and OOD detection

| File | What it does | Output (`$EUEVAL_WORKDIR/appa/...`) |
|---|---|---|
| `appa_bench.py` | shared building blocks on upstream probly: the base head `appa_mlp` (Linear 2048-128, ReLU, Dropout p, Linear 128-101), soft-target adapters of the upstream losses, data loading, output in the fork's run schema. As a script, it trains one method for a fixed number of epochs | |
| `appa_bench2.py`, `appa_bench2.sbatch` | all methods on upstream probly with one recipe: AdamW lr 1e-3, wd 1e-4 (MFVI 0), batch 128, at most 400 epochs, early stopping with patience 30 on the validation log-loss against the annotator distribution. The Laplace prior precision is chosen by upstream's grid search on the validation split, and the SWAG learning rate by validation among 0.002, 0.01 and 0.05. Stage 2 of the sbatch file runs `appa_bench_ood.py`. Tag `20261021` | `runs/20261021_main_<label>_appa_real_seed<s>/`, `ood_pred_20261021/`, `ood_results/` |
| `tasks/appa_bench2_full.txt` | the fifteen method labels x seeds 0-4, with upstream's Evidential configuration | |
| `tasks/appa_bench2_evidential_{ce,kl0,kl10k,kl001}.txt` | Evidential variants that differ in the loss and the KL weight (`TRAIN_OVER` of `appa_bench2.py`). The paper's Evidential network is `evidential_ce_kl0`: the Dirichlet expected cross-entropy without a KL term | |
| `appa_bench2_fork.py`, `appa_bench2_fork.sbatch`, `tasks/appa_fk_subensemble.txt` | `appa_bench2.py` with probly from the rerun branch: SubEnsemble with MLP heads, seeds 0-4. Tag `20261021fk` | `runs/20261021fk_main_subensemble_appa_real_seed<s>/`, ... |
| `appa_bench2_single.py`, `appa_bench2_single.sbatch`, `tasks/appa_md.txt` | one label per image: the training and validation targets are the one-hot lower median of the votes, the Bayes action of the absolute loss; the test reference is unchanged. SubEnsemble runs with the rerun branch. Tag `20261021md` | `runs/20261021md_main_<label>_appa_real_seed<s>/`, ... |
| `appa_bench_ood.py` | stage 2 of the three wrappers, in the epistemic-eval fork env. It runs the fork's `compute_decomposition` on each run and on its OOD predictions, then computes the AUROC of each OOD set (positive) against the test images (negative) with E_hat, A_hat and T_hat per loss | `runs/<run>/decomposition_{squared,absolute}.npz`, `ood_results/<run>.json`, `ood_results/<run>_scores.npz` |
| `appa_ood.py` | library of `appa_bench_ood.py` (`LOSSES`, `auroc`, output format). As a script, it scores runs that have a saved method handle of the epistemic-eval fork (`appa_pipeline.sbatch`, `STAGE=ood`) | |

`appa_pipeline.sbatch` with `STAGE=fit`, `ood` and `al` runs the epistemic-eval fork's own five method modules, their OOD
scores and their active learning (`appa_al.py`, not in this directory). These stages are not needed for the runs of
`appa_bench2*.sbatch` and `appa_al2.sbatch`.

### Active learning

| File | What it does | Output (`$EUEVAL_WORKDIR/appa/...`) |
|---|---|---|
| `appa_al2.py`, `appa_al2.sbatch`, `tasks/appa_al2.txt` | pool = the training split, test = the test split. From 100 random labeled images (the same for every arm of a seed), each arm acquires the 100 pool images with the highest score in each of 10 rounds; the learner (`appa_bench2.fit`, the static recipe) is retrained from scratch every round. Arms: random; the method's E_hat and T_hat of the absolute-loss decomposition; the true E\*, A\* and T\* of the current model. Each round also computes the test views under the absolute loss. The task list covers 14 methods (every method with an epistemic estimate) x seeds 0-4. `--train-labels one` gives the one-label protocol | `al2_20261022/<label>_seed<s>/<arm>.json` (or `--out`) |
| `appa_al2_decomp_server.py` | subprocess of `appa_al2.py` in the epistemic-eval fork env. For each round it runs the fork's decomposition and the views of `appa_views.run_rows`; requests and answers are one JSON line each | |

## Order

```bash
cd "$EUEVAL_WORKDIR"
# features, oracle
sbatch --export=ALL,STAGE=setup bridge/appa_pipeline.sbatch
# near-OOD labels (GPU, sharded); the 2,000-crop selection is drawn from the crops labeled C, D or E with p >= 0.9
python bridge/appa_vlm_label.py --model Qwen/Qwen3-VL-32B-Instruct --dtype bfloat16 --n 0 --sets LAION_OOD \
    --shard <i> --nshards <n> --out <dir>/labels_<i>
# OOD sets and their features
sbatch --export=ALL,STAGE=oodprep,OOD_SETS="laion_ood laion_id imagenet224 places365 imagenet morph",LAION_FILTER=<list.csv> \
    bridge/appa_pipeline.sbatch
# static runs and OOD scores
sbatch --array=0-74 --export=ALL,TASKFILE=bridge/tasks/appa_bench2_full.txt bridge/appa_bench2.sbatch
sbatch --array=0-9  --export=ALL,TASKFILE=bridge/tasks/appa_bench2_evidential_kl0.txt bridge/appa_bench2.sbatch
sbatch --array=0-4  --export=ALL,TASKFILE=bridge/tasks/appa_fk_subensemble.txt bridge/appa_bench2_fork.sbatch
sbatch --array=0-74 --export=ALL,TASKFILE=bridge/tasks/appa_md.txt bridge/appa_bench2_single.sbatch
# views and true components (../common/); the views run in the epistemic-eval fork clone, one call per tag
(cd appa/fork && PYTHONPATH=src:. ../venv/bin/python "$EUEVAL_WORKDIR/bridge/appa_views.py" \
    --runs "$EUEVAL_WORKDIR"/appa/runs/20261021_main_*_appa_real_seed? \
    --oracle-run "$EUEVAL_WORKDIR/appa/runs/20261005_main_oracle_appa_real_seed0" --out <abs csv>)
sbatch --array=0-<n-1> --export=ALL,DATASETS=appa,APPA_TAG=20261021,OUTDIR=<abs dir> bridge/true_components_pareto.sbatch
# separability of the OOD sets
python bridge/appa_discriminator.py
# active learning, annotator distributions and one label per image
sbatch --array=0-69 --export=ALL,TASKFILE=bridge/tasks/appa_al2.txt bridge/appa_al2.sbatch
sbatch --array=0-69 --export=ALL,TASKFILE=bridge/tasks/appa_al2.txt,EXTRA="--train-labels one --arms random E regret --out <abs dir>" \
    bridge/appa_al2.sbatch
```

## Outputs

| Output (`$EUEVAL_WORKDIR/appa/...`) | Content |
|---|---|
| `runs/<tag>_main_<label>_appa_real_seed<s>/` | `predictions.npz`, `val_predictions.npz`, `config.yaml`, `meta.json` (epochs run, best epoch, validation curve, wall times), `model.pt`, `decomposition_{squared,absolute}.npz` |
| `ood_results/<run>.json` | AUROC of every OOD set with E_hat, A_hat and T_hat under the squared and the absolute loss |
| `al2_20261022/<label>_seed<s>/<arm>.json` | per round: the number of labels, the acquired indices and the test views under the absolute loss (mean risk, mean regret, normalized selective and generalized areas) |
| `ood/discriminator/discriminator.json` | separability of the OOD sets |

The views of `../common/appa_views.py` (one CSV row per run and loss) and the true components of
`../common/true_components_pareto.py` are computed from these run directories.

## Compute

CPU jobs except the setup, the OOD sets and the vision-language model, which use one GPU each. The limits are those
of the SLURM headers: `appa_bench2*.sbatch` uses 8 cores and at most 4 h per task, of which Laplace's grid search
takes the longest; `appa_al2.sbatch` uses 8 cores and at most 24 h per task.
