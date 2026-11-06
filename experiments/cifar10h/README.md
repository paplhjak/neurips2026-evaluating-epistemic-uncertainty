# CIFAR-10 and CIFAR-10H

The CIFAR-10 experiments of the paper. The networks come from probly's public checkpoint pool (W&B project
`probly/cifar10-benchmark`, artifacts `<method>_resnet18_cifar10_<seed>:v<k>`): ResNet-18, seeds 1-3, trained on one
label per image. They are evaluated against the CIFAR-10H annotator distributions of the 10,000 CIFAR-10 test images.
The scripts convert each checkpoint into the prediction format of the authors' probly fork (the epistemic-eval fork), whose
decomposition and metrics stages then run unchanged. Only SWAG trains: it continues SGD from the base checkpoints.

The experiments run in three stages:

1. static evaluation: the realized components, the regret task and selective prediction on CIFAR-10H;
2. OOD detection: the near-OOD set is CIFAR-100; the far-OOD sets are MNIST, SVHN, Textures and Places365 (OpenOOD
   v1.5);
3. active learning on the CIFAR-10 training split. It starts from 1,000 labels and acquires 1,000 per round for 9
   rounds, retraining from scratch each round. The regret of every round is measured on CIFAR-10H.

Variables, installation and the layout in which the scripts run are described in `../README.md`. Every script runs
from the installed flat layout (`$EUEVAL_WORKDIR/bridge/`, `$EUEVAL_WORKDIR/scripts/`). Submit the jobs from
`$EUEVAL_WORKDIR`, where `logs/` must exist.

## probly checkouts

| Name | Variable | Checkout | Used by |
|---|---|---|---|
| epistemic-eval fork | `$EUEVAL_PROBLY_RECORD` | the authors' probly fork: upstream probly at `5dd45a07` with the fork overlay of `third_party/` (commit `3abe49c4` of the fork, probly 0.3.1). It is a git checkout with its `uv.lock` (Python 3.13), `data/cifar10h` and the CIFAR-10H oracle run | stage 2 of every sbatch file: `fit_uncertainty`, `extract_uncertainties`, `compute_decomposition`, `compute_metrics`, each in an ephemeral uv venv built from the lock file; `build_handles.py`, `scripts/keycompat_test.py`; the own-code active-learning arms (`al_experiment.py`, `al_native.py`) |
| benchmark | `$EUEVAL_PROBLY_BENCH` | upstream probly with its benchmark package `probly_benchmark`, at commit `fb5e06ec`, with `.venv/`; the code that trained and logged the W&B pool | downloads, `scripts/verify_checkpoints.py`, `extended_bridge.py`, `laplace_bridge.py`, stage 1 of `swag_controlled.py`, `ood_fill.py`, `ood_notions.py`, `al_bench.py`, `al_swag.py` |
| rerun branch | `$EUEVAL_PROBLY_UPSTREAM`, `$EUEVAL_PROBLY_FORK` | the interpreter of upstream probly at `9b35ae48` (`$EUEVAL_PROBLY_UPSTREAM/.venv`) with `PYTHONPATH=$EUEVAL_PROBLY_FORK/src`. The rerun branch is upstream `9b35ae48` with the upstream commits `1913590` and `fda32b5`, which add the SubEnsemble head `mlp_small` and its warm-up. Its directory name must contain `probly_fork_cr` | `cifar_se_mlp.py`, `al_bench_se_mlp.py` |

## Environment variables

| Variable | Meaning |
|---|---|
| `EUEVAL_WORKDIR` | working directory: `bridge/`, `scripts/`, `manifests/`, `artifacts/`, `artifacts_se_mlp/`, `classifiers/`, `runs/`, `runs_cifar_se_mlp/`, `reports/`, `al/`, `al_se_mlp/`, `logs/` |
| `EUEVAL_PROBLY_RECORD`, `EUEVAL_PROBLY_BENCH`, `EUEVAL_PROBLY_UPSTREAM`, `EUEVAL_PROBLY_FORK` | the checkouts above |
| `EUEVAL_DATA` | the dataset directory of the benchmark (CIFAR-10 and the OOD sets). The benchmark reads its data from `datasets/` in the home directory, and `EUEVAL_DATA` must name the same directory |
| `EUEVAL_PARTITION_GPU`, `EUEVAL_PARTITION_GPULONG` | partitions used by the submit scripts for 24 h and 72 h jobs |
| `WANDB_API_KEY` (or `wandb login`) | access to W&B for the downloads |

Script-specific variables are listed in the header of each sbatch and shell file. They include `STRATS`, `SEEDS` and
`EVAL_R0S` (`al_traj.sbatch`); `ARMS`, `SEEDS`, `ROUNDS` and `DRIVER` (`al_bench_traj.sbatch`); `R0_B`, `R0_S` and
`R0_BE` (the round-0 job ids that the submit scripts wait for); `NICE`, `THR` and `AFTER`; and `EXTRA`.

## Scripts

### Checkpoints

| File | What it does | Checkout |
|---|---|---|
| `manifests/wandb_bridge_manifest.json` | W&B run ids, artifact names, digests, method configs and logged metrics (accuracy, NLL, ECE, OOD AUROC) of the pool checkpoints; installed to `$EUEVAL_WORKDIR/manifests/` | |
| `manifests/wandb_base_probe.json` | the same for the base and Laplace checkpoints | |
| `manifests/artifacts_se_mlp_manifest.json` | upstream's retrained SubEnsemble checkpoints with MLP heads, `subensemble_resnet18_cifar10_{1,2,3}:v2`; installed as `$EUEVAL_WORKDIR/artifacts_se_mlp/manifest.json` | |
| `scripts/download_from_manifest.py` | downloads the artifacts of a manifest into `artifacts/<artifact>_v<k>/`, digest-pinned | benchmark |
| `scripts/download_artifacts.py` | downloads the artifacts of `wandb_base_probe.json` and writes `artifacts/download_report.json` | benchmark |
| `scripts/verify_checkpoints.py` | strict state-dict load and test accuracy and NLL against the logged values (GPU). Writes `reports/verify_checkpoints_report.json`, whose sample guard the later scripts check | benchmark |
| `scripts/keycompat_test.py` | key and shape match of the fork's method wrappers against the W&B checkpoints (CPU) | epistemic-eval fork |

### Static evaluation

| Method | Files | Output (`$EUEVAL_WORKDIR/...`) |
|---|---|---|
| MC-Dropout p = 0.1 (dropout inserted into the base checkpoint) | `scripts/bridge_mc_dropout.sbatch` | `classifiers/base_wandb_seed<s>.pth`, `runs/20260724_wandb_mc_dropout_cifar10h_seed<s>/` |
| MC-Dropout p = 0.5, Deep Ensembles (the first five of the ten members), Evidential, DDU | `build_handles.py` (method handles, ensemble member files, `cifar10h_wandb_ensemble_seed<s>.yaml`), then `bridge_core.sbatch` | `runs/20260724_wandb_{mc_dropout_p05,ensemble,evidential,ddu}_cifar10h_seed<s>/` |
| DropConnect p = 0.5, MFVI-BNN, BatchEnsemble, SNGP, PostNet, NatPN | `extended_bridge.py`, `extended.sbatch` | `runs/20260724_wandb_{dropconnect,bayesian,batchensemble,sngp,postnet,natpn}_cifar10h_seed<s>/` |
| Laplace (last layer, KRON) | `laplace_bridge.py`, `laplace.sbatch` | `runs/20260724_wandb_laplace_cifar10h_seed<s>/` |
| SWAG | `swag.py` (SWAG posterior), `swag_controlled.py`, `swag_controlled.sbatch` | `runs/20260728_wandb_swag_cifar10h_seed<s>/`, plus the SWA-mean and continued-SGD controls `..._swag_swa_...`, `..._sgd_ctl_...` |
| SubEnsemble (MLP heads) | `cifar_se_mlp.py`, `cifar_se_mlp.sbatch` | `runs_cifar_se_mlp/20261022_wandb_subensemble_cifar10h_seed<s>/`, `reports/ood_notions_se_mlp_seed<s>.json` |

`extended.sbatch` also processes the pool's SubEnsemble checkpoints with linear heads and the other methods listed in
`extended_bridge.PANEL`. Every run directory holds `predictions.npz` (logits `(N, K, S)` or Dirichlet parameters),
`config.yaml`, `decomposition_<loss>.npz` and `metrics_<loss>.json` for the cross-entropy and the 0/1 loss. Stage 1 of
each sbatch file writes the predictions; stage 2 runs the decomposition and metrics of the epistemic-eval fork against
the CIFAR-10H oracle run `experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0` of
`$EUEVAL_PROBLY_RECORD`. The SWAG runs also have `metrics_brier.json`.

### OOD detection

| File | What it does | Checkout |
|---|---|---|
| `ood_notions.py`, `ood_notions.sbatch` | OOD AUROC of every method of the pool with the epistemic, aleatoric and total score on the five OOD pairs of `probly_benchmark.data.get_data_ood`; SWAG through the redraw of `ood_fill.py`; one array task per seed. `--aggregate` writes the summary `reports/ood_notions.md` | benchmark |
| `ood_fill.py`, `ood_fill.sbatch` | OOD AUROC of SWAG and NatPN with the epistemic score, gated by an MC-Dropout parity check against the logged W&B values; also the helper library of `ood_notions.py` and `cifar_se_mlp.py` | benchmark |

### Active learning

| File | What it does | Checkout |
|---|---|---|
| `al_experiment.py`, `al_native.py` | driver of the own-code arms: plain-network arms (random, margin, entropy, BALD, post-hoc Laplace and DropConnect, Deep Ensembles), the fork's Evidential and DDU (`al_native.py`), and the loss-specific variants | epistemic-eval fork |
| `al_round0.sbatch` | trains the shared round-0 model per seed | epistemic-eval fork |
| `al_traj.sbatch` | one trajectory of an own-code arm, then the regret of every round on CIFAR-10H with a fixed evaluator (the fork's MC-Dropout; the ensemble arms with the fork's ensemble method) | epistemic-eval fork |
| `al_bench.py` | benchmark-native arms: each round the method is trained with the benchmark's own training loop and its predictions are written in the fork's format | benchmark |
| `al_swag.py` | SWAG arms on the plain arms' round-0 model | benchmark |
| `al_bench_traj.sbatch` | one trajectory of `al_bench.py` or `al_swag.py` (or its round-0 job), then the regret of every round | benchmark, then epistemic-eval fork |
| `submit_al_bench.sh` | submits groups A (cheaper methods), B (BatchEnsemble, SubEnsemble) and S (SWAG): a round-0 array, then the EU and TU trajectory arrays | |
| `submit_au_wave.sh` | the aleatoric arms of every method and the total arms of the Dirichlet methods | |
| `submit_loss_wave.sh` | the arms of the 0/1-loss and the Brier decomposition | |
| `al_bench_se_mlp.py`, `al_bench_se_mlp.sbatch` | `al_bench.py` with SubEnsemble's MLP heads (arm `subensemble_eu`), seeds 1-3 | rerun branch, then epistemic-eval fork |

## Order

```bash
cd "$EUEVAL_WORKDIR"
# checkpoints (network access; no GPU except the verification)
$EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/download_from_manifest.py manifests/wandb_bridge_manifest.json
$EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/download_artifacts.py
#   and the three artifacts of artifacts_se_mlp/manifest.json into artifacts_se_mlp/<artifact>_v2/, digest-checked
sbatch --gres=gpu:1 --wrap "PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/verify_checkpoints.py"
# static evaluation
sbatch scripts/bridge_mc_dropout.sbatch
$EUEVAL_PROBLY_RECORD/.venv/bin/python bridge/build_handles.py && sbatch bridge/bridge_core.sbatch
sbatch bridge/extended.sbatch
sbatch bridge/laplace.sbatch
sbatch bridge/swag_controlled.sbatch          # after bridge_mc_dropout.sbatch (base classifiers, gate reference)
sbatch --array=1-3 bridge/cifar_se_mlp.sbatch
# OOD detection (after swag_controlled.sbatch)
sbatch bridge/ood_fill.sbatch                 # optional: SWAG and NatPN with the parity gate
sbatch bridge/ood_notions.sbatch
# active learning
sbatch bridge/al_round0.sbatch
sbatch --array=0-<n-1> --dependency=afterok:<round-0 job> \
    --export=ALL,STRATS="<arm> ...",SEEDS="<seed> ...",EVAL_R0S="<0|1> ..." bridge/al_traj.sbatch
bridge/submit_al_bench.sh ABS
R0_B=<group-B round-0 job> R0_S=<group-S round-0 job> bridge/submit_au_wave.sh
R0_BE=<BatchEnsemble round-0 job> bridge/submit_loss_wave.sh
sbatch --array=1-3 bridge/al_bench_se_mlp.sbatch
```

The views, true components and aggregated active-learning curves are then computed by the scripts of `../common/`
(`notion_views_v2`, `notion_views_cifar_se`, `true_components_pareto`, `al_aggregate.py`, `al_notion_table.py`).

## Inputs

* The W&B checkpoints listed in the three manifests.
* CIFAR-10 and the CIFAR-10H counts (`cifar10h-counts.npy`) in `$EUEVAL_PROBLY_RECORD/data/cifar10h`, read through
  the fork's MD5-free CIFAR-10 class. Its training order defines the pool indices of every active-learning arm.
* The CIFAR-10H oracle run `experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0` of the
  epistemic-eval fork (the annotator distribution p\* of each test image and the oracle quantities).
* The benchmark's CIFAR-10 test set and OOD sets in `$EUEVAL_DATA` (CIFAR-100, MNIST, SVHN, Textures, Places365).
* Two inputs that the scripts here do not produce: `reports/controlled_table.csv`, the logged W&B OOD AUROCs that the
  parity gate of `ood_fill.py` reads (columns `method`, `seed`, `loss`, `ood_auroc_<set>`), and `metrics_brier.json`
  of `runs/20260724_wandb_mc_dropout_cifar10h_seed1`, which the gate of `swag_controlled.py` compares.

## Outputs

| Output (`$EUEVAL_WORKDIR/...`) | Produced by |
|---|---|
| `runs/20260724_wandb_<method>_cifar10h_seed<s>/`, `runs/20260728_wandb_swag_cifar10h_seed<s>/`, `runs_cifar_se_mlp/20261022_wandb_subensemble_cifar10h_seed<s>/` | static evaluation; input of the views and true components in `../common/` |
| `reports/ood_notions_seed<s>.json`, `reports/ood_notions_se_mlp_seed<s>.json` | `ood_notions.py`, `cifar_se_mlp.py` |
| `reports/ood_fill_seed<s>.json` | `ood_fill.py` |
| `al/prod/<arm>_seed<s>_n1000+1000x9_e200/curve.json` (and the round checkpoints of the own-code arms), `al/prod/shared/` | active-learning trajectories, round-0 caches |
| `al/regret/20260725_al_<arm>_seed<s>_r<round>/` | predictions, decomposition and metrics of every round |
| `al_se_mlp/prod/subensemble_eu_seed<s>_n1000+1000x9_e200/curve.json`, `al_se_mlp/regret/20261022_al_subensemble_eu_seed<s>_r<round>/` | `al_bench_se_mlp.sbatch` |

## Compute

V100 GPUs; the limits are those of the SLURM headers.

| Step | Time |
|---|---|
| `bridge_mc_dropout`, `bridge_core`, `laplace` | at most 2 h per task |
| `extended.sbatch` | one job, at most 3.5 h |
| `swag_controlled.sbatch` | about 50-70 min per seed |
| `ood_fill.sbatch`, `ood_notions.sbatch` | about 50 min per seed; limits 2.5 h and 5 h |
| `cifar_se_mlp.sbatch` | at most 6 h per seed |
| active-learning trajectories | at most 24 h each (BatchEnsemble and SubEnsemble at most 72 h); `al_bench_se_mlp.sbatch` at most 16 h per seed |
