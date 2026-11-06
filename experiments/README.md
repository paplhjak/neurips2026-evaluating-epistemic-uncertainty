# Experiment pipelines

These scripts produced the results of the paper. They ran as SLURM jobs on GPU nodes, and their run directories are
the inputs of the per-run evaluation. There is one directory per dataset family, plus the steps they share.

| Directory | Contents |
|---|---|
| [`cifar10h/`](cifar10h/README.md) | CIFAR-10 networks from probly's checkpoint pool (ResNet-18, seeds 1-3, one label per image) evaluated against CIFAR-10H; OOD detection with CIFAR-100 (near) and MNIST, SVHN, Textures and Places365 (far); active learning on CIFAR-10 (1,000 initial labels plus 1,000 in each of 9 rounds) |
| [`dcic/`](dcic/README.md) | The eight real DCIC datasets: 15 methods trained on the annotator distribution of each image and on one label per image (ResNet-18, seeds 1-3); OOD detection against the other DCIC datasets; active learning on seven datasets (500 initial labels plus 500 in each of 8 rounds) |
| [`appa_real/`](appa_real/README.md) | APPA-REAL: 15 methods as heads on a frozen backbone (seeds 0-4) under the absolute and the squared loss; OOD detection with LAION-Face crops (near) and ImageNet and Places365 (far); active learning (10 rounds) |
| [`common/`](common/README.md) | The steps shared by all three families: the views (selective and generalized areas of every score), the Brier decomposition, the realized components and Pareto gaps, the aggregation of the active-learning curves, the environment setup and the path variables |

## Pipeline

1. **Reference.** The annotator distribution of every test input is prepared, and the realized components of every
   run are computed against it. This is done by the oracle runs of the epistemic-eval fork: `prepare_*_p_star.py` and
   `compute_oracle.py` in [`third_party/probly_epistemic_eval`](../third_party/probly_epistemic_eval).
2. **Runs.** The dataset scripts train or load each method with probly, predict on the test inputs and on the OOD
   sets, and write a run directory.
3. **Decomposition and metrics.** In the second stage of each job, the fork's `compute_decomposition.py` and
   `compute_metrics.py` turn the predictions into the aleatoric and epistemic estimates under each loss.
4. **Evaluation.** The scripts in `common/` compute every per-run quantity:
   - the normalized areas of the regret task and of selective prediction;
   - the generalized areas;
   - the correlations of the realized components;
   - the Pareto gaps;
   - the OOD AUROCs;
   - the active-learning averages.

   The [`eueval`](../src/eueval) package of this repository implements the same quantities as a standalone library;
   its tests check it against the code here.

## probly checkouts

The runs use four checkouts of probly. All are built from public commits of
[pwhofman/probly](https://github.com/pwhofman/probly).

| Name | Variable | Checkout |
|---|---|---|
| epistemic-eval fork | `EUEVAL_PROBLY_RECORD` | Upstream probly at `5dd45a07` with the overlay in [`third_party/probly_epistemic_eval`](../third_party/probly_epistemic_eval) (branch `epistemic-eval`, commit `3abe49c4` of the authors' fork). It provides the realized components, the decompositions, the oracle runs, the method wrappers of Deep Ensemble, Evidential, DDU, MC-Dropout, Laplace and the base network, and the data loaders. |
| upstream probly | `EUEVAL_PROBLY_UPSTREAM` | Upstream probly at `9b35ae48`. Used for the APPA-REAL methods and learners and for SWAG on DCIC. |
| rerun branch | `EUEVAL_PROBLY_FORK` | Upstream `9b35ae48` with the upstream commits `1913590` (MFVI `kl_scale`) and `fda32b5` (SubEnsemble `mlp_small` head). Used for MFVI and SubEnsemble on DCIC and for SubEnsemble with MLP heads on CIFAR-10 and APPA-REAL. |
| probly benchmark | `EUEVAL_PROBLY_BENCH` | Upstream probly at `fb5e06ec` with its benchmark package. It loads the CIFAR-10 checkpoint pool of the probly benchmark and trains the benchmark-native methods on DCIC and in active learning on CIFAR-10. |

Some scripts check the commit of their checkout before they run (`3abe49c4`, `55007c6c`, `9b35ae48`). A public fork
with these commits will be linked from the main README. With a checkout assembled from the overlay or from the
upstream commits, adjust these checks.

## Installation and paths

The scripts read their paths from environment variables through `common/paths.py` and `common/paths.sh`;
[`common/README.md`](common/README.md#paths-and-environment-variables) lists every variable. The scripts import each
other by module name and call `bridge/<script>` relative to the working directory. `install_workdir.sh` installs
them into that layout:

```bash
export EUEVAL_WORKDIR=/abs/workdir EUEVAL_PROBLY_RECORD=/abs/probly-epistemic-eval   # and the others in common/README.md
experiments/install_workdir.sh
cd "$EUEVAL_WORKDIR" && sbatch bridge/<script>.sbatch                            # as in the dataset READMEs
```

The `#SBATCH --output` paths are relative to `$EUEVAL_WORKDIR`. Partitions are left to `SBATCH_PARTITION` or
`--partition`.

## Data

The datasets are not redistributed:
- **CIFAR-10H:** [jcpeterson/cifar-10h](https://github.com/jcpeterson/cifar-10h).
- **DCIC:** [Zenodo record 7180818](https://zenodo.org/records/7180818).
- **APPA-REAL:** [ChaLearn LAP](https://chalearnlap.cvc.uab.es/dataset/26/description/).
- **OOD sets:** CIFAR-100 and the OpenOOD v1.5 far-OOD sets, ImageNet and Places365 validation images, and
  [LAION-Face](https://github.com/FacePerceiver/LAION-Face).

The selection of LAION-Face crops that forms the near-OOD set of APPA-REAL is not distributed with this repository; for
more information on it, please contact the authors.
