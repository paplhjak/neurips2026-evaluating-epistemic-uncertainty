# probly extension for epistemic-uncertainty evaluation

These files extend the probly library (https://github.com/pwhofman/probly) with the evaluation used in the paper
"Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning" (NeurIPS 2026). They add:

- the realized components of a predictor against the annotator distribution p*: the Bayes risk A*, the realized
  regret E* and the risk T* = A* + E*, together with the Bayes-optimal (oracle) predictor under p*;
- the decomposition of a method's outputs into an aleatoric estimate A_hat, an epistemic estimate E_hat and a
  predictor H_hat, for the classification losses log loss (`cross_entropy`) and 0/1 loss (`zero_one`) and for the
  regression losses squared loss and absolute loss, with dedicated decompositions for the outputs of evidential
  networks (Dirichlet parameters) and DDU (class probabilities and feature density);
- the regret task and selective prediction metrics: the regret-coverage curve with its area AuReC, the excess and
  normalized areas (excess AuReC, n-AuReC), the risk-coverage curve with its area AuRC, and the Pareto gap between a
  method's achievable risk-regret surface and the oracle surface;
- the oracle runs, which compute the Bayes-optimal predictor and the Bayes risk A* under the annotator distribution
  once per dataset and test split;
- the experiment pipeline for CIFAR-10H, the DCIC datasets and APPA-REAL: data preparation, training of the base
  classifier, fitting of the UQ methods (MC-Dropout, Deep Ensemble, DDU, Evidential, Laplace), extraction of their
  outputs, decomposition and metrics.

The Brier loss is computed outside this overlay, by `experiments/common/brier.py` of the repository.

The files form an overlay: copied over a checkout of upstream probly at commit
5dd45a078048efbc1d64d996b93bf63fd0cdbfda, they reproduce the code of the authors' probly fork that the pipelines use.
A public fork of probly with the full history of these changes will be linked from the main README of this
repository.

## Applying the overlay

```bash
git clone https://github.com/pwhofman/probly.git
cd probly
git checkout 5dd45a078048efbc1d64d996b93bf63fd0cdbfda
cp -r /path/to/this/repository/third_party/probly_epistemic_eval/{src,experiments,tests} .
uv add "paretoset>=1.2.5"      # the one dependency the extension adds (probly.evaluation.pareto_gap)
uv sync                        # Python 3.13; installs probly with upstream's default group dev (torch, torchvision, ...)
```

Copy only `src/`, `experiments/` and `tests/`; the `LICENSE` and this `README.md` belong to the overlay and must not
replace upstream's files. The Laplace wrapper (`experiments/epistemic_eval/methods/laplace.py`) additionally needs
laplace-torch, which it imports when it is used:

```bash
uv pip install laplace-torch==0.2.2.2 curvlinops-for-pytorch==2.0.0 backpack-for-pytorch==1.7.1 asdfghjkl==0.1a4
```

Run every script from the root of the checkout, as `python -m experiments.epistemic_eval.scripts.<name>`. Paths in
the configs (`data/...`, `experiments/epistemic_eval/...`) are relative to that root.

### Upstream files replaced by the overlay

| File | Change |
| --- | --- |
| `src/probly/datasets/torch.py` | adds the DCIC datasets `CIFAR10HDCIC`, `MiceBone`, `Pig`, `Synthetic`, `Turkey`; `DCICDataset` loads images in `__getitem__` instead of keeping all images in memory |
| `src/probly/quantification/decomposition/__init__.py` | adds the loss-parametric dispatchers `decompose` and `decompose_from_schema` and exports the new decompositions |
| `tests/probly/datasets/test_torch.py` | adds tests for the new DCIC dataset classes |

All other files are new.

## Contents

Library code (`src/probly/`):

| Module | Content |
| --- | --- |
| `quantification/oracle.py` | Bayes-optimal predictor H* and Bayes risk A* under the annotator distribution p*, for the four losses |
| `quantification/realized_regret.py` | per-point realized regret E* of a method's predictor against p* for the four losses |
| `quantification/decomposition/__init__.py` | `decompose` (from cached logits of shape `(N, K, S)`) and `decompose_from_schema` (dispatch on the method's output schema) |
| `quantification/decomposition/classification.py` | log-loss and 0/1-loss decompositions of sampled logits |
| `quantification/decomposition/regression.py` | squared-loss and absolute-loss decompositions of sampled distributions over an ordered support (APPA-REAL ages 0 to 100) |
| `quantification/decomposition/evidential.py` | decomposition of Dirichlet parameters (Sensoy et al., 2018) |
| `quantification/decomposition/ddu.py` | decomposition of DDU outputs (Mukhoti et al., 2023) |
| `evaluation/regret_coverage.py` | regret-coverage and risk-coverage curves; AuReC, excess AuReC, n-AuReC, AuRC |
| `evaluation/selectors.py` | thresholded selectors on (A, E) and sweeps of the achievable and oracle risk-regret surfaces |
| `evaluation/pareto_gap.py` | the Pareto gap, an IGD+ distance between the oracle surface and a method's achievable surface |
| `quantification/_validation.py`, `evaluation/_validation.py` | input checks shared by the modules above |
| `method/head.py` | `MlpHead`, the MLP trained on cached backbone features (APPA-REAL) |
| `datasets/appa_real.py` | `AppaReal`, the APPA-REAL dataset with per-image apparent-age vote histograms |

Experiment pipeline (`experiments/epistemic_eval/`):

| Path | Content |
| --- | --- |
| `scripts/` | the pipeline stages (below) |
| `methods/` | wrappers that fit a UQ method with probly's implementation and cache its raw outputs: `mc_dropout.py`, `ensemble.py`, `ddu.py`, `evidential_classification.py`, `laplace.py`; shared training, seeding and hashing utilities in `_base.py` |
| `datasets/` | CIFAR-10 loading (`cifar10_canonical.py`, `cifar10_from_pngs.py`, `cifar10h_alignment.py`) and the DCIC adapter (`dcic.py`: per-seed test fold, train/validation split, providers) |
| `configs/datasets/` | one config per dataset: `cifar10h`, `appa_real`, and the DCIC datasets `benthic`, `mice_bone`, `pig`, `plankton`, `quality_mri`, `treeversity_1`, `treeversity_6`, `turkey`, `dcic_synthetic` |
| `configs/methods/` | one config per method: `mc_dropout`, `ensemble`, `ddu`, `evidential`, `laplace` |
| `assets/appa_real_backbone/backbone_meta.yaml` | identity (SHA-256) and input contract of the APPA-REAL feature backbone; the weights are not included |
| `cluster/slurm/run_grid.sh`, `run_grid_dcic.sh` | SLURM array jobs for the CIFAR-10H grid (4 methods x 3 seeds) and the DCIC grid (4 methods x 9 datasets x 5 seeds) |
| `tests/` | tests of the pipeline on synthetic data |

Unit tests of the library code are in `tests/probly/`.

## Pipeline

The method stages write into a run directory
`experiments/epistemic_eval/runs/<YYYYMMDD>_main_<method>_<dataset>_seed<N>/`. The stages record a hash of their
configuration next to every output and skip work whose output exists with a matching hash (pass `--force-recompute`,
or `--force` for the data-preparation scripts, to recompute).

| Stage | Script | Input | Output |
| --- | --- | --- | --- |
| p* | `prepare_cifar10h_p_star`, `prepare_dcic_p_star`, `prepare_appa_real_p_star` | annotator labels | `p_star.npz` with `p_star (N, K)`, `support (K,)`, `indices (N,)` |
| oracle | `compute_oracle --dataset-config C --p-star-path P [--seed N]` | p* | run `<date>_main_oracle_<dataset>_seed<N>/` with `oracle_<loss>.npz` and `p_star.npz` |
| features (APPA-REAL) | `extract_features --config C` | images, backbone weights | cached backbone features of the train, valid and test splits |
| base classifier | `train_classifier --config C --seed N` | training split | run `<date>_main_basecls_<dataset>_seed<N>/` with `classifier.pth` |
| fit | `fit_uncertainty --method-config M --dataset-config C --seed N` | training split, base classifier (MC-Dropout) | method run with the fitted method |
| extract | `extract_uncertainties --run R` | method run | `predictions.npz`, the raw outputs on the test split |
| decompose | `compute_decomposition --run R` | raw outputs | `decomposition_<loss>.npz` with A_hat, E_hat, H_hat for every loss of the dataset |
| metrics | `compute_metrics --run R --loss L --oracle-run O` | decomposition, oracle, p* | `metrics_<loss>.json` (AuReC, excess AuReC, n-AuReC, AuRC, Pareto gap, Spearman correlations between A_hat, E_hat, A* and E*) |
| table | `aggregate_results [--runs-root R] [--output-root O]` | metrics files | `results.csv` (one row per method, dataset, loss and seed) and `results_table.md` (mean and standard deviation over seeds) |
| recompute | `recompute_metrics --runs-root R [--workers W]` | method runs | `metrics_<loss>.json` of all MC-Dropout, Evidential, DDU and Ensemble runs, recomputed in parallel |

`run_grid.py` runs the stages train, fit and extract over a grid of methods, datasets and seeds given in a YAML file
(`methods`, `datasets`, `seeds`); `--dry-run` prints the commands without running them.

### CIFAR-10H

1. `download_cifar10h --dest data/cifar10h` downloads the CIFAR-10H annotations
   (`data/cifar10h/cifar-10h-master/data/cifar10h-counts.npy`).
2. The CIFAR-10 images are read from `data/cifar10h/cifar-10-batches-py/` in the format of the CIFAR-10 python
   archive (without its MD5 check). `build_canonical_cifar10_pickles` writes these batches from the CIFAR-10 images
   as PNG files (`data/cifar10-raw-images/images/{train,test}/<class>/*.png`) and the file-name-to-index map in
   `cifar10h-raw.zip`; the test batch keeps the canonical CIFAR-10 test order, which the CIFAR-10H counts follow.
3. `prepare_cifar10h_p_star` writes `data/cifar10h/p_star.npz`; `compute_oracle --dataset-config
   experiments/epistemic_eval/configs/datasets/cifar10h.yaml --p-star-path data/cifar10h/p_star.npz` writes the
   seed-0 oracle run, which every seed uses (the test set is fixed).
4. `cluster/slurm/run_grid.sh` runs, per method and seed, the base classifier (MC-Dropout only), fit, extract,
   decompose and metrics for the log loss and the 0/1 loss. The classifiers are trained with one label per image.

### DCIC

The DCIC datasets (https://zenodo.org/records/7180818) are expected under `data/<Name>/` (for example
`data/Plankton/`, `data/Treeversity#1/`), each with its folds and `annotations.json`. The test fold of seed N is the
fold at index N mod 5 of the sorted fold names; the other folds are the training pool, from which 10% are held out
for validation. The networks are ImageNet-pretrained ResNet-18 models trained on the annotator distributions.
`cluster/slurm/run_grid_dcic.sh` runs, per method, dataset and seed, `prepare_dcic_p_star` (writing
`data/<Name>/p_star_seed<N>.npz`), `compute_oracle`, the base classifier (MC-Dropout only) and the stages fit to
metrics for the log loss and the 0/1 loss.

### APPA-REAL

1. The APPA-REAL release (Agustsson et al., 2017) requires registration; `download_appa_real` prints the
   instructions and, with `--skip-download`, checks the downloaded files. The dataset config expects the release at
   `data/appa-real-release/` with the face crops.
2. `prepare_appa_real_p_star --root data/appa-real-release --split test` writes the annotator distribution over the
   integer ages 0 to 100; `compute_oracle` with this file writes the seed-0 oracle run.
3. `extract_features --config experiments/epistemic_eval/configs/datasets/appa_real.yaml` caches the features of the
   frozen ResNet-101 backbone (weights at `experiments/epistemic_eval/assets/appa_real_backbone/weights.pth`, checked
   against `backbone_meta.yaml`) in `data/appa_real_features/`.
4. `fit_uncertainty`, `extract_uncertainties`, `compute_decomposition` and `compute_metrics` (losses `squared` and
   `absolute`) run per method and seed; the methods train `MlpHead` models on the cached features. The Laplace
   wrapper supports only this mode.

## Environment variables

The SLURM scripts change into `$EUEVAL_PROBLY_RECORD`, the upstream checkout with this overlay applied (holding
`data/` and `experiments/epistemic_eval/runs/`), and build a per-task environment with `uv sync`. The partition lines
are commented out: set `SBATCH_PARTITION` or pass `--partition` to `sbatch`. Submit from a directory that contains
`logs/`.

## Tests

```bash
python -m pytest experiments/epistemic_eval/tests tests/probly/quantification tests/probly/evaluation \
    tests/probly/method/test_head.py tests/probly/datasets/test_appa_real.py tests/probly/datasets/test_torch.py
```

The tests use synthetic data. Two tests run only when the real data is present (`data/appa_real/gt_test.csv`,
CIFAR-10 PNG files) and are skipped otherwise.

## License

MIT, as probly; see `LICENSE`.
