# Shared steps: views, Brier decomposition, true components, active-learning aggregation

The scripts in this directory turn the run directories written by `../cifar10h/`, `../dcic/` and `../appa_real/` into
per-run result tables:

- the views: the selective and generalized risk and regret areas of every score;
- the true components and Pareto gaps;
- the aggregated active-learning curves.

The directory also holds the path variables used by every script of `experiments/` and the setup of the upstream probly
environment. Everything here runs on CPU.

The scripts import each other by module name (`import notion_views_v2 as NV`, `import true_components_pareto as tcp`,
...), and the SLURM scripts call `bridge/<script>` relative to `$EUEVAL_WORKDIR`. They therefore run from the flat
layout that `../install_workdir.sh` creates in `$EUEVAL_WORKDIR/bridge/`, not from this tree:

```bash
export EUEVAL_WORKDIR=/abs/workdir EUEVAL_PROBLY_RECORD=/abs/probly-epistemic-eval    # and the others below
experiments/install_workdir.sh
cd "$EUEVAL_WORKDIR" && mkdir -p logs && sbatch --array=0-15 bridge/notion_views_v2.sbatch
```

## Files

| File | What it does | Runs with |
|---|---|---|
| `paths.py`, `paths.sh` | path variables of every script of `experiments/` | any Python / bash |
| `selective_areas.py` | selective areas (AuRC, AuReC), n-AuRC, n-AuReC, generalized areas; library with a self-test | numpy |
| `brier.py` | Brier loss: realized components and decomposition of the estimates; library with a self-test | numpy |
| `notion_views_v2.py` + `.sbatch` | per-run views of the CIFAR-10H and DCIC runs | epistemic-eval fork |
| `notion_views_v2_labels.py` + `.sbatch` | the same, with the DCIC label-protocol inventories | epistemic-eval fork |
| `notion_views_dcic_up.py` + `.sbatch` | adds the DCIC runs on upstream probly (inventory `dcic_up`) | epistemic-eval fork |
| `notion_views_dcic_fork.py` + `.sbatch` | adds the DCIC runs on the probly fork (inventory `dcic_fork`) | epistemic-eval fork |
| `notion_views_cifar_se.py` | adds the CIFAR-10H SubEnsemble with MLP heads (inventory `cifar_se_mlp`) | epistemic-eval fork |
| `appa_views.py` | per-run views of the APPA-REAL runs (squared and absolute loss) | epistemic-eval fork |
| `softfill_views.py` | views and true components of two Evidential runs on Treeversity#1 | epistemic-eval fork |
| `true_components_pareto.py` + `.sbatch` | true components, Pareto gaps on the raw pair grid | epistemic-eval fork with numba, paretoset, scipy |
| `true_components_pareto_scaled.py` + `.sbatch` | Pareto gaps of the pair on standardized estimates (the gaps of the paper) | as above |
| `al_aggregate.py`, `al_notion_table.py` | CIFAR-10 active-learning curves and the table by uncertainty notion | epistemic-eval fork; numpy and scipy |
| `al_dcic_aggregate.py`, `al_dcic_aggregate_majority.py`, `al_dcic_aggregate_majority_benthic.py` | DCIC active-learning curves of the two grids and of Benthic | epistemic-eval fork |
| `al_dcic_collect_curves.py` | per-round accuracy of the DCIC active-learning runs of MFVI, SubEnsemble, SWAG and the annotator-distribution grid | standard library |
| `al_dcic_views.py` + `.sbatch` | per-run views of the models retrained in the DCIC active-learning experiment | epistemic-eval fork |
| `vendor_probly_setup.sbatch` | builds the environment of upstream probly at `9b35ae48` | upstream probly |

## probly checkouts

| Variable | Checkout | Used here for |
|---|---|---|
| `EUEVAL_PROBLY_RECORD` | the authors' probly fork, branch `epistemic-eval`, commit `3abe49c4` (probly 0.3.1, Python 3.13, its `uv.lock` installed into `.venv/` with `uv sync --frozen`) | every script in this directory except `al_dcic_collect_curves.py` and `vendor_probly_setup.sbatch`: `$EUEVAL_PROBLY_RECORD/.venv/bin/python`, working directory `$EUEVAL_PROBLY_RECORD` |
| `EUEVAL_PROBLY_UPSTREAM` | upstream probly (github.com/pwhofman/probly) at `9b35ae488160979a0a3264fa82354ad7379b1f74` | `vendor_probly_setup.sbatch`; training runs of the dataset directories |
| `EUEVAL_PROBLY_FORK` | the authors' probly fork at `55007c6c` (upstream `9b35ae48` with the MFVI `kl_scale` option and the SubEnsemble MLP head), run with the upstream interpreter and `PYTHONPATH=$EUEVAL_PROBLY_FORK/src` | training runs of the dataset directories (MFVI and SubEnsemble on DCIC, SubEnsemble with MLP heads on CIFAR-10 and APPA-REAL) |

The repository's `third_party/` holds the files of the authors' probly fork. The epistemic-eval fork computes, inside the
training jobs of the dataset directories, the decomposition `decomposition_<loss>.npz` (estimates `A_hat`, `E_hat` and
the prediction `H_hat`), the oracle runs (`p_star.npz`, `oracle_<loss>.npz`) and the in-job metrics
`metrics_<loss>.json`. It runs `experiments/epistemic_eval/scripts/{compute_decomposition, compute_metrics,
compute_oracle, prepare_cifar10h_p_star, prepare_dcic_p_star, prepare_appa_real_p_star}.py` from
`$EUEVAL_PROBLY_RECORD`. The views use its `probly.evaluation.regret_coverage` for the generalized areas. Where probly
cannot be imported, they fall back to the replica in `selective_areas.py`.

## Order

1. Environments: the epistemic-eval fork's `.venv` (`uv sync --frozen` in `$EUEVAL_PROBLY_RECORD`), then
   `vendor_probly_setup.sbatch` for upstream probly.
2. Training, inference and decomposition: the dataset directories write the run directories and the oracle runs.
3. `../install_workdir.sh`.
4. Views: `notion_views_v2*.py` and their variants, `appa_views.py`, then `softfill_views.py`.
5. True components and Pareto gaps: `true_components_pareto.py`, then `true_components_pareto_scaled.py`.
6. After the active-learning runs: `al_aggregate.py`, then `al_notion_table.py`; `al_dcic_aggregate*.py`,
   `al_dcic_collect_curves.py`, `al_dcic_views.py`.

Most modules read their path variables when they are imported, so the variables must be set even to import a module
as a library: `EUEVAL_WORKDIR` for every script, and `EUEVAL_PROBLY_RECORD` as well for `brier.py`, the views and the
true components (`EUEVAL_SCRATCH` for `al_dcic_collect_curves.py`). `selective_areas.py` and `paths.py` need none.

## Inputs

A run directory holds:

- `predictions.npz`: the test indices and either the logits `(N, K, S)` of `S` samples, the Dirichlet parameters
  `alpha`, or DDU's probabilities and density;
- `decomposition_<loss>.npz`: `A_hat`, `E_hat`, `H_hat` and the indices;
- `metrics_<loss>.json`: the in-job metrics;
- `config.yaml`.

An oracle run holds `p_star.npz` (the annotator distributions `p_star` of the test inputs, with their indices) and
`oracle_<loss>.npz` (among others `A_star`). The oracle runs are:

| Dataset | Oracle run |
|---|---|
| CIFAR-10H | `$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0` |
| DCIC | `.../runs/20260504_main_oracle_<dataset>_seed<s>`; the test fold depends on the seed |
| APPA-REAL | `$EUEVAL_WORKDIR/appa/runs/20261005_main_oracle_appa_real_seed0`; ages `0..100` |

The losses are the log loss (`cross_entropy`), the Brier loss and the 0/1 loss (`zero_one`) for classification, and the
squared and absolute losses for APPA-REAL. Each row of a run's predictions is paired with the oracle in one of two
ways:

- `equal`: the run stores the oracle's indices;
- `positional`: the run stores `0..n-1` and the oracle's indices are strictly increasing with the same length. This is
  the pairing of the fork's `compute_metrics`.

## Selective areas (`selective_areas.py`)

A score `s` orders the `N` test inputs, and lower scores are accepted first. With `v` the realized risk `T*` (AuRC) or
the realized regret `E*` (AuReC), the selective curve is `R_k = (1/k) sum_{i<=k} v_(i)` for `k = 1..N`. The area is
the mean of `R_k` over the coverages `k/N`. The normalized area is

```
n-A(s) = (A(s) - A(oracle)) / (mean(v) - A(oracle))
```

where the oracle orders the inputs by `v` itself and a random order has the area `mean(v)`. A value of 0 is the
oracle, 1 is random.

Ties are averaged by default: each tied group gets its mean value, which gives the exact expected curve under random
tie-breaking. `ties="stable"` keeps the test-index order instead. `generalised_area` reproduces
`probly.evaluation.regret_coverage.aurec/aurc`, the generalized area (cumulative sum divided by `N` on the
`(N+1)`-point coverage grid, trapezoid rule). Its normalization uses half the full-coverage mean as the random value.
`python selective_areas.py` runs the self-test.

## Brier decomposition (`brier.py`)

`brier.py` adds the Brier loss to the regret framework of the epistemic-eval fork without modifying the fork. It uses the
full multiclass Brier score, with range `[0, 2]`, and needs only numpy. Its public functions are:

| Function | Returns |
|---|---|
| `brier_regret`, `brier_regret_f64` | the realized regret `E* = ||h_hat - p*||^2` |
| `brier_a_star`, `brier_a_star_f64` | `A* = 1 - ||p*||^2` (the Gini impurity of `p*`) |
| `brier_expected_loss`, `brier_expected_loss_f64` | `T* = A* + E*` |
| `brier_oracle` | the oracle fields in the format of the fork's `compute_oracle`; the Bayes act is `p*` and the oracle's own epistemic part is 0 |
| `brier_decomposition`, `brier_decomposition_dict` | the estimates `A_hat`, `E_hat` (and `H_hat`) for the prediction schemas below |
| `brier_bma` | the model average, built as the fork's `compute_metrics` builds it |
| `install_into_probly` | registers `loss="brier"` in an imported probly, in-process only |

The estimates follow the fork's template for each schema:

- `T_hat = G(theta_bar)`, `A_hat = E_Q[G(theta)]` and `E_hat = E_Q[||theta - theta_bar||^2]`, the trace of the
  posterior covariance, with `G(p) = 1 - ||p||^2`. This holds for the sampled schema `logits_nks` and for
  `evidential_alpha` with the default `evidential_epistemic="exact"`. Both are additive.
- `evidential_epistemic="mass"` gives the fork's convention for the log and 0/1 losses (`E_hat = K / alpha0`).
- DDU (`ddu_probs_density`) inherits `A_hat = G(probs)` and `E_hat = -density`, which are not additive.

The views and the true components import the module, and so does `../cifar10h/swag_controlled.py`.

`python brier.py [--seed N] [--cache-dir DIR] [--no-ssh]` runs a self-test with these checks:

1. the closed forms against enumeration over the labels, Monte Carlo and random search;
2. additivity for each schema;
3. a zero regret exactly at `h_hat = p*`;
4. input validation;
5. `install_into_probly`, if probly can be imported.

With `EUEVAL_CLUSTER_HOST` set, it also fetches three CIFAR-10H runs and their oracle run over
`ssh $EUEVAL_CLUSTER_HOST cat` and checks them. Otherwise, or with `--no-ssh`, it uses synthetic data. Fetched files
are cached in `--cache-dir`, which defaults to `$BRIER_SELFTEST_CACHE` or a temporary directory.

## Views

Every views script writes one row per (run, loss). Each row holds the following for the selectors `E`, `A`,
`T = A + E` (the estimates) and `E_star`, `A_star`, `T_star` (the realized components):

- the selective areas `aurec_sel_*` and `aurc_sel_*` (ties averaged);
- their normalized forms `naurec_sel_*` (n-AuReC) and `naurc_sel_*` (n-AuRC);
- the stable-order areas `*_selstable_*`;
- the generalized areas `aurec_*` and `aurc_*` with their normalized forms `n*_gen_*`;
- `sp_auroc_*`: the AUROC of the score for detecting misclassified inputs.

Each row also holds `accuracy`, `n`, `mean_risk`, `mean_regret`, `mean_astar`, the oracle areas, `tie_frac_E` and
`align`. Under the log and 0/1 losses the estimates come from `decomposition_<loss>.npz`. Under the Brier loss,
`brier.py` computes the estimates and the realized components from `predictions.npz`.

The SLURM wrappers run one shard per array task (`--shard i --nshards n --out <OUTDIR>/shard_i.csv`, absolute
`--out`). The shards of a job are combined into one CSV afterwards (for example with `pandas.concat`).

| Script | Inventories (`--families`, env `FAMILIES`) | Run |
|---|---|---|
| `notion_views_v2.py` | `cifar_static` (CIFAR-10H, `runs/<date>_wandb_<method>_cifar10h_seed<s>`), `cifar_al` (`al/regret/20260725_al_*`), `dcic_archive` (the own-code DCIC runs of the epistemic-eval fork), `dcic_bench` (`runs_dcic/20260906_bench_*`: post-hoc Laplace and DropConnect, benchmark-native methods) | `sbatch --array=0-15 bridge/notion_views_v2.sbatch` |
| `notion_views_v2_labels.py` | the four above plus `dcic_labels` (`runs_dcic_labels/<date>_lbl_<method>_<soft\|hard>_<dataset>_seed<s>`), `dcic_labels_control` (`runs_dcic_labels_control/`), `dcic_rerun` (`runs_dcic_rerun_check/`); extra column `label_mode` | `FAMILIES="dcic_labels dcic_labels_control dcic_rerun"`, own `OUTDIR` |
| `notion_views_dcic_up.py` | adds `dcic_up` (`runs_dcic_up/20261020_up_*`, upstream probly) | `sbatch --array=0-3 bridge/notion_views_dcic_up.sbatch` |
| `notion_views_dcic_fork.py` | adds `dcic_fork` (`runs_dcic_fork/20261021_fk_*`: MFVI and SubEnsemble on the probly fork); default families `dcic_fork dcic_up` | `sbatch --array=0-3 bridge/notion_views_dcic_fork.sbatch` |
| `notion_views_cifar_se.py` | adds `cifar_se_mlp` (`runs_cifar_se_mlp/20261022_wandb_subensemble_*`, family `cifar_static_se_mlp`) | `python notion_views_cifar_se.py --families cifar_se_mlp --out /abs/notion_views_cifar_se_mlp.csv` |
| `appa_views.py` | the APPA-REAL run directories given by `--runs`, the oracle run by `--oracle-run` | `python appa_views.py --runs $EUEVAL_WORKDIR/appa/runs/<tag>_main_*_appa_real_seed* --oracle-run <oracle run> --out /abs/views_<tag>.csv [--check]` |
| `softfill_views.py` | `runs_dcic_softfill/20260506_soft_evidential_treeversity_1_seed{2,3}` | `python softfill_views.py --out /abs/dir` |
| `al_dcic_views.py` | the regret directories of the two DCIC active-learning grids (`--modes soft majority`) | `sbatch --array=0-15 bridge/al_dcic_views.sbatch`, then the merge job (`MERGE=1`) |

The variants register their inventories in `notion_views_v2*.INVENTORIES` and call its `main` unchanged.

`appa_views.py` computes the APPA-REAL components over the ages `0..100` for the predictive mean `q`:

- squared loss: `A* = Var_{p*}[y]` and `E* = (mean_q - mean_{p*})^2`;
- absolute loss: `A* = E_{p*}|y - lmed(p*)|` and `E* = E_{p*}|y - lmed(q)| - A*`, clipped at 0, where `lmed` is the
  lower median.

It checks `A*` against the oracle run. With `--check` it also compares `E*` with the fork's `realized_regret`.

`softfill_views.py` handles two cells: the Evidential runs on Treeversity#1, seeds 2 and 3, under the annotator
distribution. It recomputes their views and true components from the models whose OOD scores are used, so that all
results of those cells come from one model. It writes `notion_views_softfill.csv` and `true_components_softfill.csv`.

## True components and Pareto gaps

`true_components_pareto.py` (+ `.sbatch`, 8 CPUs) writes one row per (run, loss). The row has two parts.

**(a) Correlations and separation.** These are computed for every run:

- `rho_AE` and `rho_TE`: the Spearman correlations of `A*` with `E*` and of `T*` with `E*` over the test inputs;
- `sep_naurec_Tstar`: the n-AuReC of `T*` used as the score;
- `sep_naurc_Estar`: the n-AuRC of `E*` used as the score;
- `naurec_E`, `naurc_E`, `naurec_A`, `naurc_A`: the normalized areas of the estimates;
- `rho_Ahat_Ehat`: the Spearman correlation of the two estimates;
- `mean_astar` and `mean_regret`.

**(b) Pareto gaps.** These are computed under the log, Brier, squared and absolute losses, for methods with an
epistemic estimate (HetNet enters (a) only):

- Every threshold `k = 1..N` of an ordering gives the point (1 - coverage, selective risk, selective regret). Ties are
  averaged, and the empty selector is left out.
- The optimal surface `S*` collects the orderings by `(1 - lambda) A* + lambda E*` for 51 values of `lambda` in
  `[1/2, 1]`.
- The achievable surfaces are those of the single estimates `E`, `A` and `T` (DDU has no `T`) and of the pair. The
  pair is the orderings by `cos(t) A_hat + sin(t) E_hat` for 91 angles. `pairaug` adds the three single curves to the
  pair.
- The gap is IGD+ (Ishibuchi et al., 2015) from `S*` to the non-dominated achievable points, divided by the IGD+ of the
  random ordering: 0 is `S*`, 1 is random.
- Columns `gap_*` and `ngap_*` use the raw axes. Columns `sgap_*` and `nsgap_*` divide risk and regret by their
  full-coverage means, which makes all three axes unitless.

Inventories (`--datasets`, env `DATASETS`):

| Inventory | Runs |
|---|---|
| `cifar` | CIFAR-10H |
| `cifar_se_mlp` | the CIFAR-10H SubEnsemble with MLP heads |
| `dcic` | DCIC, one label per image: the nine benchmark-native and six own-code methods, seeds 1-3, the eight real datasets |
| `dcic_soft`, `dcic_soft_archive` | DCIC under the annotator distribution, datasets suffixed `_soft`; the second is the archived own-code subset |
| `dcic_rerun`, `dcic_rerun_soft` | MFVI and SubEnsemble on the probly fork, and SWAG on upstream probly, under both protocols |
| `appa` | APPA-REAL runs of the tag `--appa-tag` (env `APPA_TAG`): `20261021`, `20261021fk`, `20261021md` |

The result shards come from these invocations (env of `true_components_pareto.sbatch`):

- `DATASETS="cifar dcic appa"` (48 shards);
- `DATASETS=dcic_rerun`;
- `DATASETS=dcic_soft` and `DATASETS=dcic_soft_archive` (part (a));
- `DATASETS=dcic_rerun_soft EXTRA=--no-gap`;
- `DATASETS="dcic_soft dcic_rerun_soft"` (24 shards);
- `DATASETS=appa APPA_TAG=20261021fk` and `APPA_TAG=20261021md`;
- `DATASETS=cifar_se_mlp`.

Each takes its own `OUTDIR`. `--no-gap` skips (b), and `--limit` and `--only` restrict a shard's items.

### Gaps on standardized estimates

`true_components_pareto_scaled.py` (+ `.sbatch`) recomputes the gap of the pair on four direction grids. It imports
`true_components_pareto.py` for the inputs, sweep, fronts, IGD+, scaling and normalization. On the standardized grids,
each estimate is divided by its standard deviation over the test inputs:

| Grid | Scores | Role |
|---|---|---|
| `z361` | `cos(t) A_hat/sd(A_hat) + sin(t) E_hat/sd(E_hat)`, 361 angles | the grid of the paper |
| `z91`, `z1441` | the same with 91 and 1441 angles | resolution check |
| `raw91` | `cos(t) A_hat + sin(t) E_hat`, 91 angles | comparison grid (the grid of `true_components_pareto.py`) |

Without standardization, two estimates on very different scales leave the evenly spaced grid with almost no mixtures
of the two. For DDU, for example, the epistemic estimate is a feature-space log-density.

**The Pareto gaps reported in the paper are the column `nsgap_pairaug_z361`.** The other columns are:

- `nsgap_pairaug_<grid>` for the other grids;
- `nsgap_pair_z361`: the pair without the single curves;
- `nsgap_E`, `nsgap_A`, `nsgap_T`: the single estimates (`T` for every method);
- `sd_A`, `sd_E`, `n`;
- `sec_<grid>`: seconds per grid.

The input is `RUNS`, a CSV with the columns `run` and `loss`. It lists the (run, loss) pairs of the reported gaps:

- the log loss on CIFAR-10H and on DCIC under the annotator distribution;
- the Brier loss on CIFAR-10H;
- the absolute loss on APPA-REAL.

The runs come from the inventories `cifar`, `cifar_se_mlp`, `dcic_soft`, `dcic_rerun_soft` and `appa` (tags `20261021`,
`20261021fk`), plus the two runs of `softfill_views.py`. To run it:

```bash
sbatch --array=0-23 --export=ALL,OUTDIR=/abs/out,RUNS=/abs/runs.csv bridge/true_components_pareto_scaled.sbatch
```

`EXTRA="--grids raw91 z91 z361"` leaves out `z1441`, which can take hours on runs with a large front.

## Aggregation of the active-learning curves

These scripts read below `$EUEVAL_WORKDIR` and write to `$EUEVAL_WORKDIR/reports/` unless stated otherwise. They run in
minutes on one CPU.

| Script | Reads | Writes |
|---|---|---|
| `al_aggregate.py` | `al/prod/*x9_e200/curve.json` and `al/regret/*_al_*/metrics_{cross_entropy,zero_one}.json` (CIFAR-10, 1000 + 9 x 1000 labels) | `al_curves.csv` (accuracy, log-loss and 0/1 AuReC, Pareto gap of the fork's metrics, per strategy, seed and round), `al_curves.md` |
| `al_notion_table.py` | `reports/al_curves.csv`, the static CIFAR-10H runs' `metrics_cross_entropy.json` | `al_notion_table.md`: NAUC and regret of each method's EU, AU and TU arms |
| `al_dcic_aggregate.py` | `al_dcic/` (annotator distribution, 500 + 8 x 500, tag `20260726_aldcic`) | `al_dcic_curves.csv`, `al_dcic_report.md` |
| `al_dcic_aggregate_majority.py` | `al_dcic_majority/` (one label per image, tag `20261005_aldcicmaj`) | `al_dcic_majority_curves.csv`, `al_dcic_majority_report.md` in `$AL_DCIC_REPORTS` or `reports/` |
| `al_dcic_aggregate_majority_benthic.py` | `al_dcic_majority_benthic/` (Benthic, 250 + 8 x 250, tag `20261020_aldcicmaj_benthic`) | `al_dcic_majority_benthic_{curves.csv,report.md}`, as above |
| `al_dcic_collect_curves.py` | annotator distribution: `al_dcic_fork_soft`, `$EUEVAL_SCRATCH/neurips2026_al/al_dcic_{swag_soft,soft}`; one label per image: `al_dcic_fork`, `al_dcic_swag` | `--out`: `al_dcic_soft_20261024/al_dcic_soft_20261024_curves.csv`, `al_dcic_one_reruns_20261024/al_dcic_one_reruns_curves.csv`, each with `collect_notes.txt` |

Several conventions are shared:

- NAUC is the mean test accuracy over the checkpoints.
- At round 0 the plain-network arms share the seed's round-0 model (`shared`), while the native arms evaluate their
  own.
- The oracle arms acquire by the realized components: `oracle_eu` by `E*`, `oracle_au` by `A*` and `oracle_tu` by
  `T*`.
- Incomplete trajectories and duplicate cells are listed, not dropped silently.

## Environment setup

`vendor_probly_setup.sbatch` builds the upstream environment:

1. It checks that `$EUEVAL_PROBLY_UPSTREAM` is a clean clone at
   `9b35ae488160979a0a3264fa82354ad7379b1f74`.
2. It creates `.venv` (Python 3.13) with
   `uv sync --frozen --no-install-project --no-default-groups --group torch --group laplace --group benchmark`.
3. It imports torch and probly as a check.

The uv cache is `$EUEVAL_SCRATCH/neurips2026_scratch/uv_cache`. The project itself is not installed, so callers set
`PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src`. The probly fork (`$EUEVAL_PROBLY_FORK`) has no environment of its own: it
runs with the upstream interpreter and `PYTHONPATH=$EUEVAL_PROBLY_FORK/src`. Torch and laplace-torch versions are those
of the lock files.

## Paths and environment variables

`paths.py` (Python: `import paths as eueval_paths`, then `eueval_paths.WORKDIR`, ...) and `paths.sh` (sourced by every
`.sbatch` and `.sh` after its `#SBATCH` header) read the same variables.

- A variable without a default must be set before a script that uses it runs.
- `paths.sh` fills in the defaults and reports unset required variables.
- `sbatch` passes the submitting shell's environment to the job, so it suffices to set the variables in that shell.

| Variable | Default | Meaning |
|---|---|---|
| `EUEVAL_WORKDIR` | required | working directory: `bridge/` (installed scripts), `logs/`, `runs*/`, `al*/`, `appa/`, `reports/`, `artifacts*/`, `manifests/`, `classifiers/`, `vendor/` |
| `EUEVAL_PROBLY_RECORD` | required | the epistemic-eval fork with `.venv/` and `data/` (CIFAR-10H, DCIC) |
| `EUEVAL_PROBLY_UPSTREAM` | `$EUEVAL_WORKDIR/vendor/probly_9b35ae48` | upstream probly at `9b35ae48` with `.venv/` |
| `EUEVAL_PROBLY_FORK` | `$EUEVAL_WORKDIR/vendor/probly_fork_cr` | the rerun branch: upstream `9b35ae48` with the upstream commits `1913590` and `fda32b5` (commit `55007c6c` of the authors' fork) |
| `EUEVAL_PROBLY_BENCH` | required | the probly benchmark checkout with `.venv/` (the "benchmark env" of the dataset directories) |
| `EUEVAL_DATA` | required | datasets directory with Places365 `val_256/` |
| `EUEVAL_SCRATCH` | required | large storage: `neurips2026_al/` (active-learning roots), `dcic_up_swag/` (SWAG statistics), `neurips2026_scratch/{wandb,uv_cache}` |
| `EUEVAL_FACEBASE` | `$EUEVAL_SCRATCH/facebase/benchmarks/databases_aligned` | aligned face databases (MORPH) |
| `EUEVAL_FACES` | required | face-crop collections `LAION_OOD/`, `LAION_ID/` |
| `EUEVAL_IMAGENET_SHARDS` | required | ImageNet validation shards (far OOD for APPA-REAL) |
| `EUEVAL_APPA_REAL_SRC` | required | the APPA-REAL release (images and vote files) |
| `EUEVAL_LOCAL` | required when accessed | a local project directory; no script of this repository reads it |
| `EUEVAL_MIRROR` | a subdirectory of `$EUEVAL_LOCAL` | a local copy of the results; no script of this repository reads it |
| `EUEVAL_CLUSTER_HOST` | empty | ssh login `user@host` of the machine holding the runs; only the real-data self-test of `brier.py` |
| `EUEVAL_PARTITION_GPU`, `EUEVAL_PARTITION_GPULONG` | none | SLURM partitions of the submit scripts that choose a partition per job |

### SLURM settings

- `#SBATCH --output` paths are relative (`logs/...`). Submit from `$EUEVAL_WORKDIR`, where `logs/` must exist.
- The partitions of the original cluster appear as commented-out `##SBATCH --partition` lines. Set `SBATCH_PARTITION`
  or pass `--partition`.

### Other variables

| Variable | Read by | Purpose |
|---|---|---|
| `OUTDIR`, `NSHARDS`, `EXTRA` | the `.sbatch` wrappers | output directory, shard count, further arguments |
| `FAMILIES` | the views wrappers | views inventories |
| `DATASETS`, `APPA_TAG` | `true_components_pareto.sbatch` | inventories and APPA-REAL tag |
| `RUNS` | `true_components_pareto_scaled.sbatch` | the CSV of (run, loss) pairs |
| `MODES`, `MERGE`, `MERGED`, `SCRIPT` | `al_dcic_views.sbatch` | grids, merge job, merged CSV, script path |
| `AL_DCIC_REPORTS` | the two majority aggregators | output directory instead of `reports/` |
| `BRIER_SELFTEST_CACHE` | `brier.py` | cache of the self-test |

## Compute

The views and the true components run as CPU arrays:

| Job | CPUs | Memory | Time per shard | Shards |
|---|---|---|---|---|
| views | 2 | 16 GB | at most 3 h 50 min | 4 to 16 |
| true components, scaled gaps | 8 (numba) | 24 GB | at most 3 h 50 min | up to 48 |

`vendor_probly_setup.sbatch` needs 8 CPUs, 32 GB and under 2 h. The aggregation scripts take minutes on one CPU.
