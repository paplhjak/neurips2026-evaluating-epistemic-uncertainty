# Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning

Code of the paper by Jakub Paplhám, Willem Waegeman, Eyke Hüllermeier and Vojtěch Franc, NeurIPS 2026 (Evaluations
and Datasets Track).

Common epistemic uncertainty scores, such as the mutual information or the variance of the predictions, estimate the
**regret**: the excess loss of a predictor over the Bayes-optimal predictor. The paper evaluates epistemic
uncertainty by how well it identifies the regret, on datasets with repeated human labels, where the empirical
annotator distribution of each input serves as the reference. It compares this regret task with OOD detection, active
learning and selective prediction, and shows that the tasks rank uncertainty methods differently.

The repository extends [probly](https://github.com/pwhofman/probly), the library whose implementations of the
uncertainty methods the experiments use.

| Path | Contents |
|---|---|
| [`src/eueval/`](src/eueval) | The evaluation as a small Python package: realized components, the regret task and selective prediction, generalized areas, the Pareto gap of the risk-regret family, OOD AUROC, the active-learning average, and the agreement of method rankings. |
| [`examples/`](examples) | A runnable example on synthetic data. |
| [`tests/`](tests) | Tests of `eueval`, including equivalence with the code that computed the paper's numbers. |
| [`experiments/`](experiments) | The pipelines that produced the paper's results on CIFAR-10H, the DCIC datasets and APPA-REAL: training and inference, the decomposition into aleatoric and epistemic estimates, OOD detection, active learning and the per-run evaluation. |
| [`third_party/probly_epistemic_eval/`](third_party/probly_epistemic_eval) | Our extension of probly used by the pipelines: the realized components, the decompositions, the reference (annotator-distribution) runs and the experiment scripts, as an overlay on a public probly commit. |

## Installation

```bash
git clone https://github.com/paplhjak/neurips2026-evaluating-epistemic-uncertainty
cd neurips2026-evaluating-epistemic-uncertainty
pip install -e .              # numpy and scipy only
pip install -e ".[fast]"      # numba and paretoset: much faster Pareto gaps
pip install -e ".[test]" && pytest
```

`eueval` needs Python 3.9 or later. probly, which the experiments use, needs Python 3.12 or later.

## Evaluating a method

`eueval` needs, for every test input, the method's predictive distribution `q`, its aleatoric and epistemic estimates
`a_hat` and `e_hat`, and the annotator distribution `p` of the input:

```python
from eueval import evaluate

# q: (N, K) predictive distributions on the test inputs
# a_hat, e_hat: (N,) aleatoric and epistemic estimates under the same loss
# p: (N, K) annotator vote counts or distributions of the same inputs
views = evaluate(q, a_hat, e_hat, p, loss="log", family=True)

views["naurec_sel_E"]     # the regret task: normalized AuReC of the epistemic estimate (0 optimal, 1 random)
views["naurc_sel_T"]      # selective prediction with the total estimate
views["pareto_gap_pair"]  # Pareto gap of the weighted sums of the two estimates (0 optimal, 1 random)
```

For a method that represents its prediction by samples, such as an ensemble, MC-Dropout or a Laplace approximation,
`sample_components(samples, loss)` returns `(a_hat, e_hat, q)`. Under the log loss these are the expected entropy and
the mutual information. With probly, the samples are the predictive distributions of the forward passes collected by
its representer. The losses are `log`, `brier` and `zero_one` for classification, and `absolute` and `squared` for
regression over a finite ordered support such as the integer ages of APPA-REAL.

`python examples/quickstart.py` runs the evaluation on synthetic data. From the command line:

```bash
eueval --pred run.npz --ref reference.npz --loss log --family --out views.json
```

`run.npz` holds `q`, `a_hat` and `e_hat`, or `samples`; `reference.npz` holds `p`, plus `support` for a regression
loss.

### Where each quantity is defined

| Quantity | Paper | `eueval` |
|---|---|---|
| Realized components A\*, E\*, T\* = A\* + E\* against the annotator distribution | Sec. 3, App. A | `true_components` |
| Expected components of a sampled predictive distribution | Sec. 3 (Definition 1) | `sample_components` |
| Selective risk and regret, AuRC and AuReC, normalized areas | Sec. 4.1 | `selective_curve`, `area`, `normalized_area` |
| Generalized areas | App. F.1 | `normalized_generalized_area` |
| Optimal surface of the risk-regret family and the Pareto gap | Sec. 4.2, App. D.1 | `family.optimal_surface`, `pareto_gaps` |
| OOD AUROC, the active-learning round average (NAUC) | Sec. 5, App. E | `ood_auroc`, `nauc` |
| Agreement of method rankings, between tasks and between seeds | Sec. 5, App. G | `rank_agreement`, `seed_agreement` |
| All per-run quantities of one method on one test set | | `evaluate` |

Conventions follow the paper's numbers:
- Lower scores are accepted first.
- Ties are averaged, which gives the expected curves under random tie-breaking.
- Under the log loss, `q` is clipped at 1e-12.
- Normalized areas and gaps are 0 for the optimal ordering and 1 for a random ordering.

## Reproducing the experiments

[`experiments/README.md`](experiments/README.md) describes the pipelines: the scripts per dataset, the order in which
they run, the probly checkouts they need and the environment variables they read. They ran as SLURM jobs on GPUs.

The datasets are public:
- **CIFAR-10H:** [jcpeterson/cifar-10h](https://github.com/jcpeterson/cifar-10h); networks trained on one label per
  image of CIFAR-10.
- **DCIC benchmark:** Schmarje et al., 2022, [Zenodo record 7180818](https://zenodo.org/records/7180818).
- **APPA-REAL:** [ChaLearn LAP](https://chalearnlap.cvc.uab.es/dataset/26/description/).
- **OOD sets:** CIFAR-100 and the far-OOD sets of [OpenOOD v1.5](https://github.com/Jingkang50/OpenOOD) for CIFAR-10;
  ImageNet and Places365 validation images and faces detected in
  [LAION-Face](https://github.com/FacePerceiver/LAION-Face) images for APPA-REAL. The selection of LAION-Face crops
  that forms the near-OOD set of APPA-REAL is not distributed with this repository; for more information on it,
  please contact the authors.

## Citation

```bibtex
@inproceedings{paplham2026evaluating,
  title     = {Evaluating Epistemic Uncertainty: Beyond {OOD} Detection and Active Learning},
  author    = {Paplh{\'a}m, Jakub and Waegeman, Willem and H{\"u}llermeier, Eyke and Franc, Vojt{\v{e}}ch},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The files in `third_party/probly_epistemic_eval/` extend probly and are under probly's
MIT license, see the LICENSE file there.
