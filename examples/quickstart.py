"""Evaluate uncertainty estimates against repeated labels with eueval, on synthetic data.

Every test input has an annotator distribution, the fraction of annotators per class. A model errs where it has seen
little data: there, its prediction mixes the annotator distribution with a wrong one. Two hypothetical methods
represent this model by five predictive samples per input:

* an ensemble whose members err in different directions, so that their disagreement tracks the error, and
* a single network repeated five times, whose epistemic estimate (the mutual information) is zero everywhere.

Each method is evaluated on the regret task and on selective prediction, and the Pareto gap of its two estimates is
computed. The numbers take about half a minute without the optional accelerators (pip install "eueval[fast]").

Run:  python examples/quickstart.py
"""
import numpy as np

from eueval import evaluate, sample_components

rng = np.random.default_rng(0)
n, k, members = 300, 4, 5

# annotator distributions: 50 votes per input from a Dirichlet-distributed true conditional
votes = np.stack([rng.multinomial(50, row) for row in rng.dirichlet(np.full(k, 0.6), n)])
p = votes / votes.sum(axis=1, keepdims=True)

# where the model has seen little data (density near 0), its prediction is pulled toward a wrong distribution
density = rng.random(n)
weight = 0.7 * (1 - density)


def ensemble():
    wrong = rng.dirichlet(np.ones(k), (n, members))                   # each member errs differently
    return (1 - weight)[:, None, None] * p[:, None, :] + weight[:, None, None] * wrong


def single_network():
    wrong = rng.dirichlet(np.ones(k), n)
    q = (1 - weight)[:, None] * p + weight[:, None] * wrong
    return np.repeat(q[:, None, :], members, axis=1)                  # identical members


for name, samples in {"ensemble": ensemble(), "single network": single_network()}.items():
    a_hat, e_hat, q = sample_components(samples, "log")             # expected entropy and mutual information
    v = evaluate(q, a_hat, e_hat, p, "log", family=True)
    print(f"{name:15s} regret task n-AuReC(E) = {v['naurec_sel_E']:.3f} | "
          f"selective prediction n-AuRC(T) = {v['naurc_sel_T']:.3f} | "
          f"Pareto gap of E {v['pareto_gap_E']:.3f}, of the pair {v['pareto_gap_pair']:.3f}")
print("normalized areas and gaps: 0 = optimal ordering, 1 = random ordering")
