"""Evaluating epistemic uncertainty against repeated labels.

Code of "Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning" (NeurIPS 2026, Evaluations and
Datasets track). The modules follow the paper:

    components   realized components A*, E*, T* against a reference distribution (Section 3, Appendix A)
    selective    selective risk and regret curves, AuRC / AuReC and their normalized forms (Sections 3, 4.1)
    family       the risk-regret family: optimal surface and Pareto gap (Section 4.2, Appendix D.1)
    tasks        OOD AUROC, the active-learning round average (NAUC), agreement of method rankings (Sections 4, 5)
    evaluate     all per-run quantities of one method on one test set, and a command line
"""
from .components import sample_components, true_components
from .evaluate import evaluate
from .family import pareto_gaps
from .selective import area, normalized_area, normalized_generalized_area, oracle_area, selective_curve
from .tasks import nauc, ood_auroc, rank_agreement, seed_agreement

__all__ = ["area", "evaluate", "nauc", "normalized_area", "normalized_generalized_area", "ood_auroc",
           "oracle_area", "pareto_gaps", "rank_agreement", "sample_components", "seed_agreement",
           "selective_curve", "true_components"]
__version__ = "1.0.0"
