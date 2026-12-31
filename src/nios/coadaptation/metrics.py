"""Mutual-learning metrics for co-adaptation (P5)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MutualLearningReport:
    session_id: str
    user_hit_rate_trajectory: list[float] = field(default_factory=list)
    decoder_accuracy_trajectory: list[float] = field(default_factory=list)
    errp_precision: float = 0.0
    errp_recall: float = 0.0
    bit_rate_net_gain_itr: float = 0.0
    convergence_status: str = "stable"


def compute_mutual_learning_report(
    session_id: str,
    hit_rates: list[float],
    decoder_accs: list[float],
    errp_tp: int = 0,
    errp_fp: int = 0,
    errp_fn: int = 0,
    itr_with: float = 0.0,
    itr_without: float = 0.0,
) -> MutualLearningReport:
    precision = errp_tp / (errp_tp + errp_fp) if (errp_tp + errp_fp) > 0 else 0.0
    recall = errp_tp / (errp_tp + errp_fn) if (errp_tp + errp_fn) > 0 else 0.0
    gain = float(itr_with - itr_without)
    # Convergence heuristic.
    if len(hit_rates) >= 2 and hit_rates[-1] < hit_rates[0] - 0.1:
        status = "diverging"
    elif len(hit_rates) >= 2 and hit_rates[-1] >= hit_rates[0]:
        status = "converged"
    else:
        status = "stable"
    return MutualLearningReport(
        session_id=session_id,
        user_hit_rate_trajectory=list(hit_rates),
        decoder_accuracy_trajectory=list(decoder_accs),
        errp_precision=float(precision),
        errp_recall=float(recall),
        bit_rate_net_gain_itr=gain,
        convergence_status=status,
    )


def errp_break_even_fpr(p: float, tpr: float) -> float:
    """FPR at which the ErrP correction breaks even (gain = 0)."""
    if p <= 0:
        return 0.0
    return (1.0 - p) * tpr / p
