"""Closed-loop co-adaptation with implicit ErrP correction (P5, v3.1.0)."""

from .engine import CoAdaptiveEngine, CoAdaptiveStepResult
from .errp_detector import ErrPDecision, ErrPDetector, ErrPMethod, ErrPWindow
from .guardrails import AntiCollapseGuard, GuardrailDecision
from .metrics import MutualLearningReport, compute_mutual_learning_report, errp_break_even_fpr

__all__ = [
    "AntiCollapseGuard",
    "CoAdaptiveEngine",
    "CoAdaptiveStepResult",
    "ErrPDecision",
    "ErrPDetector",
    "ErrPMethod",
    "ErrPWindow",
    "GuardrailDecision",
    "MutualLearningReport",
    "compute_mutual_learning_report",
    "errp_break_even_fpr",
]
