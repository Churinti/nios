"""Neurorights & Consent-as-Code package (v3.0.2 — P4)."""

from __future__ import annotations

from nios.neurorights.compliance import check_compliance_for_rights
from nios.neurorights.consent_manager import ConsentManager
from nios.neurorights.policies import (
    ConsentEvaluation,
    ConsentGranularity,
    ConsentPolicy,
    NeuralRight,
    consent_level_to_policy,
)

__all__ = [
    "ConsentEvaluation",
    "ConsentGranularity",
    "ConsentManager",
    "ConsentPolicy",
    "NeuralRight",
    "check_compliance_for_rights",
    "consent_level_to_policy",
]