"""Explainability package (v2.15 decision explanations + v3.0.2 channel/band attribution).

Re-exports the legacy ``make_explanation`` helper and adds the new
``NeuralAttributor`` API for channel/band attribution.
"""

from __future__ import annotations

from nios.explainability.attributor import (
    AttributionMethod,
    AttributionReport,
    BandAttribution,
    ChannelAttribution,
    NeuralAttributor,
    SessionAttributionSummary,
)
from nios.explainability.legacy import (
    EXPLANATION_DECISIONS,
    EXPLANATION_METHOD,
    EXPLANATION_SCHEMA,
    make_explanation,
)
from nios.explainability.plausibility import PlausibilityResult

__all__ = [
    "EXPLANATION_DECISIONS",
    "EXPLANATION_METHOD",
    "EXPLANATION_SCHEMA",
    "AttributionMethod",
    "AttributionReport",
    "BandAttribution",
    "ChannelAttribution",
    "NeuralAttributor",
    "PlausibilityResult",
    "SessionAttributionSummary",
    "make_explanation",
]