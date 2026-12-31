"""Neurophysiological plausibility validation for attribution maps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nios.explainability.templates import (
    expected_bands_for,
    expected_channels_for,
    find_channel_index,
)


@dataclass(frozen=True)
class PlausibilityResult:
    """Validation of an attribution map against neurophysiological expectations."""

    erd_ers_consistent: bool
    expected_channels_active: bool
    spatial_pattern_score: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "erd_ers_consistent": self.erd_ers_consistent,
            "expected_channels_active": self.expected_channels_active,
            "spatial_pattern_score": float(self.spatial_pattern_score),
            "warnings": list(self.warnings),
        }


class PlausibilityChecker:
    """Check whether an attribution map is neurophysiologically plausible."""

    def __init__(self, paradigm: str = "motor_imagery") -> None:
        self.paradigm = paradigm

    def check(
        self,
        channel_scores: dict[str, float],
        band_scores: dict[str, float],
        predicted_class: str,
        channel_names: list[str],
    ) -> PlausibilityResult:
        warnings: list[str] = []

        # Expected channels active?
        expected = expected_channels_for(self.paradigm, predicted_class)
        active_expected = 0
        for ch in expected:
            idx = find_channel_index(channel_names, ch)
            if idx is not None and idx < len(channel_names):
                ch_name = channel_names[idx]
                score = channel_scores.get(str(ch_name), 0.0)
                try:
                    if abs(float(score)) > 0.1:  # noqa: PLR2004
                        active_expected += 1
                except (TypeError, ValueError):
                    pass
        if expected:
            expected_active = active_expected >= max(1, len(expected) // 2)
        else:
            expected_active = True
        if expected and not expected_active:
            warnings.append("expected channels not prominently active")

        # Expected bands in top?
        expected_bands = expected_bands_for(self.paradigm)
        band_ranking = sorted(band_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top_bands = [name for name, _ in band_ranking[:3]]
        erd_consistent = all(b in top_bands for b in expected_bands if b in band_scores)
        if not erd_consistent:
            warnings.append("expected bands not in top-3")

        # Spatial pattern score: correlation between attribution and expected template.
        spatial_score = self._spatial_score(channel_scores, expected, channel_names)

        return PlausibilityResult(
            erd_ers_consistent=bool(erd_consistent),
            expected_channels_active=bool(expected_active),
            spatial_pattern_score=float(spatial_score),
            warnings=warnings,
        )

    def _spatial_score(
        self,
        channel_scores: dict[str, float],
        expected: list[str],
        channel_names: list[str],
    ) -> float:
        if not channel_names:
            return 0.0
        # Build template: 1.0 for expected channels, 0 otherwise.
        template = np.zeros(len(channel_names), dtype=float)
        for ch in expected:
            idx = find_channel_index(channel_names, ch)
            if idx is not None:
                template[idx] = 1.0
        if template.sum() == 0:
            return 0.0
        vals = []
        for name in channel_names:
            v = channel_scores.get(str(name), 0.0)
            try:
                fv = float(v)
                vals.append(fv if np.isfinite(fv) else 0.0)
            except (TypeError, ValueError):
                vals.append(0.0)
        attr = np.array(vals, dtype=float)
        # Normalize.
        t_norm = template - template.mean()
        a_norm = attr - attr.mean()
        denom = float(np.linalg.norm(t_norm) * np.linalg.norm(a_norm))
        if denom == 0:
            return 0.0
        corr = float(np.dot(t_norm, a_norm) / denom)
        # Map [-1,1] to [0,1].
        return float((corr + 1.0) / 2.0)