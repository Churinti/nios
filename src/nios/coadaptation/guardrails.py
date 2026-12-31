"""Anti-collapse guardrails for co-adaptive learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GuardrailDecision:
    allow_adaptation: bool
    damping_factor: float
    drift_distance: float
    reason: str


class AntiCollapseGuard:
    def __init__(
        self,
        max_drift_threshold: float = 2.5,
        cooldown_trials: int = 5,
        max_adaptation_rate: float = 0.05,
    ) -> None:
        self.max_drift_threshold = float(max_drift_threshold)
        self.cooldown_trials = int(cooldown_trials)
        self.max_adaptation_rate = float(max_adaptation_rate)
        self._cooldown_remaining = 0

    def _matrix_log(self, m: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        m = np.asarray(m, dtype=float)
        # Symmetrize.
        m = (m + m.T) / 2.0
        try:
            w, v = np.linalg.eigh(m)
            w = np.clip(w, 1e-12, None)
            return (v * np.log(w)) @ v.T  # type: ignore[no-any-return]
        except np.linalg.LinAlgError:
            return np.zeros_like(m)

    def evaluate_step(
        self,
        current_covariance: np.ndarray[Any, Any],
        reference_centroid: np.ndarray[Any, Any],
        recent_errp_rate: float,
    ) -> GuardrailDecision:
        cur = np.asarray(current_covariance, dtype=float)
        ref = np.asarray(reference_centroid, dtype=float)
        drift = float(np.linalg.norm(self._matrix_log(cur) - self._matrix_log(ref)))
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return GuardrailDecision(
                allow_adaptation=False,
                damping_factor=0.0,
                drift_distance=drift,
                reason="cooldown",
            )
        if drift > self.max_drift_threshold:
            self._cooldown_remaining = self.cooldown_trials
            return GuardrailDecision(
                allow_adaptation=False,
                damping_factor=0.0,
                drift_distance=drift,
                reason="drift_exceeded",
            )
        if recent_errp_rate > 0.5:
            return GuardrailDecision(
                allow_adaptation=False,
                damping_factor=0.0,
                drift_distance=drift,
                reason="errp_rate_high",
            )
        damping = max(0.0, 1.0 - drift / max(self.max_drift_threshold, 1e-9))
        damping = min(damping, self.max_adaptation_rate / max(self.max_adaptation_rate, 1e-9))
        damping = min(1.0, max(0.0, damping))
        return GuardrailDecision(
            allow_adaptation=True,
            damping_factor=float(damping),
            drift_distance=drift,
            reason="ok",
        )
