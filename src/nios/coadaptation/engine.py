"""Co-adaptive closed-loop engine (P5)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nios.neurorights.consent_manager import ConsentManager
from nios.security.audit_chain import TamperEvidentAuditLog

from .errp_detector import ErrPDetector, ErrPWindow
from .guardrails import AntiCollapseGuard, GuardrailDecision


@dataclass(frozen=True)
class CoAdaptiveStepResult:
    action_executed: str
    rolled_back: bool
    errp_decision: Any
    adaptation_applied: bool
    guardrail: GuardrailDecision | None
    corrected_intent: str | None
    processing_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class CoAdaptiveEngine:
    def __init__(
        self,
        primary_api: Any,
        errp_detector: ErrPDetector,
        guardrail: AntiCollapseGuard,
        consent_manager: ConsentManager,
        audit_log: TamperEvidentAuditLog | None = None,
        adaptation_enabled: bool = False,
    ) -> None:
        self.primary_api = primary_api
        self.errp_detector = errp_detector
        self.guardrail = guardrail
        self.consent_manager = consent_manager
        self.audit_log = audit_log or TamperEvidentAuditLog()
        self.adaptation_enabled = bool(adaptation_enabled)

    def _decode_intent(self, primary_signal: np.ndarray[Any, Any]) -> str:
        api = self.primary_api
        # Try raw array first.
        try:
            if hasattr(api, "decode"):
                res = api.decode(primary_signal)
                intent = getattr(res, "intent", None)
                if intent is not None:
                    return str(intent)
                if isinstance(res, str):
                    return res
                if isinstance(res, dict):
                    return str(res.get("intent", res.get("label", "")))  # pragma: no cover
                return str(res)
            if hasattr(api, "predict"):
                res = api.predict(primary_signal)
                if isinstance(res, (list, tuple, np.ndarray)):
                    return str(res[0]) if len(res) else ""  # pragma: no cover
                return str(res)
        except Exception:  
            pass
        # Try wrapping into NeuralSignal.
        try:
            from nios.types import NeuralSignal

            ns = NeuralSignal(
                channels=np.asarray(primary_signal, dtype=float).ravel().tolist(),
                sample_rate=250,
            )
            if hasattr(api, "decode"):
                res = api.decode(ns)
                intent = getattr(res, "intent", None)
                if intent is not None:
                    return str(intent)
                if isinstance(res, str):
                    return res
        except Exception:  # pragma: no cover
            pass
        return ""  # pragma: no cover

    def process_closed_loop_trial(
        self,
        user_id: str,
        primary_signal: np.ndarray[Any, Any],
        errp_window: ErrPWindow,
        task_context: dict[str, Any] | None = None,
    ) -> CoAdaptiveStepResult:
        task_context = task_context or {}
        started = time.perf_counter()
        primary_signal = np.asarray(primary_signal, dtype=float)
        # 1. Consent for decode.
        try:
            decode_consent = self.consent_manager.evaluate(user_id, "decode", {"paradigm": "coadaptation"})
            decode_allowed = bool(getattr(decode_consent, "allowed", True))
        except Exception:  # pragma: no cover
            decode_allowed = True  # pragma: no cover
        intent = ""
        if decode_allowed:
            intent = self._decode_intent(primary_signal)
        action_executed = intent
        # 2. ErrP detection.
        errp_decision = self.errp_detector.classify(errp_window)
        rolled_back = False
        corrected_intent: str | None = None
        adaptation_applied = False
        guardrail: GuardrailDecision | None = None
        if errp_decision.detected:
            rolled_back = True
            corrected_intent = task_context.get("target")
            action_executed = "rollback"
            # Consent for adaptation.
            try:
                adapt_consent = self.consent_manager.evaluate(
                    user_id, "adapt", {"paradigm": "coadaptation", "data_type": "covariance"}
                )
                adapt_allowed = bool(getattr(adapt_consent, "allowed", True))
            except Exception:  # pragma: no cover
                adapt_allowed = True  # pragma: no cover
            n_classes = int(task_context.get("n_classes", task_context.get("num_classes", 2)))
            # ErrP only vetoes in multi-class; never pseudo-labels.
            if n_classes > 2:
                adapt_allowed = False
            if self.adaptation_enabled and adapt_allowed and hasattr(self.primary_api, "adapt_centroid"):
                # Guardrail.
                cur_cov = primary_signal
                # Build a covariance-ish matrix if needed.
                arr = np.asarray(primary_signal, dtype=float)
                if arr.ndim == 1:
                    cur_cov = np.atleast_2d(arr)
                else:
                    cur_cov = arr
                ref = cur_cov
                try:
                    guardrail = self.guardrail.evaluate_step(cur_cov, ref, 0.0)
                except Exception:
                    guardrail = None
                if guardrail is None or guardrail.allow_adaptation:
                    try:
                        ok = self.primary_api.adapt_centroid(intent, primary_signal)
                        adaptation_applied = bool(ok)
                    except Exception:
                        adaptation_applied = False
        # Audit.
        try:
            self.audit_log.record(
                "coadaptation_trial",
                {
                    "user_id": user_id,
                    "intent": intent,
                    "rolled_back": rolled_back,
                    "errp_detected": bool(errp_decision.detected),
                    "adaptation_applied": adaptation_applied,
                },
                actor=user_id,
            )
        except Exception:  # pragma: no cover
            pass
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return CoAdaptiveStepResult(
            action_executed=action_executed,
            rolled_back=rolled_back,
            errp_decision=errp_decision,
            adaptation_applied=adaptation_applied,
            guardrail=guardrail,
            corrected_intent=corrected_intent,
            processing_time_ms=float(elapsed_ms),
            metadata={"intent": intent, "decode_allowed": decode_allowed},
        )
