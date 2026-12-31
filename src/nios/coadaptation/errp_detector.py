"""Error-Related Potential (ErrP) detection for closed-loop co-adaptation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

ERRP_NE_WINDOW = (0.20, 0.28)
ERRP_PE_WINDOW = (0.32, 0.48)


class ErrPMethod(Enum):
    XDAWN_LDA = "xdawn_lda"
    RIEMANN_MDM = "riemann_mdm"
    TEMPLATE_MATCHING = "template"


@dataclass(frozen=True)
class ErrPWindow:
    data: np.ndarray[Any, Any]
    channel_names: list[str]
    sampling_rate: float
    feedback_onset_timestamp: float = 0.0


@dataclass(frozen=True)
class ErrPDecision:
    detected: bool
    confidence: float
    ne_peak_uv: float
    ne_latency_ms: float
    pe_peak_uv: float
    pe_latency_ms: float
    channel_focus: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ErrPDetector:
    def __init__(
        self,
        method: ErrPMethod = ErrPMethod.XDAWN_LDA,
        confidence_threshold: float = 0.65,
        target_channels: tuple[str, ...] = ("FCz", "Cz", "Fz"),
    ) -> None:
        self.method = method
        self.confidence_threshold = float(confidence_threshold)
        self.target_channels = tuple(target_channels)
        self._channel_names: list[str] = []
        self._sampling_rate: float = 250.0
        self._error_template: np.ndarray[Any, Any] | None = None
        self._correct_template: np.ndarray[Any, Any] | None = None
        self._threshold: float = 0.0
        self._fitted = False

    def fit(
        self,
        error_epochs: np.ndarray[Any, Any],
        correct_epochs: np.ndarray[Any, Any],
        channel_names: list[str],
        sampling_rate: float,
    ) -> ErrPDetector:
        err = np.asarray(error_epochs, dtype=float)
        cor = np.asarray(correct_epochs, dtype=float)
        if err.ndim != 3 or cor.ndim != 3:
            msg = "epochs must be (n_trials, n_channels, n_samples)"
            raise ValueError(msg)
        self._channel_names = list(channel_names)
        self._sampling_rate = float(sampling_rate)
        self._error_template = err.mean(axis=0)
        self._correct_template = cor.mean(axis=0)
        # Compute a simple score per epoch: correlation with difference template
        # plus Ne/Pe morphology, then set threshold at midpoint of class means.
        err_scores = [self._raw_score(e) for e in err]
        cor_scores = [self._raw_score(c) for c in cor]
        me = float(np.mean(err_scores)) if err_scores else 0.0
        mc = float(np.mean(cor_scores)) if cor_scores else 0.0
        self._threshold = (me + mc) / 2.0
        self._fitted = True
        return self

    def _raw_score(self, epoch: np.ndarray[Any, Any]) -> float:
        epoch = np.asarray(epoch, dtype=float)
        if self._error_template is None or self._correct_template is None:
            diff = np.zeros_like(epoch)  # pragma: no cover
        else:
            diff = self._error_template - self._correct_template
        # Correlation with difference template (flattened).
        a = epoch.ravel()
        b = diff.ravel()
        if a.size == 0 or b.size == 0 or a.size != b.size:
            corr = 0.0  # pragma: no cover
        else:
            an = a - a.mean()
            bn = b - b.mean()
            denom = float(np.linalg.norm(an) * np.linalg.norm(bn))
            corr = float(np.dot(an, bn) / denom) if denom > 0 else 0.0
        # Morphology: Ne (negative) + Pe (positive) on target channels.
        ne, _ = self._ne_peak(epoch)
        pe, _ = self._pe_peak(epoch)
        morph = (-ne + pe) / 10.0
        return corr + morph

    def _channel_indices(self) -> list[int]:
        idxs: list[int] = []
        for name in self.target_channels:
            if name in self._channel_names:
                idxs.append(self._channel_names.index(name))
        if not idxs:
            idxs = list(range(len(self._channel_names))) if self._channel_names else [0]
        return idxs

    def _ne_peak(self, data: np.ndarray[Any, Any]) -> tuple[float, float]:
        sr = self._sampling_rate
        start = int(ERRP_NE_WINDOW[0] * sr)
        end = int(ERRP_NE_WINDOW[1] * sr)
        end = max(end, start + 1)
        idxs = self._channel_indices()
        best_val = 0.0
        best_lat = ERRP_NE_WINDOW[0] * 1000.0
        # Use first target channel present for morphology reporting.
        ch = idxs[0] if idxs else 0
        if ch >= data.shape[0]:
            ch = 0  # pragma: no cover
        segment = data[ch, start:end] if data.ndim == 2 else np.ravel(data)[start:end]
        if segment.size == 0:
            return 0.0, best_lat  # pragma: no cover
        local = int(np.argmin(segment))
        best_val = float(segment[local])
        best_lat = (start + local) / sr * 1000.0
        return best_val, best_lat

    def _pe_peak(self, data: np.ndarray[Any, Any]) -> tuple[float, float]:
        sr = self._sampling_rate
        start = int(ERRP_PE_WINDOW[0] * sr)
        end = int(ERRP_PE_WINDOW[1] * sr)
        end = max(end, start + 1)
        idxs = self._channel_indices()
        ch = idxs[0] if idxs else 0
        if data.ndim == 2 and ch >= data.shape[0]:
            ch = 0  # pragma: no cover
        segment = data[ch, start:end] if data.ndim == 2 else np.ravel(data)[start:end]
        if segment.size == 0:
            return 0.0, ERRP_PE_WINDOW[0] * 1000.0  # pragma: no cover
        local = int(np.argmax(segment))
        best_val = float(segment[local])
        best_lat = (start + local) / sr * 1000.0
        return best_val, best_lat

    def _channel_focus(self, data: np.ndarray[Any, Any]) -> str:
        if not self._channel_names:
            return "Cz"
        # Channel with largest absolute Ne peak.
        sr = self._sampling_rate
        start = int(ERRP_NE_WINDOW[0] * sr)
        end = int(ERRP_NE_WINDOW[1] * sr)
        end = max(end, start + 1)
        best_ch = 0
        best_abs = -1.0
        for i in range(min(data.shape[0], len(self._channel_names))):
            seg = data[i, start:end] if data.ndim == 2 else np.ravel(data)[start:end]
            if seg.size == 0:
                continue  # pragma: no cover
            v = float(np.min(seg))
            if abs(v) > best_abs:
                best_abs = abs(v)
                best_ch = i
        if best_ch < len(self._channel_names):
            return self._channel_names[best_ch]
        return "Cz"  # pragma: no cover

    def classify(self, window: ErrPWindow) -> ErrPDecision:
        data = np.asarray(window.data, dtype=float)
        if data.ndim == 1:
            sr = window.sampling_rate
            data = data.reshape(1, -1)
        else:
            sr = window.sampling_rate
        self._sampling_rate = float(sr)
        if window.channel_names:
            self._channel_names = list(window.channel_names)
        ne_val, ne_lat = self._ne_peak(data)
        pe_val, pe_lat = self._pe_peak(data)
        focus = self._channel_focus(data)
        if not self._fitted:
            score = (-ne_val + pe_val) / 10.0
            detected = score > 0.5
            confidence = min(1.0, max(0.0, (score + 1.0) / 2.0))
        else:
            score = self._raw_score(data)
            detected = bool(score >= self._threshold)
            # confidence via distance to threshold.
            dist = abs(score - self._threshold)
            confidence = min(1.0, max(0.0, 0.5 + dist))
        if confidence < self.confidence_threshold:
            detected = False
        return ErrPDecision(
            detected=detected,
            confidence=float(confidence),
            ne_peak_uv=float(ne_val),
            ne_latency_ms=float(ne_lat),
            pe_peak_uv=float(pe_val),
            pe_latency_ms=float(pe_lat),
            channel_focus=str(focus),
            metadata={"score": float(score) if self._fitted else 0.0, "method": self.method.value},
        )
