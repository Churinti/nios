"""NeuralAttributor: channel/band attribution for NIOS decoders."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from nios.explainability.methods import (
    METHODS,
    gradient_input_attribution,
    integrated_gradients_attribution,
    perturbation_attribution,
    shap_kernel_attribution,
)
from nios.explainability.plausibility import PlausibilityChecker, PlausibilityResult


class AttributionMethod(Enum):
    INTEGRATED_GRADIENTS = "integrated_gradients"
    SHAP_KERNEL = "shap_kernel"
    PERTURBATION = "perturbation"
    GRADIENT_INPUT = "gradient_input"


@dataclass(frozen=True)
class ChannelAttribution:
    channel_name: str
    score: float
    confidence: float


@dataclass(frozen=True)
class BandAttribution:
    band_name: str
    frequency_range: tuple[float, float]
    score: float
    confidence: float


@dataclass(frozen=True)
class SessionAttributionSummary:
    n_decisions: int
    mean_channel_scores: dict[str, float]
    mean_band_scores: dict[str, float]
    mean_plausibility: float
    n_consistent: int


@dataclass
class AttributionReport:
    method: AttributionMethod
    predicted_class: str
    channels: list[ChannelAttribution]
    bands: list[BandAttribution]
    topography: dict[str, float]
    plausibility_check: PlausibilityResult
    computation_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "predicted_class": self.predicted_class,
            "channels": [
                {"channel_name": c.channel_name, "score": c.score, "confidence": c.confidence}
                for c in self.channels
            ],
            "bands": [
                {
                    "band_name": b.band_name,
                    "frequency_range": list(b.frequency_range),
                    "score": b.score,
                    "confidence": b.confidence,
                }
                for b in self.bands
            ],
            "topography": dict(self.topography),
            "plausibility_check": self.plausibility_check.to_dict(),
            "computation_time_ms": self.computation_time_ms,
        }


BAND_RANGES: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 100.0),
}

BAND_NAMES: list[str] = ["delta", "theta", "alpha", "mu", "beta", "gamma"]


class NeuralAttributor:
    """Motor de explicabilidade para decodificadores NIOS."""

    def __init__(self, method: AttributionMethod = AttributionMethod.PERTURBATION) -> None:
        self.method = method
        self._checker_cache: dict[str, PlausibilityChecker] = {}

    def _get_checker(self, paradigm: str) -> PlausibilityChecker:
        if paradigm not in self._checker_cache:
            self._checker_cache[paradigm] = PlausibilityChecker(paradigm=paradigm)
        return self._checker_cache[paradigm]

    def _channel_attribution(
        self,
        signal: np.ndarray[Any, Any],
        decoder: Any,
        channel_names: list[str],
    ) -> np.ndarray[Any, Any]:
        """Compute per-channel attribution scores."""
        METHODS.get(self.method.value, perturbation_attribution)
        if self.method == AttributionMethod.INTEGRATED_GRADIENTS:
            scores = integrated_gradients_attribution(signal, decoder, "")
        elif self.method == AttributionMethod.SHAP_KERNEL:
            scores = shap_kernel_attribution(signal, decoder, "")
        elif self.method == AttributionMethod.GRADIENT_INPUT:
            scores = gradient_input_attribution(signal, decoder, "")
        else:
            scores = perturbation_attribution(signal, decoder, "")
        return np.asarray(scores, dtype=float).ravel()

    def _band_attribution(
        self,
        signal: np.ndarray[Any, Any],
        channel_scores: np.ndarray[Any, Any],
        sampling_rate: float,
    ) -> dict[str, float]:
        """Derive per-band attribution from channel scores + FFT."""
        signal = np.asarray(signal, dtype=float)
        if signal.ndim == 1:
            signal = signal.reshape(1, -1)
        _n_channels, n_samples = signal.shape
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sampling_rate)
        spectrum = np.abs(np.fft.rfft(signal, axis=1)) ** 2

        band_scores: dict[str, float] = {}
        for band_name in BAND_NAMES:
            low, high = BAND_RANGES[band_name]
            mask = (freqs >= low) & (freqs < high)
            if not mask.any():
                band_scores[band_name] = 0.0
                continue
            band_power = float(spectrum[:, mask].mean())
            # Weight by channel attribution magnitude.
            weight = float(np.mean(np.abs(channel_scores))) if channel_scores.size else 1.0
            band_scores[band_name] = float(band_power * weight)

        # Normalize to [-1, 1].
        max_abs = max((abs(v) for v in band_scores.values()), default=1.0)
        if max_abs > 0:
            for k in list(band_scores):
                band_scores[k] = band_scores[k] / max_abs
        return band_scores

    def explain(  # noqa: PLR0913
        self,
        signal: np.ndarray[Any, Any],
        decoder: Any,
        predicted_class: str,
        channel_names: list[str],
        sampling_rate: float,
        paradigm: str = "motor_imagery",
    ) -> AttributionReport:
        started = time.perf_counter()
        signal = np.asarray(signal, dtype=float)
        signal = np.where(np.isfinite(signal), signal, 0.0)
        if signal.ndim == 1:
            # Assume (channels, samples) if we can infer, else (1, samples).
            if len(channel_names) > 1 and signal.size % len(channel_names) == 0:
                signal = signal.reshape(len(channel_names), -1)
            else:
                signal = signal.reshape(1, -1)
        if signal.ndim == 0:
            signal = signal.reshape(1, 1)

        n_channels = signal.shape[0]
        if len(channel_names) != n_channels:
            # Pad or trim channel names.
            if len(channel_names) < n_channels:
                channel_names = list(channel_names) + [
                    f"ch{i}" for i in range(len(channel_names), n_channels)
                ]
            else:
                channel_names = list(channel_names)[:n_channels]

        channel_scores = self._channel_attribution(signal, decoder, channel_names)

        # Confidence: magnitude of score.
        channel_attrs = []
        for i, name in enumerate(channel_names):
            score = float(channel_scores[i]) if i < len(channel_scores) else 0.0
            confidence = min(abs(score), 1.0)
            channel_attrs.append(ChannelAttribution(
                channel_name=str(name),
                score=float(np.clip(score, -1.0, 1.0)),
                confidence=float(confidence),
            ))

        band_scores = self._band_attribution(signal, channel_scores, sampling_rate)
        band_attrs = []
        for band_name in BAND_NAMES:
            score = float(band_scores.get(band_name, 0.0))
            band_attrs.append(BandAttribution(
                band_name=band_name,
                frequency_range=BAND_RANGES[band_name],
                score=float(np.clip(score, -1.0, 1.0)),
                confidence=min(abs(score), 1.0),
            ))

        topography = {ca.channel_name: ca.score for ca in channel_attrs}

        checker = self._get_checker(paradigm)
        channel_score_map = {ca.channel_name: ca.score for ca in channel_attrs}
        band_score_map = {ba.band_name: ba.score for ba in band_attrs}
        plausibility = checker.check(
            channel_scores=channel_score_map,
            band_scores=band_score_map,
            predicted_class=predicted_class,
            channel_names=channel_names,
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return AttributionReport(
            method=self.method,
            predicted_class=predicted_class,
            channels=channel_attrs,
            bands=band_attrs,
            topography=topography,
            plausibility_check=plausibility,
            computation_time_ms=float(elapsed_ms),
        )

    def explain_batch(  # noqa: PLR0913
        self,
        signals: np.ndarray[Any, Any],
        decoder: Any,
        predicted_classes: list[str],
        channel_names: list[str],
        sampling_rate: float,
        paradigm: str = "motor_imagery",
    ) -> list[AttributionReport]:
        signals = np.asarray(signals, dtype=float)
        if signals.ndim == 2:  # noqa: PLR2004
            signals = signals[np.newaxis, ...]
        reports = []
        for i in range(signals.shape[0]):
            pc = predicted_classes[i] if i < len(predicted_classes) else ""
            reports.append(self.explain(
                signal=signals[i],
                decoder=decoder,
                predicted_class=pc,
                channel_names=list(channel_names),
                sampling_rate=sampling_rate,
                paradigm=paradigm,
            ))
        return reports

    def aggregate_session(
        self,
        reports: list[AttributionReport],
    ) -> SessionAttributionSummary:
        if not reports:
            return SessionAttributionSummary(
                n_decisions=0,
                mean_channel_scores={},
                mean_band_scores={},
                mean_plausibility=0.0,
                n_consistent=0,
            )
        # Mean channel scores.
        channel_names = [c.channel_name for c in reports[0].channels]
        mean_ch: dict[str, float] = {}
        for name in channel_names:
            vals = [
                next((c.score for c in r.channels if c.channel_name == name), 0.0)
                for r in reports
            ]
            mean_ch[name] = float(np.mean(vals)) if vals else 0.0

        band_names = [b.band_name for b in reports[0].bands]
        mean_bd: dict[str, float] = {}
        for name in band_names:
            vals = [next((b.score for b in r.bands if b.band_name == name), 0.0) for r in reports]
            mean_bd[name] = float(np.mean(vals)) if vals else 0.0

        plausibilities = [r.plausibility_check.spatial_pattern_score for r in reports]
        n_consistent = sum(1 for r in reports if r.plausibility_check.erd_ers_consistent)

        return SessionAttributionSummary(
            n_decisions=len(reports),
            mean_channel_scores=mean_ch,
            mean_band_scores=mean_bd,
            mean_plausibility=float(np.mean(plausibilities)) if plausibilities else 0.0,
            n_consistent=n_consistent,
        )