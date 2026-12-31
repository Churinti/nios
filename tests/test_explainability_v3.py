"""Tests for v3.0.2 P10 explainable attribution."""

from __future__ import annotations

import numpy as np

from nios.explainability import (
    AttributionMethod,
    AttributionReport,
    NeuralAttributor,
    PlausibilityResult,
    SessionAttributionSummary,
)


def _decoder(x: np.ndarray) -> np.ndarray:
    # Simple linear-ish decoder returning probabilities.
    return np.array([0.7, 0.3])


class _FakeDecoder:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.array(["left_hand"])

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.7, 0.3]])


def test_attribution_method_values() -> None:
    assert AttributionMethod.PERTURBATION.value == "perturbation"
    assert AttributionMethod.INTEGRATED_GRADIENTS.value == "integrated_gradients"


def test_neural_attributor_explain_returns_report() -> None:
    attributor = NeuralAttributor(method=AttributionMethod.PERTURBATION)
    signal = np.random.default_rng(0).normal(size=(4, 64))
    decoder = _FakeDecoder()
    report = attributor.explain(
        signal=signal,
        decoder=decoder,
        predicted_class="left_hand",
        channel_names=["C3", "C4", "Cz", "FC3"],
        sampling_rate=250.0,
        paradigm="motor_imagery",
    )
    assert isinstance(report, AttributionReport)
    assert report.predicted_class == "left_hand"
    assert len(report.channels) == 4
    assert len(report.bands) == 6
    assert isinstance(report.plausibility_check, PlausibilityResult)
    assert report.computation_time_ms >= 0


def test_neural_attributor_topography() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(
        signal=signal,
        decoder=decoder,
        predicted_class="right_hand",
        channel_names=["C3", "C4"],
        sampling_rate=250.0,
    )
    assert "C3" in report.topography
    assert "C4" in report.topography


def test_explain_batch() -> None:
    attributor = NeuralAttributor()
    signals = np.random.default_rng(1).normal(size=(3, 4, 32))
    decoder = _FakeDecoder()
    reports = attributor.explain_batch(
        signals=signals,
        decoder=decoder,
        predicted_classes=["left_hand", "right_hand", "feet"],
        channel_names=["C3", "C4", "Cz", "FC3"],
        sampling_rate=250.0,
    )
    assert len(reports) == 3
    assert all(isinstance(r, AttributionReport) for r in reports)


def test_aggregate_session() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    r1 = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    r2 = attributor.explain(signal, decoder, "right_hand", ["C3", "C4"], 250.0)
    summary = attributor.aggregate_session([r1, r2])
    assert isinstance(summary, SessionAttributionSummary)
    assert summary.n_decisions == 2
    assert summary.n_consistent >= 0


def test_aggregate_session_empty() -> None:
    attributor = NeuralAttributor()
    summary = attributor.aggregate_session([])
    assert summary.n_decisions == 0


def test_channel_scores_clipped() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    for ch in report.channels:
        assert -1.0 <= ch.score <= 1.0
        assert 0.0 <= ch.confidence <= 1.0


def test_band_attribution() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 64))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    band_names = [b.band_name for b in report.bands]
    assert "mu" in band_names
    assert "beta" in band_names


def test_report_to_dict() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    d = report.to_dict()
    assert "method" in d
    assert "channels" in d
    assert "plausibility_check" in d


def test_plausibility_result_to_dict() -> None:
    pr = PlausibilityResult(
        erd_ers_consistent=True,
        expected_channels_active=True,
        spatial_pattern_score=0.8,
        warnings=[],
    )
    d = pr.to_dict()
    assert d["erd_ers_consistent"] is True
    assert d["spatial_pattern_score"] == 0.8


def test_shap_kernel_method() -> None:
    attributor = NeuralAttributor(method=AttributionMethod.SHAP_KERNEL)
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    assert report.method == AttributionMethod.SHAP_KERNEL


def test_integrated_gradients_fallback() -> None:
    attributor = NeuralAttributor(method=AttributionMethod.INTEGRATED_GRADIENTS)
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    assert isinstance(report, AttributionReport)


def test_computation_time() -> None:
    attributor = NeuralAttributor()
    signal = np.ones((2, 32))
    decoder = _FakeDecoder()
    report = attributor.explain(signal, decoder, "left_hand", ["C3", "C4"], 250.0)
    assert report.computation_time_ms < 500.0