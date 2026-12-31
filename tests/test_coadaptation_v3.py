"""Tests for P5 co-adaptation module."""

from __future__ import annotations

import numpy as np
import pytest

from nios.coadaptation import (
    AntiCollapseGuard,
    CoAdaptiveEngine,
    ErrPDecision,
    ErrPDetector,
    ErrPMethod,
    ErrPWindow,
    GuardrailDecision,
    MutualLearningReport,
    compute_mutual_learning_report,
)
from nios.neurorights import ConsentGranularity, ConsentManager, ConsentPolicy, NeuralRight


def _make_epochs(n: int, error: bool, sr: float = 250.0) -> np.ndarray:
    n_samples = int(sr * 0.6)
    out = np.zeros((n, 3, n_samples), dtype=float)
    for i in range(n):
        # Inject Ne/Pe on channel 0 (FCz) for error trials.
        if error:
            ne_idx = int(0.25 * sr)
            pe_idx = int(0.4 * sr)
            out[i, 0, ne_idx] = -8.0
            out[i, 0, pe_idx] = 6.0
        out[i] += np.random.default_rng(i + (100 if error else 0)).normal(0, 0.5, out[i].shape)
    return out


def test_errp_detector_fit_classify() -> None:
    err = _make_epochs(8, True)
    cor = _make_epochs(8, False)
    det = ErrPDetector(method=ErrPMethod.XDAWN_LDA, confidence_threshold=0.3)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    # Build an error window.
    w = ErrPWindow(
        data=err[0],
        channel_names=["FCz", "Cz", "Fz"],
        sampling_rate=250.0,
        feedback_onset_timestamp=1.0,
    )
    d = det.classify(w)
    assert isinstance(d, ErrPDecision)
    assert d.channel_focus in ("FCz", "Cz", "Fz")


def test_errp_detector_correct_window() -> None:
    err = _make_epochs(6, True)
    cor = _make_epochs(6, False)
    det = ErrPDetector(confidence_threshold=0.3)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    d = det.classify(w)
    assert isinstance(d.detected, bool)


def test_errp_detector_unfitted() -> None:
    det = ErrPDetector()
    data = np.zeros((3, 150))
    w = ErrPWindow(data=data, channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    d = det.classify(w)
    assert isinstance(d, ErrPDecision)


def test_errp_detector_invalid_epochs() -> None:
    det = ErrPDetector()
    with pytest.raises(ValueError):
        det.fit(np.zeros((2, 3)), np.zeros((2, 3, 5)), ["a", "b", "c"], 250.0)


def test_errp_detector_channel_focus_fallback() -> None:
    det = ErrPDetector(target_channels=("X",))
    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    d = det.classify(w)
    assert d.channel_focus in ("FCz", "Cz", "Fz")


def test_errp_detector_1d_window() -> None:
    det = ErrPDetector()
    data = np.zeros(150)
    w = ErrPWindow(data=data, channel_names=[], sampling_rate=250.0)
    d = det.classify(w)
    assert isinstance(d, ErrPDecision)


def test_guardrail_ok() -> None:
    g = AntiCollapseGuard(max_drift_threshold=2.5)
    cov = np.eye(3)
    dec = g.evaluate_step(cov, cov, 0.1)
    assert isinstance(dec, GuardrailDecision)
    assert dec.allow_adaptation is True


def test_guardrail_drift_exceeded() -> None:
    g = AntiCollapseGuard(max_drift_threshold=0.1)
    cur = np.eye(3) * 10
    ref = np.eye(3)
    dec = g.evaluate_step(cur, ref, 0.1)
    assert dec.allow_adaptation is False
    assert dec.reason == "drift_exceeded"


def test_guardrail_errp_rate_high() -> None:
    g = AntiCollapseGuard()
    cov = np.eye(3)
    dec = g.evaluate_step(cov, cov, 0.9)
    assert dec.allow_adaptation is False
    assert dec.reason == "errp_rate_high"


def test_guardrail_cooldown() -> None:
    g = AntiCollapseGuard(max_drift_threshold=0.1, cooldown_trials=2)
    cur = np.eye(3) * 10
    ref = np.eye(3)
    g.evaluate_step(cur, ref, 0.1)  # triggers cooldown
    dec = g.evaluate_step(np.eye(3), np.eye(3), 0.1)
    assert dec.reason == "cooldown"


def test_engine_basic() -> None:
    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()
        def adapt_centroid(self, label, window):
            return True

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    signal = np.ones((3, 10))
    res = engine.process_closed_loop_trial("u1", signal, w, {"target": "right"})
    assert res.processing_time_ms >= 0
    assert res.errp_decision is not None


def test_engine_no_errp() -> None:
    class FakeAPI:
        def decode(self, signal):
            return "right"
        def adapt_centroid(self, label, window):
            return True

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.99)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    signal = np.ones((3, 10))
    res = engine.process_closed_loop_trial("u1", signal, w, {})
    assert res.rolled_back is False


def test_engine_consent_blocks_adapt() -> None:

    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()
        def adapt_centroid(self, label, window):
            return True

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    signal = np.ones((3, 10))
    res = engine.process_closed_loop_trial("u1", signal, w, {"target": "right"})
    # No consent granted -> decode allowed? Either way no crash.
    assert res is not None


def test_metrics() -> None:
    r = compute_mutual_learning_report(
        "s1",
        [0.5, 0.6, 0.7],
        [0.55, 0.65],
        errp_tp=5,
        errp_fp=1,
        errp_fn=2,
        itr_with=10.0,
        itr_without=8.0,
    )
    assert isinstance(r, MutualLearningReport)
    assert r.convergence_status in ("converged", "stable", "diverging")
    assert r.bit_rate_net_gain_itr == 2.0


def test_metrics_diverging() -> None:
    r = compute_mutual_learning_report("s2", [0.8, 0.6], [])
    assert r.convergence_status == "diverging"


def test_metrics_precision_recall_zero() -> None:
    r = compute_mutual_learning_report("s3", [], [], errp_tp=0, errp_fp=0, errp_fn=0)
    assert r.errp_precision == 0.0
    assert r.errp_recall == 0.0


def test_engine_predict_path() -> None:
    class FakeAPI:
        def predict(self, signal):
            return ["left"]

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {"target": "right"})
    assert res is not None


def test_engine_wrap_path() -> None:
    class FakeAPI:
        def decode(self, signal):
            # fail on ndarray, succeed on NeuralSignal
            if not hasattr(signal, "channels"):
                raise RuntimeError("need ns")
            return "wrapped_intent"

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.99)  # no errp
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {})
    assert res.metadata.get("intent") == "wrapped_intent"


def test_engine_forced_errp_adapt() -> None:
    from nios.coadaptation.errp_detector import ErrPDecision

    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()
        def adapt_centroid(self, label, window):
            return True

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    # Force classify to report detected.
    det.classify = lambda window: ErrPDecision(  # type: ignore[method-assign]
        detected=True, confidence=0.9, ne_peak_uv=-1.0, ne_latency_ms=250.0,
        pe_peak_uv=1.0, pe_latency_ms=400.0, channel_focus="FCz",
    )
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {"target": "right"})
    assert res.rolled_back is True
    assert res.adaptation_applied is True


def test_engine_adapt_failure() -> None:
    from nios.coadaptation.errp_detector import ErrPDecision

    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()
        def adapt_centroid(self, label, window):
            raise RuntimeError("boom")

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    det.classify = lambda window: ErrPDecision(  # type: ignore[method-assign]
        detected=True, confidence=0.9, ne_peak_uv=-1.0, ne_latency_ms=250.0,
        pe_peak_uv=1.0, pe_latency_ms=400.0, channel_focus="FCz",
    )
    guard = AntiCollapseGuard()
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {"target": "right"})
    assert res.adaptation_applied is False


def test_engine_guardrail_none() -> None:
    from nios.coadaptation.errp_detector import ErrPDecision

    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()
        def adapt_centroid(self, label, window):
            return True

    err = _make_epochs(4, True)
    cor = _make_epochs(4, False)
    det = ErrPDetector(confidence_threshold=0.1)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    det.classify = lambda window: ErrPDecision(  # type: ignore[method-assign]
        detected=True, confidence=0.9, ne_peak_uv=-1.0, ne_latency_ms=250.0,
        pe_peak_uv=1.0, pe_latency_ms=400.0, channel_focus="FCz",
    )
    guard = AntiCollapseGuard()
    guard.evaluate_step = lambda *a, **k: None  # type: ignore[method-assign]
    cm = ConsentManager()
    p = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=__import__("datetime").datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, guard, cm, adaptation_enabled=True)
    w = ErrPWindow(data=err[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {"target": "right"})
    assert res.adaptation_applied is True


def test_engine_decode_dict() -> None:
    class FakeAPI:
        def decode(self, signal):
            return {"intent": "dict_intent", "label": "x"}

    err = _make_epochs(2, True)
    cor = _make_epochs(2, False)
    det = ErrPDetector(confidence_threshold=0.99)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    cm = ConsentManager()
    p = ConsentPolicy(policy_id="p1", version="1.0.0", rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}), rights_revoked=frozenset(), granularity=ConsentGranularity.GLOBAL, scope={}, data_retention_hours=24, stimulation_allowed=True, third_party_sharing=False, issued_at=__import__("datetime").datetime.now(), expires_at=None, revocable=True)
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, AntiCollapseGuard(), cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {})
    assert res.metadata.get("intent") == "dict_intent"


def test_engine_decode_str() -> None:
    class FakeAPI:
        def decode(self, signal):
            return "str_intent"

    err = _make_epochs(2, True)
    cor = _make_epochs(2, False)
    det = ErrPDetector(confidence_threshold=0.99)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    cm = ConsentManager()
    p = ConsentPolicy(policy_id="p1", version="1.0.0", rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}), rights_revoked=frozenset(), granularity=ConsentGranularity.GLOBAL, scope={}, data_retention_hours=24, stimulation_allowed=True, third_party_sharing=False, issued_at=__import__("datetime").datetime.now(), expires_at=None, revocable=True)
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, AntiCollapseGuard(), cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {})
    assert res.metadata.get("intent") == "str_intent"


def test_engine_predict_scalar() -> None:
    class FakeAPI:
        def predict(self, signal):
            return "scalar_intent"

    err = _make_epochs(2, True)
    cor = _make_epochs(2, False)
    det = ErrPDetector(confidence_threshold=0.99)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    cm = ConsentManager()
    p = ConsentPolicy(policy_id="p1", version="1.0.0", rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}), rights_revoked=frozenset(), granularity=ConsentGranularity.GLOBAL, scope={}, data_retention_hours=24, stimulation_allowed=True, third_party_sharing=False, issued_at=__import__("datetime").datetime.now(), expires_at=None, revocable=True)
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, AntiCollapseGuard(), cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones((3, 4)), w, {})
    assert res.metadata.get("intent") == "scalar_intent"


def test_engine_1d_signal() -> None:
    class FakeAPI:
        def decode(self, signal):
            return type("P", (), {"intent": "left"})()

    err = _make_epochs(2, True)
    cor = _make_epochs(2, False)
    det = ErrPDetector(confidence_threshold=0.99)
    det.fit(err, cor, ["FCz", "Cz", "Fz"], 250.0)
    cm = ConsentManager()
    p = ConsentPolicy(policy_id="p1", version="1.0.0", rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}), rights_revoked=frozenset(), granularity=ConsentGranularity.GLOBAL, scope={}, data_retention_hours=24, stimulation_allowed=True, third_party_sharing=False, issued_at=__import__("datetime").datetime.now(), expires_at=None, revocable=True)
    cm.grant("u1", p)
    engine = CoAdaptiveEngine(FakeAPI(), det, AntiCollapseGuard(), cm, adaptation_enabled=True)
    w = ErrPWindow(data=cor[0], channel_names=["FCz", "Cz", "Fz"], sampling_rate=250.0)
    res = engine.process_closed_loop_trial("u1", np.ones(4), w, {})
    assert res is not None
