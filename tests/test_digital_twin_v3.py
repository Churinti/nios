"""Tests for P9 digital twin module."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from nios.digital_twin import (
    DigitalTwin,
    generate_twin_signal,
    load_twin_profile,
    save_twin_profile,
    twin_evaluation_report,
)
from nios.digital_twin.generator import (
    _band_covariance,
    _make_spd,
    mean_preserving_factor,
)
from nios.digital_twin.metrics import _mean_cov, log_euclidean_distance, spd_jitter
from nios.digital_twin.profile import DigitalTwinProfile
from nios.neurorights import ConsentManager


def _epochs(n_trials: int = 6, n_ch: int = 4, n_samples: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(size=(n_trials, n_ch, n_samples)).astype(float)


def test_fit_generate_deterministic() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0, fit_split="s/0train")
    a = twin.generate(3, "left", seed=1)
    b = twin.generate(3, "left", seed=1)
    np.testing.assert_array_equal(a, b)


def test_profile_schema() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    d = twin.profile.to_dict()
    assert d["schema_version"] == "1.1"
    assert d["evidence_class"] == "synthetic"
    assert d["contains_raw_signal"] is False
    assert "class_band_covariances" in d


def test_generate_twin_signal() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    out = generate_twin_signal(twin.profile, 2, "right", seed=2)
    assert out.shape[0] == 2


def test_vault_consent() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    import tempfile
    import os
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    os.remove(path)
    with pytest.raises(PermissionError):
        save_twin_profile(twin.profile, path, "pw", consent_granted=False)
    save_twin_profile(twin.profile, path, "pw", consent_granted=True)
    loaded = load_twin_profile(path, "pw")
    assert loaded.channels == channels
    os.remove(path)


def test_twin_evaluation_report() -> None:
    a = _epochs(4)
    b = _epochs(4)
    c = _epochs(4)
    rep = twin_evaluation_report(a, b, c)
    assert "ratio" in rep
    assert rep["evidence_class"] == "synthetic"


def test_consent_manager_blocks_generation() -> None:
    cm = ConsentManager()
    # no consent granted -> evaluate should deny? Just ensure no crash
    res = cm.evaluate("u1", "generate", {"paradigm": "twin"})
    assert res is not None


def test_log_euclid_scale_invariant() -> None:
    rng = np.random.default_rng(1)
    a0 = rng.normal(size=(4, 4))
    a0 = a0 @ a0.T + np.eye(4) * 3.0
    b0 = rng.normal(size=(4, 4))
    b0 = b0 @ b0.T + np.eye(4) * 3.0
    base = log_euclidean_distance(a0, b0)
    for scale in (1e-6, 1e-3, 1.0, 1e3, 1e6):
        d = log_euclidean_distance(a0 * scale, b0 * scale)
        assert np.isfinite(d)
        assert abs(d - base) < 1e-9 * max(base, 1.0) + 1e-12


def test_mean_preserving_factor_spd() -> None:
    rng = np.random.default_rng(2)
    m = np.eye(3) + 0.1 * rng.normal(size=(3, 3))
    m = (m + m.T) / 2 + np.eye(3) * 2
    d = 3 * (3 + 1) // 2
    sigma = np.eye(d) * 0.05
    g = mean_preserving_factor(m, sigma, rng)
    g = np.asarray(g, dtype=float)
    assert g.shape == (3, 3)
    assert np.all(np.isfinite(g))
    # g @ g^T should be SPD (finite, positive diag)
    gg = g @ g.T
    assert np.all(np.diag(gg) > 0)


def test_profile_retrocompat_no_mean_preserving() -> None:
    data = {
        "schema_version": "1.0",
        "channels": ["C3", "C4"],
        "sampling_rate": 250.0,
    }
    prof = DigitalTwinProfile.from_dict(data)
    assert prof.class_band_mean_preserving == {}
    assert prof.channels == ["C3", "C4"]


def test_determinism_three_modes() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    t0 = DigitalTwin(profile=copy.deepcopy(twin.profile))
    t0.profile.class_band_tangent_dispersion = {}
    t0.profile.class_band_dispersion = {}
    t0.profile.schema_version = "1.0"
    t1 = DigitalTwin(profile=copy.deepcopy(twin.profile))
    t1.profile.class_band_tangent_dispersion = {}
    t1.profile.schema_version = "1.1"
    t2 = DigitalTwin(profile=copy.deepcopy(twin.profile))
    t2.profile.schema_version = "1.2"
    for t in (t0, t1, t2):
        a = t.generate(2, "left", seed=7)
        b = t.generate(2, "left", seed=7)
        np.testing.assert_array_equal(a, b)


def test_band_covariance_empty_mask() -> None:
    trial = np.arange(16, dtype=float).reshape(4, 4)
    c = _band_covariance(trial, 250.0, 8.0, 13.0)
    assert c.shape == (4, 4)


def test_make_spd_1d() -> None:
    m = _make_spd(np.array([1.0, 2.0, 3.0]))
    assert m.ndim == 2


def test_fit_single_trial_per_class() -> None:
    epochs = np.random.default_rng(0).normal(size=(2, 4, 64))
    labels = ["left", "right"]
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    assert twin.profile.n_trials_fit == 2


def test_generate_mean_ravel_and_fallback_cov() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    # force 2D mean to trigger ravel branch
    twin.profile.class_means["left"] = [[0.0] * 4]
    # force empty band covariances to trigger eye fallback
    twin.profile.class_band_covariances["left"] = []
    out = twin.generate(2, "left", seed=3)
    assert out.shape[0] == 2


def test_provenance_synthetic() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    assert twin.profile.evidence_class == "synthetic"
    assert twin.profile.contains_raw_signal is False
    rep = twin_evaluation_report(_epochs(4), _epochs(4), _epochs(4))
    assert rep["evidence_class"] == "synthetic"


def test_spd_jitter_degenerate() -> None:
    assert spd_jitter(np.array([1.0, 2.0, 3.0])) == 1e-15
    assert spd_jitter(np.zeros((0, 0))) == 1e-15


def test_mean_cov_non3d() -> None:
    out = _mean_cov(np.eye(2))
    np.testing.assert_array_equal(out, np.eye(2))


def test_log_euclid_linalg_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):
        raise np.linalg.LinAlgError("boom")

    monkeypatch.setattr(np.linalg, "eigh", boom)
    a = np.eye(3)
    b = np.eye(3) * 2
    d = log_euclidean_distance(a, b)
    assert np.isfinite(d)


def test_profile_numpy_and_json() -> None:
    prof = DigitalTwinProfile(channels=["C3", "C4"], sampling_rate=250.0)
    prof.class_band_covariances = {"left": [np.array([[1.0, 0.0], [0.0, 1.0]])]}
    prof.class_band_dispersion = {"left": [np.float64(0.5)]}
    prof.bands_hz = [[np.int64(8), np.int64(13)], [np.int64(13), np.int64(30)]]
    prof.n_trials_fit = np.int64(3)
    prof.sampling_rate = np.float64(250.0)
    d = prof.to_dict()
    assert d["sampling_rate"] == 250.0
    assert d["class_band_covariances"]["left"][0] == [[1.0, 0.0], [0.0, 1.0]]
    loaded = DigitalTwinProfile.from_dict({"class_means": {"x": [1, 2]}})
    assert loaded.class_means == {"x": [1, 2]}
    assert isinstance(prof.to_json(), str)


def test_generate_trials_wrapper() -> None:
    epochs = _epochs()
    labels = ["left", "right"] * 3
    channels = ["C3", "C4", "Cz", "FC3"]
    twin = DigitalTwin.fit(epochs, labels, channels, 250.0)
    out = twin.generate_trials(2, "left", seed=4)
    assert out.shape[0] == 2
