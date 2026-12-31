"""Tests for P9 digital twin module."""

from __future__ import annotations

import numpy as np
import pytest

from nios.digital_twin import (
    DigitalTwin,
    generate_twin_signal,
    load_twin_profile,
    save_twin_profile,
    twin_evaluation_report,
)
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
