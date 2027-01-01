"""Tests for the minimal CBraMod backend (P1)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
except ImportError:  # pragma: no cover - environment dependent
    torch = None

pytestmark = pytest.mark.skipif(torch is None, reason="torch not installed")

from nios.foundation.cbramod_backend import (  # noqa: E402
    CBraModBackend,
    TARGET_SAMPLES,
    verify_checkpoint,
)


def _trials(n: int, sr: float, channels: int = 7) -> np.ndarray:
    rng = np.random.default_rng(42)
    samples = round(4.0 * sr)
    # ~50 uV signal so the microvolt check passes.
    return rng.normal(scale=50.0, size=(n, channels, samples))


def test_sha256_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"not-the-real-checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint(path, expected_sha256="0" * 64)


def test_backend_disabled_by_default() -> None:
    # Ensure the env var does not leak into this test.
    os.environ.pop("NIOS_CBRA_MOD_ENABLED", None)
    backend = CBraModBackend()
    assert backend.enabled is False
    with pytest.raises(RuntimeError, match="disabled"):
        backend.load()


def test_microvolt_check_rejects_volts() -> None:
    backend = CBraModBackend(enabled=True, apply_bandpass=False)
    volts = _trials(2, 250.0) * 1e-6
    with pytest.raises(ValueError, match="microvolts"):
        backend.preprocess(volts, 250.0)


def test_resampling_shapes() -> None:
    backend = CBraModBackend(enabled=True, apply_bandpass=False)
    for sr in (250.0, 160.0, 1000.0):
        out = backend.preprocess(_trials(2, sr), sr)
        assert out.shape == (2, 7, TARGET_SAMPLES), (sr, out.shape)


def test_feature_pooling_not_channels() -> None:
    backend = CBraModBackend(enabled=True, apply_bandpass=False)
    # Bypass load() with a fake model that returns channel-tagged features.
    class FakeModel:
        def eval(self):
            return self

        def __call__(self, tensor, return_features=True):
            n = tensor.shape[0]
            features = torch.zeros(n, 7, 4, 200)
            # Channel 0 carries a marker; channels must remain separate.
            features[:, 0, :, :] = 1.0
            features[:, 1, :, :] = 2.0
            return {"features": features}

    backend._model = FakeModel()
    assert backend.is_loaded is True
    out = backend.extract_features(_trials(2, 250.0), 250.0)
    assert out.shape == (2, 7 * 200)
    # Pooled marker survives: channel 0 mean 1.0, channel 1 mean 2.0.
    assert np.allclose(out[0, :200], 1.0)
    assert np.allclose(out[0, 200:400], 2.0)


def test_deterministic_eval() -> None:
    backend = CBraModBackend(enabled=True, apply_bandpass=False)

    class FakeModel:
        def eval(self):
            return self

        def __call__(self, tensor, return_features=True):
            n = tensor.shape[0]
            features = torch.arange(n * 7 * 4 * 200, dtype=torch.float32).reshape(n, 7, 4, 200) * 0.0
            features = features + tensor.mean(dim=-1, keepdim=True).unsqueeze(-1) * 0.0
            return {"features": features + 0.5}

    backend._model = FakeModel()
    a = backend.extract_features(_trials(3, 250.0), 250.0)
    b = backend.extract_features(_trials(3, 250.0), 250.0)
    assert np.array_equal(a, b)


def test_extract_requires_loaded() -> None:
    backend = CBraModBackend(enabled=True, apply_bandpass=False)
    with pytest.raises(RuntimeError, match="not loaded"):
        backend.extract_features(_trials(1, 250.0), 250.0)
