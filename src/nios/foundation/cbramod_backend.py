"""Minimal backend for the CBraMod foundation model (P1, behind a flag).

This module is intentionally isolated from ``NeuralAPI.decode()``. It only
downloads, verifies, preprocesses and extracts patch features. It is disabled
by default and must be enabled explicitly.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_SHA256 = "a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3"
REPO_ID = "braindecode/cbramod-pretrained"
REVISION = "584cdc415913739a05d84bf0c1cb3db397764507"
TARGET_SR = 200
WINDOW_SECONDS = 4.0
TARGET_SAMPLES = 800  # 4 s at 200 Hz
PATCH_SIZE = 200
CHANNELS = ("C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4")
BANDPASS_LOW = 0.3
BANDPASS_HIGH = 75.0
_MICROVOLT_PEAK_MIN = 1e-3
DISCARDED_HEAD_TOKENS = ("final", "head", "classifier", "output_layer", "lm_head")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_deps() -> None:
    missing: list[str] = []
    try:
        import torch  # noqa: F401, PLC0415
    except Exception:  # pragma: no cover - environment dependent
        missing.append("torch")
    try:
        import scipy  # noqa: F401, PLC0415
    except Exception:  # pragma: no cover - environment dependent
        missing.append("scipy")
    try:
        import huggingface_hub  # noqa: F401, PLC0415
    except Exception:  # pragma: no cover - environment dependent
        missing.append("huggingface_hub")
    try:
        import braindecode  # type: ignore[import-untyped]  # noqa: F401, PLC0415
    except Exception:  # pragma: no cover - environment dependent
        missing.append("braindecode")
    if missing:
        raise ImportError("CBraMod backend requires: " + ", ".join(missing))


def verify_checkpoint(path: Path, expected_sha256: str = EXPECTED_SHA256) -> None:
    """Raise ``ValueError`` when the checkpoint SHA-256 does not match."""
    actual = _sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        msg = (
            f"CBraMod checkpoint SHA-256 mismatch: expected {expected_sha256}, "
            f"got {actual}"
        )
        raise ValueError(msg)


def _resample_trials(trials: np.ndarray[Any, Any], src_sr: float, dst_sr: float = TARGET_SR) -> np.ndarray[Any, Any]:  # noqa: E501
    """Resample ``(n, ch, time)`` trials to ``dst_sr`` keeping ``WINDOW_SECONDS``."""
    from scipy.signal import resample  # noqa: PLC0415

    n_trials, n_channels, n_samples = trials.shape
    dst_samples = round(WINDOW_SECONDS * dst_sr)
    if src_sr == dst_sr and n_samples == dst_samples:
        return np.asarray(trials, dtype=np.float64)
    out = np.empty((n_trials, n_channels, dst_samples), dtype=np.float64)
    for i in range(n_trials):
        for c in range(n_channels):
            out[i, c] = resample(trials[i, c], dst_samples)
    return out


def _ensure_microvolts(trials: np.ndarray[Any, Any]) -> None:
    """Raise when the signal does not look like microvolts."""
    peak = float(np.max(np.abs(trials))) if trials.size else 0.0
    if peak < _MICROVOLT_PEAK_MIN:
        msg = (
            f"CBraMod input must be in microvolts (peak {peak:.3g} "
            f"< {_MICROVOLT_PEAK_MIN}); convert from volts first"
        )
        raise ValueError(msg)


def _bandpass(trials: np.ndarray[Any, Any], sr: float) -> np.ndarray[Any, Any]:
    from scipy.signal import butter, filtfilt  # noqa: PLC0415

    nyq = sr / 2.0
    low = BANDPASS_LOW / nyq
    high = min(BANDPASS_HIGH / nyq, 0.99)
    b, a = butter(4, [low, high], btype="band")
    return filtfilt(b, a, trials, axis=-1)  # type: ignore[no-any-return]


@dataclass
class CBraModBackend:
    """Disabled-by-default backend for CBraMod feature extraction."""

    enabled: bool = False
    n_channels: int = len(CHANNELS)
    checkpoint_path: str | Path | None = None
    cache_dir: str | Path | None = None
    expected_sha256: str = EXPECTED_SHA256
    device: str = "cpu"
    apply_bandpass: bool = True
    random_weights: bool = False
    input_divisor: float = 100.0
    _model: Any = field(default=None, init=False, repr=False)
    _local_dir: Path | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        env = os.environ.get("NIOS_CBRA_MOD_ENABLED", "").strip().lower()
        if env in {"1", "true", "yes", "on"}:
            self.enabled = True

    def load(self) -> None:
        """Download (if needed), verify SHA-256 and load weights (strict)."""
        if not self.enabled:
            msg = "CBraMod backend is disabled"
            raise RuntimeError(msg)
        _require_deps()
        from braindecode.models import CBraMod  # type: ignore[import-untyped]  # noqa: PLC0415

        if self.random_weights:
            model = CBraMod(
                n_chans=self.n_channels,
                n_times=TARGET_SAMPLES,
                sfreq=TARGET_SR,
            )
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            self._model = model
            self._local_dir = None
            return

        import huggingface_hub  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415

        if self.checkpoint_path is not None:
            path = Path(self.checkpoint_path)
            if path.is_file():
                local_dir = path.parent
                safetensors_path = path
            else:
                local_dir = path
                safetensors_path = local_dir / "model.safetensors"
        else:
            cache = None if self.cache_dir is None else str(self.cache_dir)
            local_dir = Path(
                huggingface_hub.snapshot_download(
                    REPO_ID,
                    revision=REVISION,
                    cache_dir=cache,
                )
            )
            safetensors_path = local_dir / "model.safetensors"

        if not safetensors_path.exists():
            msg = f"CBraMod checkpoint not found: {safetensors_path}"
            raise FileNotFoundError(msg)

        verify_checkpoint(safetensors_path, self.expected_sha256)

        model = CBraMod.from_pretrained(
            str(local_dir),
            n_chans=self.n_channels,
            n_times=TARGET_SAMPLES,
            sfreq=TARGET_SR,
        )
        state_dict = load_file(str(safetensors_path))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        discarded = [k for k in missing if any(tok in k.lower() for tok in DISCARDED_HEAD_TOKENS)]
        not_discarded = [k for k in missing if k not in discarded]
        if unexpected:
            msg = f"Unexpected keys in CBraMod checkpoint: {unexpected}"
            raise RuntimeError(msg)
        if not_discarded:
            msg = f"Missing keys in CBraMod checkpoint: {not_discarded}"
            raise RuntimeError(msg)

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self._model = model
        self._local_dir = local_dir

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def preprocess(self, trials_uv: np.ndarray[Any, Any], src_sr: float) -> np.ndarray[Any, Any]:
        """Return trials as ``(n, ch, 800)`` float array in microvolts."""
        arr = np.asarray(trials_uv, dtype=np.float64)
        if arr.ndim != 3:  # noqa: PLR2004
            msg = f"expected (n, channels, samples), got shape {arr.shape}"
            raise ValueError(msg)
        if arr.shape[1] != self.n_channels:
            msg = f"expected {self.n_channels} channels, got {arr.shape[1]}"
            raise ValueError(msg)
        _ensure_microvolts(arr)
        resampled = _resample_trials(arr, float(src_sr), TARGET_SR)
        if self.apply_bandpass:
            resampled = _bandpass(resampled, TARGET_SR)
        return resampled

    def extract_features(self, trials_uv: np.ndarray[Any, Any], src_sr: float) -> np.ndarray[Any, Any]:  # noqa: E501
        """Extract pooled patch features with shape ``(n, 7 * 200)``."""
        if not self.is_loaded:
            msg = "CBraMod backend is not loaded"
            raise RuntimeError(msg)
        import torch  # noqa: PLC0415

        preprocessed = self.preprocess(trials_uv, src_sr)
        tensor = torch.from_numpy(preprocessed / float(self.input_divisor)).float()
        model = self._model
        model.eval()
        with torch.no_grad():
            output = model(tensor, return_features=True)
        features = output["features"]  # (n, channels, patches, 200)
        pooled = features.mean(dim=2)  # mean over patches, never over channels
        flat = pooled.reshape(pooled.shape[0], -1).cpu().numpy()
        return np.asarray(flat, dtype=np.float64)


__all__ = [
    "CHANNELS",
    "EXPECTED_SHA256",
    "REPO_ID",
    "REVISION",
    "TARGET_SAMPLES",
    "TARGET_SR",
    "CBraModBackend",
    "verify_checkpoint",
]
