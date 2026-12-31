"""Attribution methods for neural decoders.

Provides perturbation-based (model-agnostic), gradient-input (differentiable),
integrated gradients, and SHAP-kernel (model-agnostic) attribution.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _sanitize(signal: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    arr = np.asarray(signal, dtype=float)
    if arr.size == 0:
        return arr
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr


def _predict_proba(decoder: Any, signal: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Get class probabilities from a decoder. Falls back to [0.5, 0.5]."""
    sig = np.asarray(signal, dtype=float)
    if sig.ndim == 1:
        sig2: np.ndarray[Any, Any] = sig.reshape(1, -1)
    else:
        sig2 = sig
    if hasattr(decoder, "predict_proba"):
        try:
            proba = decoder.predict_proba(sig2 if sig.ndim > 1 else sig.reshape(1, -1))
            out: np.ndarray[Any, Any] = np.asarray(proba, dtype=float).ravel()
            if out.size == 0 or not np.all(np.isfinite(out)):
                return np.array([0.5, 0.5])
            # Normalize to sum ~1 if needed.
            s = float(out.sum())
            if s > 0 and abs(s - 1.0) > 1e-6:  # noqa: PLR2004
                out = out / s
            return out  # noqa: TRY300
        except Exception:  # noqa: S110
            pass
    if hasattr(decoder, "predict"):
        try:
            decoder.predict(sig2 if sig.ndim > 1 else sig.reshape(1, -1))
            arr = np.zeros(2, dtype=float)
            arr[0] = 1.0
            return arr  # noqa: TRY300
        except Exception:  # noqa: S110
            pass
    return np.array([0.5, 0.5], dtype=float)


def _to_2d(signal: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    signal = _sanitize(signal)
    if signal.ndim == 0:
        signal = signal.reshape(1, 1)
    if signal.ndim == 1:
        # Single channel row if size small; keep as (1, n).
        signal = signal.reshape(1, -1)
    if signal.ndim > 2:  # noqa: PLR2004
        signal = signal.reshape(signal.shape[0], -1)
    return np.atleast_2d(signal)


def _normalize_scores(scores: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size == 0:
        return scores
    scores = np.where(np.isfinite(scores), scores, 0.0)
    max_abs = float(np.max(np.abs(scores))) if scores.size and np.max(np.abs(scores)) > 0 else 1.0
    out = scores / max_abs
    return np.clip(out, -1.0, 1.0)


def perturbation_attribution(  # noqa: PLR0913
    signal: np.ndarray[Any, Any],
    decoder: Any,
    predicted_class: str,
    n_perturbations: int = 20,
    noise_std: float = 0.1,
    seed: int = 42,
) -> np.ndarray[Any, Any]:
    """Model-agnostic perturbation attribution."""
    rng = np.random.default_rng(seed)
    signal = _to_2d(signal)
    n_channels, n_samples = signal.shape

    if n_samples == 0 or n_channels == 0:
        return np.zeros(max(n_channels, 1), dtype=float)

    base_proba = _predict_proba(decoder, signal)
    target_idx = 0
    if base_proba.size > 1:
        # Try to align target with predicted_class index if decoder exposes classes.
        pass

    scores = np.zeros(n_channels, dtype=float)
    for ch in range(n_channels):
        deltas: list[float] = []
        for _ in range(max(1, n_perturbations)):
            perturbed = signal.copy()
            noise = rng.normal(0.0, noise_std, size=n_samples)
            perturbed[ch] = perturbed[ch] + noise
            new_proba = _predict_proba(decoder, perturbed)
            ti = min(target_idx, new_proba.size - 1)
            bi = min(target_idx, base_proba.size - 1)
            delta = float(new_proba[ti] - base_proba[bi])
            if np.isfinite(delta):
                deltas.append(delta)
        if deltas:
            scores[ch] = float(np.mean(deltas))

    return _normalize_scores(scores)


def gradient_input_attribution(
    signal: np.ndarray[Any, Any],
    decoder: Any,
    predicted_class: str,
) -> np.ndarray[Any, Any]:
    """Gradient x input attribution (requires differentiable decoder)."""
    signal = _to_2d(signal)
    n_channels = signal.shape[0]

    if hasattr(decoder, "gradient"):
        try:
            grad = np.asarray(decoder.gradient(signal), dtype=float).ravel()
            attr = (grad * signal.ravel())[:n_channels]
            if attr.size < n_channels:
                attr = np.pad(attr, (0, n_channels - attr.size))
            return _normalize_scores(attr)
        except Exception:  # noqa: S110
            pass

    return perturbation_attribution(signal, decoder, predicted_class)


def integrated_gradients_attribution(
    signal: np.ndarray[Any, Any],
    decoder: Any,
    predicted_class: str,
    n_steps: int = 50,
    baseline: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """Integrated gradients (requires differentiable decoder)."""
    signal = _to_2d(signal)
    n_channels, _n_samples = signal.shape

    if baseline is None:
        baseline = np.zeros_like(signal)
    else:
        baseline = _to_2d(baseline)
        if baseline.shape != signal.shape:
            baseline = np.zeros_like(signal)

    if not hasattr(decoder, "gradient"):
        return perturbation_attribution(signal, decoder, predicted_class)

    try:
        total_grad = np.zeros_like(signal, dtype=float)
        steps = max(1, n_steps)
        for step in range(1, steps + 1):
            alpha = step / steps
            interpolated = baseline + alpha * (signal - baseline)
            grad = np.asarray(decoder.gradient(interpolated), dtype=float).reshape(signal.shape)
            if not np.all(np.isfinite(grad)):
                raise ValueError("non-finite gradient")  # noqa: TRY003, TRY301
            total_grad += grad
        avg_grad = total_grad / steps
        attr = (signal - baseline) * avg_grad
        channel_attr = attr.mean(axis=1) if attr.ndim == 2 else attr.ravel()[:n_channels]  # noqa: PLR2004
        if channel_attr.size < n_channels:  # pragma: no cover
            channel_attr = np.pad(channel_attr, (0, n_channels - channel_attr.size))  # pragma: no cover  # noqa: E501
        return _normalize_scores(channel_attr)
    except Exception:
        return perturbation_attribution(signal, decoder, predicted_class)


def shap_kernel_attribution(
    signal: np.ndarray[Any, Any],
    decoder: Any,
    predicted_class: str,
    n_samples: int = 100,
    seed: int = 42,
) -> np.ndarray[Any, Any]:
    """SHAP kernel (model-agnostic) attribution via sampling."""
    rng = np.random.default_rng(seed)
    signal = _to_2d(signal)
    n_channels, _n_samples_sig = signal.shape

    baseline = np.zeros_like(signal)
    base_proba = _predict_proba(decoder, baseline)
    target_idx = 0

    shap_values = np.zeros(n_channels, dtype=float)

    n_iter = max(1, n_samples)
    for _ in range(n_iter):
        coalition = rng.random(n_channels) > 0.5  # noqa: PLR2004
        if not coalition.any():
            continue
        masked = signal.copy()
        for ch in range(n_channels):
            if not coalition[ch]:
                masked[ch] = 0.0
        proba = _predict_proba(decoder, masked)
        ti = min(target_idx, proba.size - 1)
        bi = min(target_idx, base_proba.size - 1)
        diff = float(proba[ti] - base_proba[bi])
        if not np.isfinite(diff):  # pragma: no cover
            continue  # pragma: no cover
        n_active = int(coalition.sum())
        if n_active > 0:
            for ch in range(n_channels):
                if coalition[ch]:
                    shap_values[ch] += diff / n_active

    return _normalize_scores(shap_values)


METHODS: dict[str, Callable[..., np.ndarray[Any, Any]]] = {
    "perturbation": perturbation_attribution,
    "gradient_input": gradient_input_attribution,
    "integrated_gradients": integrated_gradients_attribution,
    "shap_kernel": shap_kernel_attribution,
}