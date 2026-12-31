"""Evaluation metrics for digital twins (P9)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _mean_cov(epochs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 3:
        return np.eye(2)
    covs = [np.cov(e) for e in epochs]
    return np.mean(covs, axis=0)  # type: ignore[no-any-return]


def _log_euclidean_distance(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    a = (a + a.T) / 2.0
    b = (b + b.T) / 2.0
    a = a + np.eye(a.shape[0]) * 1e-9
    b = b + np.eye(b.shape[0]) * 1e-9
    try:
        wa, va = np.linalg.eigh(a)
        wb, vb = np.linalg.eigh(b)
        la = (va * np.log(np.clip(wa, 1e-12, None))) @ va.T
        lb = (vb * np.log(np.clip(wb, 1e-12, None))) @ vb.T
        return float(np.linalg.norm(la - lb))
    except np.linalg.LinAlgError:
        return float(np.linalg.norm(a - b))


def twin_evaluation_report(
    real_train: np.ndarray[Any, Any],
    real_test: np.ndarray[Any, Any],
    twin: np.ndarray[Any, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    ct = _mean_cov(real_train)
    ce = _mean_cov(real_test)
    ctw = _mean_cov(twin)
    d_real = _log_euclidean_distance(ct, ce)
    d_twin = _log_euclidean_distance(ctw, ce)
    ratio = d_twin / d_real if d_real > 0 else 1.0
    return {
        "distance_real": float(d_real),
        "distance_twin": float(d_twin),
        "ratio": float(ratio),
        "passes_inv_twin_03": bool(ratio <= 1.2),
        "evidence_class": "synthetic",
    }
