"""Evaluation metrics for digital twins (P9).

Single source of truth for the SPD log-Euclidean distance with relative
jitter (scale-invariant). All other modules import from here.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def spd_jitter(m: np.ndarray[Any, Any]) -> float:
    """Relative jitter (1e-12 of mean diag) with a 1e-15 floor."""
    m = np.asarray(m, dtype=float)
    if m.ndim != 2 or m.shape[0] == 0:
        return 1e-15
    mean_diag = float(np.mean(np.abs(np.diag(m))))
    return float(max(1e-15, 1e-12 * mean_diag))


def log_euclidean_distance(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """Scale-invariant log-Euclidean distance between two SPD matrices."""
    a = (a + a.T) / 2.0
    b = (b + b.T) / 2.0
    ja = spd_jitter(a)
    jb = spd_jitter(b)
    a = a + np.eye(a.shape[0]) * ja
    b = b + np.eye(b.shape[0]) * jb
    try:
        wa, va = np.linalg.eigh(a)
        wb, vb = np.linalg.eigh(b)
        la = (va * np.log(np.clip(wa, ja, None))) @ va.T
        lb = (vb * np.log(np.clip(wb, jb, None))) @ vb.T
        return float(np.linalg.norm(la - lb))
    except np.linalg.LinAlgError:
        return float(np.linalg.norm(a - b))


# Backwards-compatible aliases.
_spd_jitter = spd_jitter
_log_euclidean_distance = log_euclidean_distance


def _mean_cov(epochs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 3:
        return np.eye(2)
    covs = [np.cov(e) for e in epochs]
    return np.mean(covs, axis=0)  # type: ignore[no-any-return]


def twin_evaluation_report(
    real_train: np.ndarray[Any, Any],
    real_test: np.ndarray[Any, Any],
    twin: np.ndarray[Any, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    ct = _mean_cov(real_train)
    ce = _mean_cov(real_test)
    ctw = _mean_cov(twin)
    d_real = log_euclidean_distance(ct, ce)
    d_twin = log_euclidean_distance(ctw, ce)
    ratio = d_twin / d_real if d_real > 0 else 1.0
    return {
        "distance_real": float(d_real),
        "distance_twin": float(d_twin),
        "ratio": float(ratio),
        "passes_inv_twin_03": bool(ratio <= 1.2),
        "evidence_class": "synthetic",
    }
