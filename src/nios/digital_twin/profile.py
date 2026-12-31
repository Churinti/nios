"""Digital twin profile (P9)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DigitalTwinProfile:
    schema_version: str = "1.1"
    evidence_class: str = "synthetic"
    contains_raw_signal: bool = False
    channels: list[str] = field(default_factory=list)
    sampling_rate: float = 250.0
    bands_hz: list[list[float]] = field(default_factory=lambda: [[8.0, 13.0], [13.0, 30.0]])
    class_band_covariances: dict[str, Any] = field(default_factory=dict)
    class_band_dispersion: dict[str, Any] = field(default_factory=dict)
    class_band_tangent_dispersion: dict[str, Any] = field(default_factory=dict)
    class_band_mean_preserving: dict[str, Any] = field(default_factory=dict)
    fit_split: str = ""
    n_trials_fit: int = 0
    seed: int = 42
    # Extra learned params.
    class_means: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _conv(o: Any) -> Any:
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, dict):
                return {k: _conv(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_conv(x) for x in o]
            return o

        return {
            "schema_version": self.schema_version,
            "evidence_class": self.evidence_class,
            "contains_raw_signal": self.contains_raw_signal,
            "channels": list(self.channels),
            "sampling_rate": float(self.sampling_rate),
            "bands_hz": _conv(self.bands_hz),
            "class_band_covariances": _conv(self.class_band_covariances),
            "class_band_dispersion": _conv(self.class_band_dispersion),
            "class_band_tangent_dispersion": _conv(self.class_band_tangent_dispersion),
            "class_band_mean_preserving": _conv(self.class_band_mean_preserving),
            "fit_split": self.fit_split,
            "n_trials_fit": int(self.n_trials_fit),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DigitalTwinProfile:
        prof = cls()
        prof.schema_version = str(data.get("schema_version", "1.0"))
        prof.evidence_class = str(data.get("evidence_class", "synthetic"))
        prof.contains_raw_signal = bool(data.get("contains_raw_signal", False))
        prof.channels = list(data.get("channels", []))
        prof.sampling_rate = float(data.get("sampling_rate", 250.0))
        prof.bands_hz = [list(b) for b in data.get("bands_hz", [[8, 13], [13, 30]])]
        prof.class_band_covariances = data.get("class_band_covariances", {}) or {}
        prof.class_band_dispersion = data.get("class_band_dispersion", {}) or {}
        prof.class_band_tangent_dispersion = data.get("class_band_tangent_dispersion", {}) or {}
        prof.class_band_mean_preserving = data.get("class_band_mean_preserving", {}) or {}
        prof.fit_split = str(data.get("fit_split", ""))
        prof.n_trials_fit = int(data.get("n_trials_fit", 0))
        prof.seed = int(data.get("seed", 42))
        if "class_means" in data:
            prof.class_means = data["class_means"]
        return prof

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
