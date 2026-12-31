"""Data cards for benchmark datasets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class BenchmarkParadigm(Enum):
    MOTOR_IMAGERY = "motor_imagery"
    SSVEP = "ssvep"
    P300 = "p300"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class DataCard:
    dataset_id: str
    name: str
    paradigm: BenchmarkParadigm
    n_subjects: int
    n_sessions: int
    n_channels: int
    sampling_rate: float
    n_trials_per_subject: int
    classes: list[str]
    chance_level: float
    license: str
    source: str
    checksum: str
    known_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "paradigm": self.paradigm.value,
            "n_subjects": self.n_subjects,
            "n_sessions": self.n_sessions,
            "n_channels": self.n_channels,
            "sampling_rate": self.sampling_rate,
            "n_trials_per_subject": self.n_trials_per_subject,
            "classes": list(self.classes),
            "chance_level": self.chance_level,
            "license": self.license,
            "source": self.source,
            "checksum": self.checksum,
            "known_issues": list(self.known_issues),
        }

    @staticmethod
    def compute_checksum(metadata: dict[str, Any]) -> str:
        payload = json.dumps(metadata, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()


def make_data_card(  # noqa: PLR0913
    dataset_id: str,
    name: str,
    paradigm: BenchmarkParadigm,
    n_subjects: int,
    n_sessions: int,
    n_channels: int,
    sampling_rate: float,
    n_trials_per_subject: int,
    classes: list[str],
    license: str,
    source: str,
    known_issues: list[str] | None = None,
) -> DataCard:
    metadata = {
        "dataset_id": dataset_id,
        "name": name,
        "paradigm": paradigm.value,
        "n_subjects": n_subjects,
        "n_sessions": n_sessions,
        "n_channels": n_channels,
        "sampling_rate": sampling_rate,
        "n_trials_per_subject": n_trials_per_subject,
        "classes": classes,
        "license": license,
        "source": source,
    }
    checksum = DataCard.compute_checksum(metadata)
    chance_level = 1.0 / len(classes) if classes else 0.0
    return DataCard(
        dataset_id=dataset_id,
        name=name,
        paradigm=paradigm,
        n_subjects=n_subjects,
        n_sessions=n_sessions,
        n_channels=n_channels,
        sampling_rate=sampling_rate,
        n_trials_per_subject=n_trials_per_subject,
        classes=list(classes),
        chance_level=round(chance_level, 4),
        license=license,
        source=source,
        checksum=checksum,
        known_issues=list(known_issues or []),
    )