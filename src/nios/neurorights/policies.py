"""Neural rights, consent granularity, and policy dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from nios.types import ConsentLevel


class NeuralRight(Enum):
    MENTAL_PRIVACY = "mental_privacy"
    PERSONAL_IDENTITY = "personal_identity"
    FREE_WILL = "free_will"
    FAIR_ACCESS = "fair_access"
    PROTECTION_FROM_BIAS = "protection_from_bias"


class ConsentGranularity(Enum):
    GLOBAL = "global"
    PARADIGM = "paradigm"
    MODULE = "module"
    DATA_TYPE = "data_type"
    TEMPORAL = "temporal"


@dataclass(frozen=True)
class ConsentPolicy:
    policy_id: str
    version: str
    rights_granted: frozenset[NeuralRight]
    rights_revoked: frozenset[NeuralRight]
    granularity: ConsentGranularity
    scope: dict[str, list[str]]
    data_retention_hours: int
    stimulation_allowed: bool
    third_party_sharing: bool
    issued_at: datetime
    expires_at: datetime | None
    revocable: bool = True
    issuer: str = "user"

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        now = now or datetime.now()
        return now >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "rights_granted": sorted(r.value for r in self.rights_granted),
            "rights_revoked": sorted(r.value for r in self.rights_revoked),
            "granularity": self.granularity.value,
            "scope": dict(self.scope),
            "data_retention_hours": self.data_retention_hours,
            "stimulation_allowed": self.stimulation_allowed,
            "third_party_sharing": self.third_party_sharing,
            "issued_at": self.issued_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "revocable": self.revocable,
            "issuer": self.issuer,
        }


@dataclass(frozen=True)
class ConsentEvaluation:
    allowed: bool
    violated_rights: list[NeuralRight]
    violated_policies: list[str]
    reason: str
    requires_reconsent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "violated_rights": [r.value for r in self.violated_rights],
            "violated_policies": list(self.violated_policies),
            "reason": self.reason,
            "requires_reconsent": self.requires_reconsent,
        }


def consent_level_to_policy(level: ConsentLevel) -> ConsentPolicy:
    """Convert legacy ConsentLevel to an equivalent ConsentPolicy."""
    now = datetime.now()
    if level == ConsentLevel.NONE:
        granted: frozenset[NeuralRight] = frozenset()
    elif level == ConsentLevel.READ_ONLY:
        granted = frozenset({NeuralRight.MENTAL_PRIVACY})
    elif level == ConsentLevel.WRITE_ONLY:
        granted = frozenset({NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL})
    else:
        granted = frozenset(NeuralRight)
    return ConsentPolicy(
        policy_id=f"legacy-{level.value}",
        version="1.0.0",
        rights_granted=granted,
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24 if level != ConsentLevel.NONE else 0,
        stimulation_allowed=level in (ConsentLevel.WRITE_ONLY, ConsentLevel.FULL),
        third_party_sharing=False,
        issued_at=now,
        expires_at=None,
        revocable=True,
        issuer="system",
    )