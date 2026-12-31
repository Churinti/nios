"""Compliance verification helpers for neurorights."""

from __future__ import annotations

from typing import Any

from nios.neurorights.policies import NeuralRight


def check_compliance_for_rights(
    manager: Any,
    user_id: str,
    rights: list[NeuralRight] | None = None,
) -> dict[str, bool]:
    """Verify compliance for a set of neural rights."""
    if rights is None:
        rights = list(NeuralRight)
    result = manager.check_compliance(user_id, rights)
    return {str(k): bool(v) for k, v in result.items()}