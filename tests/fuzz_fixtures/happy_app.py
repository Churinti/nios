"""Neural App fixture that runs successfully inside the sandbox."""

from __future__ import annotations

from typing import Any


def handle(packet: Any = None, user_id: str = "") -> dict[str, object]:
    intent = ""
    try:
        intent = str(getattr(packet, "intent", "") or "")
    except Exception:  # pragma: no cover - defensive
        intent = ""
    return {
        "content": f"ok:{intent}",
        "confidence": 0.9,
        "user_id": user_id,
    }