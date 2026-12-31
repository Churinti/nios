"""Neurophysiological templates for plausibility validation.

Templates describe the expected spatial/frequency pattern for a given paradigm.
Used by :class:`PlausibilityChecker` to score attribution maps.
"""

from __future__ import annotations

# Expected active channels for motor imagery (hand movements).
MI_EXPECTED_CHANNELS: dict[str, list[str]] = {
    "left_hand": ["C4", "CP4", "FC4"],
    "right_hand": ["C3", "CP3", "FC3"],
    "feet": ["Cz", "FCz", "CPz"],
    "tongue": ["C3", "C4", "Cz"],
}

# Bands of interest for motor imagery.
MI_BANDS: list[str] = ["mu", "beta"]

# Channel name aliases (common 10-20 naming).
CHANNEL_ALIASES: dict[str, str] = {
    "C3": "C3",
    "C4": "C4",
    "Cz": "Cz",
    "CP3": "CP3",
    "CP4": "CP4",
    "FC3": "FC3",
    "FC4": "FC4",
    "FCz": "FCz",
    "CPz": "CPz",
}


def expected_channels_for(paradigm: str, predicted_class: str) -> list[str]:
    """Return expected active channels for a paradigm/class combination."""
    if paradigm == "motor_imagery":
        return list(MI_EXPECTED_CHANNELS.get(predicted_class, []))
    return []


def expected_bands_for(paradigm: str) -> list[str]:
    """Return expected frequency bands for a paradigm."""
    if paradigm == "motor_imagery":
        return list(MI_BANDS)
    return ["alpha", "beta"]


def channel_name_matches(name: str, target: str) -> bool:
    """Case-insensitive channel name match."""
    return str(name).strip().lower() == str(target).strip().lower()


def find_channel_index(channel_names: list[str], target: str) -> int | None:
    """Find index of a channel by name (case-insensitive)."""
    for idx, name in enumerate(channel_names):
        if channel_name_matches(str(name), target):
            return idx
    return None