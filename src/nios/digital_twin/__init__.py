"""Digital twin (subject-specific generative model) for BCI (P9, v3.2.0)."""

from .generator import DigitalTwin, generate_twin_signal
from .metrics import twin_evaluation_report
from .profile import DigitalTwinProfile
from .vault import load_twin_profile, save_twin_profile

__all__ = [
    "DigitalTwin",
    "DigitalTwinProfile",
    "generate_twin_signal",
    "load_twin_profile",
    "save_twin_profile",
    "twin_evaluation_report",
]
