"""Isolation primitives for the cognitive marketplace sandbox (P7).

Passo 1 delivers the platform-agnostic pieces: posture/capability probing,
anti-TOCTOU module-tree verification, and Windows Job Object containment.
Linux kernel enforcement (Landlock/seccomp) lands in Passo 2.
"""

from .linux_enforcer import apply_linux_isolation
from .posture import (
    SandboxCapabilities,
    SandboxCapabilityError,
    SandboxPosture,
    probe_capabilities,
)
from .tree_verify import verify_module_tree
from .windows_enforcer import (
    WindowsJobObject,
    apply_windows_job_object,
)

__all__ = [
    "SandboxCapabilities",
    "SandboxCapabilityError",
    "SandboxPosture",
    "WindowsJobObject",
    "apply_linux_isolation",
    "apply_windows_job_object",
    "probe_capabilities",
    "verify_module_tree",
]