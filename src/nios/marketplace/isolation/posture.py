# ruff: noqa: TRY300
"""Sandbox posture and capability probing (P7, Passo 1).

A posture declares what the host must guarantee before a third-party module
runs. ``STRICT`` requires real filesystem + network + syscall isolation and is
fail-closed: if the host cannot provide it, execution is refused. ``DEV_SUBPROCESS``
is the defense-in-depth mode used for official apps and local development.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from enum import Enum


class SandboxPosture(Enum):
    STRICT = "strict"
    DEV_SUBPROCESS = "dev_subprocess"


class SandboxCapabilityError(RuntimeError):
    """Raised when STRICT is requested but the host cannot guarantee isolation."""


@dataclass(frozen=True)
class SandboxCapabilities:
    platform: str
    has_no_new_privs: bool
    has_seccomp_bpf: bool
    landlock_abi_version: int
    has_rlimits: bool
    has_windows_job_object: bool
    supports_strict: bool
    warnings: tuple[str, ...]


def _linux_landlock_abi() -> int:  # pragma: no cover
    """Probe Landlock ABI version via the landlock_create_ruleset syscall.

    Delegates to ``linux_enforcer._landlock_abi_probe`` so there is a single
    implementation. Returns 0 when unavailable. Does not require root.
    """
    try:
        from nios.marketplace.isolation.linux_enforcer import _landlock_abi_probe  # noqa: PLC0415

        return _landlock_abi_probe()
    except (ImportError, AttributeError):
        if sys.platform != "linux":
            return 0
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            ret = libc.syscall(444, 0, 0, 1)
            if ret < 0:
                return 0
            return int(ret)
        except (OSError, AttributeError):
            return 0


def _linux_seccomp_available() -> bool:  # pragma: no cover
    if sys.platform != "linux":
        return False
    try:
        # seccomp is available if /proc/self/status mentions Seccomp or the
        # syscall exists. Check via ctypes.
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # prctl(PR_GET_SECCOMP, 0) -> 0/1/2
        ret = libc.prctl(21, 0, 0, 0, 0)  # PR_GET_SECCOMP
        # ret >= 0 means the call is supported (0 = disabled, 1/2 = active).
        return int(ret) >= 0
    except (OSError, AttributeError):
        return False


def _linux_no_new_privs() -> bool:  # pragma: no cover
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # prctl(PR_GET_NO_NEW_PRIVS, 0,0,0,0) -> 0/1
        ret = libc.prctl(39, 0, 0, 0, 0)  # PR_GET_NO_NEW_PRIVS
        # Supported if ret is 0 or 1 (not -1).
        return ret in (0, 1)
    except (OSError, AttributeError):
        return False


def _linux_rlimits_available() -> bool:  # pragma: no cover
    try:
        import resource as _resource  # noqa: PLC0415
        from typing import Any as _Any  # noqa: PLC0415

        _r: _Any = _resource
        _r.getrlimit(_r.RLIMIT_CPU)
        return True
    except (ImportError, OSError, ValueError):
        return False


def _windows_job_object_available() -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        return hasattr(kernel32, "CreateJobObjectW")
    except (OSError, AttributeError):
        return False


def probe_capabilities() -> SandboxCapabilities:
    """Probe real kernel/host capabilities. Never trust platform.system() alone."""
    platform = sys.platform
    warnings: list[str] = []
    if platform == "linux":
        landlock = _linux_landlock_abi()
        seccomp = _linux_seccomp_available()
        nonp = _linux_no_new_privs()
        rlimits = _linux_rlimits_available()
        job = False
        if landlock == 0:
            warnings.append("Landlock unavailable: filesystem isolation disabled")
        if not seccomp:
            warnings.append("seccomp-bpf unavailable: syscall filtering disabled")
        if not nonp:
            warnings.append("PR_SET_NO_NEW_PRIVS unavailable")
        supports_strict = bool(nonp and seccomp and landlock >= 1 and rlimits)
    elif platform == "win32":
        landlock = 0
        seccomp = False
        nonp = False
        rlimits = False
        job = _windows_job_object_available()
        if job:
            warnings.append("Windows: only Job Object containment (DEV_SUBPROCESS)")
        else:
            warnings.append("Windows: no Job Object support")
        supports_strict = False
    else:
        landlock = 0
        seccomp = False
        nonp = False
        rlimits = _linux_rlimits_available() if platform.startswith("darwin") else False
        job = False
        warnings.append(f"Unsupported platform for STRICT isolation: {platform}")
        supports_strict = False

    return SandboxCapabilities(
        platform=platform,
        has_no_new_privs=nonp,
        has_seccomp_bpf=seccomp,
        landlock_abi_version=landlock,
        has_rlimits=rlimits,
        has_windows_job_object=job,
        supports_strict=supports_strict,
        warnings=tuple(warnings),
    )


def require_strict(caps: SandboxCapabilities | None = None) -> None:
    """Fail-closed: raise SandboxCapabilityError if STRICT cannot be honored."""
    if caps is None:
        caps = probe_capabilities()
    if not caps.supports_strict:
        msg = (
            "STRICT sandbox posture requires Linux with PR_SET_NO_NEW_PRIVS, "
            "seccomp-bpf, Landlock and rlimits; current host does not qualify: "
            + "; ".join(caps.warnings or ("no details",))
        )
        raise SandboxCapabilityError(msg)