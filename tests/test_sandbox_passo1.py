"""Tests for P7 Passo 1: posture probing, tree verification, IPC cap."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import sys

from nios.marketplace.isolation import (
    SandboxCapabilityError,
    probe_capabilities,
    verify_module_tree,
)
from nios.marketplace.isolation.windows_enforcer import (
    WindowsJobObject,
    apply_windows_job_object,
)
from nios.marketplace.isolation.posture import require_strict
from nios.marketplace.isolation import linux_enforcer as le


def _fake(value):
    def syscall(*_):
        if isinstance(value, Exception):
            raise value
        return value
    return SimpleNamespace(syscall=syscall)


@pytest.mark.parametrize("platform, libc, expected", [
    ("linux", _fake(8), 8),
    ("linux", _fake(-1), 0),
    ("linux", _fake(OSError()), 0),
    ("linux", None, 0),
    ("win32", _fake(8), 0),
])
def test_landlock_abi_probe(monkeypatch, platform, libc, expected):
    monkeypatch.setattr(le, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(le, "_libc", lambda: libc)
    assert le._landlock_abi_probe() == expected


def test_probe_capabilities_returns_platform() -> None:
    caps = probe_capabilities()
    assert caps.platform in ("win32", "linux", "darwin")
    assert isinstance(caps.warnings, tuple)


def test_require_strict_raises_on_windows() -> None:
    caps = probe_capabilities()
    if caps.supports_strict:
        pytest.skip("strict supported on this host")
    with pytest.raises(SandboxCapabilityError):
        require_strict(caps)


def test_verify_module_tree_ok(tmp_path: Path) -> None:
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x = 1\n", encoding="utf-8")
    checksum = verify_module_tree(d)
    assert isinstance(checksum, str) and len(checksum) == 64


def test_verify_module_tree_rejects_symlink(tmp_path: Path) -> None:
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x = 1\n", encoding="utf-8")
    link = d / "escape"
    try:
        link.symlink_to(tmp_path)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    with pytest.raises(Exception):  # noqa: B017
        verify_module_tree(d)


def test_verify_module_tree_checksum_mismatch(tmp_path: Path) -> None:
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(Exception):  # noqa: B017
        verify_module_tree(d, expected_checksum="0" * 64)


def test_verify_module_tree_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(Exception):  # noqa: B017
        verify_module_tree(tmp_path / "nope")


def test_windows_job_object_on_windows() -> None:
    if sys.platform != "win32":
        pytest.skip("windows only")
    job = WindowsJobObject(memory_bytes=64 * 1024 * 1024)
    job.close()


def test_apply_windows_job_object_noop_on_non_windows() -> None:
    if sys.platform == "win32":
        pytest.skip("non-windows only")
    assert apply_windows_job_object(None) is False


def test_linux_enforcer_noop_off_linux() -> None:
    if sys.platform == "linux":
        pytest.skip("linux only")
    from nios.marketplace.isolation.linux_enforcer import (
        apply_linux_isolation,
        apply_rlimits,
        apply_no_new_privs,
        apply_seccomp,
        apply_landlock,
    )

    assert apply_rlimits() is False
    assert apply_no_new_privs() is False
    assert apply_seccomp() is False
    assert apply_landlock("/tmp", "/tmp") is False  # noqa: S108
    res = apply_linux_isolation(module_dir="/tmp", temp_dir="/tmp")  # noqa: S108
    assert all(v is False for v in res.values())


def test_linux_enforcer_safe_helpers() -> None:
    from nios.marketplace.isolation.linux_enforcer import (
        _arch,
        _build_seccomp_filter,
        _landlock_abi_probe,
        _seccomp_syscall_num,
    )

    arch = _arch()
    assert arch is None or isinstance(arch, int)
    assert isinstance(_landlock_abi_probe(), int)
    if arch is not None:
        prog = _build_seccomp_filter()
        assert isinstance(prog, list)
        if arch == 0xC000003E:
            assert len(prog) > 10
    if _seccomp_syscall_num() is not None:
        assert isinstance(_seccomp_syscall_num(), int)


def test_linux_enforcer_aarch64_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from nios.marketplace.isolation import linux_enforcer as le

    class _Uname:
        machine = "aarch64"

    def _uname() -> _Uname:
        return _Uname()

    monkeypatch.setattr(le.os, "uname", _uname, raising=False)
    assert le._arch() == le._AUDIT_ARCH_AARCH64
    assert le._seccomp_syscall_num() == le._SECCOMP_SYSCALL_AARCH64
    assert le._build_seccomp_filter() == []
