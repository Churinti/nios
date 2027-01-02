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
from nios.marketplace.isolation import posture as _posture_mod
from nios.marketplace.isolation import tree_verify as _tv_mod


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



def test_cov_posture_winjob_nonwin(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="linux"))
    assert _posture_mod._windows_job_object_available() is False


def test_cov_posture_winjob_ok(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="win32"))

    class K:
        CreateJobObjectW = object()

    class W:
        kernel32 = K()

    monkeypatch.setattr(_posture_mod.ctypes, "windll", W(), raising=False)
    assert _posture_mod._windows_job_object_available() is True


def test_cov_posture_winjob_fail(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="win32"))

    class W:
        @property
        def kernel32(self):
            raise OSError("boom")

    monkeypatch.setattr(_posture_mod.ctypes, "windll", W(), raising=False)
    assert _posture_mod._windows_job_object_available() is False


def test_cov_posture_linux_off(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(_posture_mod, "_linux_landlock_abi", lambda: 0)
    monkeypatch.setattr(_posture_mod, "_linux_seccomp_available", lambda: False)
    monkeypatch.setattr(_posture_mod, "_linux_no_new_privs", lambda: False)
    monkeypatch.setattr(_posture_mod, "_linux_rlimits_available", lambda: False)
    c = _posture_mod.probe_capabilities()
    assert c.supports_strict is False
    assert len(c.warnings) >= 3


def test_cov_posture_linux_on(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(_posture_mod, "_linux_landlock_abi", lambda: 1)
    monkeypatch.setattr(_posture_mod, "_linux_seccomp_available", lambda: True)
    monkeypatch.setattr(_posture_mod, "_linux_no_new_privs", lambda: True)
    monkeypatch.setattr(_posture_mod, "_linux_rlimits_available", lambda: True)
    c = _posture_mod.probe_capabilities()
    assert c.supports_strict is True
    assert c.warnings == ()


def test_cov_posture_windows(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(_posture_mod, "_windows_job_object_available", lambda: False)
    c = _posture_mod.probe_capabilities()
    assert "Windows: no Job Object support" in c.warnings
    monkeypatch.setattr(_posture_mod, "_windows_job_object_available", lambda: True)
    c2 = _posture_mod.probe_capabilities()
    assert "Windows: only Job Object containment (DEV_SUBPROCESS)" in c2.warnings


def test_cov_posture_other(monkeypatch):
    monkeypatch.setattr(_posture_mod, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(_posture_mod, "_linux_rlimits_available", lambda: False)
    c = _posture_mod.probe_capabilities()
    assert any("Unsupported platform" in w for w in c.warnings)


def test_cov_posture_require_strict_none(monkeypatch):
    fc = _posture_mod.SandboxCapabilities(
        platform="linux", has_no_new_privs=False, has_seccomp_bpf=False,
        landlock_abi_version=0, has_rlimits=False, has_windows_job_object=False,
        supports_strict=False, warnings=("x",),
    )
    monkeypatch.setattr(_posture_mod, "probe_capabilities", lambda: fc)
    with pytest.raises(_posture_mod.SandboxCapabilityError):
        _posture_mod.require_strict()



def test_cov_tv_symlink_dir_rej(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x")
    (d / "sub").mkdir()
    oi = Path.is_symlink
    or_ = Path.resolve

    def fi(s):
        return True if s.name == "sub" else oi(s)

    def fr(s):
        return tmp_path / "outside" if s.name == "sub" else or_(s)

    monkeypatch.setattr(Path, "is_symlink", fi)
    monkeypatch.setattr(Path, "resolve", fr)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d)


def test_cov_tv_symlink_dir_escape(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x")
    (d / "sub").mkdir()
    oi = Path.is_symlink
    or_ = Path.resolve

    def fi(s):
        return True if s.name == "sub" else oi(s)

    def fr(s):
        return tmp_path / "outside" if s.name == "sub" else or_(s)

    monkeypatch.setattr(Path, "is_symlink", fi)
    monkeypatch.setattr(Path, "resolve", fr)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d, allow_symlinks=True)


def test_cov_tv_symlink_file_escape(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x")
    oi = Path.is_symlink
    or_ = Path.resolve

    def fi(s):
        return True if s.name == "a.py" else oi(s)

    def fr(s):
        return tmp_path / "outside" / "a.py" if s.name == "a.py" else or_(s)

    monkeypatch.setattr(Path, "is_symlink", fi)
    monkeypatch.setattr(Path, "resolve", fr)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d, allow_symlinks=True)


def test_cov_tv_max_bytes(tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_bytes(b"x" * 100)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d, max_bytes=10)


def test_cov_tv_stat_oserror(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "boom.txt").write_text("x")
    os_ = Path.stat

    def fs(s, *a, **kw):
        if getattr(s, "name", None) == "boom.txt" and kw.get("follow_symlinks", True) is not False:
            raise OSError("boom")
        return os_(s, *a, **kw)

    monkeypatch.setattr(Path, "stat", fs)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d)


def test_cov_tv_cannot_read(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "boom.txt").write_text("x")
    or_ = Path.read_bytes

    def fr(s):
        if getattr(s, "name", None) == "boom.txt":
            raise OSError("boom")
        return or_(s)

    monkeypatch.setattr(Path, "read_bytes", fr)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d)


def test_cov_tv_special_file(monkeypatch, tmp_path):
    import stat as _st

    d = tmp_path / "mod"
    d.mkdir()
    (d / "fifo.txt").write_text("x")
    os_ = Path.stat

    class S:
        st_mode = _st.S_IFIFO
        st_size = 1

    def fs(s, *a, **kw):
        if getattr(s, "name", None) == "fifo.txt" and kw.get("follow_symlinks", True) is not False:
            return S()
        return os_(s, *a, **kw)

    monkeypatch.setattr(Path, "stat", fs)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d)


def test_cov_tv_symlink_file_rej(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x")
    oi = Path.is_symlink

    def fi(s):
        return True if s.name == "a.py" else oi(s)

    monkeypatch.setattr(Path, "is_symlink", fi)
    with pytest.raises(_tv_mod.TreeVerificationError):
        _tv_mod.verify_module_tree(d)

def test_cov_tv_stat_exec_oserror(monkeypatch, tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    (d / "a.py").write_text("x")
    os_ = Path.stat
    counter = {"n": 0}

    def fs(s, *a, **kw):
        if getattr(s, "name", None) == "a.py" and kw.get("follow_symlinks", True) is not False:
            counter["n"] += 1
            if counter["n"] >= 2:
                raise OSError("boom")
        return os_(s, *a, **kw)

    monkeypatch.setattr(Path, "stat", fs)
    _tv_mod.verify_module_tree(d)
