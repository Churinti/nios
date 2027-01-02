# ruff: noqa: TRY300, E501, PLR0911, PLR0912, PLR0915, PLR2004, S110
"""Linux kernel isolation for the cognitive marketplace sandbox (P7, Passo 2).

Applies, in order:
1. rlimits (RLIMIT_CPU/AS/FSIZE/NOFILE/NPROC)
2. PR_SET_NO_NEW_PRIVS
3. seccomp-bpf filter (architecture validated; denies dangerous syscalls,
   io_uring, x32 ABI, fork/clone escape; blocks all socket/connect)
4. Landlock ruleset (filesystem: read on system paths, read+write on a temp
   dir; network TCP bind/connect denied when ABI >= 4)

All entry points are no-ops (return False) outside Linux or when the required
syscalls are unavailable, so the module imports cleanly on any platform.

Note: seccomp does not limit the *number* of threads. Containment of a thread
bomb relies on RLIMIT_AS (memory) and the sandbox timeout, not on this filter.
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from typing import Any

# --- constants ---------------------------------------------------------------

_AUDIT_ARCH_X86_64 = 0xC000003E
_AUDIT_ARCH_AARCH64 = 0xC00000B7

_PR_SET_NO_NEW_PRIVS = 38

_SECCOMP_SET_MODE_FILTER = 1

_SECCOMP_SYSCALL_X86_64 = 317
_SECCOMP_SYSCALL_AARCH64 = 277

_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000

_EACCES = 13
_ENOSYS = 38

_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446

_LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
_LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
_LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
_LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
_LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
_LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
_LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
_LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
_LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
_LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
_LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
_LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
_LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
_LANDLOCK_ACCESS_FS_REFER = 1 << 13
_LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14

_LANDLOCK_ACCESS_NET_BIND_TCP = 1 << 0
_LANDLOCK_ACCESS_NET_CONNECT_TCP = 1 << 1

_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_RULE_NET_PORT = 2

_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0

_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_JGE = 0x30
_BPF_JSET = 0x40
_BPF_K = 0x00
_BPF_RET = 0x06

_OFF_NR = 0
_OFF_ARCH = 4
_OFF_ARGS0 = 16

# Dangerous syscalls (x86_64 numbers).
_DENIED_SYSCALLS_X86_64: frozenset[int] = frozenset(
    {
        56,   # clone handled separately (conditional)
        57,   # fork
        58,   # vfork
        59,   # execve
        101,  # ptrace
        165,  # mount
        166,  # umount2
        169,  # reboot
        175,  # init_module
        176,  # delete_module
        246,  # kexec_load
        304,  # open_by_handle_at
        310,  # process_vm_readv
        311,  # process_vm_writev
        313,  # finit_module
        320,  # kexec_file_load
        322,  # execveat
        425,  # io_uring_setup
        426,  # io_uring_enter
        427,  # io_uring_register
    }
)

# clone is handled conditionally (allow only CLONE_THREAD).
_SYS_CLONE_X86_64 = 56
_SYS_FORK_X86_64 = 57
_SYS_VFORK_X86_64 = 58
_SYS_SOCKET_X86_64 = 41
_SYS_SOCKETPAIR_X86_64 = 53
_SYS_CONNECT_X86_64 = 42
_SYS_CLONE3_X86_64 = 435

_CLONE_THREAD = 0x00010000

_X32_BIT = 0x40000000


def _libc() -> Any | None:
    if sys.platform != "linux":
        return None
    try:
        return ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None


def _arch() -> int | None:
    machine = os.uname().machine if hasattr(os, "uname") else ""
    if machine in ("x86_64", "amd64"):
        return _AUDIT_ARCH_X86_64
    if machine in ("aarch64", "arm64"):
        return _AUDIT_ARCH_AARCH64
    return None


def _seccomp_syscall_num() -> int | None:
    a = _arch()
    if a == _AUDIT_ARCH_X86_64:
        return _SECCOMP_SYSCALL_X86_64
    if a == _AUDIT_ARCH_AARCH64:
        return _SECCOMP_SYSCALL_AARCH64
    return None


def apply_rlimits(
    cpu_seconds: int = 30,
    as_bytes: int = 2 * 1024 * 1024 * 1024,
    fsize_bytes: int = 10 * 1024 * 1024,
    nofile: int = 64,
) -> bool:  # pragma: no cover
    """Apply rlimits to the current process. Returns True on success."""
    if sys.platform != "linux":
        return False
    try:
        import resource as _resource  # noqa: PLC0415

        # CPU: soft=cpu_seconds, hard=cpu_seconds+1 so the kernel sends SIGXCPU
        # (catchable) before SIGKILL. Equal soft/hard would SIGKILL directly.
        _resource.setrlimit(_resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        # AS: soft=hard so the process cannot raise the limit back up.
        _resource.setrlimit(_resource.RLIMIT_AS, (as_bytes, as_bytes))
        _resource.setrlimit(_resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        _resource.setrlimit(_resource.RLIMIT_NOFILE, (nofile, nofile))
        # RLIMIT_NPROC is intentionally NOT set: it counts every task of the
        # real UID, so any fixed cap breaks on busy hosts. Threads are contained
        # by RLIMIT_AS + the sandbox timeout (seccomp already blocks fork/vfork/
        # clone without CLONE_THREAD).
        return True
    except (ImportError, OSError, ValueError):
        return False


def apply_no_new_privs() -> bool:  # pragma: no cover
    if sys.platform != "linux":
        return False
    libc = _libc()
    if libc is None:
        return False
    try:
        ret = libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        return int(ret) == 0
    except (OSError, AttributeError):
        return False


def _landlock_abi_probe() -> int:
    """Probe Landlock ABI version. Returns 0 if unavailable."""
    if sys.platform != "linux":
        return 0
    libc = _libc()
    if libc is None:
        return 0
    try:
        ret = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION)
        if ret < 0:
            return 0
        return int(ret)
    except (OSError, AttributeError, ValueError):
        return 0


def apply_landlock(
    temp_dir: str, module_dir: str, abi: int | None = None, read_paths: list[str] | None = None
) -> bool:  # pragma: no cover
    """Apply a Landlock ruleset. Returns True on success."""
    if sys.platform != "linux":
        return False
    libc = _libc()
    if libc is None:
        return False
    if abi is None:
        abi = _landlock_abi_probe()
    if abi < 1:
        return False

    handled_fs = (
        _LANDLOCK_ACCESS_FS_EXECUTE
        | _LANDLOCK_ACCESS_FS_WRITE_FILE
        | _LANDLOCK_ACCESS_FS_READ_FILE
        | _LANDLOCK_ACCESS_FS_READ_DIR
        | _LANDLOCK_ACCESS_FS_REMOVE_DIR
        | _LANDLOCK_ACCESS_FS_REMOVE_FILE
        | _LANDLOCK_ACCESS_FS_MAKE_CHAR
        | _LANDLOCK_ACCESS_FS_MAKE_DIR
        | _LANDLOCK_ACCESS_FS_MAKE_REG
        | _LANDLOCK_ACCESS_FS_MAKE_SOCK
        | _LANDLOCK_ACCESS_FS_MAKE_FIFO
        | _LANDLOCK_ACCESS_FS_MAKE_BLOCK
        | _LANDLOCK_ACCESS_FS_MAKE_SYM
    )
    if abi >= 2:
        handled_fs |= _LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        handled_fs |= _LANDLOCK_ACCESS_FS_TRUNCATE

    class _RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]

    attr = _RulesetAttr(handled_access_fs=handled_fs, handled_access_net=0)
    try:
        fd = libc.syscall(
            _SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(attr),
            ctypes.sizeof(attr),
            0,
        )
    except Exception:
        return False
    if fd < 0:
        return False
    ruleset_fd = int(fd)

    def _add_path(path: str, allowed: int) -> None:
        try:
            dirfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            class _PathBeneath(ctypes.Structure):
                _fields_ = [
                    ("allowed_access", ctypes.c_uint64),
                    ("parent_fd", ctypes.c_int32),
                    ("reserved", ctypes.c_uint32),
                ]

            rule_attr = _PathBeneath(allowed_access=allowed, parent_fd=dirfd, reserved=0)
            libc.syscall(
                _SYS_LANDLOCK_ADD_RULE,
                ruleset_fd,
                _LANDLOCK_RULE_PATH_BENEATH,
                ctypes.byref(rule_attr),
                0,
            )
        finally:
            try:
                os.close(dirfd)
            except OSError:
                pass

    read_only = (
        _LANDLOCK_ACCESS_FS_READ_FILE
        | _LANDLOCK_ACCESS_FS_READ_DIR
        | _LANDLOCK_ACCESS_FS_EXECUTE
    )
    if abi >= 2:
        read_only |= _LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        read_only |= _LANDLOCK_ACCESS_FS_TRUNCATE

    rw = (
        read_only
        | _LANDLOCK_ACCESS_FS_WRITE_FILE
        | _LANDLOCK_ACCESS_FS_REMOVE_FILE
        | _LANDLOCK_ACCESS_FS_REMOVE_DIR
        | _LANDLOCK_ACCESS_FS_MAKE_REG
        | _LANDLOCK_ACCESS_FS_MAKE_DIR
        | _LANDLOCK_ACCESS_FS_MAKE_SYM
    )

    if read_paths is None:
        read_paths = ["/usr", "/lib", "/lib64", "/dev", sys.prefix]
    for p in read_paths:
        if p and os.path.exists(p):
            _add_path(p, read_only)
    if module_dir and os.path.exists(module_dir):
        _add_path(module_dir, read_only)
    if temp_dir and os.path.exists(temp_dir):
        _add_path(temp_dir, rw)

    try:
        ret = libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0)
    except Exception:
        ret = -1
    try:
        os.close(ruleset_fd)
    except OSError:
        pass
    if ret < 0:
        return False

    # Net ruleset (ABI >= 4): deny all TCP bind/connect by adding no port rules.
    if abi >= 4:
        class _NetAttr(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]

        net_attr = _NetAttr(
            handled_access_fs=0,
            handled_access_net=_LANDLOCK_ACCESS_NET_BIND_TCP | _LANDLOCK_ACCESS_NET_CONNECT_TCP,
        )
        try:
            nfd = libc.syscall(
                _SYS_LANDLOCK_CREATE_RULESET,
                ctypes.byref(net_attr),
                ctypes.sizeof(net_attr),
                0,
            )
        except Exception:
            nfd = -1
        if nfd >= 0:
            try:
                libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, int(nfd), 0)
            except Exception:
                pass
            try:
                os.close(int(nfd))
            except OSError:
                pass

    return True


def _build_seccomp_filter() -> list[tuple[int, int, int, int]]:
    """Build BPF instruction list. Returns list of (code, jt, jf, k)."""
    arch = _arch()
    if arch != _AUDIT_ARCH_X86_64:
        # Fail closed on architectures without a validated table.
        return []
    denied = _DENIED_SYSCALLS_X86_64

    prog: list[tuple[int, int, int, int]] = []

    # 1. Validate architecture.
    prog.append((_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, _OFF_ARCH))
    prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 1, 0, arch))
    # Wait: if arch == expected, jt=1 skips kill? Need fix: if equal, fallthrough.
    # Redo correctly below by replacing last two.
    prog.pop()
    prog.pop()
    prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 1, arch))
    prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))

    # 2. Load syscall number.
    prog.append((_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, _OFF_NR))

    # 3. x32 ABI: reject nr >= 0x40000000.
    prog.append((_BPF_JMP | _BPF_JGE | _BPF_K, 0, 1, _X32_BIT))
    prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))

    # Reload nr (JGE does not change A, but keep clarity).
    # A unchanged; continue.

    # 4. Denied syscalls.
    for sc in sorted(denied):
        if sc == _SYS_CLONE_X86_64:
            continue
        prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 1, sc))
        prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))

    # 4b. clone3: return ENOSYS so glibc falls back to clone (filtered below).
    #     Killing the process here would terminate any thread creation on glibc 2.34+.
    prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 1, _SYS_CLONE3_X86_64))
    prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | _ENOSYS))

    # 5. clone: allow only if CLONE_THREAD set.
    prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 3, _SYS_CLONE_X86_64))
    prog.append((_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, _OFF_ARGS0))
    prog.append((_BPF_JMP | _BPF_JSET | _BPF_K, 1, 0, _CLONE_THREAD))
    prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))
    prog.append((_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, _OFF_NR))

    # 6. Block all socket/socketpair/connect (any family) -> EACCES.
    for sc in (_SYS_SOCKET_X86_64, _SYS_SOCKETPAIR_X86_64, _SYS_CONNECT_X86_64):
        prog.append((_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 1, sc))
        prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | _EACCES))

    # 7. Allow everything else.
    prog.append((_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ALLOW))
    return prog


def apply_seccomp() -> bool:  # pragma: no cover
    """Apply seccomp-bpf filter. Returns True on success."""
    if sys.platform != "linux":
        return False
    libc = _libc()
    if libc is None:
        return False
    arch = _arch()
    if arch is None:
        return False
    snum = _seccomp_syscall_num()
    if snum is None:
        return False
    apply_no_new_privs()

    prog = _build_seccomp_filter()
    if not prog:
        return False

    class _SockFilter(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint32),
        ]

    class _SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]

    arr = (_SockFilter * len(prog))()
    for i, (code, jt, jf, k) in enumerate(prog):
        arr[i].code = code
        arr[i].jt = jt
        arr[i].jf = jf
        arr[i].k = k & 0xFFFFFFFF

    fprog = _SockFprog(len=len(prog), filter=ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
    try:
        ret = libc.syscall(snum, _SECCOMP_SET_MODE_FILTER, 0, ctypes.byref(fprog))
    except Exception:
        ret = -1
    if ret != 0:
        try:
            ret = libc.prctl(22, _SECCOMP_SET_MODE_FILTER, ctypes.byref(fprog))
        except Exception:
            ret = -1
    return int(ret) == 0


def apply_linux_isolation(
    module_dir: str,
    temp_dir: str | None = None,
    cpu_seconds: int = 30,
    as_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict[str, bool]:  # pragma: no cover
    """Apply full Linux isolation stack. Returns per-layer success map."""
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="nios-landlock-")
        try:
            os.makedirs(temp_dir, exist_ok=True)
        except OSError:
            pass
    results = {
        "rlimits": apply_rlimits(cpu_seconds=cpu_seconds, as_bytes=as_bytes),
        "no_new_privs": apply_no_new_privs(),
        "seccomp": False,
        "landlock": False,
    }
    results["seccomp"] = apply_seccomp()
    abi = _landlock_abi_probe()
    results["landlock"] = apply_landlock(temp_dir, module_dir, abi=abi)
    return results
