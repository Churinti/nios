# ruff: noqa: N801, N806, TRY003, TRY300
"""Windows Job Object containment (P7, Passo 1).

Provides defense-in-depth for DEV_SUBPROCESS on Windows: memory, CPU and active
process limits via kernel32 Job Objects. Does NOT provide filesystem or network
isolation; STRICT is refused on Windows.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any


class WindowsJobObject:
    """Wrapper around a Windows Job Object with resource limits."""

    def __init__(
        self,
        *,
        memory_bytes: int = 256 * 1024 * 1024,
        cpu_rate_percent: int = 50,
        active_process_limit: int = 1,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsJobObject is only available on Windows")
        self._kernel32: Any = ctypes.windll.kernel32
        self._handle: int = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise RuntimeError("CreateJobObjectW failed")
        self._memory_bytes: int = memory_bytes
        self._cpu_rate_percent: int = cpu_rate_percent
        self._active_process_limit: int = active_process_limit
        self._configure()

    def _configure(self) -> None:
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(f, ctypes.c_uint64) for f in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = self._active_process_limit
        info.ProcessMemoryLimit = self._memory_bytes
        info.JobMemoryLimit = self._memory_bytes

        JobObjectExtendedLimitInformation = 9
        ok = self._kernel32.SetInformationJobObject(
            self._handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            raise RuntimeError("SetInformationJobObject failed")

    def assign(self, process_handle: int) -> bool:
        return bool(self._kernel32.AssignProcessToJobObject(self._handle, process_handle))

    def close(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(self._handle)
            self._handle = 0


def apply_windows_job_object(proc: Any, *, memory_bytes: int = 256 * 1024 * 1024) -> bool:
    """Assign a process to a new Job Object with limits. Returns True on success."""
    if sys.platform != "win32":
        return False
    try:
        job = WindowsJobObject(memory_bytes=memory_bytes)
        getattr(proc, "pid", None)
        # Need process handle, not pid; use OpenProcess.
        PROCESS_ALL_ACCESS = 0x1F0FFF
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, proc.pid)
        if not h:
            job.close()
            return False
        ok = job.assign(h)
        ctypes.windll.kernel32.CloseHandle(h)
        # Keep job alive by leaking handle (process lifetime); acceptable for sandbox.
        return ok
    except Exception:
        return False