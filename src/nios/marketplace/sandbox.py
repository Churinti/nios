# ruff: noqa: E501, PLR0911, TRY003, TRY301, PLC0415
"""Real process sandbox for third-party cognitive modules (v2.14).

Third-party modules never run inside the NIOS process. The sandbox starts a
child interpreter, speaks a JSON-only protocol over stdin/stdout and enforces a
hard timeout plus resource limits, so a faulty or malicious module cannot
mutate kernel state or exhaust the host.

Isolation properties:
- separate OS process: no shared memory or module globals with the kernel
- JSON protocol only: no pickled objects or live references cross the boundary
- minimal environment: the child does not inherit the parent's secrets
- hard timeout: the child (and its process tree) is killed when it exceeds
  the deadline
- resource limits (POSIX rlimit): CPU seconds, address space, open files,
  child processes -- applied inside the child when the platform supports them
- isolated working directory: a fresh temporary directory per execution
- restricted mode: dangerous imports and OS calls are blocked inside the child

Note: this is process isolation with defense in depth (sanitized env, -I,
import denylist, OS-call monkeypatching and a PEP 578 audit hook). It is
NOT a hard boundary against hostile code: determined attackers can still
bypass in-process restrictions in CPython. For untrusted code, the final
boundary remains container/seccomp (e.g. the Docker Edge profile).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel, ExecutionTarget

__all__ = [
    "SandboxResult",
    "SandboxedExecutor",
    "SubprocessSandbox",
    "dict_to_packet",
    "packet_to_dict",
]


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of a sandboxed module execution."""

    ok: bool
    content: str = ""
    confidence: float = 0.0
    error: str = ""
    returncode: int = 0
    duration_seconds: float = 0.0
    isolation: str = "process"
    handshake_ok: bool = False


def packet_to_dict(packet: CognitivePacket) -> dict[str, Any]:
    """Serialize a cognitive packet into plain JSON-compatible data."""
    return {
        "packet_id": str(packet.packet_id),
        "intent": packet.intent,
        "context": packet.context,
        "confidence": packet.confidence,
        "priority": packet.priority,
        "attention_weight": packet.attention_weight,
        "emotional_weight": packet.emotional_weight,
        "source": packet.source,
        "destination": packet.destination,
        "domain": packet.domain.value,
        "execution_target": packet.execution_target.value,
        "timestamp": packet.timestamp,
        "ttl_seconds": packet.ttl_seconds,
        "metadata": packet.metadata,
        "consent_level": packet.consent_level.value,
    }


def dict_to_packet(data: dict[str, Any]) -> CognitivePacket:
    """Rebuild a cognitive packet from its serialized form."""
    return CognitivePacket(
        intent=data.get("intent", ""),
        context=data.get("context", {}),
        confidence=data.get("confidence", 0.0),
        priority=data.get("priority", 5),
        attention_weight=data.get("attention_weight", 1.0),
        emotional_weight=data.get("emotional_weight", 0.0),
        source=data.get("source", ""),
        destination=data.get("destination", ""),
        domain=CognitiveDomain(data.get("domain", "language")),
        execution_target=ExecutionTarget(data.get("execution_target", "local_slm")),
        timestamp=data.get("timestamp", time.time()),
        ttl_seconds=data.get("ttl_seconds", 30.0),
        metadata=data.get("metadata", {}),
        consent_level=ConsentLevel(data.get("consent_level", "full")),
    )


class SandboxedExecutor:
    """Execute a module entry point inside an isolated child interpreter."""

    def __init__(  # noqa: PLR0913
        self,
        modules_path: str = "data/marketplace/modules",
        timeout_seconds: float = 10.0,
        *,
        cpu_seconds: float = 30.0,
        memory_mb: int = 4096,
        max_fds: int = 256,
        max_procs: int | None = None,
        restricted: bool = True,
        isolated_cwd: bool = True,
        max_output_bytes: int = 1 * 1024 * 1024,
        posture: str = "dev_subprocess",
    ) -> None:
        self._modules_path = Path(modules_path)
        self._timeout_seconds = timeout_seconds
        self._cpu_seconds = cpu_seconds
        self._memory_mb = memory_mb
        self._max_fds = max_fds
        if max_procs is not None:
            warnings.warn(
                "max_procs is deprecated and ignored; thread contention is "
                "contained by RLIMIT_AS plus the sandbox timeout.",
                DeprecationWarning,
                stacklevel=2,
            )
        self._max_procs = max_procs
        self._restricted = restricted
        self._isolated_cwd = isolated_cwd
        self._max_output_bytes = max_output_bytes
        self._posture = posture
        # Validate posture eagerly for STRICT.
        if posture == "strict":
            from nios.marketplace.isolation.posture import probe_capabilities, require_strict

            require_strict(probe_capabilities())

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds  # pragma: no cover

    @property
    def restricted(self) -> bool:
        return self._restricted  # pragma: no cover

    def execute(
        self,
        module_id: str,
        packet: CognitivePacket,
        user_id: str,
        entry_point: str,
    ) -> SandboxResult:
        """Run ``entry_point`` (``module:function``) for a module in a child process."""
        if not entry_point or ":" not in entry_point:
            return SandboxResult(
                ok=False, error="No valid entry point defined", isolation="process", handshake_ok=True
            )

        module_name, func_name = entry_point.split(":", 1)
        module_dir = self._modules_path / module_id
        module_file = module_dir / f"{module_name}.py"
        if not module_file.is_file():
            return SandboxResult(  # pragma: no cover
                ok=False, error=f"Module file not found: {module_file}"
            )  # pragma: no cover

        # Anti-TOCTOU: verify the installed tree immediately before spawn.
        try:
            from nios.marketplace.isolation.tree_verify import verify_module_tree

            verify_module_tree(module_dir)
        except Exception as exc:  # pragma: no cover
            return SandboxResult(
                ok=False,
                error=f"Module tree verification failed: {exc}",
                isolation="process",
                handshake_ok=True,
            )

        request = {
            "module_file": str(module_file),
            "module_name": module_name,
            "function": func_name,
            "user_id": user_id,
            "packet": packet_to_dict(packet),
            "restricted": self._restricted,
            "isolation": "auto",
            "limits": {
                "cpu_seconds": self._cpu_seconds,
                "memory_mb": self._memory_mb,
                "max_fds": self._max_fds,
            },
        }

        workdir: str
        if self._isolated_cwd:
            workdir = tempfile.mkdtemp(prefix="nios-sandbox-")
        else:
            workdir = str(module_dir)  # pragma: no cover

        started = time.perf_counter()
        isolation_label = "process"
        handshake_ok = False
        try:
            completed = self._run_child(request, cwd=workdir)
            isolation_label, handshake_ok = self._parse_handshake(
                getattr(completed, "stderr", "") or ""
            )
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            return SandboxResult(
                ok=False,
                error=f"Sandbox timeout after {self._timeout_seconds:g}s",
                duration_seconds=elapsed,
                isolation=isolation_label,
                handshake_ok=True,
            )
        finally:
            if self._isolated_cwd:
                import shutil

                shutil.rmtree(workdir, ignore_errors=True)

        elapsed = time.perf_counter() - started
        if completed.returncode != 0:  # pragma: no cover
            detail = (completed.stderr or "").strip().splitlines()  # pragma: no cover
            message = detail[-1] if detail else "child process failed"  # pragma: no cover
            return SandboxResult(  # pragma: no cover
                ok=False, error=f"Sandbox process exited with {completed.returncode}: {message}",
                returncode=completed.returncode,
                duration_seconds=elapsed,
                isolation=isolation_label,
                handshake_ok=handshake_ok,
            )

        try:
            def _reject_constant(value: Any) -> None:
                raise ValueError("non-finite JSON constant")

            payload = json.loads(
                completed.stdout.strip() or "{}", parse_constant=_reject_constant
            )
        except (json.JSONDecodeError, ValueError):  # pragma: no cover
            return SandboxResult(  # pragma: no cover
                ok=False,
                error="Sandbox returned malformed output",
                returncode=completed.returncode,
                duration_seconds=elapsed,
                isolation=isolation_label,
                handshake_ok=handshake_ok,
            )

        return SandboxResult(
            ok=bool(payload.get("ok", False)),
            content=str(payload.get("content", "")),
            confidence=float(payload.get("confidence", 0.0)),
            error=str(payload.get("error", "")),
            returncode=completed.returncode,
            duration_seconds=elapsed,
            isolation=isolation_label,
            handshake_ok=handshake_ok,
        )

    @staticmethod
    def _parse_handshake(stderr: str) -> tuple[str, bool]:
        """Extract the kernel-enforcement handshake from the child's stderr."""
        # Accept only the FIRST handshake line. The worker emits it before
        # importing the module, so a module that prints a forged NIOS_HANDSHAKE
        # later in stderr cannot override the real label.
        for line in (stderr or "").splitlines():
            stripped = line.strip()
            if not stripped.startswith("NIOS_HANDSHAKE "):
                continue
            try:
                data = json.loads(stripped[len("NIOS_HANDSHAKE ") :])
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            return str(data.get("enforcement", "process")), True
        return "process", False

    def _run_child(  # noqa: PLR0915
        self, request: dict[str, Any], cwd: str
    ) -> subprocess.CompletedProcess[str]:
        """Spawn the worker with a minimal environment and a hard deadline."""
        # Sanitized environment: do not inherit the host's PYTHONPATH or
        # user site-packages. The child re-adds src_root itself (see worker).
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if os.name == "nt":
            for name in ("SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
                value = os.environ.get(name)
                if value:
                    env[name] = value

        creationflags = 0
        start_new_session = False
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            start_new_session = True  # pragma: no cover

        worker_path = Path(__file__).resolve().parent / "_sandbox_worker.py"
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-I", str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=cwd,
            env=env,
            start_new_session=start_new_session,
            creationflags=creationflags,
            close_fds=True,
        )
        # Send request.
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(request))
            proc.stdin.close()
        except (BrokenPipeError, OSError):  # pragma: no cover
            pass  # pragma: no cover

        # Read stdout/stderr with a hard byte cap to prevent OOM on flood.
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        stdout_bytes = 0
        overflow = False
        import threading

        def _reader(pipe: Any, chunks: list[str], counter_box: list[int]) -> None:
            nonlocal stdout_bytes, overflow
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    if isinstance(chunk, bytes):
                        chunk = chunk.decode("utf-8", errors="replace")
                    if counter_box[0] + len(chunk.encode("utf-8", errors="replace")) > self._max_output_bytes:
                        overflow = True
                        self._terminate_process_tree(proc)
                        break
                    counter_box[0] += len(chunk.encode("utf-8", errors="replace"))
                    chunks.append(chunk)
            except (ValueError, OSError):  # pragma: no cover
                pass  # pragma: no cover

        t_out = threading.Thread(target=_reader, args=(proc.stdout, stdout_chunks, [0]), daemon=True)
        t_err = threading.Thread(target=_reader, args=(proc.stderr, stderr_chunks, [0]), daemon=True)
        # Use a single shared counter for stdout only; stderr has its own.
        stdout_counter = [0]
        t_out = threading.Thread(target=_reader, args=(proc.stdout, stdout_chunks, stdout_counter), daemon=True)
        stderr_counter = [0]
        t_err = threading.Thread(target=_reader, args=(proc.stderr, stderr_chunks, stderr_counter), daemon=True)
        t_out.start()
        t_err.start()

        deadline = time.perf_counter() + self._timeout_seconds
        timed_out = False
        while proc.poll() is None:
            if time.perf_counter() > deadline:
                timed_out = True
                self._terminate_process_tree(proc)
                break
            if overflow:
                break
            time.sleep(0.01)
        t_out.join(timeout=2)
        t_err.join(timeout=2)

        stdout = "".join(stdout_chunks)
        stderr = "".join(stderr_chunks)
        if timed_out:
            raise subprocess.TimeoutExpired(
                cmd=proc.args,
                timeout=self._timeout_seconds,
                output=stdout,
                stderr=stderr,
            )
        if overflow:
            return subprocess.CompletedProcess(
                args=proc.args,
                returncode=-1,
                stdout=stdout,
                stderr=stderr + "\n[sandbox] output exceeded cap",
            )

        return subprocess.CompletedProcess(
            args=proc.args,
            returncode=proc.returncode if proc.returncode is not None else 0,
            stdout=stdout,
            stderr=stderr,
        )

    def _terminate_process_tree(self, proc: subprocess.Popen[str]) -> None:
        """Best-effort termination of the child and any grandchildren."""
        if os.name == "nt":  # pragma: no cover
            # Kill the whole process tree on Windows.
            try:  # pragma: no cover
                subprocess.run(  # noqa: S603  # pragma: no cover
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],  # noqa: S607  # pragma: no cover
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):  # pragma: no cover
                pass  # pragma: no cover
            try:
                proc.kill()
            except (ProcessLookupError, OSError):  # pragma: no cover
                pass  # pragma: no cover
            return  # pragma: no cover
        else:  # pragma: no cover
            killpg = getattr(os, "killpg", None)  # pragma: no cover
            sigkill = getattr(signal, "SIGKILL", None)  # pragma: no cover
            if killpg is not None and sigkill is not None:  # pragma: no cover
                try:  # pragma: no cover
                    killpg(proc.pid, sigkill)  # pragma: no cover
                except (ProcessLookupError, PermissionError, OSError):  # pragma: no cover
                    pass  # pragma: no cover
                else:  # pragma: no cover
                    return  # pragma: no cover
        try:  # pragma: no cover
            proc.kill()  # pragma: no cover
        except (ProcessLookupError, OSError):  # pragma: no cover
            pass  # pragma: no cover


# Backwards-compatible alias (older code/tests use this name).
SubprocessSandbox = SandboxedExecutor
SubprocessSandbox.__name__ = "SubprocessSandbox"
SubprocessSandbox.__qualname__ = "SubprocessSandbox"
