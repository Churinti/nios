"""Property-based fuzzing of the worker<->parent protocol (Passo 3, F-1).

Oracle: with ``restricted=True``, the worker always emits a single JSON object
describing a typed result (or a clean error). It never crashes with SIGKILL
and never hangs. Deaths are classified by signal and, when a SIGKILL occurs,
the (shrunk) input is persisted under ``artifacts/`` for triage (never under
``reports/``, which is schema-guarded by the quality gate).

On Linux the oracle also requires active kernel enforcement
(``isolation == "kernel"``) on every example, so the fuzzer exercises the
enforced path rather than the plain process path.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, given, settings, target
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FIXTURES_DIR = ROOT / "tests" / "fuzz_fixtures"
HAPPY_APP_PATH = str((FIXTURES_DIR / "happy_app.py").resolve())

# Keep the run short enough for the quality gate but still exercise shrinking.
FUZZ_SETTINGS = settings(
    max_examples=int(os.environ.get("NIOS_FUZZ_MAX_EXAMPLES", "12")),
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)


def _run_worker(payload: bytes, timeout: float = 10.0) -> tuple[int, str, str, str, bool, bool]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform != "linux":
        # Process mode: avoids kernel isolation so the fuzzer runs on any host.
        env["NIOS_DISABLE_KERNEL_ISOLATION"] = "1"
    else:
        env.pop("NIOS_DISABLE_KERNEL_ISOLATION", None)
    worker_script = str(SRC / "nios" / "marketplace" / "_sandbox_worker.py")
    timed_out = False
    enforcement = "process"
    handshake_ok = False
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run(  # noqa: S603
                [sys.executable, worker_script],
                input=payload,
                capture_output=True,
                timeout=timeout,
                env=env,
                cwd=workdir,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (exc.stdout or b"").decode("utf-8", "replace")
            stderr = (exc.stderr or b"").decode("utf-8", "replace")
            for line in stderr.splitlines():
                stripped = line.strip()
                if stripped.startswith("NIOS_HANDSHAKE "):
                    try:
                        data = json.loads(stripped[len("NIOS_HANDSHAKE ") :])
                        if isinstance(data, dict):
                            enforcement = str(data.get("enforcement", enforcement))
                            handshake_ok = True
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break
            return -1, stdout, stderr, enforcement, timed_out, handshake_ok
        stdout = proc.stdout.decode("utf-8", "replace")
        stderr = proc.stderr.decode("utf-8", "replace")
        for line in stderr.splitlines():
            stripped = line.strip()
            if stripped.startswith("NIOS_HANDSHAKE "):
                try:
                    data = json.loads(stripped[len("NIOS_HANDSHAKE ") :])
                    if isinstance(data, dict):
                        enforcement = str(data.get("enforcement", enforcement))
                        handshake_ok = True
                except (json.JSONDecodeError, ValueError):
                    pass
                break
        return proc.returncode, stdout, stderr, enforcement, timed_out, handshake_ok


def _is_typed_result(stdout: str) -> bool:
    stripped = stdout.strip()
    if not stripped:
        return False
    last = stripped.splitlines()[-1]
    try:
        obj = json.loads(last)
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(obj, dict) and "ok" in obj


def _classify(rc: int, stdout: str, stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    if rc < 0:
        sig = -rc
        mapping = {signal.SIGKILL: "-SIGKILL", 24: "-SIGXCPU", 31: "-SIGSYS"}
        return mapping.get(sig, f"-signal{sig}")
    malformed = False
    obj: dict[str, Any] = {}
    if not _is_typed_result(stdout):
        malformed = True
    else:
        try:
            parsed = json.loads(stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, ValueError):
            malformed = True
        else:
            if not isinstance(parsed, dict) or "ok" not in parsed:
                malformed = True
            else:
                obj = parsed
    if malformed:
        return "malformed"
    if obj.get("ok") is True:
        return "ok"
    err = str(obj.get("error", ""))
    if "MemoryError" in err or "MemoryError" in stderr:
        return "MemoryError"
    return "structured_error"


def _signal_name(rc: int, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    if rc < 0:
        sig = -rc
        mapping = {signal.SIGKILL: "SIGKILL", 24: "SIGXCPU", 31: "SIGSYS"}
        return mapping.get(sig, f"signal{sig}")
    return "none"


def _reason_code(category: str, stdout: str, stderr: str) -> str:  # noqa: PLR0911, PLR0912
    """Derive a coarse reason code from a classified outcome."""
    if category == "ok":
        return "ok"
    if category == "timeout":
        return "timeout"
    if category.startswith("-") or category in ("SIGKILL", "SIGXCPU", "SIGSYS"):
        if "XCPU" in category:
            return "cpu_limit"
        if "KILL" in category:
            return "signal_killed"
        return "signal_killed"
    if category == "MemoryError":
        return "memory_error"
    if category == "malformed":
        return "validation_error"
    if category == "structured_error":
        err = ""
        try:
            parsed = json.loads(stdout.strip().splitlines()[-1])
            err = str(parsed.get("error", ""))
        except (json.JSONDecodeError, ValueError, IndexError):
            err = stderr
        low = (err + " " + stderr).lower()
        if "enforcement failed" in low or "kernel isolation" in low:
            return "sandbox_error"
        if "consent" in low or "permission" in low or "permissionerror" in low:
            return "permission_error"
        if (
            "could not load module" in low
            or "module file not found" in low
            or "importerror" in low
            or "filenotfound" in low
            or "no such file" in low
            or "checksum" in low
            or "tree verification" in low
            or "not found" in low
        ):
            return "module_error"
        if "non-finite" in low or "json" in low or "valueerror" in low or "typeerror" in low:
            # ValueError from consent is already caught above; remaining ValueErrors
            # are treated as validation errors.
            if "consentlevel" not in low and "consent" not in low:
                return "validation_error"
        if "timeout" in low:
            return "timeout"
        if "sigkill" in low or "signal" in low:
            return "signal_killed"
        if "memoryerror" in low:
            return "memory_error"
        return "internal_error"
    return "internal_error"


# Strategies for the worker input.
_bytes_strategy = st.binary(min_size=0, max_size=256)
_jsonish_strategy = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10, 10),
    st.text(max_size=64),
    st.dictionaries(st.text(max_size=8), st.integers(), max_size=4),
)


_nested_value = st.recursive(
    st.one_of(
        st.text(max_size=16),
        st.integers(-5, 5),
        st.floats(allow_nan=False, allow_infinity=True, width=32),
        st.booleans(),
        st.none(),
    ),
    lambda children: st.one_of(
        st.dictionaries(st.text(max_size=6), children, max_size=4),
        st.lists(children, max_size=4),
    ),
    max_leaves=12,
)


@st.composite
def worker_payload(draw: Any) -> bytes:
    # ~20% happy path mixed in with the hostile generator.
    if draw(st.sampled_from(["happy"] + ["hostile"] * 4)) == "happy":
        obj = {
            "restricted": True,
            "isolation": "auto",
            "module_file": HAPPY_APP_PATH,
            "module_name": "happy_app",
            "function": "handle",
            "packet": {
                "intent": draw(st.text(max_size=32)),
                "context": draw(
                    st.dictionaries(st.text(max_size=8), _nested_value, max_size=6)
                ),
                "user_id": draw(st.text(max_size=16)),
            },
            "user_id": draw(st.text(max_size=16)),
            "limits": draw(
                st.sampled_from(
                    [
                        {},
                        {"cpu_seconds": 1, "memory_mb": 64, "max_fds": 32},
                        {"cpu_seconds": 1, "memory_mb": 256, "max_fds": 64},
                    ]
                )
            ),
        }
        # Move user_id out of packet (packet has no user_id field) but keep fuzzing.
        packet = obj["packet"]
        packet.pop("user_id", None)
        return json.dumps(obj, allow_nan=True).encode("utf-8")

    kind = draw(st.integers(0, 4))
    if kind == 0:
        return b""
    if kind == 1:
        return draw(_bytes_strategy)
    if kind == 2:
        text = draw(st.text(max_size=128))
        return text.encode("utf-8", "replace")
    if kind == 3:
        obj = {
            "restricted": True,
            "isolation": "auto",
            "module_file": draw(st.sampled_from(["", "/no/such/file.py", "/no/such/file.py"])),
            "module_name": draw(st.sampled_from(["m", ""])),
            "function": draw(st.sampled_from(["handle", ""])),
            "packet": draw(
                st.one_of(
                    st.just({}),
                    st.fixed_dictionaries(
                        {},
                        optional={
                            "consent_level": st.sampled_from(
                                ["full", "none", "bogus", "super_admin"]
                            ),
                            "intent": st.text(max_size=8),
                        },
                    ),
                    _jsonish_strategy,
                )
            ),
            "user_id": draw(st.sampled_from(["", "u"])),
            "limits": draw(
                st.sampled_from(
                    [
                        {},
                        {"cpu_seconds": 1, "memory_mb": 64, "max_fds": 32},
                        {"cpu_seconds": 1, "memory_mb": 256, "max_fds": 64},
                    ]
                )
            ),
        }
        return json.dumps(obj).encode("utf-8")
    # Non-finite constants (must be rejected, not crash).
    return b'{"restricted": true, "x": NaN, "y": Infinity}'


@FUZZ_SETTINGS
@given(payload=worker_payload())
def test_worker_protocol_always_returns_typed_result(payload: bytes) -> None:
    """F-1: restricted=True worker never crashes/hangs; parent gets typed result."""
    try:
        rc, stdout, stderr, enforcement, timed_out, handshake_ok = _run_worker(payload, timeout=10.0)
    except Exception as exc:  # pragma: no cover - defensive
        pytest.fail(f"worker invocation raised: {exc!r}")

    category = _classify(rc, stdout, stderr, timed_out)
    reason = _reason_code(category, stdout, stderr)
    sig_name = _signal_name(rc, timed_out)
    event(f"result:{category}")
    enforcement_label = enforcement if handshake_ok else "pre_spawn"
    event(f"enforcement:{enforcement_label}")
    event(f"handshake:{'yes' if handshake_ok else 'no'}")
    event(f"signal:{sig_name}")
    event(f"reason:{reason}")

    if timed_out:
        event("result:timeout")
        pytest.fail(f"worker hung on payload={payload[:120]!r}")

    if rc < 0:
        sig = -rc
        if sig == signal.SIGKILL:
            repro = ROOT / "artifacts" / "fuzz_repro_sigkill.bin"
            repro.parent.mkdir(parents=True, exist_ok=True)
            repro.write_bytes(payload)
            pytest.fail(
                f"SIGKILL on payload={payload[:120]!r}; "
                f"saved to {repro}; stderr={stderr[:200]!r}"
            )
        event(f"signal:{sig}")

    if sys.platform == "linux" and handshake_ok:
        # Only assert kernel enforcement when the worker actually entered the
        # restricted block (handshake present). Pre-spawn rejections (invalid
        # JSON, schema errors) never reach isolation and are not a bypass.
        assert enforcement == "kernel", (
            f"enforcement not active: {enforcement!r} payload={payload[:120]!r}"
        )

    assert _is_typed_result(stdout), (
        f"no typed result: rc={rc} stdout={stdout[:200]!r} "
        f"stderr={stderr[:200]!r} payload={payload[:120]!r}"
    )

    # Push the generator toward large inputs / high memory budgets only in the
    # aggressive (discovery) profile. Regression runs stay cheap.
    aggressive = int(os.environ.get("NIOS_FUZZ_MAX_EXAMPLES", "12")) >= 100
    if aggressive:
        mem_score = float(len(payload))
        try:
            obj = json.loads(payload)
            if isinstance(obj, dict):
                limits = obj.get("limits") or {}
                mem_score = max(mem_score, float(limits.get("memory_mb", 0)) * 1024.0)
        except (json.JSONDecodeError, ValueError):
            pass
        target(mem_score)
