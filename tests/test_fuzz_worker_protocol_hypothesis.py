"""Property-based fuzzing of the worker<->parent protocol (Passo 3, F-1).

Oracle: with ``restricted=True``, the worker always emits a single JSON object
describing a typed result (or a clean error). It never crashes with a signal
(notably SIGKILL) and never hangs. Deaths are classified by signal and, when
a SIGKILL occurs, the (shrunk) input is persisted under ``.hypothesis/`` and
also dumped to ``reports/fuzz_repro_sigkill.bin`` for triage.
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
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# Keep the run short enough for the quality gate but still exercise shrinking.
FUZZ_SETTINGS = settings(
    max_examples=int(os.environ.get("NIOS_FUZZ_MAX_EXAMPLES", "12")),
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)


def _run_worker(payload: bytes, timeout: float = 10.0) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Process mode: avoids kernel isolation so the fuzzer runs on any host.
    env["NIOS_DISABLE_KERNEL_ISOLATION"] = "1"
    worker_script = str(SRC / "nios" / "marketplace" / "_sandbox_worker.py")
    with tempfile.TemporaryDirectory() as workdir:
        proc = subprocess.run(  # noqa: S603
            [sys.executable, worker_script],
            input=payload,
            capture_output=True,
            timeout=timeout,
            env=env,
            cwd=workdir,
            check=False,
        )
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    return proc.returncode, stdout, stderr


def _is_typed_result(stdout: str) -> bool:
    stripped = stdout.strip()
    if not stripped:
        return False
    # The worker may emit only one JSON object on stdout.
    last = stripped.splitlines()[-1]
    try:
        obj = json.loads(last)
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(obj, dict) and "ok" in obj


# Strategies for the worker input.
_bytes_strategy = st.binary(min_size=0, max_size=256)
_jsonish_strategy = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10, 10),
    st.text(max_size=64),
    st.dictionaries(st.text(max_size=8), st.integers(), max_size=4),
)


@st.composite
def worker_payload(draw: Any) -> bytes:
    kind = draw(st.integers(0, 4))
    if kind == 0:
        return b""
    if kind == 1:
        return draw(_bytes_strategy)
    if kind == 2:
        # Malformed JSON text.
        text = draw(st.text(max_size=128))
        return text.encode("utf-8", "replace")
    if kind == 3:
        obj = {
            "restricted": True,
            "isolation": draw(st.sampled_from(["auto", "process", None])),
            "module_file": draw(st.sampled_from(["", "/no/such/file.py"])),
            "module_name": draw(st.sampled_from(["m", "", None])),
            "function": draw(st.sampled_from(["handle", "", None])),
            "packet": draw(st.one_of(st.just({}), _jsonish_strategy)),
            "user_id": draw(st.sampled_from(["", "u", None])),
            "limits": draw(
                st.sampled_from(
                    [{}, {"cpu_seconds": 1, "memory_mb": 64, "max_fds": 32}]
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
        rc, stdout, stderr = _run_worker(payload, timeout=10.0)
    except subprocess.TimeoutExpired:
        # A hang is an oracle violation.
        pytest.fail(f"worker hung on payload={payload[:120]!r}")

    if rc < 0:
        sig = -rc
        # SIGKILL (9) is never acceptable: record the minimal input.
        if sig == signal.SIGKILL:
            repro = ROOT / "reports" / "fuzz_repro_sigkill.bin"
            repro.parent.mkdir(parents=True, exist_ok=True)
            repro.write_bytes(payload)
            pytest.fail(
                f"SIGKILL on payload={payload[:120]!r}; "
                f"saved to {repro}; stderr={stderr[:200]!r}"
            )
        # Other signals (e.g. SIGXCPU=24) are recorded but not fatal here.
        # Still require a typed result when stdout is present.
    assert _is_typed_result(stdout), (
        f"no typed result: rc={rc} stdout={stdout[:200]!r} "
        f"stderr={stderr[:200]!r} payload={payload[:120]!r}"
    )
