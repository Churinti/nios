"""Deterministic replay of the versioned fuzz corpus (F-2).

Walks ``tests/fuzz_corpus/worker_protocol/*.json`` and re-runs each stored
payload against the worker, comparing the observed outcome with the recorded
``expected`` field. No Hypothesis is involved, so this is fast and stable.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORPUS_DIR = ROOT / "tests" / "fuzz_corpus" / "worker_protocol"
FIXTURES_DIR = ROOT / "tests" / "fuzz_fixtures"

REQUIRED_KEYS = {
    "schema_version",
    "payload_b64",
    "hypothesis_seed",
    "found_in_commit",
    "found_by",
    "expected",
    "notes",
}


def _load_entries() -> list[Path]:
    if not CORPUS_DIR.is_dir():
        return []
    return sorted(CORPUS_DIR.glob("*.json"))


def _signal_name(rc: int, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    if rc < 0:
        sig = -rc
        mapping = {signal.SIGKILL: "SIGKILL", 24: "SIGXCPU", 31: "SIGSYS"}
        return mapping.get(sig, f"signal{sig}")
    return "none"


def _reason_code(category: str, stdout: str, stderr: str) -> str:  # noqa: PLR0911, PLR0912
    if category == "ok":
        return "ok"
    if category == "timeout":
        return "timeout"
    if category.startswith("-"):
        if "XCPU" in category.upper() or "XCPU" in category:
            return "cpu_limit"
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
            if "consent" not in low:
                return "validation_error"
        return "internal_error"
    return "internal_error"


def _module_executed(category: str, reason: str) -> bool:
    if category == "ok":
        return True
    if category in ("MemoryError",):
        return True
    if category.startswith("-"):
        return True
    if category == "timeout":
        return True
    return False


def _classify(rc: int, stdout: str, stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "timeout"
    if rc < 0:
        sig = -rc
        mapping = {signal.SIGKILL: "-SIGKILL", 24: "-SIGXCPU", 31: "-SIGSYS"}
        return mapping.get(sig, f"-signal{sig}")
    stripped = stdout.strip()
    if not stripped:
        return "malformed"
    last = stripped.splitlines()[-1]
    malformed = False
    obj: dict[str, Any] = {}
    try:
        parsed = json.loads(last)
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
    return "MemoryError" if "MemoryError" in err else "structured_error"


def _matches(classified: str, expected: str) -> bool:
    c = classified.lower()
    e = expected.lower()
    if c == e:
        return True
    checks = [
        "sigxcpu" in e and c == "-sigxcpu",
        "sigkill" in e and c == "-sigkill",
        "sigsys" in e and c == "-sigsys",
        "timeout" in e and c == "timeout",
        "memoryerror" in e and c == "memoryerror",
        "ok" in e and c == "ok",
        "structured_error" in e and c == "structured_error",
    ]
    return any(checks)


def _run(payload: bytes, timeout: float = 15.0) -> tuple[int, str, str, str, bool]:  # noqa: PLR0912
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform != "linux":
        env["NIOS_DISABLE_KERNEL_ISOLATION"] = "1"
    else:
        env.pop("NIOS_DISABLE_KERNEL_ISOLATION", None)
    worker_script = str(SRC / "nios" / "marketplace" / "_sandbox_worker.py")
    enforcement = "process"
    with tempfile.TemporaryDirectory() as workdir:
        if FIXTURES_DIR.is_dir():
            for src_file in FIXTURES_DIR.iterdir():
                if src_file.is_file():
                    shutil.copy2(src_file, Path(workdir) / src_file.name)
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
            stdout = (exc.stdout or b"").decode("utf-8", "replace")
            stderr = (exc.stderr or b"").decode("utf-8", "replace")
            for line in stderr.splitlines():
                stripped = line.strip()
                if stripped.startswith("NIOS_HANDSHAKE "):
                    try:
                        data = json.loads(stripped[len("NIOS_HANDSHAKE "):])
                        if isinstance(data, dict):
                            enforcement = str(data.get("enforcement", enforcement))
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break
            return -1, stdout, stderr, enforcement, True
        stdout = proc.stdout.decode("utf-8", "replace")
        stderr = proc.stderr.decode("utf-8", "replace")
        for line in stderr.splitlines():
            stripped = line.strip()
            if stripped.startswith("NIOS_HANDSHAKE "):
                try:
                    data = json.loads(stripped[len("NIOS_HANDSHAKE "):])
                    if isinstance(data, dict):
                        enforcement = str(data.get("enforcement", enforcement))
                except (json.JSONDecodeError, ValueError):
                    pass
                break
        return proc.returncode, stdout, stderr, enforcement, False


_entries = _load_entries()


@pytest.mark.parametrize("entry_path", _entries, ids=lambda p: p.stem)
def test_corpus_entry_replay(entry_path: Path) -> None:
    if not _entries:
        pytest.skip("no corpus entries")
    raw_text = entry_path.read_text(encoding="utf-8")
    entry = json.loads(raw_text)
    assert isinstance(entry, dict)
    assert REQUIRED_KEYS.issubset(entry.keys()), f"missing keys: {REQUIRED_KEYS - set(entry.keys())}"
    assert entry["schema_version"] == "1.0"

    payload = base64.b64decode(entry["payload_b64"], validate=True)
    expected = entry["expected"]

    # Normalise expected to dict form.
    if isinstance(expected, str):
        expected = {"outcome": expected}

    outcome_exp = str(expected.get("outcome", ""))
    enforcement_exp = expected.get("enforcement")
    module_executed_exp = expected.get("module_executed")
    reason_exp = expected.get("reason_code")

    if "sig" in outcome_exp.lower() and sys.platform != "linux":
        pytest.skip("signal-based corpus entry requires Linux")

    rc, stdout, stderr, enforcement, timed_out = _run(payload)
    classified = _classify(rc, stdout, stderr, timed_out)
    assert _matches(classified, outcome_exp), (
        f"{entry_path.name}: expected {outcome_exp!r}, got {classified!r} "
        f"(rc={rc}, timed_out={timed_out}, stderr={stderr[:200]!r})"
    )

    # Enforcement check (Linux only).
    if enforcement_exp is not None and sys.platform == "linux":
        assert enforcement == enforcement_exp, (
            f"{entry_path.name}: enforcement expected {enforcement_exp!r}, got {enforcement!r}"
        )

    # module_executed check.
    if module_executed_exp is not None:
        reason = _reason_code(classified, stdout, stderr)
        actual_me = _module_executed(classified, reason)
        assert actual_me == bool(module_executed_exp), (
            f"{entry_path.name}: module_executed expected {module_executed_exp}, got {actual_me}"
        )

    # reason_code check.
    if reason_exp is not None:
        reason = _reason_code(classified, stdout, stderr)
        assert reason == reason_exp, (
            f"{entry_path.name}: reason_code expected {reason_exp!r}, got {reason!r}"
        )