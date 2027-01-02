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


def _run(payload: bytes, timeout: float = 15.0) -> tuple[int, str, str, bool]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform != "linux":
        env["NIOS_DISABLE_KERNEL_ISOLATION"] = "1"
    else:
        env.pop("NIOS_DISABLE_KERNEL_ISOLATION", None)
    worker_script = str(SRC / "nios" / "marketplace" / "_sandbox_worker.py")
    with tempfile.TemporaryDirectory() as workdir:
        # Make fixture modules available under their basenames.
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
            return -1, (exc.stdout or b"").decode("utf-8", "replace"), (exc.stderr or b"").decode("utf-8", "replace"), True
        return (
            proc.returncode,
            proc.stdout.decode("utf-8", "replace"),
            proc.stderr.decode("utf-8", "replace"),
            False,
        )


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
    expected = str(entry["expected"])

    if "sig" in expected.lower() and sys.platform != "linux":
        pytest.skip("signal-based corpus entry requires Linux")

    rc, stdout, stderr, timed_out = _run(payload)
    classified = _classify(rc, stdout, stderr, timed_out)
    assert _matches(classified, expected), (
        f"{entry_path.name}: expected {expected!r}, got {classified!r} "
        f"(rc={rc}, timed_out={timed_out}, stderr={stderr[:200]!r})"
    )
