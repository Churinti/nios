"""Fuzz the worker<->parent protocol of the marketplace sandbox (Passo 3).

Feeds random and malformed inputs to ``_sandbox_worker`` and checks that it
always answers with a single JSON object (or a clean error) instead of
crashing or hanging. Run with::

    PYTHONPATH=src python scripts/fuzz_worker_protocol.py [--iterations N]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import string
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

KIND_EMPTY = 0
KIND_RANDOM_BYTES = 1
KIND_MALFORMED_JSON = 2
KIND_VALID_JSON = 3
KIND_NONFINITE = 4
KIND_HUGE = 5
N_KINDS = 6
REPRO_LIMIT = 10


def _run_worker(payload: bytes, timeout: float = 10.0) -> tuple[int, str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = SRC
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NIOS_DISABLE_KERNEL_ISOLATION"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "nios.marketplace._sandbox_worker"],
            input=payload,
            capture_output=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace")
        return -1, out, "TIMEOUT"
    stdout = proc.stdout.decode("utf-8", "replace")
    stderr = proc.stderr.decode("utf-8", "replace")
    return proc.returncode, stdout, stderr


def _random_payload(rng: random.Random) -> bytes:
    kind = rng.randrange(N_KINDS)
    if kind == KIND_EMPTY:
        return b""
    if kind == KIND_RANDOM_BYTES:
        return os.urandom(rng.randrange(0, 256))
    if kind == KIND_MALFORMED_JSON:
        text = "".join(rng.choice(string.printable) for _ in range(rng.randrange(0, 200)))
        return text.encode("utf-8", "replace")
    if kind == KIND_VALID_JSON:
        obj = {
            "restricted": False,
            "isolation": rng.choice(["auto", "linux", "process", None, 42]),
            "module_file": rng.choice(["", "/no/such/file.py", "x"]),
            "module_name": rng.choice(["m", "", None]),
            "function": rng.choice(["handle", "", None]),
            "packet": rng.choice([{}, {"a": 1}, None, "x"]),
            "user_id": rng.choice(["", "u", None]),
            "limits": {},
        }
        return json.dumps(obj).encode("utf-8")
    if kind == KIND_NONFINITE:
        return b'{"restricted": false, "x": NaN, "y": Infinity}'
    # Huge input.
    return b'{"restricted": false, "blob": "' + b"A" * 100000 + b'"}'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    failures = 0
    for i in range(args.iterations):
        payload = _random_payload(rng)
        rc, stdout, stderr = _run_worker(payload)
        ok = True
        reason = ""
        if rc == -1:
            ok = False
            reason = "timeout"
        else:
            stripped = stdout.strip()
            if stripped:
                try:
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        ok = False
                        reason = "non-object JSON"
                except json.JSONDecodeError:
                    ok = False
                    reason = "invalid JSON on stdout"
            else:
                ok = False
                reason = "empty stdout"
        if not ok:
            failures += 1
            short_payload = payload[:200]
            short_stderr = stderr[:200]
            print(
                f"[{i}] FAIL rc={rc} reason={reason} "
                f"payload={short_payload!r} stderr={short_stderr!r}"
            )
            rep = os.path.join(tempfile.gettempdir(), f"fuzz_repro_{i}.bin")
            try:
                with open(rep, "wb") as fh:
                    fh.write(payload)
            except OSError:
                pass
            if failures > REPRO_LIMIT:
                break
    print(f"done: {args.iterations} iterations, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
