"""Probe Linux isolation capabilities and emit an evidence JSON.

Run on a real Linux host (ubuntu-24.04 recommended). Writes the report to
stdout and, when --output is given, to that file. The evidence file is the
single source of truth for the "kernel isolation" claim: v3.3.1 must not
announce kernel isolation until this script runs on CI and produces a real
evidence JSON with kernel + Landlock ABI.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# Make src importable when run as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from nios.marketplace.isolation.linux_enforcer import (  # noqa: E402
    _arch,
    _landlock_abi_probe,
)
from nios.marketplace.isolation.posture import probe_capabilities  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Linux sandbox isolation capabilities")
    parser.add_argument("--output", type=str, default=None, help="Path to write evidence JSON")
    args = parser.parse_args()

    caps = probe_capabilities()
    git_exe = shutil.which("git")
    try:
        commit_sha = subprocess.check_output(  # noqa: S603
            [git_exe, "rev-parse", "HEAD"], cwd=_ROOT, text=True
        ).strip() if git_exe else os.environ.get("GITHUB_SHA")
    except Exception:
        commit_sha = os.environ.get("GITHUB_SHA")
    evidence = {
        "schema_version": "1.0",
        "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),
        "commit_sha": commit_sha,
        "runner_image": os.environ.get("RUNNER_IMAGE", "ubuntu-24.04"),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "arch_name": platform.machine(),
        "arch_audit_const": _arch(),
        "python": sys.version.split()[0],
        "kernel": platform.release(),
        "arch": _arch(),
        "landlock_abi": _landlock_abi_probe(),
        "capabilities": {
            "has_no_new_privs": caps.has_no_new_privs,
            "has_seccomp_bpf": caps.has_seccomp_bpf,
            "landlock_abi_version": caps.landlock_abi_version,
            "has_rlimits": caps.has_rlimits,
            "supports_strict": caps.supports_strict,
            "warnings": list(caps.warnings),
        },
        "network_isolation": (
            "landlock+seccomp"
            if caps.landlock_abi_version >= 4  # noqa: PLR2004
            else ("seccomp" if caps.has_seccomp_bpf else "none")
        ),
        "label": "kernel" if caps.supports_strict else "process",
    }

    text = json.dumps(evidence, indent=2, allow_nan=False)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
