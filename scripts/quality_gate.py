"""Gate único de qualidade do NIOS (v2.11).

Roda, em sequência:

1. contrato de versionamento/estrutura dos relatórios científicos contra
   ``reports/quality_baseline.json`` (acurácia e kappa não podem cair abaixo
   do mínimo aceitável);
2. ``pytest`` com cobertura mínima;
3. ``ruff check`` em ``src/``, ``tests/`` e ``scripts/``;
4. ``mypy src/`` (opcional: ``--skip-static`` pula ruff/mypy).

Uso:
    python scripts/quality_gate.py
    python scripts/quality_gate.py --skip-static
    python scripts/quality_gate.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "reports" / "quality_baseline.json"
DEFAULT_MIN_COVERAGE = 93.5

# Per-module coverage floors (AC-H21).
MODULE_COVERAGE_FLOORS: dict[str, float] = {
    "src/nios/neurorights/consent_manager.py": 95.0,
    "src/nios/explainability/methods.py": 90.0,
    "src/nios/benchmark/harness.py": 90.0,
    "src/nios/coadaptation/errp_detector.py": 95.0,
    "src/nios/coadaptation/guardrails.py": 95.0,
    "src/nios/coadaptation/engine.py": 95.0,
    "src/nios/digital_twin/generator.py": 90.0,
    "src/nios/digital_twin/metrics.py": 95.0,
    "src/nios/digital_twin/profile.py": 95.0,
    "src/nios/marketplace/sandbox.py": 80.0,
    "src/nios/marketplace/isolation/tree_verify.py": 90.0,
    "src/nios/marketplace/isolation/posture.py": 90.0,
}


def compare_reports(
    baseline: dict[str, Any], reports: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compara métricas atuais com os pisos do baseline.

    Cada chave de ``baseline["metrics"]`` descreve um valor em JSON:
    ``{"path": ..., "field": "summary.after.mean_accuracy", "min": 0.6}``.
    ``field`` aceita caminho por pontos ou lista de chaves.
    """
    results: list[dict[str, Any]] = []
    for name, spec in baseline.get("metrics", {}).items():
        path = str(spec["path"])
        payload = reports.get(path)
        field = spec.get("field")
        minimum = float(spec.get("min", 0.0))
        maximum = spec.get("max")
        actual: Any = None
        if payload is not None and field is not None:
            actual = _dig(payload, field)
        numeric = isinstance(actual, (int, float)) and not isinstance(actual, bool)
        if maximum is not None:
            # Pisos "exatos zero" (Frente 13): falha se o valor for maior que 0.
            ok = numeric and float(actual) <= float(maximum)
        else:
            ok = numeric and float(actual) >= minimum
        results.append(
            {
                "metric": name,
                "path": path,
                "field": field,
                "minimum": minimum,
                "actual": None if actual is None else round(float(actual), 6),
                "ok": bool(ok),
            }
        )
    return results


def _dig(payload: dict[str, Any], field: Any) -> Any:
    if isinstance(field, (list, tuple)):
        keys = list(field)
    else:
        keys = [part for part in str(field).split(".") if part]
    current: Any = payload
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


def load_reports(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for spec in baseline.get("metrics", {}).values():
        path = str(spec["path"])
        if path in reports:
            continue
        file_path = ROOT / path
        if not file_path.is_file():
            reports[path] = {}
            continue
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        reports[path] = payload if isinstance(payload, dict) else {}
    return reports


def _run_command(
    command: Sequence[str], *, extra_env: dict[str, str] | None = None
) -> dict[str, Any]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(  # noqa: S603 - comandos fixos definidos neste script
        list(command),
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-8:]
    return {
        "command": " ".join(command),
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "tail": tail,
    }


def _check_module_floors() -> dict[str, Any]:
    """Verify per-module coverage floors (AC-H21)."""
    cov_path = ROOT / "coverage.json"
    if not cov_path.is_file():
        return {
            "command": "module-coverage-floors",
            "returncode": 1,
            "ok": False,
            "tail": ["coverage.json not found"],
        }
    try:
        payload = json.loads(cov_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "command": "module-coverage-floors",
            "returncode": 1,
            "ok": False,
            "tail": ["coverage.json unreadable"],
        }
    files = payload.get("files", {}) if isinstance(payload, dict) else {}
    failures: list[str] = []
    for path, floor in MODULE_COVERAGE_FLOORS.items():
        # coverage.json keys may use forward slashes with src/ prefix.
        key = None
        for k in files:
            if k.replace("\\", "/").endswith(path):
                key = k
                break
        pct = 0.0
        if key is not None:
            pct = float(files[key].get("summary", {}).get("percent_covered", 0.0))
        if pct < floor:
            failures.append(f"{path}: {pct:.2f}% < {floor}%")
    ok = len(failures) == 0
    return {
        "command": "module-coverage-floors",
        "returncode": 0 if ok else 1,
        "ok": ok,
        "tail": failures if failures else ["all module floors met"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate de qualidade do NIOS")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    baseline_path = Path(args.baseline)
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.is_file()
        else {"metrics": {}}
    )
    reports = load_reports(baseline)
    metrics = compare_reports(baseline, reports)

    commands: list[dict[str, Any]] = []
    env_note = f"PYTHONPATH={ROOT / 'src'}"
    commands.append(
        _run_command(
            [sys.executable, "scripts/validate_paired_reports.py"],
            extra_env={"PYTHONPATH": str(ROOT / "src")},
        )
    )
    commands.append(
        _run_command(
            [sys.executable, "scripts/sync_whitepaper_tables.py", "--check"],
            extra_env={"PYTHONPATH": str(ROOT / "src")},
        )
    )
    commands.append(
        _run_command(
            [sys.executable, "scripts/build_paper.py", "--check-sync"],
            extra_env={"PYTHONPATH": str(ROOT / "src")},
        )
    )
    commands.append(
        _run_command(
            [sys.executable, "scripts/build_paper.py", "--determinism-check"],
            extra_env={"PYTHONPATH": str(ROOT / "src")},
        )
    )
    if not args.skip_tests:
        commands.append(
            _run_command(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--cov=src/nios",
                    "--cov-report=json:coverage.json",
                    f"--cov-fail-under={args.min_coverage:g}",
                ]
            )
        )
        # Per-module floors (AC-H21).
        floor_result = _check_module_floors()
        commands.append(floor_result)
    if not args.skip_static:
        commands.append(
            _run_command(
                [
                    sys.executable,
                    "-m",
                    "ruff",
                    "check",
                    "src",
                    "tests",
                    "scripts",
                    "dashboard.py",
                ]
            )
        )
        commands.append(_run_command([sys.executable, "-m", "mypy", "src"]))

    ok = all(item["ok"] for item in metrics) and all(item["ok"] for item in commands)
    payload = {
        "ok": ok,
        "env": env_note,
        "min_coverage": args.min_coverage,
        "metrics": metrics,
        "commands": commands,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("NIOS quality gate")
        for metric in metrics:
            status = "ok" if metric["ok"] else "FAIL"
            print(
                f"  [{status}] {metric['metric']}: actual={metric['actual']} "
                f">= min={metric['minimum']} ({metric['path']})"
            )
        for item in commands:
            status = "ok" if item["ok"] else "FAIL"
            print(f"  [{status}] {item['command']} (exit {item['returncode']})")
            if not item["ok"]:
                for line in item.get("tail", []):
                    print(f"      | {line}")
        print(f"  result: {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
