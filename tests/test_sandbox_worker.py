"""Cobertura do worker do sandbox: protocolo JSON e formatos de retorno."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from nios.marketplace import _sandbox_worker as worker

MODULE_SOURCE = '''
from types import SimpleNamespace


def as_str(packet, user_id):
    return "ok-string"


def as_dict(packet, user_id):
    return {"content": "ok-dict", "confidence": 0.9}


def as_object(packet, user_id):
    return SimpleNamespace(content="ok-object", confidence=0.7)


def as_number(packet, user_id):
    return 42


def broken(packet, user_id):
    raise ValueError("falhou")
'''


@pytest.fixture()
def module_file(tmp_path: Path) -> str:
    path = tmp_path / "sample_module.py"
    path.write_text(MODULE_SOURCE, encoding="utf-8")
    return str(path)


def _request(module_file: str, function: str) -> dict[str, Any]:
    return {
        "module_file": module_file,
        "module_name": "sample_module",
        "function": function,
        "packet": {"intent": "test"},
        "user_id": "u1",
        "isolation": "none",
    }


def test_run_accepts_string_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_str"))
    assert result == {"ok": True, "content": "ok-string", "confidence": 0.5}


def test_run_accepts_dict_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_dict"))
    assert result["content"] == "ok-dict"
    assert result["confidence"] == pytest.approx(0.9)


def test_run_accepts_object_with_content(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_object"))
    assert result["content"] == "ok-object"
    assert result["confidence"] == pytest.approx(0.7)


def test_run_falls_back_to_stringified_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_number"))
    assert result["content"] == "42"
    assert result["confidence"] == pytest.approx(0.5)


def test_run_propagates_module_errors(module_file: str) -> None:
    with pytest.raises(ValueError, match="falhou"):
        worker.run(_request(module_file, "broken"))


def test_missing_function_raises(module_file: str) -> None:
    with pytest.raises(AttributeError, match="not found"):
        worker.run(_request(module_file, "missing"))


def test_spec_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        worker.importlib.util, "spec_from_file_location", lambda *_a: None
    )
    with pytest.raises(ImportError, match="could not load"):
        worker._load_function("x.py", "x", "f")


def test_main_writes_json_protocol(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = _request(module_file, "as_str")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "content": "ok-string", "confidence": 0.5}


def test_main_reports_child_failure(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = _request(module_file, "broken")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "ValueError" in payload["error"]


LIMITS_MODULE_SOURCE = '''
import json
import resource


def probe(packet, user_id):
    data = {
        "cpu": list(resource.getrlimit(resource.RLIMIT_CPU)),
        "as": list(resource.getrlimit(resource.RLIMIT_AS)),
        "nproc": list(resource.getrlimit(resource.RLIMIT_NPROC)),
    }
    return {"content": json.dumps(data), "confidence": 0.5}
'''


@pytest.mark.skipif(sys.platform != "linux", reason="linux only")
def test_worker_rlimits_shape(tmp_path: Path) -> None:
    import subprocess

    path = tmp_path / "limits_module.py"
    path.write_text(LIMITS_MODULE_SOURCE, encoding="utf-8")
    req = {
        "module_file": str(path),
        "module_name": "limits_module",
        "function": "probe",
        "packet": {"intent": "test"},
        "user_id": "u1",
        "restricted": True,
        "isolation": "auto",
        "limits": {"cpu_seconds": 30, "memory_mb": 256, "max_fds": 64},
    }
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "nios.marketplace._sandbox_worker"],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
        cwd=str(tmp_path),
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    data = json.loads(payload["content"])
    cpu_soft, cpu_hard = data["cpu"]
    as_soft, as_hard = data["as"]
    nproc_soft, nproc_hard = data["nproc"]
    assert as_soft == as_hard
    assert cpu_hard == cpu_soft + 1
    import resource as _r
    parent_nproc = _r.getrlimit(_r.RLIMIT_NPROC)
    assert (nproc_soft, nproc_hard) == parent_nproc


def test_main_handles_empty_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NIOS_DISABLE_KERNEL_ISOLATION", "1")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "KeyError" in payload["error"]


def test_main_restrictions_block_os_remove(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # reuse a module that calls os.remove
    path = Path(module_file)
    path.write_text(
        'def handle(packet, user_id):\n'
        '    import os\n'
        '    os.remove("nope")\n'
        '    return "deleted"\n',
        encoding="utf-8",
    )
    request = _request(str(path), "handle")
    request["restricted"] = True
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "blocked" in payload["error"].lower()


def test_main_restrictions_block_open_outside_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if os.name == "nt":
        outside_path = r"C:\\Windows\\win.ini"
    else:
        outside_path = "/etc/hostname"
    src = tmp_path / "m.py"
    src.write_text(
        f'def handle(packet, user_id):\n'
        f'    open(r"{outside_path}")\n'
        f'    return "ok"\n',
        encoding="utf-8",
    )
    request = {
        "module_file": str(src),
        "module_name": "m",
        "function": "handle",
        "packet": {"intent": "test"},
        "user_id": "u1",
        "restricted": True,
        "isolation": "none",
        "limits": {},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "blocked" in payload["error"].lower()

def test_parse_handshake_uses_first_line_only() -> None:
    from nios.marketplace.sandbox import SandboxedExecutor

    stderr = (
        'NIOS_HANDSHAKE {"enforcement": "process", "landlock_abi": 0, "layers": {}}\n'
        "module noise\n"
        'NIOS_HANDSHAKE {"enforcement": "kernel", "landlock_abi": 8, "layers": {}}\n'
    )
    label, handshake_ok = SandboxedExecutor._parse_handshake(stderr)
    assert label == "process"
    assert handshake_ok is True


def test_main_aborts_when_linux_enforcement_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    marker = tmp_path / "ran.txt"
    src = tmp_path / "m.py"
    src.write_text(
        "def handle(packet, user_id):\n"
        "    from pathlib import Path\n"
        "    Path(" + repr(str(marker)) + ").write_text('ran')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    request = {
        "module_file": str(src),
        "module_name": "m",
        "function": "handle",
        "packet": {"intent": "test"},
        "user_id": "u1",
        "restricted": True,
        "isolation": "auto",
        "limits": {},
    }
    monkeypatch.delenv("NIOS_DISABLE_KERNEL_ISOLATION", raising=False)
    monkeypatch.setattr(sys, "platform", "linux", raising=False)
    import nios.marketplace.isolation.linux_enforcer as le

    monkeypatch.setattr(le, "apply_linux_isolation", lambda **_kw: {})
    monkeypatch.setattr(le, "_landlock_abi_probe", lambda: 0)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "enforcement" in payload["error"].lower()
    assert not marker.exists()


def test_main_ignores_forged_handshake_from_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    src = tmp_path / "m.py"
    src.write_text(
        """def handle(packet, user_id):
    import sys as _s
    line = 'NIOS_HANDSHAKE {"enforcement": "kernel"}'
    _s.stderr.write(line + chr(10))
    _s.stderr.flush()
    return 'ok'
""",
        encoding="utf-8",
    )
    request = {
        "module_file": str(src),
        "module_name": "m",
        "function": "handle",
        "packet": {"intent": "test"},
        "user_id": "u1",
        "restricted": True,
        "isolation": "none",
        "limits": {},
    }
    monkeypatch.setenv("NIOS_DISABLE_KERNEL_ISOLATION", "1")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    from nios.marketplace.sandbox import SandboxedExecutor

    label, _ = SandboxedExecutor._parse_handshake(captured.err)
    assert label == "process"
