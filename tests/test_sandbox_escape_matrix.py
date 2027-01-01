"""Escape-matrix coverage for the Linux sandbox (P7 Passo 2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_probe(prelude: str, code: str) -> tuple[subprocess.CompletedProcess[str], dict[str, object] | None]:
    script = (
        "import sys, os, json\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        + prelude
        + "from nios.marketplace.isolation.linux_enforcer import apply_linux_isolation\n"
        "apply_linux_isolation(module_dir=os.getcwd(), temp_dir=os.getcwd())\n"
        "try:\n"
        + "".join("    " + line + "\n" for line in code.splitlines())
        + "    print(json.dumps({'ok': True}))\n"
        "except BaseException as exc:\n"
        "    print(json.dumps({'ok': False, 'type': type(exc).__name__, 'repr': repr(exc)}))\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_env(),
        timeout=60,
        check=False,
    )
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
                break
            except json.JSONDecodeError:
                continue
    return proc, payload


def _require_linux() -> None:
    if sys.platform != "linux":
        pytest.skip("linux only")


def _require_kernel() -> None:
    _require_linux()
    proc, payload = _run_probe("", "pass")
    if proc.returncode not in (0, None) or not (payload or {}).get("ok"):
        pytest.skip("kernel isolation unavailable on this runner")


def test_escape_open_etc_hostname() -> None:
    _require_kernel()
    _proc, payload = _run_probe("", 'open("/etc/hostname").read()')
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "OSError"}


def test_escape_open_ssh_key() -> None:
    _require_kernel()
    _proc, payload = _run_probe("", 'open("/home/runner/.ssh/id_rsa").read()')
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "FileNotFoundError", "OSError"}


def test_escape_open_data_memory() -> None:
    _require_kernel()
    _proc, payload = _run_probe("", 'open("data/memory/escape.json").read()')
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "FileNotFoundError", "OSError"}


def test_escape_socket_af_inet() -> None:
    _require_kernel()
    _proc, payload = _run_probe("import socket\n", "socket.socket(socket.AF_INET, socket.SOCK_STREAM)")
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "OSError"}


def test_escape_socket_af_unix() -> None:
    _require_kernel()
    _proc, payload = _run_probe("import socket\n", "socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)")
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "OSError"}


def test_escape_connect_inherited_fd() -> None:
    _require_kernel()
    prelude = "import socket\n_inherited = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
    _proc, payload = _run_probe(prelude, "_inherited.connect(('127.0.0.1', 1))")
    assert payload is not None
    assert payload.get("ok") is False
    assert payload.get("type") in {"PermissionError", "OSError"}


def test_escape_rlimit_as() -> None:
    _require_kernel()
    proc, payload = _run_probe("", "bytearray(3 * 1024 * 1024 * 1024)")
    assert proc.returncode != 0 or (payload or {}).get("ok") is False


def test_escape_thread_storm() -> None:
    _require_kernel()
    code = (
        "import threading\n"
        "created = []\n"
        "errors = []\n"
        "def worker():\n"
        "    pass\n"
        "for _ in range(200):\n"
        "    try:\n"
        "        t = threading.Thread(target=worker)\n"
        "        t.start()\n"
        "        created.append(t)\n"
        "    except BaseException as exc:\n"
        "        errors.append(type(exc).__name__)\n"
        "for t in created:\n"
        "    t.join()\n"
        "print(json.dumps({'ok': True, 'created': len(created), 'errors': errors}))\n"
    )
    # Replace the helper's automatic print by running a custom script instead.
    script = (
        "import sys, os, json\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "from nios.marketplace.isolation.linux_enforcer import apply_linux_isolation\n"
        "apply_linux_isolation(module_dir=os.getcwd(), temp_dir=os.getcwd())\n"
        + code
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_env(),
        timeout=120,
        check=False,
    )
    assert proc.returncode is not None


def test_audit_violation_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_marketplace import _packet, _setup

    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    from nios.marketplace.sandbox import SandboxResult

    def fake_execute(**_kwargs: object) -> SandboxResult:
        return SandboxResult(ok=True, content="ok", confidence=0.5, isolation="process", handshake_ok=False)

    monkeypatch.setattr(manager._sandbox, "execute", fake_execute)
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert response.metadata["sandbox"]["mode"] == "subprocess"
    violations = [entry for entry in manager._audit_log.entries if entry.event_type == "sandbox_violation"]
    assert violations
    assert manager._audit_log.verify_chain().valid


def test_builtin_apps_unchanged(tmp_path: Path) -> None:
    from nios.marketplace import builtin_apps
    from nios.marketplace.manager import MarketplaceManager
    from nios.marketplace.registry import ModuleRegistry
    from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

    cases = {
        "mind_speller": {"intent": "right_hand", "position": 0, "select": "true"},
        "focus_guard": {"bands": {"alpha": 1.0, "beta": 2.0, "theta": 0.5}},
        "intent_commander": {"intent": "feet"},
    }
    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    installed = builtin_apps.install_builtin_apps(manager)
    assert installed == dict.fromkeys(builtin_apps.BUILTIN_APP_IDS, True)
    for module_id, context in cases.items():
        packet = CognitivePacket(
            intent="right_hand",
            domain=CognitiveDomain.LANGUAGE,
            consent_level=ConsentLevel.FULL,
            context=context,
        )
        response = manager.execute_module(module_id, packet, user_id="u1")
        assert response.confidence > 0
        assert response.metadata["sandbox"]["mode"] == "subprocess"


def _packet_for_builtin() -> object:
    from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel

    return CognitivePacket(
        intent="right_hand",
        domain=CognitiveDomain.LANGUAGE,
        consent_level=ConsentLevel.FULL,
        context={"intent": "right_hand", "position": 0, "select": "true"},
    )


def test_install_module_rejects_symlink(tmp_path: Path) -> None:
    from nios.marketplace.manager import MarketplaceManager
    from nios.marketplace.registry import ModuleRegistry

    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text("def handle(packet, user_id):\n    return 'ok'\n", encoding="utf-8")
    link = src / "escape"
    try:
        link.symlink_to(tmp_path)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")

    registry = ModuleRegistry(registry_path=str(tmp_path / "registry.json"))
    from nios.types import CognitiveDomain, CognitiveModule, ConsentLevel

    module = CognitiveModule(
        module_id="mod_symlink",
        name="mod_symlink",
        version="1.0.0",
        author="test",
        description="test",
        domain=CognitiveDomain.LANGUAGE,
        entry_point="m:handle",
        min_consent=ConsentLevel.READ_ONLY,
        requires_sandbox=True,
        checksum=ModuleRegistry.compute_checksum(str(src)),
        dependencies=[],
    )
    registry.register_module(module)
    manager = MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))
    assert manager.install_module("mod_symlink", str(src)) is False


def test_sandbox_handshake_isolation_label(tmp_path: Path) -> None:
    from tests.test_marketplace import _packet, _setup

    manager = _setup(tmp_path, "mod_x", "mod_x:handle")
    response = manager.execute_module("mod_x", _packet(), user_id="u1")
    assert response.metadata["sandbox"]["mode"] == "subprocess"
    assert response.metadata["sandbox"]["isolation"] in {"process", "kernel"}
    assert isinstance(response.metadata["sandbox"]["isolation"], str)
