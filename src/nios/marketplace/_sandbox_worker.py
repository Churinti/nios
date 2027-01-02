# ruff: noqa: TRY003, TRY301
"""Sandbox worker: executes a third-party module inside an isolated process.

Reads one JSON request from stdin and writes one JSON response to stdout.
Anything the module itself prints is redirected to stderr so it cannot corrupt
the protocol.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

# Make the project importable even under ``python -I`` (isolated mode), which
# ignores PYTHONPATH and the user's site-packages.
_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)  # pragma: no cover

# Register lightweight package stubs so the child imports only the sandbox
# pieces it needs. Importing the full ``nios`` package pulls torch/scipy and
# can exceed the default 5s sandbox timeout on slow machines.
_NIOS_DIR = Path(_SRC_ROOT) / "nios"
for _package_name, _package_dir in (
    ("nios", _NIOS_DIR),
    ("nios.marketplace", _NIOS_DIR / "marketplace"),
):
    if _package_name not in sys.modules:
        _stub = types.ModuleType(_package_name)
        _stub.__path__ = [str(_package_dir)]
        sys.modules[_package_name] = _stub

# dict_to_packet is imported lazily inside run() so worker startup does not
# pull the heavy nios package for the common failure paths.

# Load the (lightweight, stdlib-only) packet type before restrictions and
# kernel isolation are applied, so the import is not blocked later.
try:
    from nios.types import (
        CognitiveDomain as _CognitiveDomain,
    )
    from nios.types import (
        CognitivePacket as _CognitivePacket,
    )
    from nios.types import (
        ConsentLevel as _ConsentLevel,
    )
    from nios.types import (
        ExecutionTarget as _ExecutionTarget,
    )
except ImportError:  # pragma: no cover - fallback for dev envs with user-site deps
    import site as _site  # pragma: no cover

    for _candidate in (  # pragma: no cover
        _site.getusersitepackages(),  # pragma: no cover
        os.path.join(sys.prefix, "Lib", "site-packages"),  # pragma: no cover
    ):  # pragma: no cover
        if (  # pragma: no cover
            _candidate  # pragma: no cover
            and os.path.isdir(_candidate)  # pragma: no cover
            and _candidate not in sys.path  # pragma: no cover
        ):  # pragma: no cover
            sys.path.append(_candidate)  # pragma: no cover
    from nios.types import (  # pragma: no cover
        CognitiveDomain as _CognitiveDomain,  # pragma: no cover
    )
    from nios.types import (
        CognitivePacket as _CognitivePacket,  # pragma: no cover
    )
    from nios.types import (
        ConsentLevel as _ConsentLevel,  # pragma: no cover
    )
    from nios.types import (
        ExecutionTarget as _ExecutionTarget,  # pragma: no cover
    )


_DENIED_MODULES = frozenset(
    {
        "socket",
        "subprocess",
        "ctypes",
        "cffi",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "multiprocessing",
        "concurrent",
        "webbrowser",
        "code",
        "codeop",
    }
)


class _DenyFinder:
    """Import hook that blocks dangerous top-level modules."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        # Only enforce while restrictions are active; stay inert otherwise so
        # the hook does not leak into later imports in the same process.
        if not _restrictions_active:
            return None
        top = fullname.split(".", 1)[0]
        if top in _DENIED_MODULES:
            raise ImportError(  # pragma: no cover
                f"import of '{fullname}' is blocked by sandbox"  # pragma: no cover
            )  # pragma: no cover


# State for the PEP 578 audit hook.
_loading: bool = False
_restrictions_active: bool = False
_audit_allowed_roots: tuple[str, ...] = ()
_original_os_funcs: dict[str, Any] = {}
_original_shutil_funcs: dict[str, Any] = {}

_BLOCKED_AUDIT_EVENTS = frozenset(
    {
        "socket.connect",
        "subprocess.Popen",
        "ctypes.dlopen",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.removedirs",
        "os.rename",
        "os.replace",
    }
)


def _apply_limits(limits: dict[str, Any]) -> None:  # pragma: no cover
    resource: Any = None  # pragma: no cover
    try:  # pragma: no cover
        import resource as _resource  # noqa: PLC0415  # pragma: no cover

        resource = _resource  # pragma: no cover
    except ImportError:  # pragma: no cover
        return  # platform without rlimit (e.g. Windows)  # pragma: no cover
    cpu = limits.get("cpu_seconds")  # pragma: no cover
    if cpu:  # pragma: no cover
        try:  # pragma: no cover
            # soft=cpu, hard=cpu+1 so the kernel sends SIGXCPU before SIGKILL.
            resource.setrlimit(resource.RLIMIT_CPU, (int(cpu), int(cpu) + 1))  # pragma: no cover
        except (ValueError, OSError):  # pragma: no cover
            pass  # pragma: no cover
    mem_mb = limits.get("memory_mb")  # pragma: no cover
    if mem_mb:  # pragma: no cover
        mem_bytes = int(mem_mb) * 1024 * 1024  # pragma: no cover
        try:  # pragma: no cover
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))  # pragma: no cover
        except (ValueError, OSError):  # pragma: no cover
            pass  # pragma: no cover
    nofile = limits.get("max_fds")  # pragma: no cover
    if nofile:  # pragma: no cover
        try:  # pragma: no cover
            resource.setrlimit(  # pragma: no cover
                resource.RLIMIT_NOFILE, (int(nofile), int(nofile))
            )
        except (ValueError, OSError):  # pragma: no cover
            pass  # pragma: no cover


def _install_restrictions(request: dict[str, Any] | None = None) -> None:
    global _audit_allowed_roots, _restrictions_active  # noqa: PLW0603
    if not any(isinstance(finder, _DenyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _DenyFinder())

    # Purge any already-cached dangerous modules so re-import is blocked.
    for name in list(sys.modules):
        top = name.split(".", 1)[0]
        if top in _DENIED_MODULES:
            del sys.modules[name]

    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    def _blocked(*args: Any, **kwargs: Any) -> None:
        raise PermissionError("operation blocked by sandbox")  # pragma: no cover

    # Save originals so restrictions can be restored (e.g. in tests).
    for name in (
        "system",
        "popen",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "kill",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "makedirs",
        "mkdir",
        "symlink",
        "link",
        "mkfifo",
    ):
        if hasattr(os, name) and name not in _original_os_funcs:
            _original_os_funcs[name] = getattr(os, name)
    for name in ("rmtree", "move", "copy", "copy2", "copytree"):
        if hasattr(shutil, name) and name not in _original_shutil_funcs:
            _original_shutil_funcs[name] = getattr(shutil, name)

    for name in (
        "system",
        "popen",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "kill",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "makedirs",
        "mkdir",
        "symlink",
        "link",
        "mkfifo",
    ):
        if hasattr(os, name):
            setattr(os, name, _blocked)

    for name in ("rmtree", "move", "copy", "copy2", "copytree"):
        if hasattr(shutil, name):
            setattr(shutil, name, _blocked)

    # PEP 578 audit hook: single choke point covering os.remove (incl.
    # os.unlink / pathlib.Path.unlink), socket.connect, subprocess.Popen,
    # ctypes.dlopen and open() outside the allowed roots.
    roots: list[str] = [os.getcwd(), sys.prefix, tempfile.gettempdir(), _SRC_ROOT]
    if request and request.get("module_file"):
        roots.append(str(Path(request["module_file"]).resolve().parent))
    _audit_allowed_roots = tuple(os.path.abspath(r) for r in roots)
    global _restrictions_active  # noqa: PLW0603
    _restrictions_active = True

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:  # pragma: no cover
        if not _restrictions_active:  # pragma: no cover
            return  # pragma: no cover
        if event in _BLOCKED_AUDIT_EVENTS:  # pragma: no cover
            raise PermissionError("operation blocked by sandbox")  # pragma: no cover
        if event == "open":  # pragma: no cover
            if _loading:  # pragma: no cover
                return  # pragma: no cover
            try:  # pragma: no cover
                path = args[0]  # pragma: no cover
            except (IndexError, TypeError):  # pragma: no cover
                return  # pragma: no cover
            if isinstance(path, bytes):  # pragma: no cover
                raise PermissionError("operation blocked by sandbox")  # pragma: no cover
            if not isinstance(path, (str, os.PathLike)):  # pragma: no cover
                return  # pragma: no cover
            try:  # pragma: no cover
                resolved = os.path.abspath(os.fspath(path))  # pragma: no cover
            except (TypeError, ValueError):  # pragma: no cover
                return  # pragma: no cover
            for root in _audit_allowed_roots:  # pragma: no cover
                if resolved == root or resolved.startswith(root + os.sep):  # pragma: no cover
                    return  # pragma: no cover
            raise PermissionError("operation blocked by sandbox")  # pragma: no cover

    sys.addaudithook(_audit_hook)


def _restore_restrictions() -> None:
    """Undo the os/shutil monkeypatching done by ``_install_restrictions``."""
    global _restrictions_active  # noqa: PLW0603
    _restrictions_active = False
    import os as _os  # noqa: PLC0415
    import shutil as _shutil  # noqa: PLC0415

    for name, func in _original_os_funcs.items():
        if hasattr(_os, name):
            setattr(_os, name, func)
    for name, func in _original_shutil_funcs.items():
        if hasattr(_shutil, name):
            setattr(_shutil, name, func)


def _load_function(module_file: str, module_name: str, function_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    if spec is None or spec.loader is None:
        msg = f"could not load module file {module_file}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, function_name, None)
    if func is None:
        msg = f"function {function_name} not found in {module_name}"
        raise AttributeError(msg)
    return func


def _dict_to_packet(data: dict[str, Any]) -> Any:
    """Rebuild a cognitive packet without importing the heavy sandbox module.

    The types were imported at startup (before restrictions/landlock), so
    this stays cheap and unblocked.
    """
    import time as _time  # noqa: PLC0415

    return _CognitivePacket(
        intent=data.get("intent", ""),
        context=data.get("context", {}),
        confidence=data.get("confidence", 0.0),
        priority=data.get("priority", 5),
        attention_weight=data.get("attention_weight", 1.0),
        emotional_weight=data.get("emotional_weight", 0.0),
        source=data.get("source", ""),
        destination=data.get("destination", ""),
        domain=_CognitiveDomain(data.get("domain", "language")),
        execution_target=_ExecutionTarget(data.get("execution_target", "local_slm")),
        timestamp=data.get("timestamp", _time.time()),
        ttl_seconds=data.get("ttl_seconds", 30.0),
        metadata=data.get("metadata", {}),
        consent_level=_ConsentLevel(data.get("consent_level", "full")),
    )


def run(request: dict[str, Any]) -> dict[str, Any]:
    global _loading  # noqa: PLW0603
    _loading = True
    try:
        func = _load_function(
            request["module_file"], request["module_name"], request["function"]
        )
    finally:
        _loading = False
    packet = _dict_to_packet(request.get("packet", {}))
    result = func(packet, request.get("user_id", ""))
    if isinstance(result, str):
        return {"ok": True, "content": result, "confidence": 0.5}
    if isinstance(result, dict):
        return {
            "ok": True,
            "content": str(result.get("content", "")),
            "confidence": float(result.get("confidence", 0.5)),
        }
    content = getattr(result, "content", None)
    if content is not None:
        return {
            "ok": True,
            "content": str(content),
            "confidence": float(getattr(result, "confidence", 0.5)),
        }
    return {"ok": True, "content": str(result), "confidence": 0.5}


def main() -> None:  # noqa: PLR0915, PLR0912
    protocol_out = sys.stdout
    sys.stdout = sys.stderr  # module prints must not corrupt the protocol
    try:
        raw = sys.stdin.read()
        def _reject_constant(value: object) -> None:
            raise ValueError("non-finite JSON constant")
        request = json.loads(raw, parse_constant=_reject_constant) if raw.strip() else {}
        restricted = bool(request.get("restricted", True))
        enforcement = "process"
        abi = 0
        isolation_layers: dict[str, bool] = {}
        if restricted:
            # Cache the default temp dir *before* applying rlimits, so the
            # writability probe is not subject to RLIMIT_AS/RLIMIT_NOFILE.
            import tempfile as _tempfile  # noqa: PLC0415

            _tempfile.gettempdir()
            isolation = request.get("isolation", "auto")
            linux_isolated = False
            abi = 0
            if (
                isolation in ("auto", "linux")
                and sys.platform == "linux"
                and not os.environ.get("NIOS_DISABLE_KERNEL_ISOLATION")
            ):
                try:
                    from nios.marketplace.isolation.linux_enforcer import (  # noqa: PLC0415
                        _landlock_abi_probe,
                        apply_linux_isolation,
                    )

                    _module_file = request.get("module_file", "")
                    _module_dir = (
                        str(Path(_module_file).resolve().parent)
                        if _module_file
                        else os.getcwd()
                    )
                    _limits = request.get("limits") or {}
                    _cpu = int(_limits.get("cpu_seconds") or 30)
                    _mem_mb = int(_limits.get("memory_mb") or 2048)
                    isolation_layers = apply_linux_isolation(
                        module_dir=_module_dir,
                        temp_dir=os.getcwd(),
                        cpu_seconds=_cpu,
                        as_bytes=_mem_mb * 1024 * 1024,
                    )
                    linux_isolated = bool(isolation_layers) and all(
                        isolation_layers.values()
                    )
                    abi = _landlock_abi_probe()
                except Exception:  # pragma: no cover
                    linux_isolated = False  # pragma: no cover
                    isolation_layers = {}  # pragma: no cover
            enforcement_failed = False
            if (
                isolation in ("auto", "linux")
                and sys.platform == "linux"
                and not os.environ.get("NIOS_DISABLE_KERNEL_ISOLATION")
                and not linux_isolated
            ):
                enforcement_failed = True
            if enforcement_failed:
                # Fail closed: do not import or run the module.
                protocol_out.write(
                    json.dumps(
                        {
                            "ok": False,
                            "error": "sandbox enforcement failed: kernel isolation unavailable",
                        },
                        allow_nan=False,
                    )
                )
                protocol_out.flush()
                return
            if linux_isolated:
                enforcement = "kernel"
            else:
                enforcement = "process"
                if not linux_isolated:
                    _apply_limits(request.get("limits", {}) or {})
            _install_restrictions(request)
        try:
            sys.stderr.write(
                "NIOS_HANDSHAKE "
                + json.dumps(
                    {
                        "enforcement": enforcement,
                        "landlock_abi": int(abi),
                        "layers": isolation_layers,
                    }
                )
                + "\n"
            )
            sys.stderr.flush()
        except (OSError, ValueError):  # pragma: no cover
            pass  # pragma: no cover
        try:
            payload = run(request)
        except BaseException as exc:  # report every child failure back to the parent
            payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if restricted:
                _restore_restrictions()
    except BaseException as exc:  # pragma: no cover
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}  # pragma: no cover
    protocol_out.write(json.dumps(payload, allow_nan=False))
    protocol_out.flush()


if __name__ == "__main__":  # pragma: no cover
    main()  # pragma: no cover
