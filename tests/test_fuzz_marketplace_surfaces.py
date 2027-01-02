"""In-process fuzzing of marketplace surfaces (Passo 3, F-3).

All targets run inside the NIOS process (no subprocess), so 1000 examples
complete in seconds. Results are never written to ``reports/``; when the
``NIOS_FUZZ_WRITE_REPORT`` env var is set, a short JSON summary is written
to ``artifacts/fuzz_report.json``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from nios.marketplace.sdk import ModuleManifest
from nios.marketplace.isolation.tree_verify import (
    TreeVerificationError,
    verify_module_tree,
)
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.marketplace.registry import ModuleRegistry
from nios.types import CognitiveDomain, CognitiveModule, ConsentLevel

ROOT = Path(__file__).resolve().parents[1]
MAX_EXAMPLES = int(os.environ.get("NIOS_FUZZ_MAX_EXAMPLES", "50"))

FUZZ_SETTINGS = settings(
    max_examples=MAX_EXAMPLES,
    deadline=None,
    derandomize=True,
    suppress_health_check=(HealthCheck.too_slow,),
)


# ---------------------------------------------------------------------------
# ModuleManifest
# ---------------------------------------------------------------------------


_manifest_strategy = st.fixed_dictionaries(
    {},
    optional={
        "module_id": st.text(max_size=16),
        "name": st.text(max_size=16),
        "version": st.text(max_size=16),
        "required_consent": st.text(max_size=16),
        "inputs": st.lists(st.text(max_size=8), max_size=4),
        "author": st.text(max_size=16),
        "description": st.text(max_size=16),
        "domain": st.text(max_size=16),
        "entry_point": st.text(max_size=16),
        "requires_sandbox": st.booleans(),
        "dependencies": st.lists(st.text(max_size=8), max_size=4),
        "checksum": st.text(max_size=16),
    },
)


@FUZZ_SETTINGS
@given(data=_manifest_strategy)
def test_manifest_never_crashes(data: dict) -> None:
    try:
        manifest = ModuleManifest.from_dict(data)
    except Exception as exc:  # pragma: no cover - must not happen
        pytest.fail(f"from_dict raised: {exc!r}")
    # validate returns a list of strings, never raises.
    errors = manifest.validate()
    assert isinstance(errors, list)
    # to_dict roundtrips without crash.
    dumped = manifest.to_dict()
    assert isinstance(dumped, dict)
    ModuleManifest.from_dict(dumped)


# ---------------------------------------------------------------------------
# tree_verify
# ---------------------------------------------------------------------------


@FUZZ_SETTINGS
@given(content=st.binary(min_size=1, max_size=64))
def test_tree_verify_intact_approves(content: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "mod"
        root.mkdir()
        (root / "a.py").write_bytes(content)
        checksum = verify_module_tree(root)
        # Re-verifying with the same checksum passes.
        assert verify_module_tree(root, expected_checksum=checksum) == checksum


@FUZZ_SETTINGS
@given(
    content=st.binary(min_size=1, max_size=64),
    flip_index=st.integers(min_value=0, max_value=63),
)
def test_tree_verify_bit_flip_rejects(content: bytes, flip_index: int) -> None:
    if flip_index >= len(content):
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "mod"
        root.mkdir()
        path = root / "a.py"
        path.write_bytes(content)
        checksum = verify_module_tree(root)
        # Flip one byte.
        data = bytearray(content)
        data[flip_index] ^= 0x01
        path.write_bytes(bytes(data))
        with pytest.raises(TreeVerificationError):
            verify_module_tree(root, expected_checksum=checksum)


@FUZZ_SETTINGS
@given(content=st.binary(min_size=1, max_size=64))
def test_tree_verify_extra_file_rejects(content: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "mod"
        root.mkdir()
        (root / "a.py").write_bytes(content)
        checksum = verify_module_tree(root)
        (root / "extra.py").write_bytes(b"x")
        with pytest.raises(TreeVerificationError):
            verify_module_tree(root, expected_checksum=checksum)


@FUZZ_SETTINGS
@given(content=st.binary(min_size=1, max_size=64))
def test_tree_verify_symlink_rejects(content: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "mod"
        root.mkdir()
        (root / "a.py").write_bytes(content)
        # Inject a symlink inside the tree.
        try:
            (root / "link.py").symlink_to(root / "a.py")
        except (OSError, NotImplementedError):
            return
        with pytest.raises(TreeVerificationError):
            verify_module_tree(root)


# ---------------------------------------------------------------------------
# TamperEvidentAuditLog
# ---------------------------------------------------------------------------


@FUZZ_SETTINGS
@given(n=st.integers(min_value=1, max_value=8), idx=st.integers(min_value=0, max_value=7))
def test_audit_tamper_detected(n: int, idx: int) -> None:
    if idx >= n:
        return
    log = TamperEvidentAuditLog()
    for i in range(n):
        log.record("event", {"i": i})
    assert log.verify_chain().valid is True
    log.simulate_tampering(idx, {"i": 9999})
    result = log.verify_chain()
    assert result.valid is False
    assert result.broken_at is not None
    assert result.broken_at <= idx


@FUZZ_SETTINGS
@given(n=st.integers(min_value=2, max_value=8), idx=st.integers(min_value=0, max_value=6))
def test_audit_deletion_detected(n: int, idx: int) -> None:
    if idx >= n - 1:
        return
    log = TamperEvidentAuditLog()
    for i in range(n):
        log.record("event", {"i": i})
    # Delete an entry.
    del log._records[idx]  # type: ignore[attr-defined]
    result = log.verify_chain()
    assert result.valid is False
    assert result.broken_at is not None
    assert result.broken_at <= idx


@FUZZ_SETTINGS
@given(n=st.integers(min_value=2, max_value=8), idx=st.integers(min_value=0, max_value=6))
def test_audit_reorder_detected(n: int, idx: int) -> None:
    if idx >= n - 1:
        return
    log = TamperEvidentAuditLog()
    for i in range(n):
        log.record("event", {"i": i})
    # Swap two adjacent entries.
    log._records[idx], log._records[idx + 1] = (  # type: ignore[attr-defined]
        log._records[idx + 1],
        log._records[idx],
    )
    result = log.verify_chain()
    assert result.valid is False
    assert result.broken_at is not None
    assert result.broken_at <= idx


# ---------------------------------------------------------------------------
# ModuleRegistry roundtrip
# ---------------------------------------------------------------------------


def _make_module(mid: str) -> CognitiveModule:
    return CognitiveModule(
        module_id=mid,
        name=mid,
        version="1.0.0",
        domain=CognitiveDomain.LANGUAGE,
        description="d",
        author="a",
        checksum="abc",
        requires_sandbox=True,
        min_consent=ConsentLevel.READ_ONLY,
        dependencies=[],
        entry_point=f"{mid}:handle",
        installed_at=0.0,
        enabled=True,
    )


_OPS = st.lists(
    st.tuples(
        st.sampled_from(["register", "remove", "get", "list"]),
        st.text(alphabet="ab", min_size=1, max_size=3),
    ),
    min_size=1,
    max_size=20,
)


@FUZZ_SETTINGS
@given(ops=_OPS)
def test_registry_roundtrip_json(ops: list) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        reg_path = Path(tmp) / "registry.json"
        registry = ModuleRegistry(registry_path=str(reg_path))
        installed: set[str] = set()
        for op, raw_mid in ops:
            mid = f"m_{raw_mid}"
            if op == "register":
                if mid not in installed:
                    registry.register_module(_make_module(mid))
                    installed.add(mid)
            elif op == "remove":
                registry.remove_module(mid)
                installed.discard(mid)
            elif op == "get":
                mod = registry.get_module(mid)
                if mid in installed:
                    assert mod is not None
                else:
                    assert mod is None
            elif op == "list":
                ids = {m.module_id for m in registry.list_modules()}
                assert ids == installed
        # Roundtrip via reload.
        registry2 = ModuleRegistry(registry_path=str(reg_path))
        ids2 = {m.module_id for m in registry2.list_modules()}
        assert ids2 == installed


# Write report if requested.
if os.environ.get("NIOS_FUZZ_WRITE_REPORT"):
    try:
        out = ROOT / "artifacts" / "fuzz_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"max_examples": MAX_EXAMPLES, "status": "completed"}, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass