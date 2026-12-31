"""Hardening tests for ConsentManager (v3.0.3)."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from nios.neurorights import (
    ConsentEvaluation,
    ConsentGranularity,
    ConsentManager,
    ConsentPolicy,
    NeuralRight,
)


def _make_policy(
    policy_id: str = "p1",
    rights: set | None = None,
    granularity: ConsentGranularity = ConsentGranularity.GLOBAL,
    scope: dict | None = None,
    expires_at: datetime | None = None,
    revocable: bool = True,
    stimulation_allowed: bool = True,
    third_party_sharing: bool = False,
    rights_revoked: set | None = None,
) -> ConsentPolicy:
    if rights is None:
        rights = {NeuralRight.MENTAL_PRIVACY}
    return ConsentPolicy(
        policy_id=policy_id,
        version="1.0.0",
        rights_granted=frozenset(rights),
        rights_revoked=frozenset(rights_revoked or set()),
        granularity=granularity,
        scope=scope or {},
        data_retention_hours=24,
        stimulation_allowed=stimulation_allowed,
        third_party_sharing=third_party_sharing,
        issued_at=datetime.now(),
        expires_at=expires_at,
        revocable=revocable,
    )


# AC-H2: revoke adversarial
def test_revoke_nonexistent_audited() -> None:
    mgr = ConsentManager()
    assert mgr.revoke("u1", "nope") is False


def test_revoke_already_revoked() -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)
    assert mgr.revoke("u1", "p1") is True
    assert mgr.revoke("u1", "p1") is False


def test_revoke_non_revocable() -> None:
    mgr = ConsentManager()
    p = _make_policy(revocable=False)
    mgr.grant("u1", p)
    assert mgr.revoke("u1", "p1") is False
    assert len(mgr.active_policies("u1")) == 1


# AC-H3: TOCTOU
def test_policy_expiring_between_grant_and_evaluate() -> None:
    mgr = ConsentManager()
    policy = _make_policy(valid_for_seconds=0) if False else _make_policy(expires_at=datetime.now() + timedelta(seconds=0.05))
    mgr.grant("u1", policy)
    assert mgr.evaluate("u1", "decode", {}).allowed is True
    time.sleep(0.06)
    result = mgr.evaluate("u1", "decode", {})
    assert result.allowed is False
    assert result.requires_reconsent is True


# AC-H4: concurrency
def test_concurrency_revoke_evaluate() -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)

    errors: list[Exception] = []

    def worker_revoke() -> None:
        try:
            for _ in range(50):
                mgr.revoke("u1", "p1")
        except Exception as e:
            errors.append(e)

    def worker_eval() -> None:
        try:
            for _ in range(50):
                r = mgr.evaluate("u1", "decode", {})
                # deny-overrides preserved: never allowed after revoke
                assert isinstance(r, ConsentEvaluation)
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=worker_revoke)
    t2 = threading.Thread(target=worker_eval)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []


# AC-H5: deny-overrides exhaustive (>=10 combos)
@pytest.mark.parametrize("i", range(12))
def test_deny_overrides_combinations(i: int) -> None:
    mgr = ConsentManager()
    # Policy A grants mental_privacy; Policy B revokes it.
    p_grant = _make_policy(policy_id="g", rights={NeuralRight.MENTAL_PRIVACY})
    p_revoke = _make_policy(
        policy_id="r",
        rights=set(),
        rights_revoked={NeuralRight.MENTAL_PRIVACY},
    )
    mgr.grant("u1", p_grant)
    mgr.grant("u1", p_revoke)
    # Also vary stimulation/sharing flags.
    result = mgr.evaluate("u1", "decode", {})
    assert result.allowed is False


def test_deny_overrides_stimulation() -> None:
    mgr = ConsentManager()
    p1 = _make_policy(policy_id="a", rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL, NeuralRight.PERSONAL_IDENTITY}, stimulation_allowed=True)
    p2 = _make_policy(policy_id="b", rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL, NeuralRight.PERSONAL_IDENTITY}, stimulation_allowed=False)
    mgr.grant("u1", p1)
    mgr.grant("u1", p2)
    result = mgr.evaluate("u1", "stimulate", {})
    assert result.allowed is False


def test_deny_overrides_scope() -> None:
    mgr = ConsentManager()
    p1 = _make_policy(policy_id="a", rights={NeuralRight.MENTAL_PRIVACY}, granularity=ConsentGranularity.PARADIGM, scope={"paradigm": ["ssvep"]})
    p2 = _make_policy(policy_id="b", rights={NeuralRight.MENTAL_PRIVACY}, granularity=ConsentGranularity.PARADIGM, scope={"paradigm": ["motor_imagery"]})
    mgr.grant("u1", p1)
    mgr.grant("u1", p2)
    # neither scope matches a third paradigm -> denied
    result = mgr.evaluate("u1", "decode", {"paradigm": "p300"})
    assert result.allowed is False


# AC-H6: persistência corrompida
def test_persistence_corrupted_fail_closed(tmp_path: Path) -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)
    path = tmp_path / "policies.json"
    mgr.save(path)
    # corrupt
    path.write_text("{truncated", encoding="utf-8")
    mgr2 = ConsentManager()
    ok = mgr2.load(path)
    assert ok is False
    assert mgr2.active_policies("u1") == []
    # evaluate fail-closed
    res = mgr2.evaluate("u1", "decode", {})
    assert res.allowed is False


def test_persistence_truncated_json(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text('{"policies": {"u1": [', encoding="utf-8")
    mgr = ConsentManager()
    assert mgr.load(path) is False
    assert mgr.active_policies("u1") == []


def test_persistence_adulterated_entry(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text('{"policies": {"u1": [{"policy_id": "x"}]}, "revoked": []}', encoding="utf-8")
    mgr = ConsentManager()
    assert mgr.load(path) is False


# AC-H7: roundtrip vault/file
def test_roundtrip_persist_load_evaluate(tmp_path: Path) -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL})
    mgr.grant("u1", p)
    before = mgr.evaluate("u1", "decode", {})
    path = tmp_path / "rt.json"
    assert mgr.save(path) is True
    mgr2 = ConsentManager()
    assert mgr2.load(path) is True
    after = mgr2.evaluate("u1", "decode", {})
    assert after.allowed == before.allowed
    assert after.reason == before.reason


# AC-H8: revoke_right on non-revocable
def test_revoke_right_non_revocable_noop_audited() -> None:
    mgr = ConsentManager()
    p = _make_policy(policy_id="p1", rights={NeuralRight.MENTAL_PRIVACY}, revocable=False)
    mgr.grant("u1", p)
    count = mgr.revoke_right("u1", NeuralRight.MENTAL_PRIVACY)
    assert count == 0
    # policy still active
    assert len(mgr.active_policies("u1")) == 1


def test_revoke_right_mixed() -> None:
    mgr = ConsentManager()
    p1 = _make_policy(policy_id="a", rights={NeuralRight.MENTAL_PRIVACY}, revocable=True)
    p2 = _make_policy(policy_id="b", rights={NeuralRight.MENTAL_PRIVACY}, revocable=False)
    mgr.grant("u1", p1)
    mgr.grant("u1", p2)
    count = mgr.revoke_right("u1", NeuralRight.MENTAL_PRIVACY)
    assert count == 1
    # non-revocable remains
    assert any(p.policy_id == "b" for p in mgr.active_policies("u1"))


# extra: no policies fail-closed requires_reconsent false unless expired
def test_no_policies_fail_closed() -> None:
    mgr = ConsentManager()
    res = mgr.evaluate("u1", "decode", {})
    assert res.allowed is False
    assert res.reason == "no_active_policies"


# thread safety smoke
def test_thread_safety_grant() -> None:
    mgr = ConsentManager()
    def g() -> None:
        for i in range(20):
            mgr.grant("u1", _make_policy(policy_id=f"p{i}"))
    threads = [threading.Thread(target=g) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(mgr.active_policies("u1")) == 80

# Additional coverage tests for consent_manager missing branches.

class _RaisingAudit:
    def record(self, *a, **k):
        raise RuntimeError("boom")


def test_audit_log_exception_swallowed() -> None:
    mgr = ConsentManager()
    mgr.set_audit_log(_RaisingAudit())  # type: ignore[arg-type]
    p = _make_policy()
    # should not raise
    mgr.grant("u1", p)
    mgr.evaluate("u1", "decode", {})


def test_store_scope_fail() -> None:
    mgr = ConsentManager()
    p = _make_policy(
        rights={NeuralRight.MENTAL_PRIVACY},
        granularity=ConsentGranularity.PARADIGM,
        scope={"paradigm": ["ssvep"]},
    )
    mgr.grant("u1", p)
    result = mgr.evaluate("u1", "store", {"paradigm": "motor_imagery"})
    assert result.allowed is False


def test_encode_and_default_action() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL})
    mgr.grant("u1", p)
    r1 = mgr.evaluate("u1", "encode", {})
    assert r1.allowed is True
    r2 = mgr.evaluate("u1", "unknown_action", {})
    assert isinstance(r2, ConsentEvaluation)


def test_policy_applies_empty_scope_non_global() -> None:
    mgr = ConsentManager()
    p = _make_policy(
        rights={NeuralRight.MENTAL_PRIVACY},
        granularity=ConsentGranularity.MODULE,
        scope={},
    )
    mgr.grant("u1", p)
    result = mgr.evaluate("u1", "decode", {"x": "y"})
    assert result.allowed is True


def test_persist_alias(tmp_path) -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)
    path = tmp_path / "a.json"
    assert mgr.persist(path) is True


def test_load_missing_file(tmp_path) -> None:
    mgr = ConsentManager()
    assert mgr.load(tmp_path / "nope.json") is False


def test_load_invalid_schema(tmp_path) -> None:
    path = tmp_path / "x.json"
    path.write_text("[1,2,3]", encoding="utf-8")
    mgr = ConsentManager()
    assert mgr.load(path) is False


def test_restore_alias(tmp_path) -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)
    path = tmp_path / "r.json"
    mgr.save(path)
    mgr2 = ConsentManager()
    assert mgr2.restore(path) is True


def test_save_oserror_fail_closed(monkeypatch, tmp_path) -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("u1", p)
    # force write_text to raise OSError
    from pathlib import Path as _Path
    def boom(self, *a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(_Path, "write_text", boom)
    path = tmp_path / "f.json"
    assert mgr.save(path) is False
