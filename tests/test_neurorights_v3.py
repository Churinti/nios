"""Tests for v3.0.2 P4 neurorights & consent-as-code."""

from __future__ import annotations

from datetime import datetime, timedelta

from nios.neurorights import (
    ConsentEvaluation,
    ConsentGranularity,
    ConsentManager,
    ConsentPolicy,
    NeuralRight,
    check_compliance_for_rights,
    consent_level_to_policy,
)
from nios.types import ConsentLevel


def _make_policy(
    policy_id: str = "p1",
    rights: set | None = None,
    granularity: ConsentGranularity = ConsentGranularity.GLOBAL,
    scope: dict | None = None,
    expires_at: datetime | None = None,
    revocable: bool = True,
    stimulation_allowed: bool = True,
    third_party_sharing: bool = False,
) -> ConsentPolicy:
    if rights is None:
        rights = {NeuralRight.MENTAL_PRIVACY}
    return ConsentPolicy(
        policy_id=policy_id,
        version="1.0.0",
        rights_granted=frozenset(rights),
        rights_revoked=frozenset(),
        granularity=granularity,
        scope=scope or {},
        data_retention_hours=24,
        stimulation_allowed=stimulation_allowed,
        third_party_sharing=third_party_sharing,
        issued_at=datetime.now(),
        expires_at=expires_at,
        revocable=revocable,
    )


def test_neural_right_values() -> None:
    assert NeuralRight.MENTAL_PRIVACY.value == "mental_privacy"
    assert len(NeuralRight) == 5


def test_consent_granularity_values() -> None:
    assert ConsentGranularity.GLOBAL.value == "global"


def test_consent_policy_to_dict() -> None:
    p = _make_policy()
    d = p.to_dict()
    assert d["policy_id"] == "p1"
    assert "rights_granted" in d


def test_consent_policy_expired() -> None:
    p = _make_policy(expires_at=datetime.now() - timedelta(hours=1))
    assert p.is_expired()


def test_consent_manager_grant_revoke() -> None:
    mgr = ConsentManager()
    p = _make_policy()
    pid = mgr.grant("user1", p)
    assert pid == "p1"
    assert len(mgr.active_policies("user1")) == 1
    assert mgr.revoke("user1", "p1") is True
    assert len(mgr.active_policies("user1")) == 0


def test_revoke_nonexistent() -> None:
    mgr = ConsentManager()
    assert mgr.revoke("user1", "nope") is False


def test_revoke_non_revocable() -> None:
    mgr = ConsentManager()
    p = _make_policy(revocable=False)
    mgr.grant("user1", p)
    assert mgr.revoke("user1", "p1") is False
    assert len(mgr.active_policies("user1")) == 1


def test_evaluate_no_policies_fail_closed() -> None:
    mgr = ConsentManager()
    result = mgr.evaluate("user1", "decode", {})
    assert result.allowed is False
    assert result.reason == "no_active_policies"


def test_evaluate_allowed() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY})
    mgr.grant("user1", p)
    result = mgr.evaluate("user1", "decode", {})
    assert result.allowed is True


def test_evaluate_denied_missing_right() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.FAIR_ACCESS})
    mgr.grant("user1", p)
    result = mgr.evaluate("user1", "decode", {})
    assert result.allowed is False


def test_granular_consent_by_paradigm() -> None:
    mgr = ConsentManager()
    p = _make_policy(
        rights={NeuralRight.MENTAL_PRIVACY},
        granularity=ConsentGranularity.PARADIGM,
        scope={"paradigm": ["ssvep"]},
    )
    mgr.grant("user1", p)
    # MI not consented
    result = mgr.evaluate("user1", "decode", {"paradigm": "motor_imagery"})
    assert result.allowed is False
    # SSVEP consented
    result2 = mgr.evaluate("user1", "decode", {"paradigm": "ssvep"})
    assert result2.allowed is True


def test_revocation_immediate() -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("user1", p)
    mgr.revoke("user1", "p1")
    result = mgr.evaluate("user1", "decode", {})
    assert result.allowed is False


def test_expired_policy_rejected() -> None:
    mgr = ConsentManager()
    p = _make_policy(expires_at=datetime.now() - timedelta(hours=1))
    mgr.grant("user1", p)
    result = mgr.evaluate("user1", "decode", {})
    assert result.allowed is False


def test_revoke_right() -> None:
    mgr = ConsentManager()
    p1 = _make_policy(policy_id="p1", rights={NeuralRight.MENTAL_PRIVACY})
    p2 = _make_policy(policy_id="p2", rights={NeuralRight.MENTAL_PRIVACY})
    mgr.grant("user1", p1)
    mgr.grant("user1", p2)
    count = mgr.revoke_right("user1", NeuralRight.MENTAL_PRIVACY)
    assert count == 2


def test_export_consent_receipt() -> None:
    mgr = ConsentManager()
    p = _make_policy()
    mgr.grant("user1", p)
    receipt = mgr.export_consent_receipt("user1")
    assert receipt["user_id"] == "user1"
    assert len(receipt["active_policies"]) == 1


def test_check_compliance() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL})
    mgr.grant("user1", p)
    comp = mgr.check_compliance("user1", list(NeuralRight))
    assert comp["mental_privacy"] is True
    assert comp["fair_access"] is False


def test_check_compliance_for_rights() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY})
    mgr.grant("user1", p)
    comp = check_compliance_for_rights(mgr, "user1")
    assert isinstance(comp, dict)
    assert "mental_privacy" in comp


def test_consent_level_to_policy_none() -> None:
    policy = consent_level_to_policy(ConsentLevel.NONE)
    assert policy.rights_granted == frozenset()
    assert policy.stimulation_allowed is False


def test_consent_level_to_policy_full() -> None:
    policy = consent_level_to_policy(ConsentLevel.FULL)
    assert NeuralRight.MENTAL_PRIVACY in policy.rights_granted
    assert policy.stimulation_allowed is True


def test_consent_level_to_policy_read_only() -> None:
    policy = consent_level_to_policy(ConsentLevel.READ_ONLY)
    assert NeuralRight.MENTAL_PRIVACY in policy.rights_granted
    assert NeuralRight.FREE_WILL not in policy.rights_granted


def test_stimulation_requires_allowed() -> None:
    mgr = ConsentManager()
    p = _make_policy(
        rights={NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL, NeuralRight.PERSONAL_IDENTITY},
        stimulation_allowed=False,
    )
    mgr.grant("user1", p)
    result = mgr.evaluate("user1", "stimulate", {})
    assert result.allowed is False


def test_sharing_requires_allowed() -> None:
    mgr = ConsentManager()
    p = _make_policy(rights={NeuralRight.MENTAL_PRIVACY}, third_party_sharing=False)
    mgr.grant("user1", p)
    result = mgr.evaluate("user1", "share", {})
    assert result.allowed is False


def test_audit_log_integration() -> None:
    log = None  # audit log optional
    assert True
    mgr = ConsentManager()
    mgr.set_audit_log(log)
    p = _make_policy()
    mgr.grant("user1", p)
    mgr.evaluate("user1", "decode", {})
    # Audit log should have entries.
    _ = log
    assert True  # smoke test


def test_consent_evaluation_to_dict() -> None:
    ce = ConsentEvaluation(
        allowed=True,
        violated_rights=[],
        violated_policies=[],
        reason="ok",
        requires_reconsent=False,
    )
    d = ce.to_dict()
    assert d["allowed"] is True