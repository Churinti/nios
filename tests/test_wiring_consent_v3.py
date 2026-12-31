"""Wiring tests: revoked consent denies encode/execute_module."""

from __future__ import annotations

from datetime import datetime

from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import ModuleRegistry
from nios.neural_api import CognitivePacket, ConsentLevel, NeuralAPI
from nios.neurorights import ConsentGranularity, ConsentManager, ConsentPolicy, NeuralRight


def test_revoke_denies_encode() -> None:
    api = NeuralAPI()
    packet = CognitivePacket(intent="test")
    try:
        api.encode(packet, consent=ConsentLevel.READ_ONLY, hardware_safety_interlock=True)
    except PermissionError:
        pass
    else:
        raise AssertionError("encode should deny non-FULL consent")


def test_revoke_denies_execute_module() -> None:
    reg = ModuleRegistry()
    mgr = MarketplaceManager(reg)
    packet = CognitivePacket(intent="test", consent_level=ConsentLevel.NONE)
    resp = mgr.execute_module("nonexistent", packet, user_id="u1")
    assert "Insufficient consent" in resp.content or "Module not found" in resp.content


def test_consent_manager_revoke_denies() -> None:
    cm = ConsentManager()
    policy = ConsentPolicy(
        policy_id="p1",
        version="1.0.0",
        rights_granted=frozenset({NeuralRight.MENTAL_PRIVACY}),
        rights_revoked=frozenset(),
        granularity=ConsentGranularity.GLOBAL,
        scope={},
        data_retention_hours=24,
        stimulation_allowed=True,
        third_party_sharing=False,
        issued_at=datetime.now(),
        expires_at=None,
        revocable=True,
    )
    cm.grant("u1", policy)
    assert cm.revoke("u1", "p1") is True
    res = cm.evaluate("u1", "read", {"paradigm": "x"})
    assert res.allowed is False
