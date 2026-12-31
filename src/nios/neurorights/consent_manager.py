"""ConsentManager for granular, revocable, auditable neural consent."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from nios.neurorights.policies import (
    ConsentEvaluation,
    ConsentGranularity,
    ConsentPolicy,
    NeuralRight,
)
from nios.security.audit_chain import TamperEvidentAuditLog


class ConsentManager:
    """Manage granular, revocable consent policies per user.

    Thread-safe. Fail-closed on corrupted persistence. Deny-overrides:
    the most restrictive policy always wins.
    """

    def __init__(self, vault: Any = None) -> None:
        self._vault = vault
        self._policies: dict[str, list[ConsentPolicy]] = {}  # user_id -> list
        self._revoked: set[str] = set()  # policy_ids revoked
        self._audit_log: TamperEvidentAuditLog | None = None
        self._lock = threading.RLock()

    def set_audit_log(self, audit_log: TamperEvidentAuditLog | None) -> None:
        with self._lock:
            self._audit_log = audit_log

    def _record_audit(self, action: str, details: dict[str, Any], actor: str = "user") -> None:
        if self._audit_log is not None:
            try:
                self._audit_log.record(action, details, actor=actor)
            except Exception:  # noqa: S110
                pass

    def grant(self, user_id: str, policy: ConsentPolicy) -> str:
        """Register a new consent policy. Returns policy_id."""
        with self._lock:
            if user_id not in self._policies:
                self._policies[user_id] = []
            self._policies[user_id].append(policy)
            self._record_audit(
                "consent_granted",
                {"user_id": user_id, "policy_id": policy.policy_id, "version": policy.version},
            )
            return policy.policy_id

    def revoke(self, user_id: str, policy_id: str) -> bool:
        """Revoke a specific policy. Fail-closed if not revocable."""
        with self._lock:
            policies = self._policies.get(user_id, [])
            target = None
            for p in policies:
                if p.policy_id == policy_id:
                    target = p
                    break
            if target is None:
                self._record_audit(
                    "consent_revoke_failed",
                    {"user_id": user_id, "policy_id": policy_id, "reason": "not_found"},
                )
                return False
            if policy_id in self._revoked:
                self._record_audit(
                    "consent_revoke_failed",
                    {"user_id": user_id, "policy_id": policy_id, "reason": "already_revoked"},
                )
                return False
            if not target.revocable:
                self._record_audit(
                    "consent_revoke_failed",
                    {"user_id": user_id, "policy_id": policy_id, "reason": "non_revocable"},
                )
                return False
            self._revoked.add(policy_id)
            self._record_audit(
                "consent_revoked",
                {"user_id": user_id, "policy_id": policy_id},
            )
            return True

    def revoke_right(self, user_id: str, right: NeuralRight) -> int:
        """Revoke a right across all revocable policies. Returns count affected.

        Non-revocable policies are skipped (no-op) and an audit entry is
        recorded for each skipped policy.
        """
        with self._lock:
            count = 0
            skipped = 0
            policies = self._policies.get(user_id, [])
            for p in policies:
                if right in p.rights_granted and p.policy_id not in self._revoked:
                    if not p.revocable:
                        skipped += 1
                        self._record_audit(
                            "right_revoke_blocked",
                            {"user_id": user_id, "right": right.value, "policy_id": p.policy_id, "reason": "non_revocable"},  # noqa: E501
                        )
                        continue
                    self._revoked.add(p.policy_id)
                    count += 1
            if count > 0:
                self._record_audit(
                    "right_revoked",
                    {"user_id": user_id, "right": right.value, "count": count},
                )
            if skipped > 0:
                self._record_audit(
                    "right_revoke_summary",
                    {"user_id": user_id, "right": right.value, "skipped": skipped},
                )
            return count

    def _active_policies(self, user_id: str, now: datetime | None = None) -> list[ConsentPolicy]:
        now = now or datetime.now()
        result = []
        for p in self._policies.get(user_id, []):
            if p.policy_id in self._revoked:
                continue
            if p.is_expired(now):
                continue
            result.append(p)
        return result

    def active_policies(self, user_id: str) -> list[ConsentPolicy]:
        with self._lock:
            return list(self._active_policies(user_id))

    def evaluate(  # noqa: PLR0912
        self,
        user_id: str,
        action: str,
        context: dict[str, str],
    ) -> ConsentEvaluation:
        """Evaluate whether an action is allowed under active policies."""
        with self._lock:
            all_policies = list(self._policies.get(user_id, []))
            now = datetime.now()

            # TOCTOU: detect policies that expired (revoked excluded).
            expired_exists = any(
                (p.policy_id not in self._revoked) and p.is_expired(now)
                for p in all_policies
            )
            requires_reconsent = expired_exists

            policies = self._active_policies(user_id, now)
            if not policies and not all_policies:
                self._record_audit(
                    "consent_evaluated",
                    {
                        "user_id": user_id,
                        "action": action,
                        "allowed": False,
                        "reason": "no_active_policies",
                    },
                )
                return ConsentEvaluation(
                    allowed=False,
                    violated_rights=list(NeuralRight),
                    violated_policies=[],
                    reason="no_active_policies",
                    requires_reconsent=requires_reconsent,
                )

            if not policies:
                # All expired/revoked.
                self._record_audit(
                    "consent_evaluated",
                    {
                        "user_id": user_id,
                        "action": action,
                        "allowed": False,
                        "reason": "no_active_policies",
                    },
                )
                return ConsentEvaluation(
                    allowed=False,
                    violated_rights=list(NeuralRight),
                    violated_policies=[],
                    reason="no_active_policies",
                    requires_reconsent=True,
                )

            # Deny overrides: most restrictive wins.
            violated_rights: list[NeuralRight] = []
            violated_policies: list[str] = []

            required_rights = self._required_rights(action, context)
            scope_ok = self._scope_matches(policies, context)

            # Deny-override: any policy revoking a required right blocks all.
            deny_override = False
            for p in policies:
                if self._policy_applies(p, context) and (required_rights & p.rights_revoked):
                    deny_override = True
                    for r in required_rights & p.rights_revoked:
                        if r not in violated_rights:
                            violated_rights.append(r)
            # Deny-override for stimulation/sharing flags.
            if action == "stimulate":
                for p in policies:
                    if self._policy_applies(p, context) and not p.stimulation_allowed:
                        deny_override = True
            if action == "share":
                for p in policies:
                    if self._policy_applies(p, context) and not p.third_party_sharing:
                        deny_override = True

            any_grants = False
            for p in policies:
                if self._policy_applies(p, context):
                    if required_rights.issubset(p.rights_granted) and not (
                        required_rights & p.rights_revoked
                    ):
                        if action == "stimulate" and not p.stimulation_allowed:
                            continue
                        if action == "share" and not p.third_party_sharing:
                            continue
                        any_grants = True
                        break

            if not any_grants:
                for right in required_rights:
                    if not any(
                        right in p.rights_granted and self._policy_applies(p, context)
                        for p in policies
                    ):
                        violated_rights.append(right)
                for p in policies:
                    if self._policy_applies(p, context):
                        violated_policies.append(p.policy_id)

            allowed = bool(any_grants and scope_ok and not deny_override and not requires_reconsent)

            if action == "store" and not scope_ok:
                allowed = False
                if not violated_rights:
                    violated_rights = list(required_rights)  # pragma: no cover

            reason = "allowed" if allowed else "denied_by_policy"

            result = ConsentEvaluation(
                allowed=allowed,
                violated_rights=violated_rights,
                violated_policies=violated_policies if not allowed else [],
                reason=reason,
                requires_reconsent=requires_reconsent,
            )

            self._record_audit(
                "consent_evaluated",
                {
                    "user_id": user_id,
                    "action": action,
                    "allowed": allowed,
                    "context": context,
                },
            )

            return result

    def _required_rights(self, action: str, context: dict[str, str]) -> set[NeuralRight]:
        if action == "decode":
            return {NeuralRight.MENTAL_PRIVACY}
        if action == "encode":
            return {NeuralRight.MENTAL_PRIVACY, NeuralRight.FREE_WILL}
        if action == "store":
            return {NeuralRight.MENTAL_PRIVACY}
        if action == "share":
            return {NeuralRight.MENTAL_PRIVACY}
        if action == "stimulate":
            return {
                NeuralRight.MENTAL_PRIVACY,
                NeuralRight.FREE_WILL,
                NeuralRight.PERSONAL_IDENTITY,
            }
        return {NeuralRight.MENTAL_PRIVACY}

    def _policy_applies(self, policy: ConsentPolicy, context: dict[str, str]) -> bool:
        if policy.granularity == ConsentGranularity.GLOBAL:
            return True
        scope = policy.scope
        if not scope:
            return True
        for key, allowed_values in scope.items():
            ctx_val = context.get(key)
            if ctx_val is not None and ctx_val not in allowed_values:
                return False
        return True

    def _scope_matches(self, policies: list[ConsentPolicy], context: dict[str, str]) -> bool:
        for p in policies:
            if self._policy_applies(p, context):
                return True
        return False

    def export_consent_receipt(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            policies = self._active_policies(user_id)
            return {
                "user_id": user_id,
                "exported_at": datetime.now().isoformat(),
                "active_policies": [p.to_dict() for p in policies],
                "revoked_count": sum(1 for pid in self._revoked),
            }

    def check_compliance(self, user_id: str, rights: list[NeuralRight]) -> dict[str, bool]:
        with self._lock:
            policies = self._active_policies(user_id)
            result: dict[str, bool] = {}
            for right in rights:
                granted = any(
                    right in p.rights_granted and p.policy_id not in self._revoked
                    for p in policies
                )
                revoked = any(right in p.rights_revoked for p in policies)
                result[right.value] = granted and not revoked
            return result

    # --- Persistence (fail-closed) ---

    def _policy_to_dict(self, p: ConsentPolicy) -> dict[str, Any]:
        return p.to_dict()

    @staticmethod
    def _policy_from_dict(d: dict[str, Any]) -> ConsentPolicy:
        issued = datetime.fromisoformat(d["issued_at"])
        expires = datetime.fromisoformat(d["expires_at"]) if d.get("expires_at") else None
        return ConsentPolicy(
            policy_id=d["policy_id"],
            version=d["version"],
            rights_granted=frozenset(NeuralRight(r) for r in d["rights_granted"]),
            rights_revoked=frozenset(NeuralRight(r) for r in d.get("rights_revoked", [])),
            granularity=ConsentGranularity(d["granularity"]),
            scope=d.get("scope", {}),
            data_retention_hours=d.get("data_retention_hours", 24),
            stimulation_allowed=d.get("stimulation_allowed", True),
            third_party_sharing=d.get("third_party_sharing", False),
            issued_at=issued,
            expires_at=expires,
            revocable=d.get("revocable", True),
            issuer=d.get("issuer", "user"),
        )

    def save(self, path: str | Path) -> bool:
        """Persist policies to JSON file. Returns True on success."""
        with self._lock:
            payload = {
                "policies": {
                    uid: [self._policy_to_dict(p) for p in ps]
                    for uid, ps in self._policies.items()
                },
                "revoked": sorted(self._revoked),
            }
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return True  # noqa: TRY300
            except OSError:
                return False

    def persist(self, path: str | Path) -> bool:
        return self.save(path)

    def load(self, path: str | Path) -> bool:
        """Load policies from JSON file. Fail-closed on corruption."""
        with self._lock:
            p = Path(path)
            if not p.is_file():
                return False
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                self._policies = {}
                self._revoked = set()
                self._record_audit(
                    "consent_load_failed",
                    {"path": str(path), "reason": "corrupted_or_unreadable"},
                )
                return False
            if not isinstance(raw, dict):
                self._policies = {}
                self._revoked = set()
                self._record_audit(
                    "consent_load_failed",
                    {"path": str(path), "reason": "invalid_schema"},
                )
                return False
            try:
                policies: dict[str, list[ConsentPolicy]] = {}
                for uid, lst in (raw.get("policies") or {}).items():
                    policies[uid] = [self._policy_from_dict(x) for x in lst]
                revoked = set(raw.get("revoked") or [])
            except (KeyError, ValueError, TypeError):
                self._policies = {}
                self._revoked = set()
                self._record_audit(
                    "consent_load_failed",
                    {"path": str(path), "reason": "invalid_policy_entry"},
                )
                return False
            self._policies = policies
            self._revoked = revoked
            return True

    def restore(self, path: str | Path) -> bool:
        return self.load(path)