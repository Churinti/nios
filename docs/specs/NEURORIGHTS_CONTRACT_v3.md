# Neurorights & Consent-as-Code Contract (v3.0.2 — P4)

## Scope

Formalize neural rights as versioned, verifiable policies with granular,
revocable, auditable consent. Transform simple ConsentLevel enum into a
policy framework.

## API

See `src/nios/neurorights/` package:
- `NeuralRight` enum (5 fundamental rights)
- `ConsentGranularity` enum
- `ConsentPolicy` frozen dataclass
- `ConsentEvaluation` frozen dataclass
- `ConsentManager` class with grant, revoke, revoke_right, evaluate, active_policies, export_consent_receipt, check_compliance
- `consent_level_to_policy` backward-compat converter

## Acceptance Criteria

- AC-4.1: Granular consent by paradigm blocks MI when only SSVEP consented
- AC-4.2: Revocation immediate, evaluate returns allowed=False
- AC-4.3: Expired policies rejected by evaluate
- AC-4.4: Backward compat: consent_level_to_policy(FULL) allows everything
- AC-4.5: Audit log integration for grant/revoke/evaluate
- AC-4.6: Encrypted persistence via NeuralVault when available
- AC-4.7: Fail-closed: no active policies -> allowed=False
- AC-4.8: check_compliance covers all 5 rights
- AC-4.9: test coverage >= 95%
- AC-4.10: CLI `nios consent list/revoke` functional
- AC-4.11: Spec documented and approved

## Dependencies

NeuralVault (existing), TamperEvidentAuditLog (existing), ConsentLevel (existing).

## Risks

- Conflicting policies: resolve with "deny overrides" (most restrictive wins).
- Performance: cache by user_id with short TTL.