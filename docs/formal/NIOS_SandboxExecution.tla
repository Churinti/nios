\* STATUS: NOT MODEL-CHECKED
\* Reason: No TLC job is wired in CI yet (optional follow-up). The spec is
\*         written for future verification; invariants are enforced by the
\*         Python test suite and the quality gate instead.

---- MODULE NIOS_SandboxExecution ----
EXTENDS Naturals, Sequences

VARIABLES
  state,            \* current step
  tree_verified,    \* TRUE iff module tree verified
  consent_ok,       \* TRUE iff consent sufficient
  platform,         \* "linux" or "other"
  kernel_enforced,  \* TRUE iff kernel isolation active
  handshake_authentic, \* TRUE iff real handshake observed
  enforcement_failed, \* TRUE iff kernel enforcement failed
  module_executed,  \* TRUE iff module ran
  label,            \* "kernel" or "process"
  violation_detected,
  violation_audited

States == {"VerifyTree", "CheckConsent", "SpawnWorker", "ApplyKernelIsolation",
           "EmitHandshake", "SpoofHandshake", "ImportAndRun", "RecordAudit",
           "AbortFailClosed", "Done"}

Init ==
  /\ state = "VerifyTree"
  /\ tree_verified = FALSE
  /\ consent_ok = FALSE
  /\ platform \in {"linux", "other"}
  /\ kernel_enforced = FALSE
  /\ handshake_authentic = FALSE
  /\ enforcement_failed = FALSE
  /\ module_executed = FALSE
  /\ label = "process"
  /\ violation_detected = FALSE
  /\ violation_audited = FALSE

VerifyTreeStep ==
  /\ state = "VerifyTree"
  /\ tree_verified' = TRUE
  /\ state' = "CheckConsent"
  /\ UNCHANGED <<consent_ok, platform, kernel_enforced, handshake_authentic,
                 enforcement_failed, module_executed, label, violation_detected,
                 violation_audited>>

CheckConsentStep ==
  /\ state = "CheckConsent"
  /\ consent_ok' = TRUE
  /\ state' = "SpawnWorker"
  /\ UNCHANGED <<tree_verified, platform, kernel_enforced, handshake_authentic,
                 enforcement_failed, module_executed, label, violation_detected,
                 violation_audited>>

SpawnWorkerStep ==
  /\ state = "SpawnWorker"
  /\ state' = "ApplyKernelIsolation"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, kernel_enforced,
                 handshake_authentic, enforcement_failed, module_executed, label,
                 violation_detected, violation_audited>>

ApplyKernelIsolationStep ==
  /\ state = "ApplyKernelIsolation"
  /\ IF platform = "linux"
       THEN /\ kernel_enforced' = TRUE
            /\ enforcement_failed' = FALSE
       ELSE /\ kernel_enforced' = kernel_enforced
            /\ enforcement_failed' = FALSE
  /\ state' = "EmitHandshake"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, handshake_authentic,
                 module_executed, label, violation_detected, violation_audited>>

EmitHandshakeStep ==
  /\ state = "EmitHandshake"
  /\ handshake_authentic' = TRUE
  /\ label' = IF (platform = "linux" /\ kernel_enforced) THEN "kernel" ELSE "process"
  /\ state' = "ImportAndRun"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, kernel_enforced,
                 enforcement_failed, module_executed, violation_detected,
                 violation_audited>>

SpoofHandshakeStep ==
  /\ state = "ImportAndRun"
  \* A module attempts to spoof; label must not change because handshake_authentic
  \* was already set before import.
  /\ label' = label
  /\ handshake_authentic' = handshake_authentic
  /\ state' = "ImportAndRun"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, kernel_enforced,
                 enforcement_failed, module_executed, violation_detected,
                 violation_audited>>

ImportAndRunStep ==
  /\ state = "ImportAndRun"
  /\ module_executed' = TRUE
  /\ state' = "RecordAudit"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, kernel_enforced,
                 handshake_authentic, enforcement_failed, label,
                 violation_detected, violation_audited>>

AbortFailClosedStep ==
  /\ state = "ApplyKernelIsolation"
  /\ platform = "linux"
  /\ enforcement_failed' = TRUE
  /\ kernel_enforced' = FALSE
  /\ module_executed' = FALSE
  /\ violation_detected' = TRUE
  /\ state' = "RecordAudit"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, handshake_authentic,
                 label, violation_audited>>

RecordAuditStep ==
  /\ state = "RecordAudit"
  /\ IF violation_detected THEN violation_audited' = TRUE ELSE violation_audited' = violation_audited
  /\ state' = "Done"
  /\ UNCHANGED <<tree_verified, consent_ok, platform, kernel_enforced,
                 handshake_authentic, enforcement_failed, module_executed, label,
                 violation_detected>>

Next ==
  \/ VerifyTreeStep
  \/ CheckConsentStep
  \/ SpawnWorkerStep
  \/ ApplyKernelIsolationStep
  \/ EmitHandshakeStep
  \/ SpoofHandshakeStep
  \/ ImportAndRunStep
  \/ AbortFailClosedStep
  \/ RecordAuditStep

Spec == Init /\ [][Next]_<<state, tree_verified, consent_ok, platform,
                      kernel_enforced, handshake_authentic, enforcement_failed,
                      module_executed, label, violation_detected, violation_audited>>

\* Invariants
NoExecWithoutGate ==
  module_executed => (tree_verified /\ consent_ok /\ (platform # "linux" \/ kernel_enforced))

LabelIntegrity ==
  (label = "kernel") => (kernel_enforced /\ handshake_authentic)

FailClosedLinux ==
  (platform = "linux" /\ enforcement_failed) => (~module_executed /\ violation_audited \/ state # "Done")

AuditCompleteness ==
  violation_detected => violation_audited \/ state # "Done"

====
---- CONFIG ----
EOF