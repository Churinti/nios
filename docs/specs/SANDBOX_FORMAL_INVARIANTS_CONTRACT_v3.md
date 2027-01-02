# SANDBOX_FORMAL_INVARIANTS_CONTRACT_v3

## Status
RFC (v3.3.2). Consolidates the invariants enforced by the marketplace
sandbox (process + kernel) and the fuzzing surfaces (F-1..F-3).

## 1. Scope
This contract applies to `SandboxedExecutor` / `SubprocessSandbox`
(`src/nios/marketplace/sandbox.py`), the worker
(`src/nios/marketplace/_sandbox_worker.py`), the Linux enforcer
(`src/nios/marketplace/isolation/linux_enforcer.py`), the tree verifier
(`src/nios/marketplace/isolation/tree_verify.py`), and the audit log
(`src/nios/security/audit_chain.py`).

## 2. Invariants (INV-SBX-01..09)

- **INV-SBX-01** (separate process): a module never executes in the kernel
  process; it runs in a child interpreter started with `-I`.
- **INV-SBX-02** (JSON only): only JSON crosses the boundary; no pickled
  objects or live references.
- **INV-SBX-03** (timeout): a module exceeding the deadline is killed together
  with its process tree.
- **INV-SBX-04** (typed result): the worker always emits a single JSON object
  with an `ok` field, or a clean error; never SIGKILL, never hang.
- **INV-SBX-05** (fail-closed Linux): if kernel isolation cannot be applied on
  Linux, the worker aborts before importing the module.
- **INV-SBX-06** (anti-TOCTOU): the module tree is re-verified immediately
  before spawn; checksum mismatch or structural violation aborts execution.
- **INV-SBX-07** (audit): every sandbox violation is recorded in the
  tamper-evident audit log.
- **INV-SBX-08** (typed manifest): `ModuleManifest` validation never crashes on
  adversarial input; invalid data yields a typed error list.
- **INV-SBX-09** (handshake frontier): on Linux, `handshake_ok == True`
  implies `isolation == "kernel"`; and `handshake_ok == False` implies
  `module_executed == False`. Formally:
  - `linux ∧ handshake_ok ⇒ isolation == "kernel"`
  - `¬handshake_ok ⇒ ¬module_executed`

## 3. Handshake grammar
The worker emits, on stderr, before importing the module, a single line:

```
NIOS_HANDSHAKE {"enforcement": "...", "landlock_abi": N, "layers": {...}}
```

Only the first such line is honored by the parent (`_parse_handshake`); a
module that later prints a forged `NIOS_HANDSHAKE` cannot override the real
label. The handshake is flushed before import. On Linux, when enforcement
fails, the worker aborts and emits no handshake (fail-closed).

## 4. Spoofing resistance
- The handshake is emitted before `_install_restrictions` and before module
  import.
- The parent parses only the first handshake line.
- A module running after import cannot retroactively change the enforcement
  label observed by the parent.

## 5. Corpus schema (F-2)
Entries live in `tests/fuzz_corpus/worker_protocol/*.json` with schema_version
`1.0`. Required keys: `schema_version`, `payload_b64`, `hypothesis_seed`,
`found_in_commit`, `found_by`, `expected`, `notes`.

`expected` is an object with:
- `outcome`: classified result (`ok`, `structured_error`, `-SIGXCPU`, `-SIGKILL`, ...).
- `enforcement`: `kernel` on Linux (optional on other platforms).
- `module_executed`: boolean.
- `reason_code`: coarse reason (`ok`, `cpu_limit`, `module_error`,
  `permission_error`, `validation_error`, `signal_killed`, `timeout`,
  `internal_error`).

## 6. Platform posture matrix

| Platform | Filesystem | Syscalls | Network | Enforcement label |
|----------|------------|----------|---------|-------------------|
| Linux x86_64 | Landlock (read system paths; rw temp dir) | seccomp-bpf | TCP bind/connect denied (ABI>=4) | `kernel` |
| Linux (no landlock/seccomp) | none | none | none | fail-closed (no run) |
| Windows | none (process) | none (process) | none (process) | `process` |
| macOS / other Unix | none (process) | none (process) | none (process) | `process` |

## 7. Fuzzing surfaces (F-3)
In-process targets (1000 examples):
- `ModuleManifest`: adversarial dicts never crash; invalid data yields typed
  errors.
- `tree_verify`: intact tree approved; 1-bit flip, extra file, symlink injection
  rejected 100%.
- `TamperEvidentAuditLog`: payload/hash edit, deletion, reordering make
  `verify_chain().valid == False` with `broken_at <= mutated_index`.
- `ModuleRegistry`: register/install/uninstall/search sequences roundtrip
  through JSON with no loss or orphan state.
EOF