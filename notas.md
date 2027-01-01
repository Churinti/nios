# NIOS v3.3.1

Release restrita a Linux x86_64. Corrige limites de recursos e o probe do
Landlock ABI; remove `RLIMIT_NPROC` (quebrava em hosts ocupados).

## Mudanças

- `RLIMIT_NPROC` removido do enforcer e do worker.
- `RLIMIT_CPU` com hard = soft + 1 (SIGXCPU antes de SIGKILL).
- `RLIMIT_AS` com soft = hard.
- `_landlock_abi_probe`: removido ramo `ret > 1024`.
- `max_procs` agora emite `DeprecationWarning` quando informado.
- Claim de isolamento de kernel no README.
- Testes `test_landlock_abi_probe` (5 casos) e `test_worker_rlimits_shape`.

## Evidência

SHA testado: fbd288dbedb3ff7ae3edf937494d3c3958ce5e52
Artefato: sandbox_isolation_evidence.json (anexado a esta release).
Ambiente: ubuntu-24.04, Landlock ABI 8, 17/17 testes de escape aprovados,
3 skips (apenas Windows/fora de Linux), cobertura 96.1%.
