# NIOS v2 — Threat Model: Sandbox do Marketplace

Este documento define o que o sandbox de módulos de terceiros do NIOS garante,
o que **não** garante e como operar código não confiável com segurança. Ele
cobre o `SubprocessSandbox` / `SandboxedExecutor` em
`src/nios/marketplace/sandbox.py` e o worker `_sandbox_worker.py`.

## 1. Ativos e fronteira de confiança

| Ativo | Descrição |
|-------|-----------|
| Estado do kernel | memória, barramento, firewall, métricas e processos em execução |
| Dados do usuário | memórias no SMFS, perfis de calibração, sessões do Flight Recorder |
| Segredos | variáveis de ambiente do processo pai e arquivos fora do diretório de trabalho |
| Recursos do host | CPU, memória, descritores de arquivo e processos |
| Código de terceiros | pacote instalado via Marketplace e executado por `handle(packet, user_id)` |

**Fronteira:** o módulo de terceiros é **não confiável**. O NIOS instala o
pacote com verificação de checksum SHA-256 e executá-lo em um processo filho
separado. O processo pai (kernel) é confiável.

## 2. O que o sandbox garante

O `SubprocessSandbox` oferece isolamento de processo com defesa em
profundidade. Ele é uma barreira prática contra módulos defeituosos ou
maliciosos comuns, não uma garantia formal contra código hostil:

- **Processo separado:** o módulo roda em um interpretador filho com `-I`
  (modo isolado, sem diretório atual nem user-site no `sys.path`).
- **Protocolo JSON apenas:** pacotes e resultados atravessam stdin/stdout como
  JSON. Nenhum objeto Python ou pickle cruza a fronteira.
- **Ambiente mínimo:** o filho não herda os segredos do processo pai.
- **Timeout rígido:** o filho e sua árvore de processos são encerrados ao
  estourar o prazo.
- **Limites de recurso (POSIX):** CPU, espaço de endereço, arquivos abertos e
  processos filhos, aplicados dentro do filho quando a plataforma suporta.
- **Diretório de trabalho isolado:** um diretório temporário novo por execução.
- **Modo restrito:** denylist de imports perigosos (`socket`, `subprocess`,
  `ctypes`, ...), bloqueio de chamadas de SO (`os.remove`, `os.system`, ...) e
  um audit hook PEP 578 (`sys.addaudithook`) como ponto único de checagem.
- **Fluxo de dados limitado:** o resultado é entregue como JSON, com timeout e
  saída limitada.

Os cenários automatizados em `tests/test_marketplace.py` cobrem os ataques
básicos: `os.remove` e `socket` são bloqueados dentro do sandbox.

## 3. O que o sandbox NÃO garante

- **Não é container nem VM.** No Linux, o Passo 2 (P7) adiciona seccomp-bpf e
  Landlock como defesa em profundidade, mas não há namespace de rede/sistema de
  arquivos nem cgroups. O processo filho ainda vê o host fora do que essas
  camadas bloqueiam.
- **Não é uma barreira rígida contra código hostil.** As restrições dentro do
  CPython (denylist, monkeypatch, audit hook) podem ser contornadas por um
  atacante determinado. Elas são defesa em profundidade.
- **Não protege contra exaustão além dos rlimits.** Em plataformas sem rlimit
  (por exemplo, Windows), os limites de CPU/memória não são aplicados; o
  timeout continua valendo.
- **Não faz isolamento multi-tenant do dashboard/bridge.** O sandbox protege a
  execução de módulos, não o servidor HTTP local nem o painel Streamlit.

## 4. Cenários de ameaça e controles

| Cenário | Controle atual | Risco residual |
|---------|----------------|----------------|
| Módulo tenta apagar/alterar arquivos | audit hook PEP 578 + monkeypatch de `os.remove`/`os.system` | Pode contornar dentro do processo CPython; contenção real exige container |
| Módulo tenta abrir socket ou subprocesso | denylist de imports e de chamadas de SO | Idem: barreira de processo, não de kernel |
| Módulo em loop infinito | timeout rígido com encerramento da árvore de processos | Pequeno: o custo do timeout é cobrado por execução |
| Módulo consome memória/CPU excessiva | rlimits POSIX (quando disponíveis) + timeout | Em plataformas sem rlimit, só o timeout atua |
| Módulo tenta ler segredos do processo pai | ambiente mínimo no filho; sem pickle/objetos vivos | Filho ainda enxerga o filesystem do host (ex.: arquivos de dados) |
| Módulo devolve saída maliciosa | resultado trafega como JSON tipado; sem execução no pai | Conteúdo ainda deve ser validado por quem consome (firewall/consentimento) |
| Módulo forjado/checksum divergente | checksum SHA-256 validado na instalação e antes da execução | O checksum é de integridade, não de autenticidade da origem |

## 5. Requisitos para código não confiável em produção

Para módulos de terceiros que não sejam confiáveis, execute cada módulo em um
micro-container dedicado, derivado por exemplo do perfil Docker edge do NIOS:

- um container por módulo ou por execução, com **sem rede** (`--network none`);
- sistema de arquivos **somente leitura** (`--read-only`) e `tmpfs` mínimo;
- usuário **não root** e `--cap-drop ALL`;
- limites de CPU/memória/PIDs e timeout externo;
- nenhum segredo do host montado no container;
- canal de entrada/saída restrito ao protocolo JSON do NIOS.

O sandbox embutido continua útil como primeira camada e para desenvolvimento e
CI. Em produção com código não confiável, o container é a fronteira final.

## 6. Controles relacionados

- **Vault fail-closed:** `NeuralVault` usa apenas AES-256-GCM via
  `cryptography`; sem a biblioteca levanta `ImportError` e recusa iniciar.
- **Consentimento e firewall:** o `NeuralFirewall` decide ALLOW/BLOCK/SANDBOX
  antes da execução e registra a decisão no log encadeado por SHA-256.
- **Estimulação:** `NeuralAPI.encode()` exige `ConsentLevel.FULL`, token de uso
  único e `hardware_safety_interlock=True` (`STIMULATION_SAFETY_LOCK = True`).

## 7. Referências no código

- `src/nios/marketplace/sandbox.py` — `SubprocessSandbox`, `SandboxedExecutor`.
- `src/nios/marketplace/_sandbox_worker.py` — worker filho, rlimits e audit hook.
- `tests/test_marketplace.py` — cenários de ameaça automatizados do sandbox.
- `docs/specs/SECURITY_FIREWALL_CONTRACT_v2.md` — contrato do firewall.

## 8. Isolamento de kernel Linux (P7, Passo 2)

No Linux x86_64, o sandbox aplica, em ordem: rlimits (CPU, AS, FSIZE,
NOFILE), `PR_SET_NO_NEW_PRIVS`, filtro seccomp-bpf e regras Landlock.
`RLIMIT_NPROC` não é aplicado: ele conta todas as tarefas do UID real, e o
seccomp já bloqueia fork/vfork/clone sem `CLONE_THREAD`.
Fora do Linux (ou sem as syscalls necessárias) todas as chamadas são no-op e
o isolamento permanece apenas em nível de processo.

- **seccomp-bpf:** nega syscalls perigosas (fork, vfork, execve, mount,
  ptrace, process_vm_readv/writev, io_uring_*, ...), bloqueia a ABI x32 e
  todas as chamadas `socket`/`socketpair`/`connect` (retorno `EACCES`), e
  permite `clone` somente com `CLONE_THREAD`. `clone3` retorna `ENOSYS` para
  que a glibc caia no `clone` filtrado. `vfork` e `clone` sem
  `CLONE_THREAD` terminam o processo (`KILL_PROCESS`).
- **io_uring:** as operações do io_uring **não passam pelo filtro seccomp**
  em alguns caminhos; o bloqueio das syscalls `io_uring_setup`/`enter`/
  `register` é a defesa **primária** contra bypass do filtro seccomp (o
  Landlock atua como segunda camada em VFS/TCP). Sem o bloqueio no seccomp,
  um atacante poderia usar io_uring para contornar a denylist de syscalls.
- **ptrace (101), process_vm_readv (310), process_vm_writev (311):** bloqueados
  pelo filtro seccomp em conjunto com `PR_SET_NO_NEW_PRIVS` (que impede ganho
  de privilégio). O Landlock atua como segunda camada em VFS/TCP, mas não é
  o mecanismo que impede ptrace/process_vm. A denylist é defesa em
  profundidade e permanece ativa.
- **Landlock:** ABI obtida via syscall 444 (`landlock_create_ruleset`) com a
  flag de versão (`LANDLOCK_CREATE_RULESET_VERSION`), não via `uname` nem
  constante. Leitura em caminhos de sistema; leitura+escrita apenas no
  diretório temporário; rede TCP (bind/connect) negada quando ABI >= 4.
- **Threads:** o seccomp não limita a quantidade de threads. A contenção de
  uma bomba de threads depende de `RLIMIT_AS` (memória) e do timeout do
  sandbox. O módulo pode reduzir pilhas com `threading.stack_size`, então na
  prática o freio é o timeout.
- **Modo `process` (macOS e outros Unix sem seccomp):** sem filtro de
  syscalls, contra bomba de processos resta apenas o limite de processos do
  usuário do sistema operacional.
- **Handshake:** o worker emite `NIOS_HANDSHAKE` em stderr com
  `enforcement`, `landlock_abi` e `layers`, e faz `flush` antes de importar
  o módulo. No Linux, se o enforcement falhar, o worker aborta sem importar
  o módulo (fail-closed).
- **Limitação da denylist:** a denylist de syscalls é uma lista finita e não
  cobre syscalls futuras do kernel; novas syscalls podem escapar até serem
  adicionadas. O Landlock (VFS/TCP) é a segunda camada, mas não substitui
  uma política de allowlist.
- **Fronteira pre_spawn vs kernel:** rejeições pré-spawn (JSON inválido,
  schema, arquivo inexistente) ocorrem antes do handshake e não exercitam o
  sandbox; elas são reportadas como `enforcement:pre_spawn` (não `process`),
  para não sugerir que um subprocesso rodou sem filtro. Apenas após o
  handshake válido vale o claim `enforcement:kernel`.
- **Spec formal:** `docs/formal/NIOS_SandboxExecution.tla` modela a máquina de
  estados; **a spec formal não foi verificada por model checker** (TLC) nesta
  versão.
- **Escopo do claim:** Linux x86_64 apenas. Outras arquiteturas/plataformas
  não recebem o claim de isolamento de kernel. Em Linux aarch64 os módulos
  não executam, porque a tabela de syscalls não foi validada.
