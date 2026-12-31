# Errata — diagnósticos do gêmeo digital (P9)

Os diagnósticos em `docs/diagnostics/` (Passo 0, n-scaling e ablação de `G`)
usam o jitter **relativo** (1e-12 da diagonal média) introduzido na v3.2.1.

Os diagnósticos da v3.2.0 usavam jitter fixo `1e-9·I` e estão **superseded**:
a escala da covariância afetava a distância log-Euclidiana, o que mascarava
o deslocamento real de sessão (`d_real ≈ 0,385`). Os arquivos antigos não
devem ser ingeridos como relatório de benchmark pelo `quality_gate.py`
(eles não estão em `reports/quality_baseline.json`).

- `diagnostic0.json` — Passo 0: `d_mean_twin_vs_0train` com jitter relativo.
- `n_scaling.json` — n ∈ {144, 1440, 14400}: `d_gen_tr` 0,116 → 0,059 → 0,033.
- `ablate_g.json` — ablação `G` on/off: on 0,052, off 71,9.

O `n_mc` usado em `fit()` para estimar `E` dentro de `mean_preserving_factor`
é `n_ref = 20000` (padrão). Esse piso de Monte Carlo (~0,02) explica a queda
de ~1,9× por década em vez de √10 ≈ 3,16×.
