# P1 — Foundation Models: Evaluation Protocol (pre-registered)

Date: 2026-12-31. Status: encerrado no piloto (P1 Fase 1). Data de fechamento: 2027-01-01.
Commit: 4c3371d5a67591780118c573dcb7bee092244ba3. Checkpoint SHA-256: a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3.

## 1. Scope

This protocol governs the P1 foundation-model (FM) evaluation on motor imagery.
It does not change INV-03, INV-TWIN-08 or any other invariant. The digital twin
stays experimental and is not used here.

## 2. Data

- Development dataset: BNCI2014_001. It has been used in too many decisions to
  confirm anything; it is used only to build and freeze the pipeline.
- Decision dataset: PhysionetMI (subjects 21-109; exclusions 88, 89, 92, 100, 104
  fixed before any confirmation run; N = 84).
- Second confirmation: Lee2019 (subjects 21-54).

A candidate checkpoint pre-trained on BNCI2014_001 cannot be evaluated on
BNCI2014_001. For a checkpoint pre-trained on PhysionetMI (e.g. LaBraM, EEGPT),
PhysionetMI is dropped from confirmation; for a checkpoint pre-trained only on
TUEG (e.g. CBraMod, BENDR), both confirmation datasets stay.

## 3. Arms (same subjects, trials, window and 7 channels)

| Arm | Pipeline | Role |
|---|---|---|
| A (primary) | MDM + EA, retrained per fold | Baseline (best config of the matrix method) |
| B | Bandpower + logistic regression | Gain over simple features |
| C (primary) | Frozen CBraMod + linear probe, **no EA**, µV/100, 200 Hz, mean-pool of 4 patches | Main hypothesis (best config of the FM) |
| C′ (exploratory) | CBraMod + EA | Legitimate question; not part of the success criterion |
| A′ (exploratory) | MDM without EA | Idem |
| D | Same architecture, random weights + probe | Whether the gain comes from pre-training |

Methodological note: CBraMod does not receive EA. EA aligns covariances for
matrix-based methods (MDM, CSP). CBraMod is a transformer that takes signal in
µV/100 and has its own internal normalisation; EA before CBraMod would be a
transformation it never saw in pre-training. The fair comparison is "best
config of each method", not "same transformation in both". If EA on/off became
an official arm in every decoder, the number of comparisons would double and
Holm would become so conservative that nothing would pass. Keep A vs C as the
primary test; A′ and C′ are exploratory with a separate correction.

The v2 artifact cannot serve as arm A on BNCI2014_001 because it was trained on
it. The input scale (µV / 100) is fixed before the pilot. Arm D (same architecture, random weights + probe) is the control for
pre-training; without it a gain cannot be attributed to pre-training. Arm B is
bandpower + logistic regression and is not a pre-training control.

### 3.0 Filters and channel order (frozen before the run)

- MDM (arm A) keeps the MOABB default band-pass (8-32 Hz).
- CBraMod (arm C) uses its own broadband extraction (0.3-75 Hz) because the
  checkpoint was pre-trained on broadband TUEG. Feeding the 8-32 Hz MOABB
  output to CBraMod would discard the pre-training distribution.
- The 7 sensorimotor channels are fixed in order: C3, C4, Cz, FC3, FC4, CP3,
  CP4. The ACPE is convolutional, so channel order is not arbitrary.

### 3.1 Patch aggregation (frozen before the run)

BNCI2014_001 epochs are about 4 s at 200 Hz, which yields 4 patches of 1 s
(200 samples) for CBraMod. The 4 patch embeddings inside one window are combined by arithmetic mean over
patches only. Pooling never mixes channels, otherwise C3/C4 lateralization is
lost. The result is 7 x 200 = 1400 features, classified by a regularised
linear probe fitted inside each fold. Alternatives (max pooling, CLS token)
are exploratory and do not participate in the success criterion.

## 4. Primary endpoint

Kappa with k = 0 (probe trained only on the other subjects). In a balanced
binary task, +3 pp accuracy equals +6 pp kappa. PhysionetMI has about 45 trials
per subject, so k = 40 would leave only 5 for testing. MDM drops at k = 10-20
on BNCI2014_001, which would favour the FM. Few-shot curves are secondary and
live only on Lee2019.

Direction and power (explicit):

- Primary: Δkappa(C − A) ≥ +0.06 on PhysionetMI (N = 84 after exclusions,
  sufficient power).
- Decision: the BNCI pilot (N = 9) has no power for the statistical test; it
  serves to freeze the pipeline and measure the std for the power recalculation.
- Secondary: non-inferiority at k <= 10 for CBraMod vs k = 40 for MDM
  (Lee2019, Holm-corrected).

Do not read a p > 0.05 on the 9-subject BNCI pilot as "it does not work".

## 5. Success criteria (decision dataset, then second confirmation)

Path 1 (superiority):
- Mean delta kappa (C - A) >= 0.06.
- Paired 95% CI above zero.
- C > D, also with CI above zero.

Path 2 (non-inferiority): CBraMod with k <= 10 is non-inferior to MDM with
k = 40, with the lower bound of the paired 95% CI above -0.03.

The two paths are corrected with Holm. A 2 pp kappa gate is not used.

If it fails, the record is "experimental, no demonstrated gain". No checkpoint
or k change after seeing confirmation.

## 6. Checkpoint candidate (CBraMod)

- Pre-training: TUEG only (Temple University Hospital EEG), 27,062 h,
  14,987 subjects, 40+ channel configurations. Does not include BNCI2014_001,
  Lee2019 or PhysionetMI. PhysionetMI stays in confirmation.
- License: MIT (code and weights).
- Repository: https://github.com/wjq-learning/CBraMod
- Checkpoint: braindecode/cbramod-pretrained on Hugging Face, model.safetensors,
  revision 584cdc4159.
- SHA-256 (model.safetensors, revision 584cdc4159):
  a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3
- Expected rate: 200 Hz. Resample from 250 Hz; do not just feed a 250 Hz tensor
  (10 Hz becomes 8 Hz for the model).
- Input units: 100 µV per unit (divide µV by 100, or multiply V by 10000).
- Channels: 19 standard 10-20 in pre-training, but accepts any count (ACPE).
  The 7 sensorimotor channels need no adapter.
- Patch size: 200 samples = 1 s at 200 Hz. Minimum window: 1 s.
- Parameters: ~4-5 M.

EEG-Conformer is not a foundation model; it is a supervised architecture and is
excluded from the candidate list.

## 7. Statistical power note

With 8 pp std in the paired differences, detecting +3 pp at 80% power needs
about 56 subjects. Use BNCI2014_001 for development and PhysionetMI (subjects
21-109, exclusions 88, 89, 92, 100, 104) for the decision; Lee2019 (subjects
21-54) is the second confirmation. Recalculate with the real std from BNCI. Wilcoxon with n = 9
needs W <= 5 (p ~ 0.039); it does not require all 9 subjects to agree.

## 8. Execution order

1. Checkpoint card: SHA-256, license, corpus, rate, unit, reference, channels.
2. Sanity: strict weight load, unit test, C != D, CPU latency.
3. Pilot on BNCI2014_001: freeze the pipeline and measure the std.
4. Commit the protocol, then confirmation.

No registry, CLI or NeuralAPI integration before step 4. If the FM does not win,
that code has no use.

## 9. Contamination

Contamination depends on which datasets the candidate checkpoint was pre-trained
on, not on the NIOS v2 MDM. The MDM trained on BNCI2014_001 is already handled
by the LOSO protocol and does not by itself bar BNCI for P1.
A candidate checkpoint pre-trained on BNCI2014_001 cannot be evaluated on
BNCI2014_001.
Use PhysionetMI or Lee2019 as the evaluation dataset, or a second dataset,
unless the candidate's pre-training list excludes BNCI2014_001.

## 12. Resultados do piloto (BNCI2014_001, N=9, LOSO) — encerramento

Critérios inalterados (ver secoes 4 e 5). Resultados:

| Braço | κ médio |
|---|---:|
| A (MDM+EA corrigido) | 0,368 |
| B (bandpower+LR) | 0,206 |
| C (CBraMod pré-treinado, sem EA) | 0,309 |
| D (pesos aleatórios, 5 seeds) | 0,109 (DP 0,023) |
| Cp (CBraMod+EA, exploratório) | 0,196 |

Δκ(C−A) = −0,059, IC 95% [−0,128; +0,009].
Δκ(C−D) = +0,200 (exploratório, BNCI, N=9).
Δκ(C−B) = +0,103, IC 95% [−0,037; +0,243].

Decisão: Path 1 exige Δκ(C−A) ≥ +0,06 com IC acima de zero. Obtido −0,059 com limite
superior +0,009. PhysionetMI não aberto. Veredito: "pré-treino ajuda, sem ganho sobre
MDM + EA". AC-1.7: CBraMod congelado + linear probe permanece experimental.

Limitações registradas:
- Braço A usa EA por sujeito, que consome os 288 trials do sujeito de teste sem rótulo
  (transdutivo). Cp mostrou que aplicar EA antes do CBraMod piora o resultado, mas a
  vantagem transdutiva de A fica documentada.
- Atribuição do 0,684: o ganho vem do EA por sujeito (0,5899 -> 0,6813); o whitener
  global adiciona ~0,003 (0,6813 -> 0,6840). Whitener global sozinho fica em chance
  (0,5000). Isolamento do whitener por construção (fit só com train_X); o teste de
  rótulos embaralhados verifica vazamento de rótulo (~0,03), não do whitener.
- D reportado com 5 seeds (média 0,109, DP 0,023); a conclusão "pré-treino ajuda" é
  exploratória (BNCI, N=9).
- PCA não foi usado em nenhum pipeline; a justificativa anterior de 72/259 trials
  estava errada (LOSO = 8 x 288 = 2304). Nenhuma escolha por melhor κ.
- Latência (batch=1, CPU): p50 = 11,6 ms, p95 = 12,1 ms (arm C).

## 10. Baseline

Re-evaluate MDM on the same harness and folds as the new model before claiming
improvement. The ONNX number (0.7041) and scikit-learn number (0.6840) describe
the NIOS v2 artifact, not the candidate checkpoint.

## 11. Channels

The 7 sensorimotor channels are the reference set, in fixed order:
C3, C4, Cz, FC3, FC4, CP3, CP4. The ACPE is convolutional, so channel order is
not arbitrary and must be fixed and documented. Accepting 7 channels does not
prove 7-channel performance. CBraMod accepts any count, but the order must match
pre-training. CBraMod revision 584cdc4159, SHA-256
a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3.
EOF
echo done