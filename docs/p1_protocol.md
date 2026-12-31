# P1 — Foundation Models: Evaluation Protocol (pre-registered)

Date: 2026-12-31. Status: pre-registered before any confirmation run.

## 1. Scope

This protocol governs the P1 foundation-model (FM) evaluation on motor imagery.
It does not change INV-03, INV-TWIN-08 or any other invariant. The digital twin
stays experimental and is not used here.

## 2. Data

- Development dataset: BNCI2014_001. It has been used in too many decisions to
  confirm anything; it is used only to build and freeze the pipeline.
- Decision dataset: PhysionetMI (subjects 21-109, exclusions fixed before any
  confirmation run).
- Second confirmation: Lee2019 (subjects 1-20).

A candidate checkpoint pre-trained on BNCI2014_001 cannot be evaluated on
BNCI2014_001. For a checkpoint pre-trained on PhysionetMI (e.g. LaBraM, EEGPT),
PhysionetMI is dropped from confirmation; for a checkpoint pre-trained only on
TUEG (e.g. CBraMod, BENDR), both confirmation datasets stay.

## 3. Arms (same subjects, trials, window and 7 channels)

| Arm | What it isolates |
|---|---|
| A. MDM + EA, retrained per fold | Baseline |
| B. Bandpower + logistic regression | Gain over simple features |
| C. Frozen FM + linear probe | Main hypothesis |
| D. Same architecture, random weights + probe | Whether the gain comes from pre-training |

The v2 artifact cannot serve as arm A on BNCI2014_001 because it was trained on
it. Euclidean Alignment removes the physical unit (µV/V), so "with EA" and
"without EA" are separate arms; the input scale (µV / 100) is fixed before the
pilot. Decide in the pilot whether arms C and D use EA, then freeze that choice.
Arm D (same architecture, random weights) is the control for pre-training; without
it a gain cannot be attributed to pre-training.

## 4. Primary endpoint

Kappa with k = 0 (probe trained only on the other subjects). In a balanced
binary task, +3 pp accuracy equals +6 pp kappa. PhysionetMI has about 45 trials
per subject, so k = 40 would leave only 5 for testing. MDM drops at k = 10-20
on BNCI2014_001, which would favour the FM. Few-shot curves are secondary and
live only on Lee2019.

## 5. Success criteria (decision dataset, then second confirmation)

Path 1 (superiority):
- Mean delta kappa (C - A) >= 0.06.
- Paired 95% CI above zero.
- C > D, also with CI above zero.

Path 2 (non-inferiority at k = 40): C is non-inferior to A, with the lower
bound of the paired 95% CI above -0.03.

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
about 56 subjects. Use BNCI2014_001 for development and PhysionetMI (109
subjects, exclusions fixed before) for the decision; Lee2019 is the second
confirmation. Recalculate with the real std from BNCI. Wilcoxon with n = 9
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

## 10. Baseline

Re-evaluate MDM on the same harness and folds as the new model before claiming
improvement. The ONNX number (0.7041) and scikit-learn number (0.6840) describe
the NIOS v2 artifact, not the candidate checkpoint.

## 11. Channels

The 7 sensorimotor channels used in P9 are the reference set, in fixed order
(C3, Cz, C4, CP3, CPz, CP4, FCz or the documented P9 order). The ACPE is
convolutional, so channel order is not arbitrary and must be fixed and documented.
Accepting 7 channels does not prove 7-channel performance. CBraMod accepts any
count, but the order must match pre-training. CBraMod revision 584cdc4159,
SHA-256 a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3.
EOF
echo done