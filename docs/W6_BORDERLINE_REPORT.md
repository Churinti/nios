# W-6 — Borderline windows: measured rates

## What was measured

Two replay sets ran through the same pipeline on both sides (Python reference and
browser WASM: `nios-dsp` -> ONNX Web), with the channel-quality weighter disabled
(W-2 mode) and the frozen whitener applied in microvolt space:

| Set | Source | Windows | Non-finite | Borderline (prob. margin < 0.05) | Finite stable | Rate (borderline) |
|---|---|---|---|---|---|---|
| Session (synthetic) | Seeded synthetic recording | 60 | 0 | 2 | 58 | 3.3 % |
| Pressure (synthetic) | Seeded noise/mixture windows, no label | 200 | 48 | 0 | 152 | 0.0 % |
| Session (PhysionetMI, S1) | MOABB PhysionetMI, 250 Hz | 45 | 0 | 9 | 36 | 20.0 % |
| Session (PhysionetMI, S2) | MOABB PhysionetMI, 250 Hz | 42 | 0 | 7 | 35 | 16.7 % |
| Session (PhysionetMI, S3) | MOABB PhysionetMI, 250 Hz | 45 | 0 | 8 | 37 | 17.8 % |

Total windows replayed: 260 synthetic + 132 PhysionetMI = 392.
Non-finite (NaN) windows: 48 (all in the pressure set; 0 in sessions).
Borderline windows: 2 (synthetic) + 24 (PhysionetMI) = 26.
Finite stable windows: 210 (synthetic) + 108 (PhysionetMI) = 318.

## Parity outcome (W-3a..W-3d)

- W-3a (aligned windows): pass on every window (260/260 synthetic, 132/132 PhysionetMI).
- W-3b (probabilities, diff <= 1e-4): pass on every window; max observed diff
  4.2e-7 (synthetic) and 5.4e-7 (PhysionetMI). 48 pressure windows produced NaN
  on both sides (fail-closed: rejected, not counted as stable).
- W-3c (same class and same abstention on finite stable windows, margin >= 0.05):
  0 disagreements (210 synthetic + 108 PhysionetMI).
- W-3d (borderline windows listed with margin and both sides' output; class swap
  accepted only there): 0 class swaps occurred in the 26 borderline windows.
  Largest margin among swaps: none.
- Confidence parity: max diff 4.2e-7 (synthetic), 5.4e-7 (PhysionetMI).
- Abstention parity (offline replay at thresholds 0.55 and 0.60): 0 disagreements
  on every set (344 finite windows tested; 48 non-finite excluded as automatic agreement).

## Fail-closed (NaN)

48 pressure windows yielded non-finite (NaN) probabilities on both sides, caused by
singular covariance in the Riemann pipeline (eigenvalue ~2e-9). Both sides now
reject non-finite inputs and outputs: Rust `nios-dsp` returns `NonFiniteInput`,
Python `MotorImageryModel.predict` raises `ValueError("non-finite ONNX output")`,
and the replay glue marks the window `non_finite: true` with `idle_observe`.
These 48 are not counted as stable or borderline.

## Conclusion for the page text

The real replay rate is not "~15 %". On PhysionetMI it is 18.2 % (24/132) across
3 subjects (S1-S3), Wilson 95 % CI ~12.5 % to ~25.6 %. On the synthetic session it
was 3.3 % (2/60); the pressure set produced 0 %. The page and the W-6 report
should state the measured ~18 % for real recordings and note the small sample
(3 subjects, 132 windows).

## W-5 — decision latency (browser)

Measured in Chromium (Playwright) on the same machine used for the replay:

- Machine: AMD Ryzen 5 5600GT, 12 logical threads, 33.7 GB RAM, Windows 10.
- Stack: onnxruntime-web (wasm backend) + `nios-dsp` WASM (release build).
- Scope: discrete epoch inference (one decision per 1001-sample window), not the
  sliding 250 Hz path; desktop Chromium only (not mobile/Firefox/Safari).
- Cold-start (first inference including `.wasm` load) excluded from p50/p95.
- The 48 non-finite windows are excluded from p50/p95 (fail-fast path, not representative of a decode).
- p50: 0.80 ms per decision. p95: 1.90 ms per decision. (n = 212 finite synthetic windows; 48 fail-fast excluded.)

## Bundle size (INV-WASM-05)

- `nios-dsp` WASM + glue (gzipped): ~14.7 KB (limit < 500 KB) — pass.
- `onnxruntime-web` runtime is separate (several MB) and is not part of the 500 KB budget.

## PhysionetMI calibration (W)

`W` for S1-S3 was computed in a separate calibration block (first half of the
epochs, scaled to microvolts) via `NeuralAPI.update_euclidean_alignment`, not
in-sample on the test epochs. Only the first half of the epochs adjusted W;
the second half (test epochs) used the frozen W. Recorded per subject in the
session files.

## Scope notes

- `channel_quality_weighter` is off in both sides for W-3 (W-2 mode). The default
  runtime keeps it on, so the demo diverges from the default runtime; the page
  must show this difference.
- The runtime decodes on every new sample (~250 / s) once the buffer is full.
  The replay used discrete epochs, not the sliding 250 / s path; that difference
  is declared here and is not a parity claim.
- Abstention threshold used: 0.0 (disabled), matching `model_meta.json`.
- Confidence = probability of the argmax (no margin output in v2; outputs are
  `probabilities` and `label`). The 0.05 cut uses `|p0 - p1|`.

## Fail-closed eigenvalue gate (v3.4.0)

- Accepted interval: `[poly_lo, poly_hi]` = `[0.03979787963684565,
  23.226540512396692]` (microvolt space).
- 96 of the 200 synthetic pressure windows fall outside the interval and are
  rejected on both sides; 60 session + 132 PhysionetMI windows stay accepted.
- 3 class swaps in `scan_eigenvalue_parity.py` (scale 1e3, 1e6,
  common_average_ref) are rejected after the gate; parity on accepted windows
  unchanged (0 swaps, 0 abstention disagreements).
- See `docs/NUMERICAL_LIMITS.md`.
PYEOF