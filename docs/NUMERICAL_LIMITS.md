# Numerical limits of the WASM runtime (v3.4.0)

## Accepted eigenvalue interval

The frozen whitener operates in microvolt space. The Chebyshev
approximation of `log(x)` is valid only on `[poly_lo, poly_hi]`. For the
released model:

- `poly_lo` = 0.03979787963684565
- `poly_hi` = 23.226540512396692

These bounds come from `RiemannEAPipeline.fit` on the whitened
covariances of the PhysionetMI S1-S3 calibration block (microvolts):

- `poly_lo = max(1e-4, min_eigenvalue * 0.5)`
- `poly_hi = min(1e3, max_eigenvalue * 2.0)`

They are derived from the EEG domain (whitened covariance eigenvalues of
microvolt-scale signals), not fitted back from observed divergences.

## Fail-closed behavior

A window is rejected (not silently extrapolated) when:

1. any input sample is non-finite (NaN/Inf); or
2. any eigenvalue of the whitened covariance falls outside
   `[poly_lo, poly_hi]`, checked by Cholesky of `C - poly_lo*I` and
   `poly_hi*I - C` on both Python and Rust sides.

Rejection surfaces as `ValueError` (Python), `EigenvalueOutOfRange` /
`NonFiniteInput` (Rust/WASM) and `non_finite: true` with
`idle_observe` in the browser replay. No partial output is produced.

## Divergence at extreme scales

`scripts/scan_eigenvalue_parity.py` varies the smallest eigenvalue and
the overall scale of the window. Findings:

- 49 cases; 3 class swaps: `scale=1e3`, `scale=1e6`,
  `common_average_ref`.
- `max prob_diff` ≈ 0.1586 (`scale=1e6`).
- The swaps happen because the Chebyshev polynomial extrapolates outside
  its validity interval, producing a different label than the exact
  `eigh` reference.

After fail-closed, those cases are rejected on both sides (their
whitened covariance eigenvalues fall outside `[poly_lo, poly_hi]`), so
they no longer reach the ONNX graph. Parity on accepted windows is
unchanged.

## Common average reference

`common_average_ref` subtracts the channel mean (normal scale). Its
whitened covariance has a near-zero eigenvalue (~1e-6), below
`poly_lo`. It is therefore rejected by the fail-closed gate. This is a
behavior change versus v3.3.x: a window that previously produced a label
via Chebyshev extrapolation now returns `idle_observe`. Scope of the
WASM runtime is consequently "validated for eigenvalues in
`[poly_lo, poly_hi]`".

## W-3 parity scope

Of the 344 finite windows in the W-3 sets, 96 synthetic pressure windows
fall outside the interval and are rejected by both sides; the 60 session
windows and 132 PhysionetMI windows remain accepted. No accepted window
falls outside the interval. Parity on accepted windows: 0 class swaps,
0 abstention disagreements.