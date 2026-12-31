# P9 Digital Twin — Evaluation Protocol (pre-registered)

Date: 2026-12-31. Status: pre-registered before the n-scaling run.

## 1. Scope

This protocol governs the evaluation of the digital twin (P9) on BNCI2014_001,
9 subjects, 0train -> 1test. It does not change INV-03. INV-03 stays as defined
in `scripts/eval_twin_p9.py`: `ratio = d_twin / d_real`, pass if `ratio <= 1.2`,
where `d_real = log_euclid(mean_band_cov(train), mean_band_cov(test))` and
`d_twin = log_euclid(mean_band_cov(twin), mean_band_cov(test))`, with
`mean_band_cov` the arithmetic mean of per-trial band covariances (mu band,
8-13 Hz, unless stated).

## 2. Pre-committed rule (formalized after v1.2)

Formalized on 2026-12-31, after the v1.2 result was seen. Recorded here with
that note so the rule is versioned, not only conversational.

Rule: if the mean shift of the generator (diagnostic 0, max over classes/bands
of `d_mean_twin_vs_0train`) is approximately zero, then the INV-03 failure of
the high-dispersion mode is NOT treated as a generator bias, and INV-03 is NOT
redefined. The high-dispersion mode stays experimental.

## 3. Diagnostic 0 (mean shift)

For each subject, for each class and band:
- `d_mean_twin_vs_0train = log_euclid(mean_band_cov(twin_trials), mean_band_cov(real_train_trials))`.
Report max and mean over classes/bands per subject.

Columns (named): `subject, class, band, d_mean_twin_vs_0train, d_0train_vs_1test`.

Persisted output: `artifacts/diagnostic0_v12.json` (gitignored), with commit hash,
seed and script version.

## 4. n-scaling diagnostic (post-hoc, does not replace INV-03)

Question: is the INV-03 failure of the anisotropic mode caused by Monte Carlo
noise in the mean of n generated trials?

Procedure:
- Use the anisotropic (v1.2) profile, same seeds and profiles as `eval_twin_p9.py`.
- For each subject, for n in {144, 1440, 14400}:
  - Generate n trials total, class proportions matching the subject's 0train labels.
  - Compute `d_gen_tr = log_euclid(mean_band_cov(gen), mean_band_cov(real_train))` (mu band).
  - Compute `d_twin = log_euclid(mean_band_cov(gen), mean_band_cov(real_test))`.
  - Compute `ratio = d_twin / d_real` (d_real fixed from real data).
  - Record: n, d_gen_tr, d_twin, d_real, ratio, passes (ratio <= 1.2).

Prediction (written before running):
- If d_gen_tr falls ~1/sqrt(n) and INV-03 passes at large n: the failure is
  Monte Carlo noise. The metric is ill-conditioned when d_real is small.
- If d_gen_tr plateaus: there is a real bias; the tangent-space
  non-commutativity hypothesis (recentring path on the manifold) returns.

Result label: `INV-03@n_large`, diagnostic post-hoc. It does not replace the
official INV-03.

## 5. In-sample caveat

The anisotropic mode uses a Wishart scale factor 0.7 fitted on the same 9
subjects. Until it is derived analytically or fitted by LOSO, the anisotropic
mode is in-sample. Reported as such in the CHANGELOG and release notes.

## 6. Mode selection

Default mode: v1.0 (no dispersion). Experimental mode: v1.2 anisotropic,
behind `dispersion_mode` in {none, isotropic, anisotropic}.

The twin is NOT scientific evidence and NOT augmentation data. It stays in the
test bench until a held-out (LOSO) validation removes the "experimental" label
(target: v3.2.1).
