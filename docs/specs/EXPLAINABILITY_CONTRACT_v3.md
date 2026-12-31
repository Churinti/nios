# Explainable Attribution Contract (v3.0.2 — P10)

## Scope

Channel/band attribution for existing decoders (bandpower, CSP+LDA, Riemann MDM,
ONNX v2) with neurophysiological plausibility validation.

## API

See `src/nios/explainability/` package:
- `AttributionMethod` enum
- `ChannelAttribution`, `BandAttribution`, `AttributionReport`, `PlausibilityResult`
- `NeuralAttributor` class with `explain`, `explain_batch`, `aggregate_session`

## Acceptance Criteria

- AC-10.1: Channel salience correlation with ERD/ERS template >= 0.6 on 9/9 BNCI subjects
- AC-10.2: mu (8-13 Hz) and beta (13-30 Hz) in top-3 bands for CSP decoder, 100% subjects
- AC-10.3: ONNX v2 attribution parity with Python pipeline >= 0.90 correlation
- AC-10.4: plausibility_check.erd_ers_consistent >= 70% of correct decisions
- AC-10.5: correct decisions have higher plausibility than incorrect, p < 0.05
- AC-10.6: computation_time_ms per trial < 500ms
- AC-10.7: test coverage >= 90%
- AC-10.8: CLI `nios explain --report <file> --json` functional
- AC-10.9: deterministic checksum with seed, 100% reproducible

## Dependencies

numpy, scikit-learn, onnxruntime (already installed). No new dependencies.

## Risks

- Integrated Gradients requires differentiability; use perturbation-based fallback for CSP+LDA and Riemann MDM.
- Plausibility is paradigm-dependent; start with motor imagery, document limitations for SSVEP/P300.