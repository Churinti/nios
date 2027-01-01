# Telemetry & Sustainability Contract (v3 — P15)

## Scope

Measure and report energy and carbon cost per inference for the NIOS runtime.
The contract is non-blocking: no runtime behaviour changes are required to
collect the metrics.

## Canonical ledger schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "NIOSTelemetrySustainabilityReport",
  "type": "object",
  "required": ["schema_version", "run_id", "wall_time_s", "n_inferences", "energy_method"],
  "properties": {
    "schema_version": { "type": "string", "enum": ["1.0"] },
    "run_id": { "type": "string" },
    "checkpoint_sha256": { "type": ["string", "null"] },
    "device": { "type": "string" },
    "wall_time_s": { "type": "number", "minimum": 0 },
    "n_inferences": { "type": "integer", "minimum": 0 },
    "latency_ms_per_inference": { "type": "number", "minimum": 0 },
    "energy_kwh": { "type": ["number", "null"] },
    "energy_method": {
      "type": "string",
      "enum": ["unmeasured", "rapl", "nvml", "tdp_estimate"]
    },
    "grid_gco2_per_kwh": { "type": ["number", "null"] },
    "carbon_gco2e": { "type": ["number", "null"] }
  },
  "additionalProperties": false
}
```

## Acceptance invariants

- AC-15.1: every `decode()` emits one record when telemetry is enabled.
- AC-15.2: telemetry is opt-in (disabled by default).
- AC-15.3: no change to `decode()` numerical output when telemetry is on.
- AC-15.4: records are append-only and never contain raw neural signal.
- AC-15.5: report aggregates mean energy/carbon per backend and per model.
- AC-15.6: if `energy_method == "unmeasured"`, then `energy_kwh` must be `null`.

## Dependencies

None new. Uses existing latency profiler and metadata.

## Risks

- Energy measurement accuracy varies by hardware; document estimation method.
- Carbon factors are region/time dependent; keep configurable.