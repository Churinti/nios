# Benchmark/Leaderboard Contract (v3.0.2 — P12)

## Scope

Transform existing MOABB integration into standardized benchmark harness with
data cards, comparable reports, and CLI leaderboard.

## API

See `src/nios/benchmark/` package:
- `BenchmarkParadigm` enum
- `DataCard` frozen dataclass
- `BenchmarkResult` frozen dataclass
- `LeaderboardEntry` frozen dataclass
- `BenchmarkHarness` class with register_dataset, run, compare, leaderboard, export_report, validate_reproducibility

## Acceptance Criteria

- AC-12.1: Data cards for PhysionetMI, BNCI2014_001, Lee2019_MI
- AC-12.2: Reproducible: same seed -> same results
- AC-12.3: Leaderboard functional via CLI
- AC-12.4: Statistical comparison with Wilcoxon paired
- AC-12.5: Reproducibility validation for existing reports
- AC-12.6: CLI `nios benchmark run` functional
- AC-12.7: Backward compat: v2.12 reports readable by new harness
- AC-12.8: test coverage >= 90%

## Dependencies

ScientificBenchmark (existing), MOABB (optional), reports/ (existing).

## Risks

- MOABB API changes between versions. Mitigate with version pin and immutable data cards.
- Public leaderboard requires server infrastructure; keep local/CLI for v3.0.2.