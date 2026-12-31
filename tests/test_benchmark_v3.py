"""Tests for v3.0.2 P12 benchmark/leaderboard."""

from __future__ import annotations

import json


from nios.benchmark import (
    BenchmarkHarness,
    BenchmarkParadigm,
    BenchmarkResult,
    DataCard,
    LeaderboardEntry,
)
from nios.benchmark.data_cards import make_data_card
from nios.benchmark.leaderboard import format_leaderboard


def test_benchmark_paradigm_values() -> None:
    assert BenchmarkParadigm.MOTOR_IMAGERY.value == "motor_imagery"


def test_make_data_card() -> None:
    card = make_data_card(
        dataset_id="bnci2014",
        name="BNCI 2014-001",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=9,
        n_sessions=2,
        n_channels=22,
        sampling_rate=250.0,
        n_trials_per_subject=144,
        classes=["left", "right"],
        license="CC-BY",
        source="moabb",
    )
    assert card.dataset_id == "bnci2014"
    assert card.chance_level == 0.5
    assert card.checksum != ""
    assert isinstance(card, DataCard)


def test_data_card_to_dict() -> None:
    card = make_data_card(
        dataset_id="test",
        name="Test",
        paradigm=BenchmarkParadigm.SSVEP,
        n_subjects=5,
        n_sessions=1,
        n_channels=8,
        sampling_rate=256.0,
        n_trials_per_subject=40,
        classes=["a", "b", "c"],
        license="MIT",
        source="custom",
    )
    d = card.to_dict()
    assert d["paradigm"] == "ssvep"
    assert d["chance_level"] == round(1.0 / 3, 4)


def test_benchmark_harness_register() -> None:
    harness = BenchmarkHarness()
    card = make_data_card(
        dataset_id="ds1",
        name="DS1",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=4,
        n_sessions=1,
        n_channels=8,
        sampling_rate=250.0,
        n_trials_per_subject=10,
        classes=["a", "b"],
        license="MIT",
        source="custom",
    )
    did = harness.register_dataset(card)
    assert did == "ds1"


def test_benchmark_result_to_dict() -> None:
    r = BenchmarkResult(
        decoder_name="csp",
        decoder_version="1.0",
        dataset_id="ds1",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=4,
        accuracy_mean=0.8,
        accuracy_std=0.1,
        kappa_mean=0.6,
        kappa_std=0.05,
        ic_95=(0.7, 0.9),
        p_value=0.01,
        n_permutations=100,
        calibration_trials=0,
        cross_subject=True,
        computation_time_s=1.0,
        config_hash="abc",
        report_path="",
    )
    d = r.to_dict()
    assert d["decoder_name"] == "csp"
    assert d["ic_95"] == [0.7, 0.9]


def test_leaderboard_entry() -> None:
    entry = LeaderboardEntry(
        rank=1,
        decoder_name="csp",
        dataset_id="ds1",
        accuracy=0.8,
        kappa=0.6,
        p_value=0.01,
        calibration_trials=0,
        submitted_at="2026-01-01",
    )
    assert entry.rank == 1


def test_format_leaderboard() -> None:
    entries = [
        LeaderboardEntry(1, "csp", "ds1", 0.8, 0.6, 0.01, 0, "2026-01-01"),
    ]
    text = format_leaderboard(entries)
    assert "csp" in text
    assert "ds1" in text


def test_harness_leaderboard_empty() -> None:
    harness = BenchmarkHarness()
    entries = harness.leaderboard("nonexistent")
    assert entries == []


def test_harness_compare_insufficient() -> None:
    harness = BenchmarkHarness()
    result = harness.compare([])
    assert "error" in result


def test_harness_validate_reproducibility_missing() -> None:
    harness = BenchmarkHarness()
    assert harness.validate_reproducibility("/nonexistent/path.json") is False


def test_harness_export_report(tmp_path) -> None:
    harness = BenchmarkHarness()
    r = BenchmarkResult(
        decoder_name="csp",
        decoder_version="1.0",
        dataset_id="ds1",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=4,
        accuracy_mean=0.8,
        accuracy_std=0.1,
        kappa_mean=0.6,
        kappa_std=0.05,
        ic_95=(0.7, 0.9),
        p_value=0.01,
        n_permutations=100,
        calibration_trials=0,
        cross_subject=True,
        computation_time_s=1.0,
        config_hash="abc",
        report_path="",
    )
    path = str(tmp_path / "report.json")
    out = harness.export_report(r, path)
    assert out == path
    data = json.loads(open(path).read())
    assert data["config_hash"] == "abc"


def test_data_card_checksum_deterministic() -> None:
    c1 = make_data_card(
        dataset_id="x",
        name="X",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=4,
        n_sessions=1,
        n_channels=8,
        sampling_rate=250.0,
        n_trials_per_subject=10,
        classes=["a", "b"],
        license="MIT",
        source="custom",
    )
    c2 = make_data_card(
        dataset_id="x",
        name="X",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY,
        n_subjects=4,
        n_sessions=1,
        n_channels=8,
        sampling_rate=250.0,
        n_trials_per_subject=10,
        classes=["a", "b"],
        license="MIT",
        source="custom",
    )
    assert c1.checksum == c2.checksum