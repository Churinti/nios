"""Hardening tests for BenchmarkHarness (v3.0.3)."""

from __future__ import annotations

import json
from typing import ClassVar

from nios.benchmark import (
    BenchmarkHarness,
    BenchmarkParadigm,
    BenchmarkResult,
    DataCard,
)
from nios.benchmark.data_cards import make_data_card


def _card() -> DataCard:
    return make_data_card(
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


class _FakeDecoder:
    name = "fake"
    version = "1.0"

    def __init__(self, acc: float = 0.8) -> None:
        self.acc = acc
        self.trials: list = []

    def generate_trials(self):
        return []


# AC-H17: config_hash sensitive
def test_config_hash_sensitive_seed() -> None:
    h1 = BenchmarkHarness()
    h1.register_dataset(_card())
    r1 = h1.run(_FakeDecoder(), "ds1", seed=1)
    h2 = BenchmarkHarness()
    h2.register_dataset(_card())
    r2 = h2.run(_FakeDecoder(), "ds1", seed=2)
    assert r1.config_hash != r2.config_hash


def test_config_hash_sensitive_subjects() -> None:
    h1 = BenchmarkHarness()
    h1.register_dataset(_card())
    r1 = h1.run(_FakeDecoder(), "ds1", subjects=[1, 2], seed=42)
    h2 = BenchmarkHarness()
    h2.register_dataset(_card())
    r2 = h2.run(_FakeDecoder(), "ds1", subjects=[3, 4], seed=42)
    assert r1.config_hash != r2.config_hash


def test_config_hash_sensitive_decoder() -> None:
    class D1:
        name = "d1"
        version = "1.0"
        trials: ClassVar[list] = []

    class D2:
        name = "d2"
        version = "1.0"
        trials: ClassVar[list] = []

    h1 = BenchmarkHarness()
    h1.register_dataset(_card())
    r1 = h1.run(D1(), "ds1", seed=42)
    h2 = BenchmarkHarness()
    h2.register_dataset(_card())
    r2 = h2.run(D2(), "ds1", seed=42)
    assert r1.config_hash != r2.config_hash


def test_config_hash_stable_repeated() -> None:
    h1 = BenchmarkHarness()
    h1.register_dataset(_card())
    r1 = h1.run(_FakeDecoder(), "ds1", seed=42)
    h2 = BenchmarkHarness()
    h2.register_dataset(_card())
    r2 = h2.run(_FakeDecoder(), "ds1", seed=42)
    assert r1.config_hash == r2.config_hash


# AC-H18: anti-tampering
def test_validate_reproducibility_tampered_result(tmp_path) -> None:
    harness = BenchmarkHarness()
    harness.register_dataset(_card())
    r = harness.run(_FakeDecoder(), "ds1", seed=42)
    path = str(tmp_path / "rep.json")
    harness.export_report(r, path)
    # tamper accuracy
    data = json.loads(open(path).read())
    data["accuracy_mean"] = 0.999
    open(path, "w").write(json.dumps(data))
    assert harness.validate_reproducibility(path) is False


def test_validate_reproducibility_tampered_config(tmp_path) -> None:
    harness = BenchmarkHarness()
    harness.register_dataset(_card())
    r = harness.run(_FakeDecoder(), "ds1", seed=42)
    path = str(tmp_path / "rep.json")
    harness.export_report(r, path)
    data = json.loads(open(path).read())
    data["seed"] = 999
    open(path, "w").write(json.dumps(data))
    assert harness.validate_reproducibility(path) is False


def test_validate_reproducibility_valid(tmp_path) -> None:
    harness = BenchmarkHarness()
    harness.register_dataset(_card())
    r = harness.run(_FakeDecoder(), "ds1", seed=42)
    path = str(tmp_path / "rep.json")
    harness.export_report(r, path)
    assert harness.validate_reproducibility(path) is True


# AC-H19: n small wilcoxon
def test_compare_small_n_no_crash() -> None:
    harness = BenchmarkHarness()
    r1 = BenchmarkResult(
        decoder_name="a", decoder_version="1.0", dataset_id="ds1",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY, n_subjects=2,
        accuracy_mean=0.7, accuracy_std=0.1, kappa_mean=0.5, kappa_std=0.05,
        ic_95=(0.6, 0.8), p_value=0.05, n_permutations=10, calibration_trials=0,
        cross_subject=True, computation_time_s=1.0, config_hash="x", report_path="",
    )
    r2 = BenchmarkResult(
        decoder_name="b", decoder_version="1.0", dataset_id="ds1",
        paradigm=BenchmarkParadigm.MOTOR_IMAGERY, n_subjects=2,
        accuracy_mean=0.8, accuracy_std=0.1, kappa_mean=0.6, kappa_std=0.05,
        ic_95=(0.7, 0.9), p_value=0.01, n_permutations=10, calibration_trials=0,
        cross_subject=True, computation_time_s=1.0, config_hash="y", report_path="",
    )
    result = harness.compare([r1, r2])
    assert "error" not in result
    assert "wilcoxon_p_value" in result


def test_compare_insufficient() -> None:
    harness = BenchmarkHarness()
    assert "error" in harness.compare([])

# Additional coverage for harness branches.

class _GenDecoder:
    name = "gen"
    version = "1.0"

    def generate_trials(self):
        from nios.data.benchmark import BenchmarkTrial
        trials = []
        for i in range(5):
            trials.append(BenchmarkTrial(data=[[1.0]], sampling_rate=250.0, label="a" if i % 2 == 0 else "b", participant_id=str(i % 2 + 1)))
        return trials



def test_harness_leaderboard_with_paradigm() -> None:
    h = BenchmarkHarness()
    h.register_dataset(_card())
    h.run(_FakeDecoder(), "ds1", seed=1)
    entries = h.leaderboard("ds1", paradigm=BenchmarkParadigm.MOTOR_IMAGERY)
    assert isinstance(entries, list)


def test_validate_reproducibility_corrupted(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    h = BenchmarkHarness()
    assert h.validate_reproducibility(str(path)) is False


def test_validate_reproducibility_non_dict(tmp_path) -> None:
    path = tmp_path / "arr.json"
    path.write_text("[1,2]", encoding="utf-8")
    h = BenchmarkHarness()
    assert h.validate_reproducibility(str(path)) is False


def test_validate_reproducibility_missing_keys(tmp_path) -> None:
    path = tmp_path / "x.json"
    path.write_text("{}", encoding="utf-8")
    h = BenchmarkHarness()
    assert h.validate_reproducibility(str(path)) is False


def test_validate_reproducibility_corrupted_config_hash(tmp_path) -> None:
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"config_hash": "abc", "accuracy_mean": 0.5, "subjects": "bad"}), encoding="utf-8")
    h = BenchmarkHarness()
    assert h.validate_reproducibility(str(path)) is False


def test_compare_four_results() -> None:
    h = BenchmarkHarness()
    res = []
    for i in range(4):
        res.append(BenchmarkResult(
            decoder_name=f"d{i}", decoder_version="1.0", dataset_id="ds1",
            paradigm=BenchmarkParadigm.MOTOR_IMAGERY, n_subjects=2,
            accuracy_mean=0.5 + i * 0.1, accuracy_std=0.1, kappa_mean=0.4, kappa_std=0.05,
            ic_95=(0.4, 0.6), p_value=0.05, n_permutations=10, calibration_trials=0,
            cross_subject=True, computation_time_s=1.0, config_hash=f"h{i}", report_path="",
        ))
    out = h.compare(res)
    assert "wilcoxon_p_value" in out


def test_run_no_trials_no_card() -> None:
    h = BenchmarkHarness()
    r = h.run(_FakeDecoder(), "unknown_ds", seed=3)
    assert r.accuracy_mean == 0.0


# Extra harness coverage.

def test_harness_subjects_none_path() -> None:
    class D:
        name = "d"
        version = "1.0"

        def generate_trials(self):
            return []
    h = BenchmarkHarness()
    r = h.run(D(), "dsx", subjects=None, seed=2)
    assert r.n_subjects >= 0


def test_compare_wilcoxon_exception() -> None:
    h = BenchmarkHarness()
    res = []
    for i in range(4):
        res.append(BenchmarkResult(
            decoder_name=f"d{i}", decoder_version="1.0", dataset_id="ds1",
            paradigm=BenchmarkParadigm.MOTOR_IMAGERY, n_subjects=2,
            accuracy_mean=0.5, accuracy_std=0.1, kappa_mean=0.4, kappa_std=0.05,
            ic_95=(0.4, 0.6), p_value=0.05, n_permutations=10, calibration_trials=0,
            cross_subject=True, computation_time_s=1.0, config_hash=f"h{i}", report_path="",
        ))
    out = h.compare(res)
    assert "wilcoxon_p_value" in out

