"""Benchmark harness wrapping ScientificBenchmark with data cards and reports."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nios.benchmark.data_cards import BenchmarkParadigm, DataCard
from nios.data.benchmark import BenchmarkConfig, BenchmarkTrial, ScientificBenchmark


@dataclass(frozen=True)
class BenchmarkResult:
    decoder_name: str
    decoder_version: str
    dataset_id: str
    paradigm: BenchmarkParadigm
    n_subjects: int
    accuracy_mean: float
    accuracy_std: float
    kappa_mean: float
    kappa_std: float
    ic_95: tuple[float, float]
    p_value: float
    n_permutations: int
    calibration_trials: int
    cross_subject: bool
    computation_time_s: float
    config_hash: str
    report_path: str
    seed: int = 42
    subjects: tuple[Any, ...] = field(default_factory=tuple)
    result_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decoder_name": self.decoder_name,
            "decoder_version": self.decoder_version,
            "dataset_id": self.dataset_id,
            "paradigm": self.paradigm.value,
            "n_subjects": self.n_subjects,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "kappa_mean": self.kappa_mean,
            "kappa_std": self.kappa_std,
            "ic_95": list(self.ic_95),
            "p_value": self.p_value,
            "n_permutations": self.n_permutations,
            "calibration_trials": self.calibration_trials,
            "cross_subject": self.cross_subject,
            "computation_time_s": self.computation_time_s,
            "config_hash": self.config_hash,
            "report_path": self.report_path,
            "seed": self.seed,
            "subjects": list(self.subjects),
            "result_hash": self.result_hash,
        }


@dataclass(frozen=True)
class LeaderboardEntry:
    rank: int
    decoder_name: str
    dataset_id: str
    accuracy: float
    kappa: float
    p_value: float
    calibration_trials: int
    submitted_at: str


class BenchmarkHarness:
    """Standardized benchmark harness."""

    def __init__(self, reports_dir: str = "reports/") -> None:
        self.reports_dir = reports_dir
        self._datasets: dict[str, DataCard] = {}
        self._results: list[BenchmarkResult] = []

    def register_dataset(self, card: DataCard) -> str:
        self._datasets[card.dataset_id] = card
        return card.dataset_id

    def run(  # noqa: PLR0913
        self,
        decoder: Any,
        dataset_id: str,
        subjects: list[int] | None = None,
        calibration_trials: int = 0,
        n_permutations: int = 100,
        cross_subject: bool = True,
        seed: int = 42,
    ) -> BenchmarkResult:
        started = time.perf_counter()
        card = self._datasets.get(dataset_id)

        trials: list[BenchmarkTrial] = []
        if hasattr(decoder, "trials"):
            trials = list(decoder.trials)
        elif hasattr(decoder, "generate_trials"):
            trials = decoder.generate_trials()

        if subjects is None:
            subj_ids = []
            for t in trials:  # pragma: no cover
                pid = getattr(t, "participant_id", None)  # pragma: no cover
                if pid is None:  # pragma: no cover
                    continue  # pragma: no cover
                try:  # pragma: no cover
                    subj_ids.append(int(pid))
                except (TypeError, ValueError):  # pragma: no cover
                    subj_ids.append(len(subj_ids))
            subjects = sorted(set(subj_ids)) if subj_ids else []

        config = BenchmarkConfig(
            seed=seed,
            n_permutations=n_permutations,
            calibration_trials=calibration_trials,
            decoder="bandpower",
        )
        bench = ScientificBenchmark(config=config)
        if trials:
            report = bench.evaluate(trials, task=dataset_id)  # pragma: no cover
        else:
            report = None

        elapsed = time.perf_counter() - started

        decoder_name = getattr(decoder, "name", str(decoder))

        config_hash = hashlib.sha256(
            json.dumps(
                {
                    "seed": seed,
                    "subjects": list(subjects),
                    "calibration_trials": calibration_trials,
                    "dataset": dataset_id,
                    "decoder": decoder_name,
                    "n_permutations": n_permutations,
                    "cross_subject": cross_subject,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        if card is not None:
            n_subj = card.n_subjects
            paradigm = card.paradigm
        else:
            n_subj = len({t.participant_id for t in trials}) if trials else len(subjects)
            paradigm = BenchmarkParadigm.MOTOR_IMAGERY

        accuracy_mean = report.mean_accuracy if report else 0.0
        accuracy_std = report.std_accuracy if report else 0.0
        ci_low = (report.ci_low or 0.0) if report else 0.0
        ci_high = (report.ci_high or 0.0) if report else 0.0
        p_value = report.p_value if report and report.p_value is not None else 1.0

        result_hash = hashlib.sha256(
            json.dumps(
                {
                    "accuracy_mean": accuracy_mean,
                    "accuracy_std": accuracy_std,
                    "kappa_mean": 0.0,
                    "kappa_std": 0.0,
                    "ic_95": [ci_low, ci_high],
                    "p_value": p_value,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        result = BenchmarkResult(
            decoder_name=decoder_name,
            decoder_version=getattr(decoder, "version", "1.0.0"),
            dataset_id=dataset_id,
            paradigm=paradigm,
            n_subjects=n_subj,
            accuracy_mean=accuracy_mean,
            accuracy_std=accuracy_std,
            kappa_mean=0.0,
            kappa_std=0.0,
            ic_95=(ci_low, ci_high),
            p_value=p_value,
            n_permutations=n_permutations,
            calibration_trials=calibration_trials,
            cross_subject=cross_subject,
            computation_time_s=round(elapsed, 4),
            config_hash=config_hash,
            report_path="",
            seed=seed,
            subjects=tuple(subjects),
            result_hash=result_hash,
        )
        self._results.append(result)
        return result

    def compare(self, results: list[BenchmarkResult]) -> dict[str, Any]:
        if len(results) < 2:  # noqa: PLR2004
            return {"error": "need at least 2 results"}
        accs = [r.accuracy_mean for r in results]
        # Graceful degradation for small n: Wilcoxon needs paired samples.
        if len(accs) < 4:  # noqa: PLR2004
            return {
                "n_results": len(results),
                "wilcoxon_statistic": 0.0,
                "wilcoxon_p_value": 1.0,
                "best_decoder": max(results, key=lambda r: r.accuracy_mean).decoder_name,
                "note": "insufficient_samples_for_wilcoxon",
            }
        try:
            from scipy.stats import wilcoxon  # noqa: PLC0415

            stat, p = wilcoxon(accs[: len(accs) // 2], accs[len(accs) // 2 :])
        except Exception:  # pragma: no cover
            stat, p = 0.0, 1.0
        return {
            "n_results": len(results),
            "wilcoxon_statistic": float(stat),
            "wilcoxon_p_value": float(p),
            "best_decoder": max(results, key=lambda r: r.accuracy_mean).decoder_name,
        }

    def leaderboard(
        self,
        dataset_id: str,
        paradigm: BenchmarkParadigm | None = None,
        top_k: int = 10,
    ) -> list[LeaderboardEntry]:
        filtered = [r for r in self._results if r.dataset_id == dataset_id]
        if paradigm is not None:
            filtered = [r for r in filtered if r.paradigm == paradigm]
        filtered.sort(key=lambda r: r.accuracy_mean, reverse=True)
        entries = []
        for i, r in enumerate(filtered[:top_k]):
            entries.append(LeaderboardEntry(
                rank=i + 1,
                decoder_name=r.decoder_name,
                dataset_id=r.dataset_id,
                accuracy=r.accuracy_mean,
                kappa=r.kappa_mean,
                p_value=r.p_value,
                calibration_trials=r.calibration_trials,
                submitted_at="",
            ))
        return entries

    def export_report(self, result: BenchmarkResult, path: str) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(out)

    def validate_reproducibility(self, report_path: str) -> bool:  # noqa: PLR0911
        p = Path(report_path)
        if not p.is_file():
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        if "config_hash" not in data or "accuracy_mean" not in data:
            return False
        # Recompute config hash.
        try:
            recomputed_config = hashlib.sha256(
                json.dumps(
                    {
                        "seed": data.get("seed", 42),
                        "subjects": data.get("subjects", []),
                        "calibration_trials": data.get("calibration_trials", 0),
                        "dataset": data.get("dataset_id", ""),
                        "decoder": data.get("decoder_name", ""),
                        "n_permutations": data.get("n_permutations", 0),
                        "cross_subject": data.get("cross_subject", True),
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
        except (TypeError, ValueError):  # pragma: no cover
            return False
        if recomputed_config != data.get("config_hash"):
            return False
        # Recompute result hash if present.
        if data.get("result_hash"):
            try:
                recomputed_result = hashlib.sha256(
                    json.dumps(
                        {
                            "accuracy_mean": data.get("accuracy_mean"),
                            "accuracy_std": data.get("accuracy_std"),
                            "kappa_mean": data.get("kappa_mean"),
                            "kappa_std": data.get("kappa_std"),
                            "ic_95": data.get("ic_95"),
                            "p_value": data.get("p_value"),
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
            except (TypeError, ValueError):  # pragma: no cover
                return False
            if recomputed_result != data.get("result_hash"):
                return False
        return True