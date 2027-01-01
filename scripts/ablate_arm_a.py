# ruff: noqa: N803, N806, E501
"""Ablation of arm A (MDM + EA) on BNCI2014_001 (LOSO, 9 subjects).

Varies one factor at a time against the historical 0.684 accuracy baseline
produced by scripts/train_motor_imagery_v2_onnx.py. Prints a per-subject table
and writes reports/ablate_arm_a.json.

Factors:
  F_EA   EA scope: none | per_subject (train-script style) | grouped (run_p1 style)
  F_DEC  decoder: riemann_mdm (CovarianceFeatures+MDM) | riemann_ea (RiemannEAPipeline)
  F_FILT filter: none | bandpass 0.3-75 Hz
  F_WIN  window: full (1001 samples) | 3 s (750 samples)
  F_SESS sessions: all (0-5) | first session only
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scipy.signal import butter, filtfilt

from nios.data.benchmark import trials_from_epochs
from nios.data.decoders import build_decoder, euclidean_alignment
from nios.data.motor_imagery import RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
SUBJECTS = list(range(1, 10))
LABELS = ("left_hand", "right_hand")


def load_subject_epochs(sid: int, paradigm: str = "LeftRightImagery") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    provider = NeuralDatasetProvider()
    kwargs: dict = {
        "dataset_name": "BNCI2014_001",
        "subject_id": sid,
        "channels": CHANNELS,
    }
    if paradigm == "MotorImagery":
        kwargs.update(paradigm_name="MotorImagery", events=["left_hand", "right_hand"], n_classes=2)
    else:
        kwargs.update(paradigm_name="LeftRightImagery")
    rec = provider.load_moabb(**kwargs)
    trials = trials_from_epochs(rec)
    X = np.asarray([t.data for t in trials], dtype=np.float64)
    y = np.asarray([0 if t.label == "left_hand" else 1 for t in trials], dtype=int)
    np.asarray([int(t.session_id) for t in trials], dtype=int) if False else None
    # session ids come from record; reconstruct from trials (session_id stored)
    sess = np.asarray([int(t.session_id) for t in trials], dtype=int)
    return X, y, sess


def per_subject_ea(X: np.ndarray) -> np.ndarray:
    """Whiten each subject's epochs by its own mean covariance (train-script style)."""
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in X], dtype=float)
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.einsum("ij,njk->nik", whitener, X)


def bandpass(X: np.ndarray, sr: float = 250.0) -> np.ndarray:
    nyq = sr / 2.0
    low = 0.3 / nyq
    high = min(75.0 / nyq, 0.99)
    b, a = butter(4, [low, high], btype="band")
    return filtfilt(b, a, X, axis=-1)


def crop_window(X: np.ndarray, n_samples: int) -> np.ndarray:
    return X[:, :, :n_samples]


# ruff: noqa: PLR0913
def run_variant(
    name: str,
    *,
    ea_scope: str,
    decoder: str,
    filt: bool,
    window: int | None,
    sessions: str,
    paradigm: str = "LeftRightImagery",
) -> dict:
    # Load.
    X_by: dict[int, np.ndarray] = {}
    y_by: dict[int, np.ndarray] = {}
    sess_by: dict[int, np.ndarray] = {}
    for sid in SUBJECTS:
        X, y, s = load_subject_epochs(sid, paradigm)
        if sessions == "first":
            mask = s == s.min()  # keep first session id
            # actually keep session 0
            mask = s == 0
            X, y, s = X[mask], y[mask], s[mask]
        if filt:
            X = bandpass(X)
        if window is not None:
            X = crop_window(X, window)
        if ea_scope == "per_subject":
            X = per_subject_ea(X)
        X_by[sid] = X
        y_by[sid] = y
        sess_by[sid] = s

    per_subject: dict[int, dict] = {}
    for test_sid in SUBJECTS:
        train_X = np.concatenate([X_by[s] for s in SUBJECTS if s != test_sid], axis=0)
        train_y = np.concatenate([y_by[s] for s in SUBJECTS if s != test_sid], axis=0)
        test_X = X_by[test_sid]
        test_y = y_by[test_sid]
        train_groups = np.concatenate(
            [np.full(len(y_by[s]), s, dtype=int) for s in SUBJECTS if s != test_sid], axis=0
        )

        if ea_scope == "grouped":
            all_epochs = np.concatenate([train_X, test_X], axis=0)
            all_groups = np.concatenate([train_groups, np.full(len(test_y), test_sid, dtype=int)], axis=0)
            aligned = _align_grouped(all_epochs, all_groups)
            trX = aligned[: len(train_y)]
            teX = aligned[len(train_y):]
        elif ea_scope == "per_subject":
            trX, teX = train_X, test_X
        else:  # none
            trX, teX = train_X, test_X

        if decoder == "riemann_ea":
            pipe = RiemannEAPipeline(channels=tuple(CHANNELS))
            pipe.fit(trX, [LABELS[i] for i in train_y.tolist()])
            preds = []
            for epoch in teX:
                intent, _ = pipe.predict(epoch, 250.0)
                preds.append(0 if intent in ("focus", "left_hand") else 1)
            pred = np.asarray(preds, dtype=int)
        else:
            model = build_decoder("riemann_mdm", sampling_rate=250.0)
            model.fit(trX, train_y)
            pred = model.predict(teX)

        kappa = float(cohen_kappa_score(test_y, pred, labels=[0, 1]))
        acc = float(balanced_accuracy_score(test_y, pred))
        per_subject[test_sid] = {"kappa": kappa, "balanced_accuracy": acc, "n": len(test_y)}

    kappas = [v["kappa"] for v in per_subject.values()]
    accs = [v["balanced_accuracy"] for v in per_subject.values()]
    return {
        "name": name,
        "params": {
            "ea_scope": ea_scope,
            "decoder": decoder,
            "filter": filt,
            "window": window,
            "sessions": sessions,
            "paradigm": paradigm,
        },
        "mean_kappa": float(np.mean(kappas)),
        "std_kappa": float(np.std(kappas)),
        "mean_accuracy": float(np.mean(accs)),
        "per_subject": {str(k): v for k, v in per_subject.items()},
    }


def _align_grouped(epochs, group_array):
    aligned = np.array(epochs, dtype=float, copy=True)
    for group in np.unique(group_array):
        mask = group_array == group
        aligned[mask] = euclidean_alignment(epochs[mask])
    return aligned


def confusion_matrix(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def main() -> None:
    variants = [
        # Historical baseline (train-script style): per-subject EA + RiemannEAPipeline (global whitener).
        ("H0_hist", {"ea_scope": "per_subject", "decoder": "riemann_ea", "filt": False, "window": None, "sessions": "all"}),
        # run_p1 arm A style: grouped EA + riemann_mdm.
        ("A_runp1", {"ea_scope": "grouped", "decoder": "riemann_mdm", "filt": False, "window": None, "sessions": "all"}),
        # Per-subject EA + riemann_mdm (no global whitener).
        ("A_persubj_mdm", {"ea_scope": "per_subject", "decoder": "riemann_mdm", "filt": False, "window": None, "sessions": "all"}),
        # No EA + riemann_mdm.
        ("A_noEA_mdm", {"ea_scope": "none", "decoder": "riemann_mdm", "filt": False, "window": None, "sessions": "all"}),
        # No EA + riemann_ea pipeline (global whitener only).
        ("A_noEA_riea", {"ea_scope": "none", "decoder": "riemann_ea", "filt": False, "window": None, "sessions": "all"}),
        # Bandpass on top of run_p1 style.
        ("A_bp", {"ea_scope": "grouped", "decoder": "riemann_mdm", "filt": True, "window": None, "sessions": "all"}),
        # 3s window.
        ("A_3s", {"ea_scope": "grouped", "decoder": "riemann_mdm", "filt": False, "window": 750, "sessions": "all"}),
        # First session only.
        ("A_sess0", {"ea_scope": "grouped", "decoder": "riemann_mdm", "filt": False, "window": None, "sessions": "first"}),
    ]

    results = []
    for name, params in variants:
        t0 = time.perf_counter()
        r = run_variant(name, **params)
        r["wall_time_s"] = round(time.perf_counter() - t0, 2)
        results.append(r)
        print(f"{name:16s}  kappa={r['mean_kappa']:.4f}  acc={r['mean_accuracy']:.4f}  ({r['wall_time_s']}s)")

    # Confusion matrices for S5 and S8 for the run_p1-style variant.
    cm_report = {}
    for variant_name in ("A_runp1",):
        vr = next(r for r in results if r["name"] == variant_name)
        cm_report[variant_name] = vr["per_subject"]

    out = {
        "dataset": "BNCI2014_001",
        "channels": CHANNELS,
        "subjects": SUBJECTS,
        "variants": results,
        "notes": {
            "historical_accuracy": 0.6840,
            "historical_kappa_approx": 0.368,
            "pca_trials_loso": "8 subjects x 288 = 2304, not 72/259",
        },
    }
    out_path = Path("reports/ablate_arm_a.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {out_path}")

    # Console table.
    print("\n| Variant | κ mean | acc mean |")
    print("|---|---:|---:|")
    for r in results:
        print(f"| {r['name']} | {r['mean_kappa']:.4f} | {r['mean_accuracy']:.4f} |")


if __name__ == "__main__":
    main()
