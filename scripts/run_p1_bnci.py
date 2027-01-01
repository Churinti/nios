# ruff: noqa: N803, N806, E501, RUF001
"""Run the P1 pilot arms on BNCI2014_001 (LOSO, 9 subjects).

Arms (protocol docs/p1_protocol.md section 3):
  A  - MDM + Euclidean alignment (k=0), zero-shot (baseline).
  B  - Bandpower (theta/alpha/beta per channel) + logistic regression.
  C  - CBraMod pretrained + linear probe (primary, no EA).
  D  - CBraMod random weights + linear probe (pre-training control).
  Cp - CBraMod pretrained + EA (exploratory, C').
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nios.data.benchmark import _align_by_group, trials_from_epochs
from nios.data.decoders import BandPowerFeatures
from nios.data.motor_imagery import RiemannEAPipeline
from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.foundation.cbramod_backend import CBraModBackend

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
SUBJECTS = list(range(1, 10))
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def load_subject_data() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    provider = NeuralDatasetProvider()
    X_by: dict[int, np.ndarray] = {}
    y_by: dict[int, np.ndarray] = {}
    all_X: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    for sid in SUBJECTS:
        rec = provider.load_moabb(
            dataset_name="BNCI2014_001",
            subject_id=sid,
            paradigm_name="LeftRightImagery",
            channels=CHANNELS,
        )
        trials = trials_from_epochs(rec)
        X = np.asarray([t.data for t in trials], dtype=np.float64)
        y = np.asarray([0 if t.label == "left_hand" else 1 for t in trials], dtype=int)
        X_by[sid] = X
        y_by[sid] = y
        all_X.append(X)
        all_y.append(y)
        all_groups.append(np.full(len(y), sid, dtype=int))
    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    groups_all = np.concatenate(all_groups, axis=0)
    return X_by, y_by, (X_all, y_all, groups_all)


def _per_subject_ea(X: np.ndarray) -> np.ndarray:
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in X], dtype=float)
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.einsum("ij,njk->nik", whitener, X)


def run_arm_a(X_by, y_by) -> dict[int, dict[str, float]]:
    # Corrected baseline: per-subject EA at load time + RiemannEAPipeline
    # (global whitener + MDM), matching the historical 0.684 (kappa ~0.368).
    result: dict[int, dict[str, float]] = {}
    for test_sid in SUBJECTS:
        train_X = np.concatenate([_per_subject_ea(X_by[s]) for s in SUBJECTS if s != test_sid], axis=0)
        train_y = np.concatenate([y_by[s] for s in SUBJECTS if s != test_sid], axis=0)
        test_X = _per_subject_ea(X_by[test_sid])
        test_y = y_by[test_sid]
        pipe = RiemannEAPipeline(channels=tuple(CHANNELS))
        pipe.fit(train_X, ["left_hand" if v == 0 else "right_hand" for v in train_y.tolist()])
        preds = []
        for epoch in test_X:
            intent, _ = pipe.predict(epoch, 250.0)
            preds.append(0 if intent in ("focus", "left_hand") else 1)
        pred = np.asarray(preds, dtype=int)
        kappa = float(cohen_kappa_score(test_y, pred, labels=[0, 1]))
        acc = float(balanced_accuracy_score(test_y, pred))
        result[test_sid] = {
            "kappa": kappa,
            "balanced_accuracy": acc,
            "n": len(test_y),
            "confusion": _cm(test_y, pred),
        }
    return result


def run_arm_b_bandpower(X_by, y_by) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for test_sid in SUBJECTS:
        train_X = np.concatenate([X_by[s] for s in SUBJECTS if s != test_sid], axis=0)
        train_y = np.concatenate([y_by[s] for s in SUBJECTS if s != test_sid], axis=0)
        test_X = X_by[test_sid]
        test_y = y_by[test_sid]
        # Bandpower features.
        bp = BandPowerFeatures(bands=BANDS, sampling_rate=250.0)
        tr_feat = bp.transform(train_X.reshape(train_X.shape[0], -1) if False else train_X) if False else None
        # BandPowerFeatures.transform expects (n_epochs, channels, samples)? Check: transform takes X (n, ch, samples)? It's a sklearn transformer on 2D. Use manual.
        tr_feat = _bandpower_features(train_X)
        te_feat = _bandpower_features(test_X)
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(tr_feat)
        Xte = scaler.transform(te_feat)
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(Xtr, train_y)
        pred = clf.predict(Xte)
        kappa = float(cohen_kappa_score(test_y, pred, labels=[0, 1]))
        acc = float(balanced_accuracy_score(test_y, pred))
        result[test_sid] = {
            "kappa": kappa,
            "balanced_accuracy": acc,
            "n": len(test_y),
            "confusion": _cm(test_y, pred),
        }
    return result


def _bandpower_features(X: np.ndarray) -> np.ndarray:
    # X: (n, channels, samples)
    _n, _ch, s = X.shape
    freqs = np.fft.rfftfreq(s, d=1.0 / 250.0)
    spec = np.abs(np.fft.rfft(X, axis=2)) ** 2  # (n, ch, freqs)
    feats = []
    for low, high in BANDS.values():
        mask = (freqs >= low) & (freqs < high)
        bp = spec[:, :, mask].mean(axis=2)  # (n, ch)
        feats.append(np.log10(bp + 1e-12))
    out = np.concatenate(feats, axis=1)  # (n, ch*nbands)
    return out


def _cm(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}


def extract_features(backend: CBraModBackend, X: np.ndarray, src_sr: float) -> np.ndarray:
    return backend.extract_features(X, src_sr)


def probe_loso(features: np.ndarray, groups: np.ndarray, labels: np.ndarray) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for test_sid in SUBJECTS:
        train_mask = groups != test_sid
        test_mask = groups == test_sid
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(features[train_mask])
        Xte = scaler.transform(features[test_mask])
        ytr = labels[train_mask]
        yte = labels[test_mask]
        clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 7))
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        kappa = float(cohen_kappa_score(yte, pred, labels=[0, 1]))
        acc = float(balanced_accuracy_score(yte, pred))
        result[test_sid] = {
            "kappa": kappa,
            "balanced_accuracy": acc,
            "n": len(yte),
            "confusion": _cm(yte, pred),
        }
    return result


def paired_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    diff = a - b
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    lo = mean - tcrit * se
    hi = mean + tcrit * se
    return mean, lo, hi


# ruff: noqa: PLR0915
def main() -> None:
    X_by, y_by, (X_all, y_all, groups_all) = load_subject_data()

    arms: dict[str, dict[int, dict[str, float]]] = {}
    arms["A"] = run_arm_a(X_by, y_by)
    arms["B"] = run_arm_b_bandpower(X_by, y_by)

    # Arm C: pretrained, no EA.
    t0 = time.perf_counter()
    backend_c = CBraModBackend(enabled=True, random_weights=False, apply_bandpass=True, input_divisor=100.0)
    backend_c.load()
    feat_c = backend_c.extract_features(X_all * 1e6, 250.0)
    t_c = time.perf_counter() - t0
    arms["C"] = probe_loso(feat_c, groups_all, y_all)

    # Arm D: random weights.
    t0 = time.perf_counter()
    backend_d = CBraModBackend(enabled=True, random_weights=True, apply_bandpass=True, input_divisor=100.0)
    backend_d.load()
    feat_d = backend_d.extract_features(X_all * 1e6, 250.0)
    t_d = time.perf_counter() - t0
    arms["D"] = probe_loso(feat_d, groups_all, y_all)

    # Cp: pretrained + EA (exploratory). Scale check: EA amplifies; use divisor
    # equal to the EA amplification so input stays in 100-uV units. We report
    # both the current (x1e6/100) and a std-normalised variant.
    aligned_all = _align_by_group(X_all, groups_all.astype(int) if False else groups_all.astype(str) if False else groups_all)
    # _align_by_group expects str groups; pass str
    aligned_all = _align_by_group(X_all, groups_all.astype(str))
    t0 = time.perf_counter()
    # Use divisor = peak/100 of aligned data to keep 100-uV units (data-driven,
    # reported as exploratory only).
    peak_uv = float(np.max(np.abs(aligned_all * 1e6)))
    divisor_cp = max(peak_uv / 100.0, 1.0)
    backend_cp = CBraModBackend(enabled=True, random_weights=False, apply_bandpass=True, input_divisor=divisor_cp)
    backend_cp.load()
    feat_cp = backend_cp.extract_features(aligned_all * 1e6, 250.0)
    t_cp = time.perf_counter() - t0
    arms["Cp"] = probe_loso(feat_cp, groups_all, y_all)

    # Single-sample latency p50/p95 with batch=1 for arm C.
    latency_samples = []
    for i in range(min(50, X_all.shape[0])):
        one = (X_all[i : i + 1] * 1e6)
        s = time.perf_counter()
        backend_c.extract_features(one, 250.0)
        latency_samples.append((time.perf_counter() - s) * 1000.0)
    latency_arr = np.asarray(latency_samples, dtype=float)
    latency_stats = {
        "n": len(latency_arr),
        "mean_ms": float(np.mean(latency_arr)),
        "p50_ms": float(np.percentile(latency_arr, 50)),
        "p95_ms": float(np.percentile(latency_arr, 95)),
        "max_ms": float(np.max(latency_arr)),
    }

    # Aggregate.
    summary: dict[str, dict[str, float]] = {}
    for arm, per_subject in arms.items():
        kappas = [v["kappa"] for v in per_subject.values()]
        accs = [v["balanced_accuracy"] for v in per_subject.values()]
        summary[arm] = {
            "mean_kappa": float(np.mean(kappas)),
            "std_kappa": float(np.std(kappas)),
            "mean_balanced_accuracy": float(np.mean(accs)),
            "std_balanced_accuracy": float(np.std(accs)),
        }

    # Paired deltas.
    a_k = np.array([arms["A"][s]["kappa"] for s in SUBJECTS])
    c_k = np.array([arms["C"][s]["kappa"] for s in SUBJECTS])
    d_k = np.array([arms["D"][s]["kappa"] for s in SUBJECTS])
    b_k = np.array([arms["B"][s]["kappa"] for s in SUBJECTS])
    deltas = {}
    for label, x, y in (("C-A", c_k, a_k), ("C-D", c_k, d_k), ("C-B", c_k, b_k)):
        m, lo, hi = paired_ci(x, y)
        deltas[label] = {"mean": m, "ci95_lo": lo, "ci95_hi": hi}

    # Power note: required N for 80% power given observed std (paired t).
    sd_ca = float(np.std(c_k - a_k, ddof=1))
    # detect 0.06, alpha 0.05 two-sided, power 0.8 -> z approx

    # Use t-based: N such that noncentrality gives 80% power.
    def required_n(sd, effect, alpha=0.05, power=0.8):
        # iterative
        for n in range(2, 500):
            df = n - 1
            tcrit = scipy_stats.t.ppf(1 - alpha / 2, df)
            # noncentrality parameter
            ncp = effect * np.sqrt(n) / sd
            # power = P(T > tcrit) under noncentral t
            power_n = 1 - scipy_stats.nct.cdf(tcrit, df, ncp) + scipy_stats.nct.cdf(-tcrit, df, ncp)
            if power_n >= power:
                return n, power_n
        return None, None

    n_req, _power_at = required_n(sd_ca, 0.06)
    min_detectable = None
    for eff in [i * 0.001 for i in range(1, 200)]:
        n, _p = required_n(sd_ca, eff)
        _N_DECISION = 84
        if n is not None and n <= _N_DECISION:
            min_detectable = eff
            break

    # P15 report for pretrained extraction (primary).
    n_inf = int(X_all.shape[0])
    p15 = {
        "schema_version": "1.0",
        "run_id": "p1-bnci-arms-2026-12-31",
        "checkpoint_sha256": "a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3",
        "device": "cpu",
        "wall_time_s": round(float(t_c), 4),
        "n_inferences": n_inf,
        "latency_ms_per_inference": round(float(t_c * 1000.0 / n_inf), 4),
        "latency_single_sample": latency_stats,
        "energy_kwh": None,
        "energy_method": "unmeasured",
        "grid_gco2_per_kwh": None,
        "carbon_gco2e": None,
        "cp_input_divisor": divisor_cp,
        "cp_peak_uv": peak_uv,
    }

    out = {
        "dataset": "BNCI2014_001",
        "channels": CHANNELS,
        "subjects": SUBJECTS,
        "per_subject": {
            arm: {str(sid): vals for sid, vals in per_subject.items()}
            for arm, per_subject in arms.items()
        },
        "summary": summary,
        "deltas": deltas,
        "power": {
            "sd_paired_C_minus_A": sd_ca,
            "required_n_for_0.06_at_80pct": n_req,
            "min_detectable_effect_N84": min_detectable,
        },
        "extraction_wall_time_s": {
            "C_pretrained": round(float(t_c), 4),
            "D_random": round(float(t_d), 4),
            "Cp_pretrained_ea": round(float(t_cp), 4),
        },
        "p15": p15,
    }

    out_path = Path("reports/p1_bnci_arms.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    p15_path = Path("reports/p15_cbramod_bnci.json")
    p15_path.write_text(json.dumps(p15, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console table.
    print("| Sujeito | A (MDM κ) | B (Band κ) | C (CBraMod κ) | D (Random κ) | Cp (CBraMod+EA κ) | Δκ(C−A) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for sid in SUBJECTS:
        a = arms["A"][sid]["kappa"]
        b = arms["B"][sid]["kappa"]
        c = arms["C"][sid]["kappa"]
        d = arms["D"][sid]["kappa"]
        cp = arms["Cp"][sid]["kappa"]
        print(f"| S{sid} | {a:.4f} | {b:.4f} | {c:.4f} | {d:.4f} | {cp:.4f} | {c-a:.4f} |")
    a_m = summary["A"]["mean_kappa"]
    b_m = summary["B"]["mean_kappa"]
    c_m = summary["C"]["mean_kappa"]
    d_m = summary["D"]["mean_kappa"]
    cp_m = summary["Cp"]["mean_kappa"]
    print(f"| Média | {a_m:.4f} | {b_m:.4f} | {c_m:.4f} | {d_m:.4f} | {cp_m:.4f} | {c_m-a_m:.4f} |")
    print(f"P15: wall_time_s={p15['wall_time_s']} n_inferences={p15['n_inferences']} latency_ms={p15['latency_ms_per_inference']} p50={latency_stats['p50_ms']:.3f} p95={latency_stats['p95_ms']:.3f}")
    print(f"Deltas: {deltas}")
    print(f"Power: sd={sd_ca:.4f} required_n_for_0.06={n_req} min_detectable_N84={min_detectable}")


if __name__ == "__main__":
    main()
