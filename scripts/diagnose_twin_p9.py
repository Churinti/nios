"""Passo 0 diagnostic for P9 digital twin (mean shift / scale check).

Prints, per subject, mode, class and band:
  d_mean_twin_vs_0train  distance between the mean of generated (twin) trial
                          band-covariances and the mean of real 0train trial
                          band-covariances (log-Euclidean).
  d_0train_vs_1test      distance between real 0train and real 1test means
                          (the denominator side of INV-03).

Persists the full output to artifacts/diagnostic0.json (gitignored) with
commit hash, seed and script version, per the P9 evaluation protocol.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.digital_twin import DigitalTwin
from nios.digital_twin.generator import _band_covariance
from nios.digital_twin.metrics import log_euclidean_distance as log_euclid_dist

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
SR = 250.0
BANDS = [[8.0, 13.0], [13.0, 30.0]]
EPOCH_SAMPLES = 1001
SEED = 42
SCRIPT_VERSION = "1.1"


def load_subject(subject_id):
    prov = NeuralDatasetProvider()
    rec = prov.load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject_id,
        paradigm_name="MotorImagery",
        channels=CHANNELS,
        session_column="session",
    )
    data = np.asarray(rec.data, dtype=float)
    es = rec.epoch_samples
    epochs = np.stack([data[:, i * es : (i + 1) * es] for i in range(rec.num_epochs)], axis=0)
    labels = np.asarray(rec.epoch_labels)
    sessions = np.asarray(rec.epoch_sessions)
    tr = sessions == "0train"
    te = sessions == "1test"
    return epochs[tr], labels[tr], epochs[te], labels[te]


def mean_band_cov(epochs, lo, hi):
    covs = [_band_covariance(e, SR, lo, hi) for e in epochs]
    return np.mean(covs, axis=0)


def make_twin(tr_epochs, tr_labels, mode):
    twin = DigitalTwin.fit(tr_epochs, list(tr_labels), CHANNELS, SR, bands=BANDS, fit_split="0train", seed=SEED)
    if mode == "v1.0":
        twin.profile.class_band_tangent_dispersion = {}
        twin.profile.class_band_dispersion = {}
        twin.profile.schema_version = "1.0"
    elif mode == "v1.2":
        twin.profile.schema_version = "1.2"
    else:
        raise ValueError(mode)
    return twin


def run_subject(sid, mode):
    tr_epochs, tr_labels, te_epochs, te_labels = load_subject(sid)
    twin = make_twin(tr_epochs, tr_labels, mode)
    gen_trials = []
    for i, lab in enumerate(tr_labels):
        t = twin.generate(1, lab, seed=SEED + i, n_samples=EPOCH_SAMPLES)
        gen_trials.append(t[0])
    gen_arr = np.asarray(gen_trials)

    rows = []
    classes = sorted(set(tr_labels.tolist()), key=lambda x: str(x))
    for c in classes:
        idx_tr = [i for i, l in enumerate(tr_labels) if l == c]
        idx_gen = [i for i, l in enumerate(tr_labels) if l == c]
        ce_tr = tr_epochs[idx_tr]
        ce_gen = gen_arr[idx_gen]
        ce_te = te_epochs[[i for i, l in enumerate(te_labels) if l == c]]
        if len(ce_te) == 0:
            ce_te = ce_tr
        for band in BANDS:
            lo, hi = float(band[0]), float(band[1])
            m_tr = mean_band_cov(ce_tr, lo, hi)
            m_gen = mean_band_cov(ce_gen, lo, hi)
            m_te = mean_band_cov(ce_te, lo, hi)
            rows.append({
                "subject": sid,
                "mode": mode,
                "class": str(c),
                "band": f"{lo:g}-{hi:g}",
                "d_mean_twin_vs_0train": round(float(log_euclid_dist(m_gen, m_tr)), 6),
                "d_0train_vs_1test": round(float(log_euclid_dist(m_tr, m_te)), 6),
            })
    return rows


def commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    out_rows = []
    summary = {}
    for mode in ("v1.0", "v1.2"):
        print(f"=== mode {mode} ===")
        mode_rows = []
        for sid in range(1, 10):
            rows = run_subject(sid, mode)
            mode_rows.extend(rows)
            vals = [r["d_mean_twin_vs_0train"] for r in rows]
            print(f"subject {sid}: max_d_gen_tr={max(vals):.4f} mean_d_gen_tr={sum(vals)/len(vals):.4f}")
        out_rows.extend(mode_rows)
        # per-subject max
        per_subj = {}
        for sid in range(1, 10):
            vs = [r["d_mean_twin_vs_0train"] for r in mode_rows if r["subject"] == sid]
            per_subj[sid] = {"max": round(max(vs), 6), "mean": round(sum(vs) / len(vs), 6)}
        summary[mode] = per_subj

    # persist
    Path("artifacts").mkdir(exist_ok=True)
    payload = {
        "metadata": {
            "commit": commit_hash(),
            "seed": SEED,
            "script": "scripts/diagnose_twin_p9.py",
            "script_version": SCRIPT_VERSION,
            "modes": ["v1.0", "v1.2"],
        },
        "rows": out_rows,
        "summary": summary,
    }
    Path("artifacts/diagnostic0.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("persisted artifacts/diagnostic0.json")


if __name__ == "__main__":
    main()
