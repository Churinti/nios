"""n-scaling diagnostic for the P9 digital twin (pre-registered in docs/p9_eval_protocol.md).

Runs the anisotropic (v1.2) twin with n_trials in {144, 1440, 14400} and records,
per subject and n: d_gen_tr (mean twin vs 0train), d_twin (twin vs 1test),
d_real (0train vs 1test, fixed), ratio, passes.

Result label: INV-03@n_large (diagnostic post-hoc; does not replace official INV-03).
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
EPOCH_SAMPLES = 1001
BANDS = [[8.0, 13.0], [13.0, 30.0]]
MU = (8.0, 13.0)
NS = [144, 1440, 14400]
SEED = 42
SCRIPT_VERSION = "1.0"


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


def mean_band_cov_from_trials(trials):
    covs = [_band_covariance(t, SR, MU[0], MU[1]) for t in trials]
    return np.mean(covs, axis=0)


def commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    rows = []
    for sid in range(1, 10):
        tr_epochs, tr_labels, te_epochs, te_labels = load_subject(sid)
        twin = DigitalTwin.fit(tr_epochs, list(tr_labels), CHANNELS, SR, bands=BANDS, fit_split="BNCI2014_001/0train", seed=SEED)
        twin.profile.schema_version = "1.2"  # anisotropic (tangent dispersion present)
        # fixed d_real
        tr_cov = mean_band_cov_from_trials(tr_epochs)
        te_cov = mean_band_cov_from_trials(te_epochs)
        d_real = float(log_euclid_dist(tr_cov, te_cov))

        classes = sorted(set(tr_labels.tolist()), key=lambda x: str(x))
        for n in NS:
            n_per = n // len(classes)
            covs_gen = []
            for c in classes:
                batch = twin.generate(n_per, c, seed=SEED + classes.index(c) * 1000 + n, n_samples=EPOCH_SAMPLES)
                covs_gen.extend([_band_covariance(t, SR, MU[0], MU[1]) for t in batch])
            gen_mean = np.mean(covs_gen, axis=0)
            d_gen_tr = float(log_euclid_dist(gen_mean, tr_cov))
            d_twin = float(log_euclid_dist(gen_mean, te_cov))
            ratio = d_twin / d_real if d_real > 0 else float("inf")
            rows.append({
                "subject": sid,
                "n": n,
                "d_gen_tr": round(d_gen_tr, 6),
                "d_twin": round(d_twin, 6),
                "d_real": round(d_real, 6),
                "ratio": round(ratio, 4),
                "passes": bool(ratio <= 1.2),
            })
            print(f"subject {sid} n={n}: d_gen_tr={d_gen_tr:.4f} ratio={ratio:.4f} passes={ratio<=1.2}")

    # summary per n
    summary = {}
    for n in NS:
        rs = [r for r in rows if r["n"] == n]
        summary[str(n)] = {
            "median_d_gen_tr": round(float(np.median([r["d_gen_tr"] for r in rs])), 6),
            "mean_d_gen_tr": round(float(np.mean([r["d_gen_tr"] for r in rs])), 6),
            "passes": sum(1 for r in rs if r["passes"]),
            "median_ratio": round(float(np.median([r["ratio"] for r in rs])), 4),
        }
    print(json.dumps(summary, indent=2))

    Path("artifacts").mkdir(exist_ok=True)
    payload = {
        "metadata": {
            "commit": commit_hash(),
            "seed": SEED,
            "script": "scripts/n_scaling_twin.py",
            "script_version": SCRIPT_VERSION,
            "mode": "v1.2 anisotropic",
            "ns": NS,
            "note": "INV-03@n_large, diagnostic post-hoc, does not replace official INV-03",
        },
        "rows": rows,
        "summary": summary,
    }
    Path("artifacts/n_scaling.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("persisted artifacts/n_scaling.json")


if __name__ == "__main__":
    main()
