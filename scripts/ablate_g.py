"""Ablation of mean-preserving factor G (on vs off) for P9 twin v1.2.

Reports, per subject and aggregated:
  d_gen_tr with G stored (on) and with G = I (off)
  INV-08 gap with G on and G off
"""
from __future__ import annotations

import copy
import json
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
SEED = 42


def load_subject(sid):
    prov = NeuralDatasetProvider()
    rec = prov.load_moabb(dataset_name="BNCI2014_001", subject_id=sid,
                          paradigm_name="MotorImagery", channels=CHANNELS,
                          session_column="session")
    data = np.asarray(rec.data, dtype=float)
    es = rec.epoch_samples
    epochs = np.stack([data[:, i * es:(i + 1) * es] for i in range(rec.num_epochs)], axis=0)
    labels = np.asarray(rec.epoch_labels)
    sessions = np.asarray(rec.epoch_sessions)
    return epochs[sessions == "0train"], labels[sessions == "0train"], epochs[sessions == "1test"], labels[sessions == "1test"]


def mean_band_cov(trials, lo=MU[0], hi=MU[1]):
    covs = [_band_covariance(t, SR, lo, hi) for t in trials]
    return np.mean(covs, axis=0)


def bandpower_features(epochs):
    from nios.digital_twin.generator import _band_covariance as bc
    feats = []
    for e in epochs:
        bp = []
        for lo, hi in [(8, 13), (13, 30)]:
            f = bc(e, SR, lo, hi)
            bp.extend(np.diag(f).tolist())
        feats.append(bp)
    return np.asarray(feats)


def disable_G(twin):
    t = copy.deepcopy(twin)
    mp = t.profile.class_band_mean_preserving
    if isinstance(mp, dict):
        for cls in mp:
            if isinstance(mp[cls], list):
                n_ch = len(t.profile.channels)
                mp[cls] = [np.eye(n_ch).tolist() for _ in mp[cls]]
    t.profile.class_band_mean_preserving = mp
    return t


def gen_for_labels(twin, labels, n_samples=EPOCH_SAMPLES):
    labels = np.asarray(labels)
    out = [None] * len(labels)
    for cls in sorted(set(labels.tolist()), key=lambda x: str(x)):
        idx = [i for i, l in enumerate(labels) if l == cls]
        if not idx:
            continue
        batch = twin.generate(len(idx), cls, seed=42 + idx[0], n_samples=n_samples)
        for k, i in enumerate(idx):
            out[i] = batch[k]
    return np.asarray(out)


def main():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rows = []
    for sid in range(1, 10):
        tr, trl, te, tel = load_subject(sid)
        twin = DigitalTwin.fit(tr, list(trl), CHANNELS, SR, bands=BANDS, fit_split="0train", seed=SEED)
        twin.profile.schema_version = "1.2"
        twin_off = disable_G(twin)

        tr_cov = mean_band_cov(tr)
        te_cov = mean_band_cov(te)
        d_real = log_euclid_dist(tr_cov, te_cov)

        # d_gen_tr large n
        classes = sorted(set(trl.tolist()), key=lambda x: str(x))
        for mode, t in (("on", twin), ("off", twin_off)):
            covs = []
            for c in classes:
                n_per = 200
                batch = t.generate(n_per, c, seed=SEED + classes.index(c) * 1000, n_samples=EPOCH_SAMPLES)
                covs.extend([_band_covariance(x, SR, MU[0], MU[1]) for x in batch])
            gen_mean = np.mean(covs, axis=0)
            d_gen_tr = log_euclid_dist(gen_mean, tr_cov)

            # INV-08
            gen_arr = gen_for_labels(t, tel)
            xtr = bandpower_features(tr)
            xte = bandpower_features(te)
            xtw = bandpower_features(gen_arr)
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            clf = LinearDiscriminantAnalysis()
            clf.fit(xtr, list(trl))
            acc_real_real = float(np.mean(clf.predict(xte) == np.asarray(tel)))
            acc_real_twin = float(np.mean(clf.predict(xtw) == np.asarray(tel)))
            gap = abs(acc_real_real - acc_real_twin)
            rows.append({
                "subject": sid, "mode": mode,
                "d_gen_tr": round(d_gen_tr, 6),
                "acc_real_real": round(acc_real_real, 4),
                "acc_real_twin": round(acc_real_twin, 4),
                "gap": round(gap, 4),
                "inv08_pass": bool(gap <= 0.10),
            })
            print(f"sid {sid} G={mode}: d_gen_tr={d_gen_tr:.4f} gap={gap:.3f} pass={gap<=0.10}")

    # aggregate
    agg = {}
    for mode in ("on", "off"):
        rs = [r for r in rows if r["mode"] == mode]
        agg[mode] = {
            "median_d_gen_tr": round(float(np.median([r["d_gen_tr"] for r in rs])), 6),
            "inv08_pass": sum(1 for r in rs if r["inv08_pass"]),
            "median_gap": round(float(np.median([r["gap"] for r in rs])), 4),
        }
    print(json.dumps(agg, indent=2))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/ablate_g.json").write_text(json.dumps({"rows": rows, "agg": agg}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

