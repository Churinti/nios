"""Validate INV-TWIN-08 on Lee2019_MI (20 subjects)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.digital_twin import DigitalTwin
from nios.digital_twin.generator import _band_covariance

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
BANDS = [[8.0, 13.0], [13.0, 30.0]]


def load_subject(sid):
    prov = NeuralDatasetProvider()
    rec = prov.load_moabb(
        dataset_name="Lee2019_MI",
        subject_id=sid,
        paradigm_name="MotorImagery",
        channels=CHANNELS,
        session_column="session",
    )
    data = np.asarray(rec.data, dtype=float)
    es = rec.epoch_samples
    epochs = np.stack([data[:, i * es : (i + 1) * es] for i in range(rec.num_epochs)], axis=0)
    labels = np.asarray(rec.epoch_labels)
    sessions = np.asarray(rec.epoch_sessions)
    tr_mask = sessions == sessions[0] if False else None
    # sessions are '1' and '2'
    uniq = sorted(set(str(x) for x in sessions))
    train_mask = sessions == uniq[0]
    test_mask = sessions == uniq[1]
    return epochs[train_mask], labels[train_mask], epochs[test_mask], labels[test_mask], float(rec.sampling_rate)


def band_cov(e, sr, lo, hi):
    return _band_covariance(e, sr, lo, hi)


def bandpower_features(epochs, sr):
    feats = []
    for e in epochs:
        bp = []
        for lo, hi in BANDS:
            f = _band_covariance(e, sr, lo, hi)
            bp.extend(np.diag(f).tolist())
        feats.append(bp)
    return np.asarray(feats)


def classify_acc(xtr, ytr, xte, yte):
    clf = LinearDiscriminantAnalysis()
    clf.fit(xtr, ytr)
    pred = clf.predict(xte)
    return float(np.mean(pred == yte))


def gen_for_labels(twin, labels, sr, n_samples):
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


def make_versions(twin):
    import copy
    v12 = copy.deepcopy(twin)
    v12.profile.schema_version = "1.2"
    v11 = copy.deepcopy(twin)
    v11.profile.class_band_tangent_dispersion = {}
    v11.profile.schema_version = "1.1"
    v10 = copy.deepcopy(twin)
    v10.profile.class_band_tangent_dispersion = {}
    v10.profile.class_band_dispersion = {}
    v10.profile.schema_version = "1.0"
    # also clear mean_preserving for v10/v11? v11 tangent cleared so not used; v10 too
    return v12, v11, v10


def main():
    results = []
    for sid in range(1, 21):
        try:
            tr_epochs, tr_labels, te_epochs, te_labels, sr = load_subject(sid)
        except Exception as e:
            print("skip", sid, e)
            continue
        n_samples = te_epochs.shape[2]
        twin = DigitalTwin.fit(tr_epochs, list(tr_labels), CHANNELS, sr, bands=BANDS, fit_split="lee2019/s1", seed=42)
        v12, v11, v10 = make_versions(twin)
        xtr = bandpower_features(tr_epochs, sr)
        xte = bandpower_features(te_epochs, sr)
        acc_real = classify_acc(xtr, list(tr_labels), xte, list(te_labels))
        row = {"subject": sid, "acc_real": round(acc_real, 4), "sr": sr, "n_train": len(tr_labels), "n_test": len(te_labels)}
        for name, tv in [("v12", v12), ("v11", v11), ("v10", v10)]:
            gen = gen_for_labels(tv, te_labels, sr, n_samples)
            xg = bandpower_features(gen, sr)
            acc_twin = classify_acc(xtr, list(tr_labels), xg, list(te_labels))
            row[f"acc_twin_{name}"] = round(acc_twin, 4)
            row[f"gap_{name}"] = round(abs(acc_real - acc_twin), 4)
            row[f"pass_{name}"] = bool(abs(acc_real - acc_twin) <= 0.10)
        results.append(row)
        print(json.dumps({k: row[k] for k in ["subject", "acc_real", "gap_v12", "pass_v12", "gap_v10", "pass_v10"]}))
    # summary
    for name in ["v12", "v11", "v10"]:
        passes = sum(1 for r in results if r[f"pass_{name}"])
        print(f"{name}: {passes}/{len(results)} pass INV-08")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/twin_inv08_lee2019.json").write_text(json.dumps({"subjects": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
