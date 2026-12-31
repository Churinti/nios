"""Evaluate digital twin fidelity on real BNCI2014_001 (P9).

The twin is fit (adjusted) on the 0train (session 0) split of each subject;
real test is the 1test (session 1) split. INV-TWIN-08 compares
acc(0train -> real 1test) vs acc(0train -> twin generated from 0train).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy import stats

from nios.data.neural_dataset_provider import NeuralDatasetProvider
from nios.digital_twin import DigitalTwin
from nios.digital_twin.generator import _band_covariance
from nios.digital_twin.metrics import log_euclidean_distance as log_euclid

CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
SR = 250.0
EPOCH_SAMPLES = 1001
BANDS = [[8.0, 13.0], [13.0, 30.0]]
CHANCE_LEVEL = 0.25


def load_subject(subject_id: int):
    prov = NeuralDatasetProvider()
    rec = prov.load_moabb(
        dataset_name="BNCI2014_001",
        subject_id=subject_id,
        paradigm_name="MotorImagery",
        channels=CHANNELS,
        session_column="session",
    )
    data = np.asarray(rec.data, dtype=float)  # channels x samples
    n_epochs = rec.num_epochs
    es = rec.epoch_samples
    epochs = np.stack(
        [data[:, i * es : (i + 1) * es] for i in range(n_epochs)], axis=0
    )  # (n, ch, samples)
    labels = np.asarray(rec.epoch_labels)
    sessions = np.asarray(rec.epoch_sessions)
    train_mask = sessions == "0train"
    test_mask = sessions == "1test"
    return epochs[train_mask], labels[train_mask], epochs[test_mask], labels[test_mask]


def mean_cov(epochs):
    covs = [np.cov(e) for e in epochs]
    return np.mean(covs, axis=0)


def mean_band_cov(epochs, lo=8.0, hi=13.0):
    covs = [_band_covariance(e, SR, lo, hi) for e in epochs]
    return np.mean(covs, axis=0)


def dispersion_band(epochs, lo=8.0, hi=13.0):
    covs = [_band_covariance(e, SR, lo, hi) for e in epochs]
    mc = np.mean(covs, axis=0)
    dists = [log_euclid(c, mc) for c in covs]
    return float(np.mean(dists)), float(np.std(dists))


def lateralization_direction(epochs, labels):
    left = epochs[labels == "left_hand"]
    if len(left) == 0:
        return 0
    vals = []
    for e in left:
        cov = _band_covariance(e, SR, 8.0, 13.0)
        vals.append(np.diag(cov))
    arr = np.mean(vals, axis=0)
    ci_c3 = CHANNELS.index("C3")
    ci_c4 = CHANNELS.index("C4")
    return int(np.sign(arr[ci_c3] - arr[ci_c4]))


def bandpower_features(epochs):
    feats = []
    for e in epochs:
        bp = []
        for (lo, hi) in [(8, 13), (13, 30)]:
            f = _band_covariance(e, SR, lo, hi)
            bp.extend(np.diag(f).tolist())
        feats.append(bp)
    return np.asarray(feats)


def classify_acc(xtr, ytr, xte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: PLC0415

    clf = LinearDiscriminantAnalysis()
    clf.fit(xtr, ytr)
    pred = clf.predict(xte)
    return float(np.mean(pred == yte))


def binom_p(acc, n, chance=CHANCE_LEVEL):
    k = round(acc * n)
    return float(stats.binomtest(k, n, chance, alternative="greater").pvalue)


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


def eval_version(twin, te_epochs, te_labels, tr_epochs, tr_labels, sid_subjects):
    gen_arr = gen_for_labels(twin, te_labels)
    # INV-03 (mu band)
    tr_cov = mean_band_cov(tr_epochs)
    te_cov = mean_band_cov(te_epochs)
    tw_cov = mean_band_cov(gen_arr)
    d_real = log_euclid(tr_cov, te_cov)
    d_twin = log_euclid(tw_cov, te_cov)
    ratio = d_twin / d_real if d_real > 0 else float("inf")
    # own closer (covariance of all channels, raw)
    d_own = log_euclid(mean_cov(gen_arr), mean_cov(te_epochs))
    others = []
    for oid in range(1, 10):
        if oid == sid_subjects:
            continue
        _, _, ote, _ = subjects_data_placeholder[oid]
        others.append(log_euclid(mean_cov(gen_arr), mean_cov(ote)))
    own_closer = bool(d_own < float(np.mean(others))) if others else False
    # lateralization
    twin_dir = lateralization_direction(gen_arr, te_labels)
    test_dir = lateralization_direction(te_epochs, te_labels)
    lat_match = bool(twin_dir == test_dir and twin_dir != 0)
    # classification (twin->real)
    xtw = bandpower_features(gen_arr)
    acc_tr = classify_acc(xtw, list(te_labels), bandpower_features(te_epochs), list(te_labels))
    p_tr = binom_p(acc_tr, len(te_labels))
    # INV-TWIN-08: real session1 -> twin session2 vs real session2
    xtr_real = bandpower_features(tr_epochs)
    xte_real = bandpower_features(te_epochs)
    acc_real_real = classify_acc(xtr_real, list(tr_labels), xte_real, list(te_labels))
    acc_real_twin = classify_acc(xtr_real, list(tr_labels), xtw, list(te_labels))
    inv08_pass = bool(abs(acc_real_real - acc_real_twin) <= 0.10)
    # dispersion
    disp_tw = dispersion_band(gen_arr)
    disp_tr = dispersion_band(tr_epochs)
    disp_te = dispersion_band(te_epochs)
    return {
        "gen_arr": gen_arr,
        "ratio": float(ratio),
        "passes_inv03": bool(ratio <= 1.2),
        "d_own": float(d_own),
        "own_closer": own_closer,
        "lat_twin": int(twin_dir),
        "lat_match": lat_match,
        "acc_twin_real": float(acc_tr),
        "p_twin_real": float(p_tr),
        "acc_real_real": float(acc_real_real),
        "acc_real_twin": float(acc_real_twin),
        "passes_inv08": bool(inv08_pass),
        "twin_beats_chance": bool(p_tr < 0.05),
        "dispersion_twin": [round(x, 4) for x in disp_tw],
        "dispersion_train": [round(x, 4) for x in disp_tr],
        "dispersion_test": [round(x, 4) for x in disp_te],
        "dispersion_ratio_twin_over_train": round(disp_tw[0] / disp_tr[0], 4) if disp_tr[0] > 0 else float("inf"),
    }


# subjects_data placeholder filled in main
subjects_data_placeholder = {}


def main():
    global subjects_data_placeholder
    out = {"subjects": []}
    subjects_data = {}
    for sid in range(1, 10):
        tr_epochs, tr_labels, te_epochs, te_labels = load_subject(sid)
        subjects_data[sid] = (tr_epochs, tr_labels, te_epochs, te_labels)
    subjects_data_placeholder = subjects_data

    # Precompute twins
    twins = {}
    for sid in range(1, 10):
        tr_epochs, tr_labels, te_epochs, te_labels = subjects_data[sid]
        twin = DigitalTwin.fit(
            tr_epochs, list(tr_labels), CHANNELS, SR, bands=BANDS, fit_split="BNCI2014_001/0train", seed=42
        )
        # v1.2: full (tangent dispersion present)
        twin_v12 = copy.deepcopy(twin)
        twin_v12.profile.schema_version = "1.2"
        # v1.1: clear tangent dispersion, keep scalar
        twin_v11 = copy.deepcopy(twin)
        twin_v11.profile.class_band_tangent_dispersion = {}
        twin_v11.profile.schema_version = "1.1"
        # v1.0: clear both dispersions
        twin_v10 = copy.deepcopy(twin)
        twin_v10.profile.class_band_tangent_dispersion = {}
        twin_v10.profile.class_band_dispersion = {}
        twin_v10.profile.schema_version = "1.0"
        twins[sid] = (twin_v12, twin_v11, twin_v10)

    # lateralization agreement 0train vs 1test
    lat_agree = {}
    for sid in range(1, 10):
        tr_epochs, tr_labels, te_epochs, te_labels = subjects_data[sid]
        d0 = lateralization_direction(tr_epochs, tr_labels)
        d1 = lateralization_direction(te_epochs, te_labels)
        lat_agree[sid] = (d0, d1, d0 == d1 and d0 != 0)

    # classification real->real per subject
    for sid in range(1, 10):
        tr_epochs, tr_labels, te_epochs, te_labels = subjects_data[sid]
        twin_v12, twin_v11, twin_v10 = twins[sid]
        xtr = bandpower_features(tr_epochs)
        xte = bandpower_features(te_epochs)
        acc_rr = classify_acc(xtr, list(tr_labels), xte, list(te_labels))
        p_rr = binom_p(acc_rr, len(te_labels))

        ev12 = eval_version(twin_v12, te_epochs, te_labels, tr_epochs, tr_labels, sid)
        ev11 = eval_version(twin_v11, te_epochs, te_labels, tr_epochs, tr_labels, sid)
        ev10 = eval_version(twin_v10, te_epochs, te_labels, tr_epochs, tr_labels, sid)

        row = {
            "subject": sid,
            "chance_level": CHANCE_LEVEL,
            # v1.2
            "ratio_distance_v12": round(ev12["ratio"], 4),
            "passes_inv03_v12": ev12["passes_inv03"],
            "own_closer_v12": ev12["own_closer"],
            "d_own_v12": round(ev12["d_own"], 4),
            "lat_twin_v12": ev12["lat_twin"],
            "lat_match_v12": ev12["lat_match"],
            "acc_twin_real_v12": round(ev12["acc_twin_real"], 4),
            "p_twin_real_v12": round(ev12["p_twin_real"], 6),
            "acc_real_twin_v12": round(ev12["acc_real_twin"], 4),
            "passes_inv08_v12": ev12["passes_inv08"],
            "twin_beats_chance_v12": ev12["twin_beats_chance"],
            "dispersion_train": ev12["dispersion_train"],
            "dispersion_twin_v12": ev12["dispersion_twin"],
            "dispersion_test": ev12["dispersion_test"],
            "dispersion_ratio_v12": ev12["dispersion_ratio_twin_over_train"],
            # v1.1
            "ratio_distance_v11": round(ev11["ratio"], 4),
            "passes_inv03_v11": ev11["passes_inv03"],
            "own_closer_v11": ev11["own_closer"],
            "lat_match_v11": ev11["lat_match"],
            "acc_twin_real_v11": round(ev11["acc_twin_real"], 4),
            "acc_real_twin_v11": round(ev11["acc_real_twin"], 4),
            "passes_inv08_v11": ev11["passes_inv08"],
            "twin_beats_chance_v11": ev11["twin_beats_chance"],
            "dispersion_twin_v11": ev11["dispersion_twin"],
            # v1.0
            "ratio_distance_v10": round(ev10["ratio"], 4),
            "passes_inv03_v10": ev10["passes_inv03"],
            "own_closer_v10": ev10["own_closer"],
            "lat_match_v10": ev10["lat_match"],
            "acc_twin_real_v10": round(ev10["acc_twin_real"], 4),
            "acc_real_twin_v10": round(ev10["acc_real_twin"], 4),
            "passes_inv08_v10": ev10["passes_inv08"],
            "twin_beats_chance_v10": ev10["twin_beats_chance"],
            "dispersion_twin_v10": ev10["dispersion_twin"],
            # real
            "lat_train_test_agree": bool(lat_agree[sid][2]),
            "lat_train": lat_agree[sid][0],
            "lat_test_real": lat_agree[sid][1],
            "acc_real_real": round(acc_rr, 4),
            "p_real_real": round(p_rr, 6),
            "real_beats_chance": bool(p_rr < 0.05),
        }
        out["subjects"].append(row)
        print(json.dumps({"subject": sid, "v12_ratio": row["ratio_distance_v12"], "v11_ratio": row["ratio_distance_v11"], "v10_ratio": row["ratio_distance_v10"]}))

    out["summary"] = {
        "n_subjects": len(out["subjects"]),
        "chance_level": CHANCE_LEVEL,
        "inv03_pass_v12": sum(1 for s in out["subjects"] if s["passes_inv03_v12"]),
        "inv03_pass_v11": sum(1 for s in out["subjects"] if s["passes_inv03_v11"]),
        "inv03_pass_v10": sum(1 for s in out["subjects"] if s["passes_inv03_v10"]),
        "inv04_pass_v12": sum(1 for s in out["subjects"] if s["own_closer_v12"]),
        "inv04_pass_v11": sum(1 for s in out["subjects"] if s["own_closer_v11"]),
        "inv04_pass_v10": sum(1 for s in out["subjects"] if s["own_closer_v10"]),
        "inv05_pass_v12": sum(1 for s in out["subjects"] if s["lat_match_v12"]),
        "inv05_pass_v11": sum(1 for s in out["subjects"] if s["lat_match_v11"]),
        "inv05_pass_v10": sum(1 for s in out["subjects"] if s["lat_match_v10"]),
        "inv06_real_beat": sum(1 for s in out["subjects"] if s["real_beats_chance"]),
        "inv06_twin_beat_v12": sum(1 for s in out["subjects"] if s["twin_beats_chance_v12"]),
        "inv06_twin_beat_v11": sum(1 for s in out["subjects"] if s["twin_beats_chance_v11"]),
        "inv06_twin_beat_v10": sum(1 for s in out["subjects"] if s["twin_beats_chance_v10"]),
        "inv08_pass_v12": sum(1 for s in out["subjects"] if s["passes_inv08_v12"]),
        "inv08_pass_v11": sum(1 for s in out["subjects"] if s["passes_inv08_v11"]),
        "inv08_pass_v10": sum(1 for s in out["subjects"] if s["passes_inv08_v10"]),
        "lat_train_test_agree": sum(1 for s in out["subjects"] if s["lat_train_test_agree"]),
        "dispersion_ratio_median_v12": round(float(np.median([s["dispersion_ratio_v12"] for s in out["subjects"]])), 4),
    }
    print(json.dumps(out["summary"], indent=2))

    Path("reports").mkdir(exist_ok=True)
    Path("reports/twin_p9_evaluation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
