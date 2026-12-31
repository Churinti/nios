"""Scale test for P9 twin: multiply signal by 1000 and compare d_real/dispersion."""
from __future__ import annotations

import numpy as np

import importlib.util
spec = importlib.util.spec_from_file_location("eval_twin_p9", "scripts/eval_twin_p9.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
load_subject = mod.load_subject
mean_band_cov = mod.mean_band_cov
dispersion_band = mod.dispersion_band
log_euclid = mod.log_euclid
from nios.digital_twin.generator import _band_covariance

SCALE = 1000.0

def report(label, epochs_tr, epochs_te):
    tr_cov = mean_band_cov(epochs_tr)
    te_cov = mean_band_cov(epochs_te)
    d_real = log_euclid(tr_cov, te_cov)
    disp_tr = dispersion_band(epochs_tr)
    disp_te = dispersion_band(epochs_te)
    print(f"{label}: d_real={d_real:.6f} disp_train={disp_tr} disp_test={disp_te}")

for sid in [1]:
    tr, trl, te, tel = load_subject(sid)
    report("orig", tr, te)
    report("x1000", tr * SCALE, te * SCALE)
    # per-trial dispersion range
    covs = [_band_covariance(e, 250.0, 8.0, 13.0) for e in tr]
    mc = np.mean(covs, axis=0)
    dists = [log_euclid(c, mc) for c in covs]
    print("orig per-trial dist min/max:", min(dists), max(dists), "mean", np.mean(dists))
    covs2 = [_band_covariance(e * SCALE, 250.0, 8.0, 13.0) for e in tr]
    mc2 = np.mean(covs2, axis=0)
    dists2 = [log_euclid(c, mc2) for c in covs2]
    print("x1000 per-trial dist min/max:", min(dists2), max(dists2), "mean", np.mean(dists2))
