"""Replay a W-3 session file through the Python reference pipeline.

Mirrors what the browser does in web/replay.js: channel routing + frozen
whitener (W @ x) + ONNX, with the channel-quality weighter disabled (W-2
mode) and the abstention threshold from the session metadata.

Usage:
    python scripts/replay_wasm_session.py --session PATH --out reports/w3_python.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nios.data.motor_imagery import MotorImageryModel  # noqa: E402

RIEMANN_CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]


def _route(window, channels):
    # reorder to canonical RIEMANN_CHANNELS
    idx = [channels.index(c) for c in RIEMANN_CHANNELS]
    return np.asarray(window, dtype=float)[idx, :]


def _run_one(model, W, scale, window_raw, rate, abst_threshold, poly_lo=0.03979787963684565, poly_hi=23.226540512396692):  # noqa: N803, PLR0913, E501
    ch = window_raw.shape[0]
    sm = window_raw.shape[1]
    _route(window_raw, None) if False else window_raw
    # assume already canonical; if channels provided reorder handled by caller
    aligned = W @ (np.asarray(window_raw, dtype=float) * scale)
    # reshape to channels x samples
    aligned2d = aligned.reshape(ch, sm)
    # Fail-closed: reject windows whose aligned covariance eigenvalues fall
    # outside the Chebyshev validity interval [poly_lo, poly_hi].
    _lo = float(poly_lo)
    _hi = float(poly_hi)
    _cov = np.atleast_2d(np.cov(aligned2d))
    _cov = (_cov + _cov.T) / 2.0
    # Cholesky of C - lo*I and hi*I - C (no regularization, ddof=1)
    try:
        np.linalg.cholesky(_cov - np.eye(ch) * _lo)
        np.linalg.cholesky(np.eye(ch) * _hi - _cov)
    except np.linalg.LinAlgError:
        return {
            "aligned": None,
            "probabilities": None,
            "label": "idle_observe",
            "final_label": "idle_observe",
            "confidence": 0.0,
            "abstained": False,
            "prob_margin": 0.0,
            "margin_raw": None,
            "non_finite": True,
        }
    batch = np.asarray(aligned2d, dtype=np.float32).reshape(1, ch, sm)
    input_name = model.session.get_inputs()[0].name
    outputs = model.session.run(None, {input_name: batch})
    probs = np.asarray(outputs[0], dtype=float).reshape(-1)
    non_finite = bool(not np.all(np.isfinite(probs)))
    if non_finite:
        return {
            "aligned": aligned2d.tolist(),
            "probabilities": [float(x) for x in probs.tolist()],
            "label": "idle_observe",
            "final_label": "idle_observe",
            "confidence": 0.0,
            "abstained": False,
            "prob_margin": 0.0,
            "margin_raw": None,
            "non_finite": True,
        }
    label_idx = int(np.asarray(outputs[1]).reshape(-1)[0])
    labels = list(model.labels)
    label = labels[min(label_idx, len(labels) - 1)]
    margin_raw = None
    if len(outputs) >= 3: # noqa: PLR2004
        margin_raw = float(np.asarray(outputs[2], dtype=float).ravel()[0])
    if margin_raw is not None and np.isfinite(margin_raw):
        confidence = 0.5 + 0.5 * min(1.0, max(0.0, margin_raw))
    else:
        confidence = float(probs[label_idx])
    abstained = False
    final_label = label
    if abst_threshold > 0 and label != "idle_observe" and confidence < abst_threshold:
        abstained = True
        final_label = "idle_observe"
    sortedp = sorted(probs.tolist(), reverse=True)
    prob_margin = float(sortedp[0] - sortedp[1]) if len(sortedp) >= 2 else 0.0 # noqa: PLR2004
    return {
        "aligned": aligned2d.tolist(),
        "probabilities": [float(x) for x in probs.tolist()],
        "label": label,
        "final_label": final_label,
        "confidence": float(confidence),
        "abstained": abstained,
        "prob_margin": prob_margin,
        "margin_raw": margin_raw,
        "non_finite": False,
    }


def _replay_set(model, sess, windows):
    W = np.asarray(sess["whitener_matrix"], dtype=float) # noqa: N806
    scale = float(sess["input_scale_v"]) if "input_scale_v" in sess else (1e6 if sess.get("input_unit") == "Volt" else 1.0) # noqa: E501
    # manifest uses input_unit; session has input_unit
    if sess.get("input_unit") == "Volt":
        scale = 1e6
    else:
        scale = 1.0
    rate = float(sess["sampling_rate"])
    int(sess["n_samples"])
    channels = sess["channels"]
    abst = float(sess.get("abstention_threshold") or 0.0)
    bool(sess.get("channel_quality_weighter", False))
    # W-2 mode: ignore cq (disabled). If cq True we'd apply weights; here disabled.
    out = []
    for w in windows:
        arr = np.asarray(w["samples"], dtype=float)
        # route by channel names? data already canonical; but apply reorder if needed
        # channels order declared; reorder to canonical
        if channels != RIEMANN_CHANNELS:
            idx = [channels.index(c) for c in RIEMANN_CHANNELS]
            arr = arr[idx, :]
            channels = RIEMANN_CHANNELS
        res = _run_one(
            model,
            W,
            scale,
            arr,
            rate,
            abst,
            float(sess.get("poly_lo", 0.03979787963684565)),
            float(sess.get("poly_hi", 23.226540512396692)),
        )
        res["id"] = w["id"]
        if "label" in w:
            res["label_expected"] = w["label"]
        out.append(res)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    sess = json.loads(Path(args.session).read_text(encoding="utf-8"))
    model = MotorImageryModel.load(str(ROOT / "models" / "motor_imagery_v2.onnx"))

    report_sets = {}
    for name, key in [("session", "session_windows"), ("pressure", "pressure_windows")]:
        wins = sess.get(key, [])
        if not wins:
            report_sets[name] = []
            continue
        t0 = time.perf_counter()
        res = _replay_set(model, sess, wins)
        dt = time.perf_counter() - t0
        report_sets[name] = res
        print(f"{name}: {len(res)} windows in {dt:.2f}s")

    report = {
        "side": "python",
        "session_file": args.session,
        "schema": sess.get("schema"),
        "channels": sess.get("channels"),
        "sampling_rate": sess.get("sampling_rate"),
        "n_samples": sess.get("n_samples"),
        "input_unit": sess.get("input_unit"),
        "channel_quality_weighter": sess.get("channel_quality_weighter"),
        "abstention_threshold": sess.get("abstention_threshold"),
        "whitener_matrix": sess.get("whitener_matrix"),
        "model_path": "models/motor_imagery_v2.onnx",
        "session_results": report_sets["session"],
        "pressure_results": report_sets["pressure"],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    # fix ROOT path import
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))
    raise SystemExit(main())