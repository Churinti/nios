"""Varredura: ONNX (Chebyshev) vs eigh exato para autovalores minimos.

Compara o grafo ONNX do motor_imagery_v2 com o calculo exato em Python,
variando o menor autovalor da covariancia branqueada, a escala da janela
e casos degenerados (canal plano, referencia media, canal rebaixado).

Uso:
    python scripts/scan_eigenvalue_parity.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "motor_imagery_v2.onnx"

rng = np.random.default_rng(0)


def com_autovalor_minimo(x: np.ndarray, lam: float) -> np.ndarray:
    x = x - x.mean(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    s = s.copy()
    s[-1] = np.sqrt(lam * (x.shape[1] - 1))
    return (u * s) @ vt


def load_onnx() -> tuple[ort.InferenceSession, dict]:
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    return sess, meta


def extract(sess) -> dict:
    # use onnx library
    import onnx  # noqa: PLC0415

    model = onnx.load(str(MODEL))
    out = {}
    for init in model.graph.initializer:
        arr = onnx.numpy_helper.to_array(init)
        out[init.name] = arr
    return out


def exact_predict(w, m, x):
    ch = w.shape[0]
    cov = np.atleast_2d(np.cov(x))
    cov = (cov + cov.T) / 2.0 + np.eye(ch) * 1e-6
    wcov = w @ cov @ w.T
    wcov = (wcov + wcov.T) / 2.0
    # exact logm via eigh
    vals, vecs = np.linalg.eigh(wcov)
    vals = np.clip(vals, 1e-12, None)
    logm = (vecs * np.log(vals)) @ vecs.T
    # upper vector
    pairs = []
    for i in range(ch):
        for j in range(i, ch):
            pairs.append((i, j))
    weights = np.array([1.0 if i == j else np.sqrt(2.0) for i, j in pairs])
    feat = np.array([logm[i, j] for i, j in pairs]) * weights
    # distances to centroids M (K, n_feat)
    d2 = np.sum((m - feat) ** 2, axis=1)  # squared euclidean in log space? approx
    # Actually ONNX computes ||feat - centroid||^2 via feat_sq - 2 dot + mnorm
    sq = np.sum(feat * feat)
    dot = m @ feat
    mnorm = np.sum(m * m, axis=1)
    d2 = sq - 2 * dot + mnorm
    d2 = np.clip(d2, 0, None)
    idx = int(np.argmin(d2))
    prob = np.exp(-d2)  # not exact softmax but ranking same; ONNX uses softmax over -d2
    # ONNX: logits = -d2; softmax
    logits = -d2
    prob = np.exp(logits - logits.max())
    prob = prob / prob.sum()
    return idx, prob, d2


def onnx_predict(sess, x):
    batch = x.astype(np.float32).reshape(1, x.shape[0], x.shape[1])
    outs = sess.run(None, {"input": batch})
    probs = np.asarray(outs[0], dtype=float).reshape(-1)
    label = int(np.asarray(outs[1]).reshape(-1)[0])
    return label, probs


def run_case(sess, inits, x, name):
    w = inits["W"].astype(float)
    m = inits["M"].astype(float)
    # ONNX
    try:
        o_label, o_prob = onnx_predict(sess, x)
    except Exception as e:
        return {"name": name, "onnx_error": str(e)}
    # exact
    try:
        e_idx, e_prob, _ = exact_predict(w, m, x)
    except Exception as e:
        return {"name": name, "exact_error": str(e)}
    swap = o_label != e_idx
    if o_prob.shape == e_prob.shape:
        prob_diff = float(np.max(np.abs(o_prob - e_prob)))
    else:
        prob_diff = float("nan")
    return {
        "name": name,
        "onnx_label": o_label,
        "exact_label": e_idx,
        "swap": swap,
        "prob_diff": prob_diff,
    }


def main():
    sess, _meta = load_onnx()
    inits = extract(sess)
    w = inits["W"].astype(float)
    ch = w.shape[0]

    results = []
    # 1. autovalor minimo
    base = rng.standard_normal((ch, 1001))
    for lam in np.logspace(0, -10, 41):
        x = com_autovalor_minimo(base.copy(), lam)
        r = run_case(sess, inits, x, f"eigmin_lam={lam:.2e}")
        results.append(r)

    # 2. escala da janela inteira
    for factor in [1e-6, 1e-3, 1.0, 1e3, 1e6]:
        x = base.copy() * factor
        r = run_case(sess, inits, x, f"scale={factor:.0e}")
        results.append(r)

    # 3. canal plano
    x = base.copy()
    x[0, :] = 0.0
    results.append(run_case(sess, inits, x, "flat_channel"))

    # 4. referencia media (subtract channel mean)
    x = base.copy() - base.mean(axis=0, keepdims=True)
    results.append(run_case(sess, inits, x, "common_average_ref"))

    # 5. canal rebaixado (ChannelQualityWeighter effect: reduce amplitude)
    x = base.copy()
    x[2, :] *= 1e-3
    results.append(run_case(sess, inits, x, "downweighted_channel"))

    # summarize
    swaps = [r for r in results if r.get("swap")]
    maxdiff = max(
        (r.get("prob_diff", 0) for r in results if np.isfinite(r.get("prob_diff", float("nan")))),
        default=0,
    )
    print("cases:", len(results))
    print("class swaps:", len(swaps))
    for r in swaps:
        print("  SWAP:", r["name"], r.get("onnx_label"), r.get("exact_label"))
    print("max prob_diff:", maxdiff)
    # show eigmin details
    print("\n--- eigmin details ---")
    for r in results:
        if r["name"].startswith("eigmin"):
            print(r["name"], "swap=", r.get("swap"), "prob_diff=", r.get("prob_diff"))
    # save
    out = ROOT / "reports" / "eigenvalue_scan.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print("saved", out)


if __name__ == "__main__":
    main()