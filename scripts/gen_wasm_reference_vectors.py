"""Generate reference vectors for the W-2 WASM parity work.

Synthetic data only (no redistribution of BNCI/PhysionetMI excerpts). Both
classes are represented. Scale convention: 1 V = 1e6 uV (input_scale Volt=1e6,
Microvolt=1). Window length comes from the model metadata: 4.004 s @ 250 Hz =
1001 samples.

Outputs (under ``tests/data/wasm_reference/`` by default):

* ``raw_window_v.npy``        raw window in volts, shape ``(7, 1001)``
* ``raw_window_uv.npy``       same window in microvolts
* ``whitener_matrix.npy``     frozen ``W`` (7 x 7), float64, microvolt space
* ``whitened_window_v.npy``   ``W @ (raw_v * 1e6)``
* ``whitened_window_uv.npy``  ``W @ (raw_uv * 1)``
* ``onnx_output_v.json``      probabilities + label + confidence (V path)
* ``onnx_output_uv.json``     same for the microvolt path
* ``model_meta.json``         channels, labels, rate, window, threshold, sha256
* ``manifest.json``           metadata + convention + INV-WASM-STATIC-EA
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "tests" / "data" / "wasm_reference"

INPUT_SCALE_V = 1e6
INPUT_SCALE_UV = 1.0
TRAINING_SCALE = 1e6
N_SAMPLES = 1001
SEED = 42
CHANNELS = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"]
N_EPOCHS = 40


def _synthetic_epochs() -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(SEED)
    rate = 250.0
    n_per_class = N_EPOCHS // 2
    epochs_list: list[np.ndarray] = []
    labels_list: list[int] = []
    for cls in (0, 1):
        for _ in range(n_per_class):
            # amplitude ~ 1e-5 V (10 uV), with a class-dependent mean shift
            base = rng.normal(0.0, 1e-5, size=(len(CHANNELS), N_SAMPLES))
            base = base + (1e-5 if cls == 0 else -1e-5)
            epochs_list.append(base)
            labels_list.append(cls)
    epochs = np.asarray(epochs_list, dtype=float)  # (epochs, channels, samples)
    labels = np.asarray(labels_list, dtype=int)
    return epochs, labels, rate


def _frozen_whitener(epochs: np.ndarray) -> np.ndarray:
    scaled = np.asarray(epochs, dtype=float) * TRAINING_SCALE
    covs = np.asarray([np.atleast_2d(np.cov(e)) for e in scaled], dtype=float)
    reference = (covs.mean(axis=0) + covs.mean(axis=0).T) / 2.0
    vals, vecs = np.linalg.eigh(reference)
    vals = np.clip(vals, 1e-12, None)
    whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    return np.asarray(whitener, dtype=np.float64)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _onnx_run(model: Any, window: np.ndarray) -> dict[str, Any]:
    label, confidence = model.predict(np.asarray(window, dtype=float), 250.0)
    batch = np.asarray(window, dtype=np.float32).reshape(1, len(model.channels), -1)
    input_name = model.session.get_inputs()[0].name
    outputs = model.session.run(None, {input_name: batch})
    probabilities = np.asarray(outputs[0], dtype=float).reshape(-1)
    out: dict[str, Any] = {
        "probabilities": [float(x) for x in probabilities.tolist()],
        "label": label,
        "labels": list(model.labels),
        "confidence": float(confidence),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate W-2 WASM reference vectors")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "src"))
    from nios.data.motor_imagery import MotorImageryModel  # noqa: PLC0415

    print("Generating synthetic epochs...")
    epochs, labels, rate = _synthetic_epochs()
    print("  epochs:", epochs.shape, "rate:", rate, "classes:", np.unique(labels))

    W = _frozen_whitener(epochs) # noqa: N806
    np.save(out_dir / "whitener_matrix.npy", W)
    print("  W shape:", W.shape)

    rng = np.random.default_rng(SEED + 1)
    epoch_idx = int(rng.integers(0, epochs.shape[0]))
    raw_v = np.asarray(epochs[epoch_idx, :, :], dtype=np.float64)
    raw_uv = raw_v * INPUT_SCALE_V

    np.save(out_dir / "raw_window_v.npy", raw_v)
    np.save(out_dir / "raw_window_uv.npy", raw_uv)

    whitened_v = W @ (raw_v * INPUT_SCALE_V)
    whitened_uv = W @ (raw_uv * INPUT_SCALE_UV)
    np.save(out_dir / "whitened_window_v.npy", whitened_v)
    np.save(out_dir / "whitened_window_uv.npy", whitened_uv)

    model = MotorImageryModel.load(str(ROOT / "models" / "motor_imagery_v2.onnx"))

    onnx_v = _onnx_run(model, whitened_v)
    onnx_uv = _onnx_run(model, whitened_uv)
    (out_dir / "onnx_output_v.json").write_text(
        json.dumps(onnx_v, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "onnx_output_uv.json").write_text(
        json.dumps(onnx_uv, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # model_meta.json
    meta = {
        "channels": list(model.channels),
        "labels": list(model.labels),
        "sampling_rate": float(model.sampling_rate),
        "window_seconds": float(model.window_seconds),
        "window_samples": round(model.window_seconds * model.sampling_rate),
        "abstention_threshold": model.default_abstention_threshold,
        "sha256": _sha256_file(ROOT / "models" / "motor_imagery_v2.onnx"),
        "input_shape": [1, len(model.channels), None],
    }
    (out_dir / "model_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "schema": "nios-wasm-reference-v1",
        "model": "models/motor_imagery_v2.onnx",
        "channels": CHANNELS,
        "sampling_rate": rate,
        "n_samples": N_SAMPLES,
        "training_scale": TRAINING_SCALE,
        "input_scale_v": INPUT_SCALE_V,
        "input_scale_uv": INPUT_SCALE_UV,
        "input_unit_v": "Volt",
        "input_unit_uv": "Microvolt",
        "channel_quality_weighter_default": True,
        "w2_mode": "channel_quality_weighter_disabled",
        "seed": SEED,
        "synthetic": True,
        "classes_represented": [0, 1],
        "whitener_shape": list(W.shape),
        "raw_window_shape": list(raw_v.shape),
        "whitened_window_shape": list(whitened_v.shape),
        "convention": "whitener operates in microvolt space; input_scale converts V->uV (1e6) or uV->uV (1). Raw window in volts is scale-variant input, normalized to microvolts by input_scale before the whitener.", # noqa: E501
        "raw_window_v": "scale-variant input, normalized before whitener",
        "raw_window_uv": "native scale",
        "tolerances": {
            "whitened_window": "rtol 1e-6",
            "whitener_matrix": "rtol 1e-12",
            "onnx_output": "atol 1e-4",
        },
        "invariants": [
            "INV-WASM-01",
            "INV-WASM-02",
            "INV-WASM-03",
            "INV-WASM-04",
            "INV-WASM-STATIC-EA",
        ],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Wrote vectors to", out_dir)
    print("  onnx_v:", onnx_v)
    print("  onnx_uv:", onnx_uv)
    print("  whitened equal:", np.allclose(whitened_v, whitened_uv, rtol=1e-6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())