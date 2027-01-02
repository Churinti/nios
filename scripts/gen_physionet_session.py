"""Generate a W-3 replay session from PhysionetMI (MOABB).

One output file per subject, with the subject's frozen whitener (computed from
the calibration half) and all epochs as windows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nios.data.motor_imagery import RIEMANN_CHANNELS  # noqa: E402
from nios.data.neural_dataset_provider import NeuralDatasetProvider  # noqa: E402
from nios.neural_api import NeuralAPI, NeuralAPIConfig  # noqa: E402

SEED = 7
DEFAULT_SUBJECTS = [1, 2, 3]


def _load_subject(subject):
    record = NeuralDatasetProvider().load_moabb(
        dataset_name="PhysionetMI",
        subject_id=subject,
        paradigm_name="LeftRightImagery",
        channels=list(RIEMANN_CHANNELS),
        tmax=4.1,
        resample=250.0,
    )
    data = np.asarray(record.data, dtype=float)
    epochs = np.transpose(
        data.reshape(record.num_channels, record.num_epochs, record.epoch_samples),
        (1, 0, 2),
    )
    labels = np.asarray(
        [
            0 if str(name).lower() in ("left_hand", "left") else
            1 if str(name).lower() in ("right_hand", "right") else -1
            for name in record.epoch_labels
        ],
        dtype=int,
    )
    keep = labels >= 0
    return epochs[keep], labels[keep], float(record.sampling_rate)


def _frozen_whitener(epochs):
    # calibration half
    calib = epochs[: max(1, len(epochs) // 2)]
    block = np.concatenate(calib, axis=1) * 1e6  # calibrate in microvolt space
    api = NeuralAPI(NeuralAPIConfig(
        model_path="missing.joblib",
        onnx_model_path=str(ROOT / "models" / "motor_imagery_v2.onnx"),
        onnx_model_path_v2=str(ROOT / "models" / "motor_imagery_v2.onnx"),
        channel_indices=tuple(range(len(RIEMANN_CHANNELS))),
        channel_quality_weighter=False,
    ))
    aligned = api.update_euclidean_alignment(block)
    W = np.asarray(api._calibrated_ea_whitener, dtype=float) # noqa: N806
    return W, aligned


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--out-dir", default=str(ROOT / "tests" / "data" / "wasm_session"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for subject in args.subjects:
        epochs, labels, rate = _load_subject(subject)
        # trim to n_samples 1001
        n_samples = 1001
        epochs = epochs[:, :, :n_samples]
        W, _ = _frozen_whitener(epochs) # noqa: N806
        windows = []
        for i, (ep, lab) in enumerate(zip(epochs, labels, strict=False)):
            windows.append({"id": f"s{subject}_ep{i:04d}", "label": int(lab), "samples": ep.tolist()}) # noqa: E501
        payload = {
            "schema": "nios-w3-session-v1",
            "subject": subject,
            "channels": list(RIEMANN_CHANNELS),
            "sampling_rate": rate,
            "n_samples": n_samples,
            "input_unit": "Volt",
            "channel_quality_weighter": False,
            "abstention_threshold": 0.0,
            "whitener_matrix": W.tolist(),
            "session_windows": windows,
            "pressure_windows": [],
        }
        out = out_dir / f"session_physionet_s{subject}.json"
        out.write_text(json.dumps(payload), encoding="utf-8")
        print("wrote", out, len(windows), "windows")


if __name__ == "__main__":
    raise SystemExit(main())