"""Generate a W-3 replay session for Python/browser parity measurement.

Outputs a JSON file with:
* metadata (channels, rate, n_samples, whitener, input_unit, cq_weighter, abstention_threshold)
* session_windows: list of windows (channels x samples) from a synthetic recording
* pressure_windows: N seeded noise/mixture windows without expected labels
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "tests" / "data" / "wasm_session" / "session_w3.json"

sys.path.insert(0, str(ROOT / "src"))
from nios.data.motor_imagery import RIEMANN_CHANNELS  # noqa: E402

SEED = 7
N_SAMPLES = 1001
RATE = 250.0
N_SESSION = 60
N_PRESSURE = 200


def _load_whitener() -> np.ndarray:
    import numpy as np  # noqa: PLC0415
    p = ROOT / "tests" / "data" / "wasm_reference" / "whitener_matrix.npy"
    return np.load(p)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    W = _load_whitener() # noqa: N806

    # session windows: synthetic recording, sliding-ish epochs with class drift
    session_windows = []
    for i in range(N_SESSION):
        cls = 0 if (i % 2 == 0) else 1
        base = rng.normal(0.0, 1e-5, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
        base = base + (1e-5 if cls == 0 else -1e-5)
        # add slow drift
        base = base + 0.5e-5 * np.sin(np.linspace(0, 2*np.pi, N_SAMPLES))[None, :]
        session_windows.append({
            "id": f"sess_{i:04d}",
            "label": int(cls),
            "samples": base.tolist(),
        })

    # pressure windows: noise + mixtures, no expected label
    pressure_windows = []
    for i in range(N_PRESSURE):
        kind = rng.integers(0, 4)
        if kind == 0:
            w = rng.normal(0.0, 1e-5, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
        elif kind == 1:
            w = rng.normal(0.0, 5e-5, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
        elif kind == 2: # noqa: PLR2004
            a = rng.normal(0.0, 1e-5, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
            b = rng.normal(0.0, 1e-5, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
            w = 0.5 * a + 0.5 * b
        else:
            w = rng.normal(0.0, 1e-6, size=(len(RIEMANN_CHANNELS), N_SAMPLES))
            w[0] += 1e-4
        pressure_windows.append({
            "id": f"press_{i:04d}",
            "samples": w.tolist(),
        })

    payload = {
        "schema": "nios-w3-session-v1",
        "channels": list(RIEMANN_CHANNELS),
        "sampling_rate": RATE,
        "n_samples": N_SAMPLES,
        "input_unit": "Volt",
        "channel_quality_weighter": False,
        "abstention_threshold": 0.0,
        "poly_lo": 0.03979787963684565,
        "poly_hi": 23.226540512396692,
        "whitener_matrix": W.tolist(),
        "session_windows": session_windows,
        "pressure_windows": pressure_windows,
    }
    out.write_text(json.dumps(payload), encoding="utf-8")
    print("wrote", out, "session", len(session_windows), "pressure", len(pressure_windows))


if __name__ == "__main__":
    raise SystemExit(main())