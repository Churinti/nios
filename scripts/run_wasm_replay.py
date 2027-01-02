"""Run the W-3 replay in the browser (Playwright + onnxruntime-web + wasm).

Usage:
    python scripts/run_wasm_replay.py --session tests/data/wasm_session/session_w3.json \\
        --out reports/w3_browser.json
"""
from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _start_server(port):
    handler = http.server.SimpleHTTPRequestHandler
    httpd = socketserver.TCPServer(("127.0.0.1", port), handler)
    httpd.allow_reuse_address = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def main(argv=None):  # noqa: PLR0915
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    session_path = Path(args.session)
    if not session_path.is_absolute():
        session_path = (ROOT / session_path).resolve()
    rel_session = session_path.relative_to(ROOT).as_posix()
    session_url = f"http://127.0.0.1:{args.port}/{rel_session}"
    model_url = f"http://127.0.0.1:{args.port}/models/motor_imagery_v2.onnx"

    httpd = _start_server(args.port)
    time.sleep(0.5)

    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        captured: list = []
        def _on_request(r):
            captured.append(r.url)
        page.on("request", _on_request)
        page.goto(f"http://127.0.0.1:{args.port}/web/replay.html")
        page.wait_for_timeout(500)
        # wait for ready
        for _ in range(60):
            if page.evaluate("() => window.__ready__ === true"):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("page not ready") # noqa: TRY003

        # First pass: load model + session (network allowed).
        result = page.evaluate(
            """async (payload) => {
                const r = await window.runReplay(payload);
                return r;
            }""",
            {"modelUrl": model_url, "sessionUrl": session_url},
        )
        # Offline check (W-4): after load, replay must issue zero requests.
        captured.clear()
        sess_obj = json.loads(session_path.read_text(encoding="utf-8"))
        page.context.set_offline(True)
        try:
            page.evaluate(
                """async (payload) => {
                    const r = await window.runReplay(payload);
                    return r;
                }""",
                {"modelUrl": model_url, "session": sess_obj},
            )
        finally:
            page.context.set_offline(False)
        if captured:
            raise RuntimeError(f"W-4 offline violated: {captured}") # noqa: TRY003
        import os  # noqa: PLC0415
        os.makedirs(str(ROOT / "artifacts"), exist_ok=True)
        page.screenshot(path=str(ROOT / "artifacts" / "w_demo.png"))
        browser.close()

    httpd.shutdown()

    # Re-read session for metadata
    sess = json.loads(session_path.read_text(encoding="utf-8"))
    report = {
        "side": "browser",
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
        "session_results": [],
        "pressure_results": [],
    }
    # result.results is flat for all windows; need split by id prefix
    report["session_results"] = result.get("session_results", [])
    report["pressure_results"] = result.get("pressure_results", [])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path, "session", len(report["session_results"]), "pressure", len(report["pressure_results"])) # noqa: E501


if __name__ == "__main__":
    raise SystemExit(main())