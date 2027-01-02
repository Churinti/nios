"""Compare Python and browser W-3 replay reports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _index(results):
    return {r["id"]: r for r in results}


def _combined_max(a, b):
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    err = np.abs(a - b)
    scale = 1e-6 + 1e-6 * np.abs(b)
    return float(np.max(err / scale))


def _prob_diff(p, b):
    pp_raw = p.get("probabilities")
    bb_raw = b.get("probabilities")
    if pp_raw is None or bb_raw is None:
        if pp_raw is None and bb_raw is None:
            return 0.0
        return float("inf")
    pp = np.asarray(pp_raw, dtype=float)
    bb = np.asarray(bb_raw, dtype=float)
    if not (np.all(np.isfinite(pp)) and np.all(np.isfinite(bb))):
        if not np.all(np.isfinite(pp)) and not np.all(np.isfinite(bb)):
            return 0.0
        return float("inf")
    return float(np.max(np.abs(pp - bb)))


def _compare_set(py_res, br_res, margin_threshold=0.05): # noqa: PLR0912, PLR0915
    py_idx = _index(py_res)
    br_idx = _index(br_res)
    ids = [i for i in py_idx if i in br_idx]

    aligned_ok = 0
    prob_ok = 0
    class_agree_stable = 0
    class_agree_borderline = 0
    class_disagree = []
    abstain_disagree = []
    borderline_list = []
    class_swap_borderline = []

    n_stable = 0
    n_borderline = 0
    n_nonfinite = 0
    n_finite_stable = 0

    aligned_max = 0.0
    prob_max = 0.0
    conf_max = 0.0

    for rid in ids:
        p = py_idx[rid]
        b = br_idx[rid]

        nf = bool(p.get("non_finite") or b.get("non_finite"))
        if nf:
            n_nonfinite += 1

        cm = _combined_max(p["aligned"], b["aligned"])
        aligned_max = max(aligned_max, cm)
        if cm <= 1.0:
            aligned_ok += 1

        pd = _prob_diff(p, b)
        if not (math.isnan(pd) or math.isinf(pd)):
            prob_max = max(prob_max, pd)
        if pd <= 1e-4: # noqa: PLR2004
            prob_ok += 1

        # confidence parity
        if not nf:
            cd = abs(float(p.get("confidence", 0)) - float(b.get("confidence", 0)))
            conf_max = max(conf_max, cd)

        pm = float(p["prob_margin"])
        borderline = (not nf) and (pm < margin_threshold)
        if borderline:
            n_borderline += 1
        else:
            n_stable += 1

        if not nf and not borderline:
            n_finite_stable += 1

        if p["label"] == b["label"]:
            if borderline:
                class_agree_borderline += 1
            elif not nf:
                class_agree_stable += 1
        else:
            class_disagree.append({
                "id": rid,
                "python_label": p["label"],
                "browser_label": b["label"],
                "prob_margin": pm,
                "borderline": borderline,
                "python_confidence": p.get("confidence"),
                "browser_confidence": b.get("confidence"),
            })
            if borderline:
                class_swap_borderline.append({"id": rid, "prob_margin": pm})

        if not (p["abstained"] == b["abstained"] and p["final_label"] == b["final_label"]):
            abstain_disagree.append({
                "id": rid,
                "python_abstained": p["abstained"],
                "browser_abstained": b["abstained"],
                "python_final": p["final_label"],
                "browser_final": b["final_label"],
            })

        if borderline:
            borderline_list.append({
                "id": rid,
                "prob_margin": pm,
                "python_label": p["label"],
                "browser_label": b["label"],
                "python_final": p["final_label"],
                "browser_final": b["final_label"],
                "python_confidence": p.get("confidence"),
                "browser_confidence": b.get("confidence"),
            })

    bad_class_disagree = [d for d in class_disagree if not d["borderline"]]
    max_swap_margin = max((d["prob_margin"] for d in class_swap_borderline), default=None)

    summary = {
        "n_windows": len(ids),
        "n_nonfinite": n_nonfinite,
        "n_borderline": n_borderline,
        "n_stable_raw": n_stable,
        "n_finite_stable": n_finite_stable,
        "borderline_rate": (n_borderline / len(ids)) if ids else 0.0,
        "W-3a_aligned_ok": aligned_ok,
        "W-3b_prob_ok": prob_ok,
        "W-3c_finite_stable_class_agree": class_agree_stable,
        "class_disagree_total": len(class_disagree),
        "class_disagree_stable (must be 0)": len(bad_class_disagree),
        "class_swaps_in_borderline": len(class_swap_borderline),
        "max_margin_with_swap": max_swap_margin,
        "abstain_disagree_total": len(abstain_disagree),
        "aligned_combined_max": aligned_max,
        "prob_diff_max": prob_max,
        "confidence_diff_max": conf_max,
    }
    return {
        "summary": summary,
        "ids": ids,
        "class_disagree": class_disagree,
        "class_swap_borderline": class_swap_borderline,
        "abstain_disagree": abstain_disagree,
        "bad_class_disagree_stable": bad_class_disagree,
        "borderline_list": borderline_list,
        "n_stable": n_stable,
        "n_borderline": n_borderline,
        "n_nonfinite": n_nonfinite,
    }


def _abstention_replay(py_res, br_res, thresholds):
    """Offline abstention parity at non-zero thresholds using saved confidence."""
    py_idx = _index(py_res)
    br_idx = _index(br_res)
    out = {}
    for thr in thresholds:
        agree = 0
        total = 0
        swaps = 0
        for rid in py_idx:
            if rid not in br_idx:
                continue
            p = py_idx[rid]
            b = br_idx[rid]
            if p.get("non_finite"):
                continue
            total += 1
            p_abs = bool(thr > 0 and p["label"] != "idle_observe" and float(p["confidence"]) < thr)
            b_abs = bool(thr > 0 and b["label"] != "idle_observe" and float(b["confidence"]) < thr)
            if p_abs == b_abs:
                agree += 1
            if p_abs != b_abs:
                swaps += 1
        out[str(thr)] = {"total": total, "agree": agree, "disagree": total - agree}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--browser", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--abstention-thresholds", type=float, nargs="*", default=[0.55, 0.60])
    args = parser.parse_args(argv)

    py = json.loads(Path(args.python).read_text(encoding="utf-8"))
    br = json.loads(Path(args.browser).read_text(encoding="utf-8"))

    out = {
        "python_report": args.python,
        "browser_report": args.browser,
        "margin_threshold": args.margin,
        "abstention_thresholds_tested": args.abstention_thresholds,
        "session": _compare_set(py["session_results"], br["session_results"], args.margin),
        "pressure": _compare_set(py["pressure_results"], br["pressure_results"], args.margin),
    }
    # offline abstention replay
    out["session"]["abstention_replay"] = _abstention_replay(
        py["session_results"], br["session_results"], args.abstention_thresholds
    )
    out["pressure"]["abstention_replay"] = _abstention_replay(
        py["pressure_results"], br["pressure_results"], args.abstention_thresholds
    )

    total_nf = out["session"]["n_nonfinite"] + out["pressure"]["n_nonfinite"]
    total_borderline = out["session"]["n_borderline"] + out["pressure"]["n_borderline"]
    total_windows = out["session"]["summary"]["n_windows"] + out["pressure"]["summary"]["n_windows"]
    total_swaps = (out["session"]["summary"]["class_swaps_in_borderline"]
                   + out["pressure"]["summary"]["class_swaps_in_borderline"])
    out["aggregate"] = {
        "total_windows": total_windows,
        "total_nonfinite": total_nf,
        "total_borderline": total_borderline,
        "borderline_rate": total_borderline / total_windows if total_windows else 0.0,
        "total_class_swaps_in_borderline": total_swaps,
        "finite_stable_total": (out["session"]["summary"]["n_finite_stable"]
                                + out["pressure"]["summary"]["n_finite_stable"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)
    print(json.dumps(out["aggregate"], indent=2))
    print("session:", json.dumps(out["session"]["summary"], indent=2))
    print("pressure:", json.dumps(out["pressure"]["summary"], indent=2))
    print("session abstention replay:", json.dumps(out["session"]["abstention_replay"], indent=2))
    print("pressure abstention replay:", json.dumps(out["pressure"]["abstention_replay"], indent=2))


if __name__ == "__main__":
    raise SystemExit(main())