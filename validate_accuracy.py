"""
Strict validation scorer for 5x60s hand-labelled clips vs detected_events_for_eval.json.
Usage:
    python validate_accuracy.py output/hand_label_5x60s.csv
    python validate_accuracy.py --self-test-zero-obs
"""

import csv
import json
import sys
from pathlib import Path


def score_identity(ai_ver_s: int, human_on_s: float, raw_other_on_cam_s: float) -> tuple[float | None, int, str]:
    """
    Never returns 100% when ai_ver_s == 0.
    Uses pigeonhole lower-bound on wrong-person verified seconds: if the pipeline
    verified more seconds than the target was actually on screen, the excess MUST
    be wrong-person seconds (cutaways already excluded by ArcFace are not penalized).
    """
    if ai_ver_s <= 0:
        return None, 0, "NO_OBSERVATIONS"
    min_wrong_s = max(0, round(ai_ver_s - human_on_s)) if human_on_s > 0 else round(raw_other_on_cam_s)
    acc = round(max(0.0, 100.0 * (1.0 - min_wrong_s / ai_ver_s)), 1)
    return acc, min_wrong_s, ("PASS" if acc >= 95.0 else "FAIL")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test-zero-obs":
        acc, _, status = score_identity(0, 60, 0)
        assert acc is None and status == "NO_OBSERVATIONS", f"Expected None/NO_OBSERVATIONS, got {acc}/{status}"
        print("Zero-observation self-test PASSED: ai_ver_s=0 -> acc=None, status=NO_OBSERVATIONS")
        return

    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/hand_label_5x60s.csv")
    eval_path = Path("output/detected_events_for_eval.json")
    feat_path = Path("output/eval_features.json")

    events = json.loads(eval_path.read_text(encoding="utf-8"))
    vds_by_url = {}
    if feat_path.exists():
        for vd in json.loads(feat_path.read_text(encoding="utf-8"))["videos_data"]:
            vds_by_url[vd["url"]] = vd

    with csv_path.open("r", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))

    rows_out = []
    tot_window_s = tot_ver_s = tot_min_wrong_s = 0
    tot_hg = tot_ag = tot_hs = tot_as = 0
    g_abs_errs, g_pct_errs, g_pct_errs_vis = [], [], []
    s_abs_errs, s_pct_errs = [], []

    for c in clips:
        if not c.get("human_gestures", "").strip():
            continue
        url, lo, hi = c["url"], float(c["start_s"]), float(c["end_s"])
        dur = hi - lo

        ai_g = sum(1 for g in events["gestures"] if g["url"] == url and lo <= g["t"] < hi)
        ai_eye = sum(1 for e in events["smile_events"] if e["url"] == url and e["type"] == "eye_engaged" and lo <= e["peak_t"] < hi)
        ai_mouth = sum(1 for e in events["smile_events"] if e["url"] == url and e["type"] == "mouth_only" and lo <= e["peak_t"] < hi)
        ai_s = ai_eye + ai_mouth

        ver_times = [t for t in events["verified_seconds_by_url"].get(url, []) if lo <= t < hi]
        ai_ver_s = len(set(round(t, 0) for t in ver_times))

        wrist_vis_pct = None
        if url in vds_by_url:
            frs = [fr for fr in vds_by_url[url]["frames"] if lo <= fr["t"] < hi]
            if frs:
                w_cnt = sum(1 for fr in frs if fr.get("lw") is not None or fr.get("rw") is not None)
                wrist_vis_pct = round(100.0 * w_cnt / len(frs), 1)

        hg = int(c["human_gestures"])
        hs = int(c["human_eye_smiles"]) + int(c["human_mouth_smiles"])
        human_on_s = float(c.get("human_on_screen_s") or 0)
        other_cam_s = float(c.get("human_wrong_person_s") or 0)

        id_acc, min_wrong_s, id_status = score_identity(ai_ver_s, human_on_s, other_cam_s)

        tot_window_s += dur
        tot_ver_s += ai_ver_s
        tot_min_wrong_s += min_wrong_s
        tot_hg += hg
        tot_ag += ai_g
        tot_hs += hs
        tot_as += ai_s

        g_diff = abs(ai_g - hg)
        g_abs_errs.append(g_diff)
        g_err_pct = round(g_diff / hg * 100, 1) if hg > 0 else (0.0 if ai_g == 0 else None)
        if hg > 0:
            g_pct_errs.append(g_diff / hg * 100)
            if wrist_vis_pct is None or wrist_vis_pct >= 45.0:
                g_pct_errs_vis.append(g_diff / hg * 100)

        s_diff = abs(ai_s - hs)
        s_abs_errs.append(s_diff)
        s_err_pct = round(s_diff / hs * 100, 1) if hs > 0 else (0.0 if ai_s == 0 else None)
        if hs > 0:
            s_pct_errs.append(s_diff / hs * 100)

        rows_out.append({
            "clip_id": c["clip_id"],
            "window": f"{c['start_mmss']}-{c['end_mmss']}",
            "duration_s": round(dur, 1),
            "role": c.get("role", ""),
            "human_on_screen_s": human_on_s,
            "raw_other_on_cam_s": other_cam_s,
            "ai_verified_s": ai_ver_s,
            "min_wrong_verified_s": min_wrong_s,
            "id_precision_pct": id_acc,
            "id_status": id_status,
            "wrist_vis_pct": wrist_vis_pct,
            "human_gestures": hg, "ai_gestures": ai_g, "gesture_abs_err": g_diff, "gesture_err_pct": g_err_pct,
            "human_smiles": hs, "ai_smiles": ai_s, "ai_eye_smiles": ai_eye, "ai_mouth_smiles": ai_mouth,
            "smile_abs_err": s_diff, "smile_err_pct": s_err_pct,
        })

    if not rows_out:
        sys.exit("No filled clips found in CSV.")

    if tot_ver_s == 0:
        overall_id, id_pass = None, False
    else:
        overall_id = round(max(0.0, 100.0 * (1.0 - tot_min_wrong_s / tot_ver_s)), 1)
        id_pass = overall_id >= 95.0

    pooled_g_err = round(abs(tot_ag - tot_hg) / tot_hg * 100, 1) if tot_hg > 0 else None
    mean_g_all = round(sum(g_pct_errs) / len(g_pct_errs), 1) if g_pct_errs else None
    mean_g_vis = round(sum(g_pct_errs_vis) / len(g_pct_errs_vis), 1) if g_pct_errs_vis else None
    mae_g = round(sum(g_abs_errs) / len(g_abs_errs), 2)

    pooled_s_err = round(abs(tot_as - tot_hs) / tot_hs * 100, 1) if tot_hs > 0 else None
    mean_s_err = round(sum(s_pct_errs) / len(s_pct_errs), 1) if s_pct_errs else None
    mae_s = round(sum(s_abs_errs) / len(s_abs_errs), 2)

    summary = {
        "clips_checked": len(rows_out),
        "total_window_seconds": round(tot_window_s, 1),
        "sample_size_target_met": tot_window_s >= 240.0,
        "total_ai_verified_seconds": tot_ver_s,
        "min_wrong_verified_seconds": tot_min_wrong_s,
        "overall_identity_precision_pct": overall_id,
        "identity_method_note": "Lower-bound wrong seconds = max(0, ai_verified_s - human_on_screen_s); returns null/NO_OBSERVATIONS when ai_verified_s == 0.",
        "identity_pass": id_pass,
        "gesture_totals": {"ai": tot_ag, "human": tot_hg},
        "overall_gesture_pooled_err_pct": pooled_g_err,
        "gesture_mean_abs_clip_err_pct_all_5": mean_g_all,
        "gesture_mean_abs_clip_err_pct_wrist_vis_ge_45": mean_g_vis,
        "gesture_mae_per_clip": mae_g,
        "gesture_pass_pooled": (pooled_g_err is not None and pooled_g_err <= 20.0),
        "smile_totals": {"ai": tot_as, "human": tot_hs},
        "overall_smile_pooled_err_pct": pooled_s_err,
        "smile_active_clip_err_pct": mean_s_err,
        "smile_mae_per_clip": mae_s,
        "smile_pass_pooled": (pooled_s_err is not None and pooled_s_err <= 20.0),
        "per_clip": rows_out,
    }
    Path("output/accuracy_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== STRICT VALIDATION SUMMARY ({len(rows_out)} clips, {tot_window_s:.0f}s total) ===")
    for r in rows_out:
        id_s = f"{r['id_precision_pct']}%" if r["id_precision_pct"] is not None else "N/A (0 obs)"
        w_s = f"{r['wrist_vis_pct']}%" if r["wrist_vis_pct"] is not None else "N/A"
        print(f"  {r['clip_id']} ({r['window']}, {r['duration_s']}s, {r['role']}): "
              f"ID={id_s} (ver={r['ai_verified_s']}s, min_wrong={r['min_wrong_verified_s']}s) | "
              f"wrist_vis={w_s} | Gest {r['ai_gestures']}/{r['human_gestures']} (err {r['gesture_err_pct']}%) | "
              f"Smiles {r['ai_smiles']}/{r['human_smiles']} (err {r['smile_err_pct']}%)")

    ov_id = f"{overall_id}%" if overall_id is not None else "N/A (0 obs)"
    print(f"\nOVERALL Identity Precision  : {ov_id} ({tot_ver_s - tot_min_wrong_s}/{tot_ver_s}s) [{'PASS' if id_pass else 'FAIL'}]")
    print(f"GESTURES Pooled Error       : {pooled_g_err}% ({tot_ag}/{tot_hg}) | Mean Per-Clip (all 5): {mean_g_all}% | Wrist-Vis>=45% (4 clips): {mean_g_vis}% | MAE: {mae_g}")
    print(f"SMILES   Pooled Error       : {pooled_s_err}% ({tot_as}/{tot_hs}) | Active-Clip Err (clip_5): {mean_s_err}% | MAE: {mae_s}")
    print(f"SAMPLE SIZE (>=240s target) : {tot_window_s:.0f}s [{'PASS' if summary['sample_size_target_met'] else 'SHORT'}]")
    print("\nSaved: output/accuracy_report.json")


if __name__ == "__main__":
    main()
