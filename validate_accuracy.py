"""
Compare manual 5-clip hand labels against detected_events_for_eval.json.

Usage:
    python validate_accuracy.py output/hand_label_template_v2.csv
"""

import csv
import json
import sys
from pathlib import Path


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/hand_label_template_v2.csv")
    eval_path = Path("output/detected_events_for_eval.json")

    if not csv_path.exists():
        sys.exit(f"Hand-label CSV not found: {csv_path}")
    if not eval_path.exists():
        sys.exit(f"Detected events file not found: {eval_path}")

    events = json.loads(eval_path.read_text(encoding="utf-8"))
    with csv_path.open("r", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))

    rows_out = []
    tot_ver_s, tot_wrong_s = 0.0, 0.0
    tot_hg, tot_ag = 0, 0
    tot_hs, tot_as = 0, 0

    for c in clips:
        if not c.get("human_gestures", "").strip():
            print(f"Skipping unfilled clip: {c.get('clip_id')}")
            continue
        url = c["url"]
        lo, hi = float(c["start_s"]), float(c["end_s"])
        dur = hi - lo

        # AI counts inside this exact window
        ai_g = sum(1 for g in events["gestures"] if g["url"] == url and lo <= g["t"] < hi)
        ai_eye = sum(1 for e in events["smile_events"] if e["url"] == url and e["type"] == "eye_engaged" and lo <= e["peak_t"] < hi)
        ai_mouth = sum(1 for e in events["smile_events"] if e["url"] == url and e["type"] == "mouth_only" and lo <= e["peak_t"] < hi)
        ai_s = ai_eye + ai_mouth

        ver_times = [t for t in events["verified_seconds_by_url"].get(url, []) if lo <= t < hi]
        ai_ver_s = len(set(round(t, 0) for t in ver_times))

        hg = int(c["human_gestures"])
        hs = int(c["human_eye_smiles"]) + int(c["human_mouth_smiles"])
        wrong_s = float(c.get("human_wrong_person_s") or 0)

        tot_ver_s += max(ai_ver_s, 1)
        tot_wrong_s += wrong_s
        tot_hg += hg
        tot_ag += ai_g
        tot_hs += hs
        tot_as += ai_s

        g_err = abs(ai_g - hg) / hg * 100 if hg > 0 else (0.0 if ai_g == 0 else 100.0)
        s_err = abs(ai_s - hs) / hs * 100 if hs > 0 else (0.0 if ai_s == 0 else 100.0)
        id_acc = max(0.0, 100.0 * (1.0 - wrong_s / max(ai_ver_s, 1)))

        rows_out.append({
            "clip_id": c["clip_id"],
            "window": f"{c['start_mmss']}-{c['end_mmss']}",
            "role": c.get("role", ""),
            "id_acc_pct": round(id_acc, 1),
            "human_gestures": hg, "ai_gestures": ai_g, "gesture_err_pct": round(g_err, 1),
            "human_smiles": hs, "ai_smiles": ai_s, "smile_err_pct": round(s_err, 1),
        })

    if not rows_out:
        sys.exit("No filled clips found in CSV yet.")

    overall_id = max(0.0, 100.0 * (1.0 - tot_wrong_s / max(tot_ver_s, 1)))
    overall_g_err = abs(tot_ag - tot_hg) / tot_hg * 100 if tot_hg > 0 else 0.0
    overall_s_err = abs(tot_as - tot_hs) / tot_hs * 100 if tot_hs > 0 else 0.0

    summary = {
        "clips_checked": len(rows_out),
        "overall_identity_acc_pct": round(overall_id, 1),
        "identity_pass": overall_id >= 95.0,
        "overall_gesture_err_pct": round(overall_g_err, 1),
        "gesture_pass": overall_g_err <= 20.0,
        "overall_smile_err_pct": round(overall_s_err, 1),
        "smile_pass": overall_s_err <= 20.0,
        "per_clip": rows_out,
    }
    Path("output/accuracy_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ACCURACY VALIDATION SUMMARY ===")
    for r in rows_out:
        print(f"  {r['clip_id']} ({r['window']}, {r['role']}): ID={r['id_acc_pct']}% | Gestures {r['ai_gestures']}/{r['human_gestures']} (err {r['gesture_err_pct']}%) | Smiles {r['ai_smiles']}/{r['human_smiles']} (err {r['smile_err_pct']}%)")
    print(f"\nOVERALL Identity Match : {summary['overall_identity_acc_pct']}%  [{'PASS' if summary['identity_pass'] else 'CHECK'}] (target >= 95%)")
    print(f"OVERALL Gesture Error  : {summary['overall_gesture_err_pct']}%  [{'PASS' if summary['gesture_pass'] else 'TUNE'}] (target <= 20%)")
    print(f"OVERALL Smile Error    : {summary['overall_smile_err_pct']}%  [{'PASS' if summary['smile_pass'] else 'TUNE'}] (target <= 20%)")
    print("\nSaved: output/accuracy_report.json")


if __name__ == "__main__":
    main()