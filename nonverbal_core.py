"""
SIMAT nonverbal module: core metric logic (standalone prototype)
------------------------------------------------------------------
Turns per-frame body landmarks + transcript word timestamps + speaking turns
into the nonverbal metrics in the assignment's JSON format.

It deliberately does NOT download video, recognise faces, or run any model.
Those parts need Balaji's approval (dependencies, legal sign-off). This file
only does the maths, so it can be tested now and plugged in later.

INPUT FORMATS (agree final versions with Balaji):
  frame : {"t": seconds, "sw": shoulder width in pixels,
           "ls","rs": [x,y] shoulders, "lh","rh": [x,y] hips or None,
           "lw","rw": [x,y] wrists or None, "cut": bool}
          Pixel coordinates, y increases downward. None = not reliably visible.
  turn  : {"url": source video URL, "start": s, "end": s}   (target speaking turn)
  word  : {"word": str, "start": s, "end": s}

USAGE (one call per video, then aggregate across all videos):
  results  = analyse_turns(frames, turns, words)
  results += analyse_turns(frames2, turns2, words2)
  output   = build_output("george-hojeige", results, identity_match=None)

RULES BUILT IN: behaviour only (emotion-word guard on every output string),
recruitment off-switch, audit log. See the assignment's non-negotiable rules.

Every number below marked PLACEHOLDER is a starting value to tune against the
hand-labelled clips, not a fact.
"""

import json
import os
import re
from datetime import datetime, timezone

import numpy as np

# ---------------------------------------------------------------------------
# Parameters (PLACEHOLDER values: tune against the 5 hand-labelled clips)
# ---------------------------------------------------------------------------
PARAMS = {
    "gesture_speed": 0.8,       # wrist speed, in shoulder-widths per second
    "gesture_min_dur": 0.25,    # seconds a wrist must keep moving to count
    "gesture_merge_gap": 0.30,  # merge movements closer together than this
    "chest_frac": 0.40,         # chest line = 40% of the way from shoulders to hips
    "pause_min": 0.25,          # a gap between words at least this long = a pause
    "min_turn_seconds": 10.0,   # turns with less usable footage are left out of ranges
    "min_gestures_for_share": 3,
}

# Gesture definition (write this in the handover notes):
#   A gesture is a period where a wrist moves faster than `gesture_speed`
#   shoulder-widths per second for at least `gesture_min_dur` seconds, while
#   the target is speaking. Movements of both wrists that overlap or sit within
#   `gesture_merge_gap` seconds are one gesture. Movement across a camera cut
#   is never counted.

HEIGHT_CLASSES = ("below_waist", "navel", "chest_or_above")

BLOCKED_FEATURES = {"role_fit_scorer", "compare_candidates",
                    "interview_questions", "bulk_upload"}

DISCLAIMER = "Read from public video, not a test. Use it as a hypothesis."


# ---------------------------------------------------------------------------
# Rule 2: recruitment off-switch. PLACEHOLDER: confirm the real mechanism
# (config flag, feature flag service) with Balaji.
# ---------------------------------------------------------------------------
def module_enabled(caller=None):
    if os.environ.get("SIMAT_NONVERBAL_ENABLED", "1") != "1":
        return False
    return caller not in BLOCKED_FEATURES


# ---------------------------------------------------------------------------
# Rule 7: audit log (JSON lines). PLACEHOLDER: SIMAT likely has its own logger.
# ---------------------------------------------------------------------------
class AuditLog:
    def __init__(self, path="nonverbal_audit.jsonl"):
        self.path = path

    def write(self, event, **details):
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "event": event, **details}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def delete_files(paths, log=None):
    """Rule 4: delete raw video, face crops and embeddings after processing."""
    for p in paths:
        try:
            os.remove(p)
            if log:
                log.write("deleted", path=p)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Time helper
# ---------------------------------------------------------------------------
def fmt_t(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Gestures
# ---------------------------------------------------------------------------
def _median_dt(frames):
    return float(np.median(np.diff([f["t"] for f in frames]))) if len(frames) > 1 else 0.1


def _hand_speeds(frames, key, max_dt):
    """Wrist speed in shoulder-widths/second between consecutive valid frames."""
    out, prev = [], None
    for f in frames:
        if f.get("cut"):
            prev = None  # never measure movement across a camera cut
        p = f.get(key)
        if p is None:
            prev = None
            continue
        if prev is not None:
            dt = f["t"] - prev["t"]
            if 0 < dt <= max_dt:
                sw = (f["sw"] + prev["sw"]) / 2
                dist = float(np.hypot(p[0] - prev["p"][0], p[1] - prev["p"][1]))
                out.append({"t": f["t"], "speed": dist / sw / dt, "frame": f})
        prev = {"t": f["t"], "p": p, "sw": f["sw"]}
    return out


def _runs(samples, thr, merge_gap, min_dur, dt):
    runs, cur = [], None
    for s in samples:
        if s["speed"] < thr:
            continue
        if cur is not None and s["t"] - cur["end"] <= merge_gap:
            cur["end"] = s["t"]
            cur["samples"].append(s)
        else:
            if cur is not None:
                runs.append(cur)
            cur = {"start": s["t"], "end": s["t"], "samples": [s]}
    if cur is not None:
        runs.append(cur)
    return [r for r in runs if r["end"] - r["start"] + dt >= min_dur]


def classify_height(f, hand, params=PARAMS):
    """Body as the ruler: below the hip line / navel (hip to chest) / chest or above.
    Returns "partial" when the hips aren't reliably in frame (never guess)."""
    hips = [f[k][1] for k in ("lh", "rh") if f.get(k) is not None]
    if len(hips) < 2:
        return "partial"
    y_hip = float(np.mean(hips))
    y_shoulder = (f["ls"][1] + f["rs"][1]) / 2
    y_chest = y_shoulder + params["chest_frac"] * (y_hip - y_shoulder)
    wy = f[hand][1]
    if wy > y_hip:
        return "below_waist"
    if wy > y_chest:
        return "navel"
    return "chest_or_above"


def detect_gestures(frames, params=PARAMS):
    if len(frames) < 3:
        return []
    dt = _median_dt(frames)
    max_dt = max(0.5, 3 * dt)
    cands = []
    for hand in ("lw", "rw"):
        for r in _runs(_hand_speeds(frames, hand, max_dt), params["gesture_speed"],
                       params["gesture_merge_gap"], params["gesture_min_dur"], dt):
            peak = max(r["samples"], key=lambda s: s["speed"])
            cands.append({"start": r["start"], "end": r["end"], "peak_t": peak["t"],
                          "peak_speed": peak["speed"], "hand": hand, "frame": peak["frame"]})
    cands.sort(key=lambda g: g["start"])
    merged = []
    for g in cands:  # one gesture per overlapping two-handed movement
        if merged and g["start"] <= merged[-1]["end"] + params["gesture_merge_gap"]:
            m = merged[-1]
            m["end"] = max(m["end"], g["end"])
            if g["peak_speed"] > m["peak_speed"]:
                m.update(peak_t=g["peak_t"], peak_speed=g["peak_speed"],
                         hand=g["hand"], frame=g["frame"])
        else:
            merged.append(dict(g))
    for g in merged:
        g["height"] = classify_height(g["frame"], g["hand"], params)
    return merged


# ---------------------------------------------------------------------------
# Per-turn analysis
# ---------------------------------------------------------------------------
def analyse_turns(frames, turns, words, params=PARAMS):
    gestures = detect_gestures(frames, params)
    dt = _median_dt(frames)
    results = []
    for tr in turns:
        lo, hi = tr["start"], tr["end"]
        # usable footage = frames in the turn where at least one wrist is visible
        cover = dt * sum(1 for f in frames if lo <= f["t"] < hi
                         and (f.get("lw") is not None or f.get("rw") is not None))
        g = [x for x in gestures if lo <= x["peak_t"] < hi]
        counts = {k: sum(1 for x in g if x["height"] == k) for k in HEIGHT_CLASSES + ("partial",)}
        classified = len(g) - counts["partial"]

        w = [x for x in words if lo <= x["start"] < hi]
        dur = hi - lo
        pauses = [b["start"] - a["end"] for a, b in zip(w, w[1:])
                  if b["start"] - a["end"] >= params["pause_min"]]

        enough = cover >= params["min_turn_seconds"]
        results.append({
            "url": tr["url"], "start": lo, "end": hi, "cover_s": cover,
            "n_gestures": len(g), "counts": counts, "classified": classified,
            "rate": (len(g) / (cover / 60)) if enough else None,
            "shares": ({k: counts[k] / classified for k in HEIGHT_CLASSES}
                       if classified >= params["min_gestures_for_share"] else None),
            "n_words": len(w), "duration": dur,
            "wpm": (len(w) / dur * 60) if (w and dur >= params["min_turn_seconds"]) else None,
            "pauses": pauses,
            "avg_pause": float(np.mean(pauses)) if pauses else None,
            "gestures": [{"url": tr["url"], "t": x["peak_t"], "height": x["height"]} for x in g],
        })
    return results


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _range(vals):
    a = np.array(vals, dtype=float)
    if len(a) >= 3:
        return [round(float(np.percentile(a, 25)), 3), round(float(np.percentile(a, 75)), 3)]
    return [round(float(a.min()), 3), round(float(a.max()), 3)]  # too few turns: min/max


def _spread(items, n=3):
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def _turn_evidence(turns_vals, median, n=3):
    """Turns whose value is closest to the median represent the typical behaviour."""
    ranked = sorted(turns_vals, key=lambda tv: abs(tv[1] - median))[:n]
    return [{"url": t["url"], "t": fmt_t(t["start"])} for t, _ in sorted(ranked, key=lambda x: x[0]["start"])]


def aggregate_metrics(results):
    metrics = []

    # --- gesture rate (gestures per minute of speaking time) ---
    elig = [r for r in results if r["rate"] is not None]
    if elig:
        total_min = sum(r["cover_s"] for r in elig) / 60
        value = sum(r["n_gestures"] for r in elig) / total_min
        vals = [r["rate"] for r in elig]
        metrics.append({
            "id": "gesture_rate_per_min", "value": round(value, 2), "range": _range(vals),
            "turns_used": len(elig),
            "evidence": _turn_evidence([(r, r["rate"]) for r in elig], float(np.median(vals))),
            "reading": f"Gestures about {value:.1f} times per minute of speaking time",
        })

    # --- gesture height (share of gestures per band) ---
    all_g = [g for r in results for g in r["gestures"]]
    total_g = len(all_g)
    classified = [g for g in all_g if g["height"] != "partial"]
    if classified:
        coverage = len(classified) / total_g
        share_turns = [r for r in results if r["shares"] is not None]
        labels = {"below_waist": "below the waist", "navel": "at navel height",
                  "chest_or_above": "at chest height or above"}
        for k in HEIGHT_CLASSES:
            value = sum(1 for g in classified if g["height"] == k) / len(classified)
            hits = sorted((g for g in classified if g["height"] == k), key=lambda g: g["t"])
            m = {"id": f"gesture_height_{k}", "value": round(value, 3),
                 "range": _range([r["shares"][k] for r in share_turns]) if share_turns
                 else [round(value, 3), round(value, 3)],
                 "turns_used": len(share_turns),
                 "evidence": [{"url": g["url"], "t": fmt_t(g["t"])} for g in _spread(hits)],
                 "reading": f"{value * 100:.0f}% of gestures {labels[k]}"}
            if coverage < 1:  # some gestures had the lower body out of frame
                m["partial"] = True
                m["coverage"] = round(coverage, 3)
                m["reading"] += f" (hips visible for {coverage * 100:.0f}% of gestures)"
            if not m["evidence"]:
                m["evidence"] = []  # no gesture in this band; nothing to show
            metrics.append(m)

    # --- speaking pace ---
    pace = [r for r in results if r["wpm"] is not None]
    if pace:
        value = sum(r["n_words"] for r in pace) / (sum(r["duration"] for r in pace) / 60)
        vals = [r["wpm"] for r in pace]
        metrics.append({
            "id": "speaking_pace_wpm", "value": round(value, 1), "range": _range(vals),
            "turns_used": len(pace),
            "evidence": _turn_evidence([(r, r["wpm"]) for r in pace], float(np.median(vals))),
            "reading": f"Speaks at about {value:.0f} words per minute",
        })

    # --- average pause length ---
    all_pauses = [p for r in results for p in r["pauses"]]
    ptur = [r for r in results if r["avg_pause"] is not None]
    if all_pauses and ptur:
        value = float(np.mean(all_pauses))
        vals = [r["avg_pause"] for r in ptur]
        metrics.append({
            "id": "pause_length_avg_s", "value": round(value, 2), "range": _range(vals),
            "turns_used": len(ptur),
            "evidence": _turn_evidence([(r, r["avg_pause"]) for r in ptur], float(np.median(vals))),
            "reading": f"Pauses between words average {value:.1f} seconds",
        })
    return metrics


# ---------------------------------------------------------------------------
# Rule 1 guard: behaviour, not emotion
# ---------------------------------------------------------------------------
BANNED = ["happy", "happiness", "sad", "angry", "anger", "afraid", "fear", "nervous",
          "anxious", "anxiety", "stressed", "stress", "excited", "excitement",
          "enthusiastic", "enthusiasm", "confident", "joy", "genuine", "sincere",
          "honest", "honesty", "lying", "lie", "deceptive", "truthful", "emotion",
          "emotional", "mood", "feeling", "feels", "warm", "charismatic"]
_BANNED_RE = re.compile(r"\b(" + "|".join(BANNED) + r")\b", re.IGNORECASE)


def assert_no_emotion_language(obj, path="output"):
    """Raises if any text value contains emotion/intent/truthfulness language."""
    if isinstance(obj, str):
        m = _BANNED_RE.search(obj)
        if m:
            raise ValueError(f"Emotion-type word '{m.group(0)}' found in {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k != "url":
                assert_no_emotion_language(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_emotion_language(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def build_output(person, results, identity_match=None):
    """identity_match: 0-1 quality of the face match (None until that part exists)."""
    metrics = aggregate_metrics(results)
    minutes = round(sum(r["cover_s"] for r in results) / 60, 1)
    sources = len({r["url"] for r in results})
    out = {
        "person": person, "minutes_analysed": minutes, "sources": sources,
        "label": "AI estimate", "disclaimer": DISCLAIMER, "metrics": metrics,
    }
    if identity_match is None:
        # Honest: identity matching isn't built, so no confidence is claimed.
        out["confidence"] = None
        out["confidence_note"] = "Identity match not measured yet"
    else:
        # PLACEHOLDER formula: agree the real one with Balaji.
        out["confidence"] = round(100 * (0.4 * min(minutes / 45, 1)
                                         + 0.3 * min(sources / 5, 1)
                                         + 0.3 * identity_match))
    result = {"nonverbal": out}
    assert_no_emotion_language(result)
    return result
