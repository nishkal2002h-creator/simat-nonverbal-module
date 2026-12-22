"""
Tests for nonverbal_core.py using SYNTHETIC data with known answers.
Run:  python test_nonverbal_core.py
Passing here means the maths is right; it says nothing about real-video accuracy
(that needs the hand-labelled clips).
"""

import json
import os

import nonverbal_core as nc

URL = "https://example.com/video1"
FPS = 10
# (time, wrist height in pixels). Hips sit at y=500, chest line at y=380.
GESTURES = ([(t, 440) for t in (5, 15, 25, 35, 45)]      # turn 1: navel
            + [(65, 330), (75, 330)]                     # turn 2: chest or above
            + [(85, 540)]                                # turn 2: below the waist
            + [(t, 440) for t in (125, 135, 145, 155)])  # turn 3: hips out of frame


def make_frames(honour_cut=True):
    frames = []
    for i in range(180 * FPS):
        t = i / FPS
        y = 520  # wrist at rest, below the hip line
        for t0, gy in GESTURES:
            if t0 - 1.0 <= t < t0 + 1.6:
                y = gy
        x = 520
        for t0, _ in GESTURES:
            k = round((t - t0) * FPS)
            if 0 <= k < 6:
                x = 520 + (15 if k % 2 == 0 else -15)   # waving = fast wrist movement
        rw, lw, cut = [x, y], [380, 520], False
        if 100.0 <= t < 100.4:                          # hard case: camera cuts
            k = round((t - 100.0) * FPS)
            rw = [900 if k % 2 == 0 else 520, 440]
            cut = honour_cut
        if 50.0 <= t < 58.0:                            # hands out of frame
            rw = lw = None
        hips = (None, None) if t >= 120.0 else ([410, 500], [490, 500])  # seated: no hips
        frames.append({"t": t, "sw": 100.0, "ls": [400, 300], "rs": [500, 300],
                       "lh": hips[0], "rh": hips[1], "lw": lw, "rw": rw, "cut": cut})
    return frames


def make_words():
    words = [{"word": "w", "start": 0.6 * i, "end": 0.6 * i + 0.3} for i in range(100)]
    words += [{"word": "w", "start": 60 + 0.4 * i, "end": 60 + 0.4 * i + 0.35} for i in range(150)]
    return words


TURNS = [{"url": URL, "start": 0, "end": 60},
         {"url": URL, "start": 60, "end": 120},
         {"url": URL, "start": 120, "end": 180}]


def approx(a, b, tol=0.01):
    assert abs(a - b) <= tol, f"{a} != {b} (tol {tol})"


def metric(out, mid):
    return next(m for m in out["nonverbal"]["metrics"] if m["id"] == mid)


# 1. Gesture detection and height classes ---------------------------------
frames = make_frames()
g = nc.detect_gestures(frames)
assert len(g) == 12, f"expected 12 gestures, got {len(g)}"
heights = [x["height"] for x in g]
assert heights == ["navel"] * 5 + ["chest_or_above"] * 2 + ["below_waist"] + ["partial"] * 4, heights

# 2. Hard case: movement across a camera cut must not count ----------------
assert len(nc.detect_gestures(make_frames(honour_cut=False))) == 13, "test would not notice cuts"
print("cut handling: OK (without the cut flag a fake gesture appears; with it, none)")

# 3. Full pipeline ---------------------------------------------------------
results = nc.analyse_turns(frames, TURNS, make_words())
out = nc.build_output("test-person", results)

approx(metric(out, "gesture_rate_per_min")["value"], 12 / (172 / 60))   # pooled over usable footage
approx(metric(out, "gesture_height_navel")["value"], 5 / 8, 0.001)
approx(metric(out, "gesture_height_chest_or_above")["value"], 2 / 8, 0.001)
approx(metric(out, "gesture_height_below_waist")["value"], 1 / 8, 0.001)
nav = metric(out, "gesture_height_navel")
assert nav["partial"] is True, "hips were missing for 4 gestures: must be flagged partial"
approx(nav["coverage"], 8 / 12, 0.001)
approx(metric(out, "speaking_pace_wpm")["value"], 125.0)
approx(metric(out, "pause_length_avg_s")["value"], 0.3)

for m in out["nonverbal"]["metrics"]:
    assert m["range"][0] <= m["range"][1]
    assert m["reading"]
    assert m["evidence"] or m["id"].startswith("gesture_height"), f"{m['id']} has no evidence"
    for e in m["evidence"]:
        assert e["url"] == URL and len(e["t"]) >= 5
print("metrics, ranges, evidence: OK")

# 4. Rules -----------------------------------------------------------------
json.dumps(out)  # serialisable
try:
    nc.assert_no_emotion_language({"reading": "He seemed nervous and happy"})
    raise SystemExit("FAIL: emotion language was not caught")
except ValueError:
    print("emotion-word guard: OK")

assert nc.module_enabled(None) is True
for blocked in ("role_fit_scorer", "compare_candidates", "interview_questions", "bulk_upload"):
    assert nc.module_enabled(blocked) is False, blocked
os.environ["SIMAT_NONVERBAL_ENABLED"] = "0"
assert nc.module_enabled(None) is False
os.environ["SIMAT_NONVERBAL_ENABLED"] = "1"
print("recruitment off-switch: OK")

assert out["nonverbal"]["confidence"] is None  # identity matching not built: no fake confidence
assert out["nonverbal"]["label"] == "AI estimate"

print("\nAll tests passed. Sample output:\n")
print(json.dumps(out, indent=2))
