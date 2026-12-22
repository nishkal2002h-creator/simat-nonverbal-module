"""
Extract per-frame body landmarks from a LOCAL video file (MediaPipe Holistic).

Usage:
    python extract_landmarks.py my_clip.mp4 --fps 10 --out my_clip_frames.json

Writes the "frame" format that nonverbal_core.py expects.

IMPORTANT LIMITS (prototype):
- NO identity checking. It assumes the one prominent person IS the target, so
  only trust it on single-person clips (e.g. your own recordings) for now.
  Diarisation + face matching to the profile photo come later, after Balaji
  and legal confirm the approach.
- Needs mediapipe==0.10.14 (newer versions removed mp.solutions).
- Output is intermediate data: delete it once metrics are computed (rule 4).
- Gestures are fast, so sample at 10 fps or more (the older 5 fps default in
  video_analyzer.py is too coarse for this).
"""

import argparse
import json
import sys

import cv2
import mediapipe as mp
import numpy as np

PL = mp.solutions.pose.PoseLandmark


def point(lm, w, h, min_vis):
    """Pixel coords, or None if not reliably visible OR outside the image.
    The outside-the-image check matters for seated podcasts: MediaPipe still
    'predicts' hips below the frame, with low confidence, and we must not use them."""
    if lm.visibility < min_vis or not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
        return None
    return [round(lm.x * w, 1), round(lm.y * h, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-visibility", type=float, default=0.5)
    ap.add_argument("--cut-threshold", type=float, default=30.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / args.fps))

    # smooth_landmarks=False: smoothing would blunt fast wrist movement.
    holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                              smooth_landmarks=False,
                                              min_detection_confidence=0.5,
                                              min_tracking_confidence=0.5)
    frames, prev_thumb, pending_cut, idx = [], None, False, -1
    while True:
        if not cap.grab():
            break
        idx += 1
        if idx % step:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        h, w = img.shape[:2]
        t = idx / src_fps

        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32)
        if prev_thumb is not None and np.abs(thumb - prev_thumb).mean() > args.cut_threshold:
            pending_cut = True  # carried to the next recorded frame even if this one is skipped
        prev_thumb = thumb

        res = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            continue
        lm = res.pose_landmarks.landmark
        v = args.min_visibility
        ls, rs = point(lm[PL.LEFT_SHOULDER], w, h, v), point(lm[PL.RIGHT_SHOULDER], w, h, v)
        if ls is None or rs is None:
            continue  # without shoulders there is no body ruler
        sw = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
        if sw < 0.03 * w:
            continue  # person too small in frame
        frames.append({"t": round(t, 3), "sw": round(sw, 1), "ls": ls, "rs": rs,
                       "lh": point(lm[PL.LEFT_HIP], w, h, v), "rh": point(lm[PL.RIGHT_HIP], w, h, v),
                       "lw": point(lm[PL.LEFT_WRIST], w, h, v), "rw": point(lm[PL.RIGHT_WRIST], w, h, v),
                       "cut": pending_cut})
        pending_cut = False
    cap.release()

    out = args.out or args.video.rsplit(".", 1)[0] + "_frames.json"
    with open(out, "w") as f:
        json.dump({"video": args.video, "sampled_fps": args.fps, "frames": frames}, f)
    hips = sum(1 for fr in frames if fr["lh"] and fr["rh"])
    print(f"{len(frames)} usable frames written to {out}")
    if frames:
        print(f"  hips reliably visible in {100 * hips / len(frames):.0f}% of them "
              "(gesture height will be 'partial' otherwise)")


if __name__ == "__main__":
    main()
