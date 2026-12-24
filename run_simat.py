"""
SIMAT Nonverbal Video Analysis Module — Reproducible GPU Pipeline (v2)
----------------------------------------------------------------------
Usage:
    # Full run (keeps non-biometric numeric cache for fast threshold tuning):
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --keep-features

    # Instant 0.5s recompute after tuning thresholds against 5 hand-labelled clips:
    python run_simat.py --recompute-only --gesture-speed 0.9 --au12-thr 0.35 --au06-thr 0.30

    # Production run (deletes raw video + temp artifacts even on failed/skipped videos):
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --delete-raw
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import soundfile as sf
import torch

# PyTorch 2.6+ defaults weights_only=True, which breaks trusted pyannote 3.1 checkpoints.
_orig_torch_load = torch.load
torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})

from faster_whisper import WhisperModel
from feat import Detectorv2
from pyannote.audio import Pipeline

import nonverbal_core as nc

# ---------------------------------------------------------------------------
# Default parameters (overridable via CLI flags for fast calibration)
# ---------------------------------------------------------------------------
FACE_MATCH_THRESHOLD = 0.38
MIN_FACE_WIDTH_PX = 40
DEFAULT_HOLISTIC_FPS = 6.0     # ~1.7x faster than 10 fps; still >= 2 frames per 0.3s gesture
DEFAULT_AU_SAMPLE_FPS = 2.0    # 2 fps catches brief smiles cleanly for event grouping
AU_BATCH_SIZE = 24
SMILE_MERGE_GAP_S = 1.5
SMILE_MIN_FRAMES = 1
CUT_THRESHOLD = 30.0
MIN_VISIBILITY = 0.50

TOPIC_KEYWORDS = {
    "pricing_and_money": ["price", "pricing", "cost", "fee", "money", "revenue", "tax", "capital", "profit", "percent", "million", "billion"],
    "ai_and_tech": ["ai", "artificial", "technology", "tech", "tool", "platform", "software", "digital", "data", "automation"],
    "team_and_hiring": ["hire", "hiring", "team", "staff", "people", "talent", "culture", "manager", "leader", "leadership"],
    "growth_and_market": ["growth", "grow", "market", "dubai", "uae", "sme", "business", "company", "scale", "exit", "renewal", "demand"],
}

PL = mp.solutions.pose.PoseLandmark


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_wav(video_path: str, wav_path: str) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        wav_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def download_video(url: str, out_dir: str) -> str:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_tmpl = os.path.join(out_dir, "%(id)s.%(ext)s")
    cmd = [
        "python", "-m", "yt_dlp",
        "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b",
        "--ffmpeg-location", ffmpeg,
        "-o", out_tmpl,
        url,
    ]
    subprocess.run(cmd, check=True)
    mp4s = sorted(Path(out_dir).glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4s:
        raise FileNotFoundError(f"yt-dlp produced no MP4 for {url}")
    return str(mp4s[0])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def get_id_cols(df) -> list[str]:
    return sorted([c for c in df.columns if str(c).startswith("Identity_")], key=lambda x: int(str(x).split("_")[1]))


def detect_aus_and_identity(det: Detectorv2, img_paths: list[str]) -> list[dict]:
    """Runs py-feat Detectorv2; immediately drops all emotion columns (Rule 1)."""
    if not img_paths:
        return []
    out = []
    for i in range(0, len(img_paths), AU_BATCH_SIZE):
        batch = img_paths[i:i + AU_BATCH_SIZE]
        df = det.detect(batch, data_type="image")
        if df is None or len(df) == 0:
            continue
        id_cols = get_id_cols(df)
        for _, row in df.iterrows():
            au06 = float(row["AU06"]) if "AU06" in df.columns and np.isfinite(row["AU06"]) else None
            au12 = float(row["AU12"]) if "AU12" in df.columns and np.isfinite(row["AU12"]) else None
            emb = np.array([float(row[c]) for c in id_cols], dtype=np.float32) if id_cols else None
            face_w = float(row["FaceRectWidth"]) if "FaceRectWidth" in df.columns and np.isfinite(row["FaceRectWidth"]) else 999.0
            inp = str(row["input"]) if "input" in df.columns else ""
            out.append({"input": inp, "au06": au06, "au12": au12, "emb": emb, "face_w": face_w})
    return out


def extract_reference_embedding(det: Detectorv2, ref_path: str) -> np.ndarray:
    rows = detect_aus_and_identity(det, [ref_path])
    if not rows or rows[0]["emb"] is None:
        raise RuntimeError(f"No face embedding found in {ref_path}")
    return max(rows, key=lambda r: r["face_w"])["emb"]


def mp_point(lm, w: int, h: int, min_vis: float):
    if lm.visibility < min_vis or not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
        return None
    return [round(lm.x * w, 1), round(lm.y * h, 1)]


# ---------------------------------------------------------------------------
# Stage 1 & 2: Whisper + pyannote
# ---------------------------------------------------------------------------
def transcribe_words(whisper_model: WhisperModel, wav_path: str) -> list[dict]:
    segments, _ = whisper_model.transcribe(wav_path, word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                txt = (w.word or "").strip()
                if txt:
                    words.append({"word": txt, "start": round(float(w.start), 3), "end": round(float(w.end), 3)})
    return words


def diarize_speakers(diar_pipe: Pipeline, wav_path: str) -> list[dict]:
    audio_np, sr = sf.read(wav_path, dtype="float32")
    audio_np = audio_np[None, :] if audio_np.ndim == 1 else audio_np.T
    diar_out = diar_pipe({"waveform": torch.from_numpy(audio_np), "sample_rate": sr})
    ann = getattr(diar_out, "speaker_diarization", diar_out)
    return [
        {"speaker": str(spk), "start": float(seg.start), "end": float(seg.end)}
        for seg, _, spk in ann.itertracks(yield_label=True)
        if seg.end - seg.start >= 1.5
    ]


# ---------------------------------------------------------------------------
# Stage 3: Identify target speaker via ArcFace R50
# ---------------------------------------------------------------------------
def identify_target_speaker(
    video_path: str, diar_turns: list[dict], det: Detectorv2, ref_emb: np.ndarray, tmp_dir: str
) -> tuple[str | None, float, dict]:
    by_spk = defaultdict(list)
    for t in diar_turns:
        by_spk[t["speaker"]].append(t)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    scores_by_spk = {}
    temp_imgs = []

    try:
        for spk, turns in by_spk.items():
            turns_sorted = sorted(turns, key=lambda x: x["end"] - x["start"], reverse=True)[:10]
            sample_ts = []
            for tr in turns_sorted:
                dur = tr["end"] - tr["start"]
                sample_ts.append(tr["start"] + dur * 0.35)
                if dur > 8.0:
                    sample_ts.append(tr["start"] + dur * 0.70)
            sample_ts = sample_ts[:16]

            img_paths = []
            for i, ts in enumerate(sample_ts):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
                ok, frame = cap.read()
                if not ok:
                    continue
                p = os.path.join(tmp_dir, f"id_{spk}_{i}.jpg")
                cv2.imwrite(p, frame)
                img_paths.append(p)
                temp_imgs.append(p)

            dets = detect_aus_and_identity(det, img_paths)
            best_per_img = {}
            for d in dets:
                if d["emb"] is None or d["face_w"] < MIN_FACE_WIDTH_PX:
                    continue
                sim = cosine_sim(ref_emb, d["emb"])
                k = os.path.basename(d["input"])
                if k not in best_per_img or sim > best_per_img[k]:
                    best_per_img[k] = sim

            vals = list(best_per_img.values())
            hits = sum(1 for v in vals if v >= FACE_MATCH_THRESHOLD)
            scores_by_spk[spk] = {
                "samples": len(vals),
                "hits": hits,
                "hit_rate": round(hits / len(vals), 3) if vals else 0.0,
                "median_sim": round(float(np.median(vals)), 3) if vals else 0.0,
                "total_turn_s": round(sum(t["end"] - t["start"] for t in turns), 1),
            }
    finally:
        cap.release()
        nc.delete_files(temp_imgs)

    candidates = [
        (spk, s) for spk, s in scores_by_spk.items()
        if s["hits"] >= 2 and s["median_sim"] >= FACE_MATCH_THRESHOLD
    ]
    if not candidates:
        return None, 0.0, scores_by_spk
    best_spk, best_stats = max(candidates, key=lambda x: (x[1]["hit_rate"], x[1]["median_sim"]))
    return best_spk, best_stats["hit_rate"], scores_by_spk


# ---------------------------------------------------------------------------
# Stage 4: Extract Holistic + AU06/AU12 (with separate timings!)
# ---------------------------------------------------------------------------
def extract_target_features(
    video_path: str,
    target_turns: list[dict],
    det: Detectorv2,
    ref_emb: np.ndarray,
    tmp_dir: str,
    holistic_fps: float,
    au_fps: float,
) -> tuple[list[dict], list[dict], dict, float, float]:
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    h_step = max(1, round(src_fps / holistic_fps))
    au_every = max(1, round(holistic_fps / au_fps))

    frames = []
    au_job_paths = []
    au_job_meta = []
    prev_thumb = None
    sample_idx = 0

    t_hol0 = time.time()
    try:
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            for tr_idx, tr in enumerate(target_turns):
                start_f = int(tr["start"] * src_fps)
                end_f = int(tr["end"] * src_fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                pending_cut = True

                for f_idx in range(start_f, end_f):
                    if not cap.grab():
                        break
                    if (f_idx - start_f) % h_step != 0:
                        continue
                    ok, img = cap.retrieve()
                    if not ok:
                        continue
                    h, w = img.shape[:2]
                    t = f_idx / src_fps

                    thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32)
                    if prev_thumb is not None and np.abs(thumb - prev_thumb).mean() > CUT_THRESHOLD:
                        pending_cut = True
                    prev_thumb = thumb

                    if sample_idx % au_every == 0:
                        p = os.path.join(tmp_dir, f"au_{tr_idx}_{f_idx}.jpg")
                        cv2.imwrite(p, img)
                        au_job_paths.append(p)
                        au_job_meta.append({"file": os.path.basename(p), "t": round(t, 3), "url": tr["url"], "turn_idx": tr_idx})
                    sample_idx += 1

                    res = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    if not res.pose_landmarks:
                        continue
                    lm = res.pose_landmarks.landmark
                    ls = mp_point(lm[PL.LEFT_SHOULDER], w, h, MIN_VISIBILITY)
                    rs = mp_point(lm[PL.RIGHT_SHOULDER], w, h, MIN_VISIBILITY)
                    if ls is None or rs is None:
                        continue
                    sw = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
                    if sw < 0.03 * w:
                        continue

                    frames.append({
                        "t": round(t, 3),
                        "sw": round(sw, 1),
                        "ls": ls,
                        "rs": rs,
                        "lh": mp_point(lm[PL.LEFT_HIP], w, h, MIN_VISIBILITY),
                        "rh": mp_point(lm[PL.RIGHT_HIP], w, h, MIN_VISIBILITY),
                        "lw": mp_point(lm[PL.LEFT_WRIST], w, h, MIN_VISIBILITY),
                        "rw": mp_point(lm[PL.RIGHT_WRIST], w, h, MIN_VISIBILITY),
                        "cut": pending_cut,
                    })
                    pending_cut = False
    finally:
        cap.release()
    holistic_s = round(time.time() - t_hol0, 2)

    t_au0 = time.time()
    try:
        raw_dets = detect_aus_and_identity(det, au_job_paths)
    finally:
        nc.delete_files(au_job_paths)
    pyfeat_s = round(time.time() - t_au0, 2)

    dets_by_file = defaultdict(list)
    for d in raw_dets:
        dets_by_file[os.path.basename(d["input"])].append(d)

    verified_au = []
    verified_times_by_bucket = set()
    skipped_unmatched = 0
    au06_vals, au12_vals = [], []

    for m in au_job_meta:
        cands = dets_by_file.get(m["file"], [])
        best, best_sim = None, -1.0
        for d in cands:
            if d["emb"] is None or d["face_w"] < MIN_FACE_WIDTH_PX:
                continue
            sim = cosine_sim(ref_emb, d["emb"])
            if sim > best_sim:
                best_sim = sim
                best = d
        if best is None or best_sim < FACE_MATCH_THRESHOLD:
            skipped_unmatched += 1
            continue
        verified_times_by_bucket.add(round(m["t"], 0))
        if best["au06"] is not None and best["au12"] is not None:
            au06_vals.append(best["au06"])
            au12_vals.append(best["au12"])
            verified_au.append({
                "url": m["url"],
                "t": m["t"],
                "turn_idx": m["turn_idx"],
                "au06": round(best["au06"], 4),
                "au12": round(best["au12"], 4),
                "sim": round(best_sim, 3),
            })

    verified_frames = [fr for fr in frames if round(fr["t"], 0) in verified_times_by_bucket]
    diag = {
        "holistic_frames_raw": len(frames),
        "holistic_frames_verified": len(verified_frames),
        "au_frames_checked": len(au_job_meta),
        "au_frames_verified": len(verified_au),
        "au_frames_skipped_unmatched": skipped_unmatched,
        "au06_range": [round(min(au06_vals), 3), round(max(au06_vals), 3)] if au06_vals else None,
        "au12_range": [round(min(au12_vals), 3), round(max(au12_vals), 3)] if au12_vals else None,
    }
    return verified_frames, verified_au, diag, holistic_s, pyfeat_s


# ---------------------------------------------------------------------------
# Discrete Smile EVENTS (grouped, not raw frame counts!)
# ---------------------------------------------------------------------------
def detect_smile_events(all_au: list[dict], au12_thr: float, au06_thr: float) -> list[dict]:
    """Groups consecutive AU12 >= au12_thr frames (gap <= 1.5s) into discrete smile events."""
    if not all_au:
        return []
    ordered = sorted(all_au, key=lambda x: (x["url"], x["t"]))
    events, cur = [], None

    for a in ordered:
        if a["au12"] < au12_thr:
            continue
        if (
            cur is not None
            and cur["url"] == a["url"]
            and cur["turn_idx"] == a["turn_idx"]
            and a["t"] - cur["end"] <= SMILE_MERGE_GAP_S
        ):
            cur["end"] = a["t"]
            cur["frames"].append(a)
        else:
            if cur is not None:
                events.append(cur)
            cur = {"url": a["url"], "turn_idx": a["turn_idx"], "start": a["t"], "end": a["t"], "frames": [a]}
    if cur is not None:
        events.append(cur)

    final_events = []
    for ev in events:
        if len(ev["frames"]) < SMILE_MIN_FRAMES:
            continue
        peak_f = max(ev["frames"], key=lambda x: x["au12"])
        peak_au06 = max(x["au06"] for x in ev["frames"])
        ev_type = "eye_engaged" if peak_au06 >= au06_thr else "mouth_only"
        final_events.append({
            "url": ev["url"],
            "turn_idx": ev["turn_idx"],
            "start": round(ev["start"], 2),
            "end": round(ev["end"], 2),
            "peak_t": round(peak_f["t"], 2),
            "peak_au12": round(peak_f["au12"], 4),
            "peak_au06": round(peak_au06, 4),
            "type": ev_type,
        })
    return final_events


def compute_smile_metrics(smile_events: list[dict], au12_thr: float, au06_thr: float) -> list[dict]:
    if not smile_events:
        return [
            {
                "id": "smile_type_eye_engaged",
                "value": 0.0,
                "range": [0.0, 0.0],
                "range_basis": "insufficient_events",
                "turns_used": 0,
                "events_count": 0,
                "evidence": [],
                "evidence_note": f"No smile events met AU12 >= {au12_thr}",
                "reading": f"No discrete AU12 smile events detected (threshold {au12_thr})",
            }
        ]

    eye = [e for e in smile_events if e["type"] == "eye_engaged"]
    mouth = [e for e in smile_events if e["type"] == "mouth_only"]
    n_total = len(smile_events)
    val_eye = len(eye) / n_total
    val_mouth = len(mouth) / n_total

    by_turn = defaultdict(list)
    for e in smile_events:
        by_turn[(e["url"], e["turn_idx"])].append(e)
    turn_eye = [sum(1 for x in grp if x["type"] == "eye_engaged") / len(grp) for grp in by_turn.values()]
    turn_mouth = [1.0 - v for v in turn_eye]

    def _rng(vals):
        if len(vals) >= 3:
            return [round(float(np.percentile(vals, 25)), 3), round(float(np.percentile(vals, 75)), 3)], "iqr_25_75"
        if vals:
            return [round(min(vals), 3), round(max(vals), 3)], "min_max_small_sample"
        return [0.0, 0.0], "insufficient_samples"

    def _ev(items):
        if not items:
            return []
        idx = np.linspace(0, len(items) - 1, min(3, len(items))).round().astype(int)
        return [{"url": items[i]["url"], "t": nc.fmt_t(items[i]["peak_t"])} for i in sorted(set(idx))]

    r_eye, b_eye = _rng(turn_eye)
    r_mouth, b_mouth = _rng(turn_mouth)

    m_eye = {
        "id": "smile_type_eye_engaged",
        "value": round(val_eye, 3),
        "range": r_eye,
        "range_basis": b_eye,
        "turns_used": len(turn_eye),
        "events_count": len(eye),
        "total_smile_events": n_total,
        "evidence": _ev(eye),
        "reading": f"AU6 + AU12 eye-engaged movement in {val_eye * 100:.0f}% of {n_total} smile events (AU12>={au12_thr}, AU06>={au06_thr})",
    }
    if not m_eye["evidence"]:
        m_eye["evidence_note"] = "0 observed eye-engaged smile events"

    m_mouth = {
        "id": "smile_type_mouth_only",
        "value": round(val_mouth, 3),
        "range": r_mouth,
        "range_basis": b_mouth,
        "turns_used": len(turn_mouth),
        "events_count": len(mouth),
        "total_smile_events": n_total,
        "evidence": _ev(mouth),
        "reading": f"AU12 mouth-only movement in {val_mouth * 100:.0f}% of {n_total} smile events (AU12>={au12_thr}, AU06<{au06_thr})",
    }
    if not m_mouth["evidence"]:
        m_mouth["evidence_note"] = "0 observed mouth-only smile events"

    return [m_eye, m_mouth]


def compute_topic_congruence(all_results: list[dict], all_words_by_url: dict) -> list[dict]:
    elig = [r for r in all_results if r["rate"] is not None]
    if not elig:
        return []
    overall_rate = sum(r["n_gestures"] for r in elig) / (sum(r["cover_s"] for r in elig) / 60)
    if overall_rate <= 0:
        return []
    by_topic = defaultdict(list)
    for r in elig:
        words = {
            w["word"].lower().strip(".,!?")
            for w in all_words_by_url.get(r["url"], [])
            if r["start"] <= w["start"] < r["end"]
        }
        for topic, kws in TOPIC_KEYWORDS.items():
            if words.intersection(kws):
                by_topic[topic].append(r)
    out = []
    for topic, rs in by_topic.items():
        if len(rs) < 2:
            continue
        t_rate = sum(r["n_gestures"] for r in rs) / (sum(r["cover_s"] for r in rs) / 60)
        out.append({"topic": topic, "metric": "gesture_rate", "change": round((t_rate - overall_rate) / overall_rate, 2), "turns": len(rs)})
    return out


# ---------------------------------------------------------------------------
# Reproducible Aggregation, Per-Metric Confidence & Host-vs-Guest Comparison
# ---------------------------------------------------------------------------
def build_final_json(
    person: str,
    videos_data: list[dict],
    skipped_videos: list[dict],
    params: dict,
    au12_thr: float,
    au06_thr: float,
) -> tuple[dict, dict]:
    all_results = []
    all_au = []
    all_words_by_url = {}
    id_rates = []
    by_role_results = defaultdict(list)
    by_role_smiles = defaultdict(list)

    for vd in videos_data:
        res = nc.analyse_turns(vd["frames"], vd["target_turns"], vd["words"], params=params)
        all_results.extend(res)
        all_au.extend(vd["au_rows"])
        all_words_by_url[vd["url"]] = vd["words"]
        id_rates.append(vd["hit_rate"])
        role = vd.get("role", "unknown")
        by_role_results[role].extend(res)
        by_role_smiles[role].extend(detect_smile_events(vd["au_rows"], au12_thr, au06_thr))

    avg_id = float(np.mean(id_rates)) if id_rates else None
    out = nc.build_output(person, all_results, identity_match=avg_id)

    # Ensure gesture_height is always represented even if hips are 100% hidden
    has_height = any(m["id"].startswith("gesture_height_") for m in out["nonverbal"]["metrics"])
    all_g = [g for r in all_results for g in r["gestures"]]
    if all_g and not has_height:
        out["nonverbal"]["metrics"].append({
            "id": "gesture_height_partial",
            "value": None,
            "range": None,
            "range_basis": "lower_body_out_of_frame",
            "turns_used": 0,
            "partial": True,
            "coverage": 0.0,
            "evidence": [{"url": all_g[0]["url"], "t": nc.fmt_t(all_g[0]["t"])}],
            "reading": "Lower body out of frame across analysed segments; gesture height marked partial",
        })

    smile_events = detect_smile_events(all_au, au12_thr, au06_thr)
    out["nonverbal"]["metrics"].extend(compute_smile_metrics(smile_events, au12_thr, au06_thr))
    out["nonverbal"]["topic_congruence"] = compute_topic_congruence(all_results, all_words_by_url)

    # Reproducible per-metric confidence & range basis
    id_val = avg_id if avg_id is not None else 0.0
    for m in out["nonverbal"]["metrics"]:
        turns = m.get("turns_used", 0) or 0
        if "range_basis" not in m:
            m["range_basis"] = "iqr_25_75" if turns >= 3 else ("min_max_small_sample" if turns > 0 else "insufficient_samples")
        if m["id"].startswith("gesture_height_") and not m.get("evidence") and "evidence_note" not in m:
            m["evidence_note"] = "0 observed occurrences in hip-visible segments"

        cov = float(m.get("coverage", 1.0))
        if m.get("partial") and cov == 0.0:
            m["confidence"] = 0
            m["confidence_basis"] = "coverage=0.00 (lower body out of frame across analysed segments)"
        else:
            sample_n = m.get("total_smile_events", turns) if m["id"].startswith("smile_type_") else turns
            sample_factor = min(sample_n / 10.0, 1.0)
            m["confidence"] = round(100 * (0.45 * id_val + 0.30 * cov + 0.25 * sample_factor))
            m["confidence_basis"] = f"0.45*id({id_val:.3f}) + 0.30*cov({cov:.3f}) + 0.25*sample({sample_factor:.2f})"

    # Host vs Guest context summary (directly supports scaling to 48 recordings!)
    by_role = {}
    for role, rs in by_role_results.items():
        elig = [r for r in rs if r["rate"] is not None]
        pace = [r for r in rs if r["wpm"] is not None]
        evs = by_role_smiles.get(role, [])
        by_role[role] = {
            "minutes_analysed": round(sum(r["cover_s"] for r in rs) / 60, 1),
            "sources": len({r["url"] for r in rs}),
            "gesture_rate_per_min": round(sum(r["n_gestures"] for r in elig) / (sum(r["cover_s"] for r in elig) / 60), 2) if elig else None,
            "speaking_pace_wpm": round(sum(r["n_words"] for r in pace) / (sum(r["duration"] for r in pace) / 60), 1) if pace else None,
            "smile_events": len(evs),
            "smile_eye_engaged_share": round(sum(1 for e in evs if e["type"] == "eye_engaged") / len(evs), 3) if evs else None,
        }

    out["nonverbal"]["context_summary"] = {
        "videos_attempted": len(videos_data) + len(skipped_videos),
        "videos_included": len(videos_data),
        "videos_skipped": skipped_videos,
        "by_role": by_role,
        "parameters_used": {**params, "au12_thr": au12_thr, "au06_thr": au06_thr, "face_match_thr": FACE_MATCH_THRESHOLD},
    }

    nc.assert_no_emotion_language(out)

    # Compact event list for validate_accuracy.py
    eval_events = {
        "gestures": all_g,
        "smile_events": smile_events,
        "verified_seconds_by_url": {
            vd["url"]: sorted({round(fr["t"], 1) for fr in vd["frames"]})
            for vd in videos_data
        },
        "target_turns_by_url": {
            vd["url"]: [{"start": t["start"], "end": t["end"]} for t in vd["target_turns"]]
            for vd in videos_data
        },
    }
    return out, eval_events


def pick_five_check_clips(videos_data: list[dict]) -> list[dict]:
    """Selects 5 ~1-minute clips spread across all analysed videos for hand-labelling."""
    picks = []
    for vd in videos_data:
        long_turns = sorted(vd["target_turns"], key=lambda x: x["end"] - x["start"], reverse=True)
        for tr in long_turns[:2]:
            picks.append({
                "clip_id": f"clip_{len(picks) + 1}",
                "video_title": vd["title"],
                "role": vd.get("role", "unknown"),
                "url": vd["url"],
                "start_s": round(tr["start"], 1),
                "end_s": round(min(tr["end"], tr["start"] + 60.0), 1),
                "start_mmss": nc.fmt_t(tr["start"]),
                "end_mmss": nc.fmt_t(min(tr["end"], tr["start"] + 60.0)),
                "human_on_screen_s": "",
                "human_wrong_person_s": "",
                "human_gestures": "",
                "human_eye_smiles": "",
                "human_mouth_smiles": "",
                "notes": "",
            })
            if len(picks) >= 5:
                return picks
    return picks[:5]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="sources.json")
    ap.add_argument("--ref", default="pic.jpg")
    ap.add_argument("--person", default="george-hojeige")
    ap.add_argument("--out", default="output/george-hojeige.json")
    ap.add_argument("--caller", default=None)
    ap.add_argument("--delete-raw", action="store_true", help="Rule 4: delete raw videos in finally block")
    ap.add_argument("--keep-features", action="store_true", help="Save numeric landmarks/AUs for fast --recompute-only")
    ap.add_argument("--recompute-only", action="store_true", help="Recompute JSON from saved eval_features.json in <1s")
    ap.add_argument("--holistic-fps", type=float, default=DEFAULT_HOLISTIC_FPS)
    ap.add_argument("--au-fps", type=float, default=DEFAULT_AU_SAMPLE_FPS)
    ap.add_argument("--gesture-speed", type=float, default=nc.PARAMS["gesture_speed"])
    ap.add_argument("--gesture-min-dur", type=float, default=nc.PARAMS["gesture_min_dur"])
    ap.add_argument("--au12-thr", type=float, default=0.35)
    ap.add_argument("--au06-thr", type=float, default=0.30)
    ap.add_argument("--whisper-model", default="base")
    args = ap.parse_args()

    if not nc.module_enabled(args.caller):
        raise SystemExit(f"Module disabled for caller={args.caller!r} (EU AI Act recruitment rule).")

    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_cache = out_dir / "eval_features.json"
    audit = nc.AuditLog(str(out_dir / "nonverbal_audit.jsonl"))

    params = {**nc.PARAMS, "gesture_speed": args.gesture_speed, "gesture_min_dur": args.gesture_min_dur}

    if args.recompute_only:
        payload = json.loads(feat_cache.read_text(encoding="utf-8"))
        out, eval_events = build_final_json(
            args.person, payload["videos_data"], payload["skipped_videos"],
            params, args.au12_thr, args.au06_thr
        )
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        (out_dir / "detected_events_for_eval.json").write_text(json.dumps(eval_events, indent=2), encoding="utf-8")
        print(f"Recomputed {out_path} in <1s (gesture_speed={args.gesture_speed}, au12_thr={args.au12_thr}, au06_thr={args.au06_thr})")
        return

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("Missing HF_TOKEN environment variable for pyannote diarisation.")

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== SIMAT Nonverbal Pipeline v2 | device={device_str} | videos={len(sources)} | holistic_fps={args.holistic_fps} | au_fps={args.au_fps} ===")

    t_load0 = time.time()
    whisper_model = WhisperModel(args.whisper_model, device=device_str, compute_type="float16" if device_str == "cuda" else "int8")
    diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    diar_pipe.to(torch.device(device_str))
    det = Detectorv2(device=device_str)
    ref_emb = extract_reference_embedding(det, args.ref)
    print(f"Models loaded in {time.time() - t_load0:.1f}s")

    audit.write(
        "pipeline_start",
        person=args.person,
        device=device_str,
        models={
            "whisper": f"faster-whisper-{args.whisper_model}",
            "diarisation": "pyannote/speaker-diarization-3.1",
            "face_au": "py-feat-2.1.5-Detectorv2(retinaface+arcface_r50+multitask_v2)",
            "pose": f"mediapipe-0.10.14-holistic@{args.holistic_fps}fps",
        },
    )

    videos_data = []
    skipped_videos = []
    timings = []

    for s_idx, src in enumerate(sources):
        url = src["url"]
        title = src.get("title", url)
        role = src.get("role", "unknown")
        vpath = src.get("file")
        downloaded = False
        tmp_dir = tempfile.mkdtemp(prefix=f"simat_{s_idx}_")
        wav_path = os.path.join(tmp_dir, f"audio_{s_idx}.wav")
        tm = {"title": title, "url": url, "role": role, "device": device_str}

        try:
            if not vpath or not os.path.exists(vpath):
                print(f"\n[{s_idx + 1}/{len(sources)}] Downloading {url} ...")
                vpath = download_video(url, tmp_dir)
                downloaded = True

            print(f"\n[{s_idx + 1}/{len(sources)}] Processing ({role}): {title}")

            t0 = time.time()
            extract_wav(vpath, wav_path)
            tm["ffmpeg_wav_s"] = round(time.time() - t0, 2)

            t0 = time.time()
            words = transcribe_words(whisper_model, wav_path)
            tm["whisper_s"] = round(time.time() - t0, 2)
            print(f"  Whisper: {len(words)} words ({tm['whisper_s']}s)")

            t0 = time.time()
            diar_turns = diarize_speakers(diar_pipe, wav_path)
            tm["diarize_s"] = round(time.time() - t0, 2)
            print(f"  Diarisation: {len(diar_turns)} turns ({tm['diarize_s']}s)")

            t0 = time.time()
            target_spk, hit_rate, spk_scores = identify_target_speaker(vpath, diar_turns, det, ref_emb, tmp_dir)
            tm["speaker_id_s"] = round(time.time() - t0, 2)
            print(f"  Target speaker: {target_spk} (hit_rate={hit_rate:.2f}) | {spk_scores}")

            if target_spk is None:
                skipped_videos.append({"title": title, "url": url, "reason": "No speaker met face-match threshold (>=0.38)"})
                audit.write("video_skipped", url=url, title=title, reason="uncertain_identity", scores=spk_scores)
                continue

            target_turns = [
                {"url": url, "start": t["start"], "end": t["end"]}
                for t in diar_turns if t["speaker"] == target_spk
            ]

            frames, au_rows, diag, hol_s, au_s = extract_target_features(
                vpath, target_turns, det, ref_emb, tmp_dir, args.holistic_fps, args.au_fps
            )
            tm["holistic_cpu_s"] = hol_s
            tm["pyfeat_cuda_s"] = au_s
            print(f"  Vision: holistic={hol_s}s, pyfeat={au_s}s | {diag}")

            videos_data.append({
                "title": title, "url": url, "role": role,
                "hit_rate": hit_rate, "target_turns": target_turns,
                "words": words, "frames": frames, "au_rows": au_rows, "diag": diag,
            })
            audit.write("video_done", url=url, role=role, target_speaker=target_spk,
                        match_hit_rate=hit_rate, diag=diag, timings=tm)
        except Exception as exc:
            skipped_videos.append({"title": title, "url": url, "reason": f"error: {exc}"})
            audit.write("video_failed", url=url, title=title, error=repr(exc))
            print(f"  ERROR on {title}: {exc}")
        finally:
            # Rule 4: ALWAYS clean up temp WAV, face crops, and (when --delete-raw or downloaded) raw video
            timings.append(tm)
            if os.path.exists(wav_path):
                nc.delete_files([wav_path], log=audit)
            if (args.delete_raw or downloaded) and vpath and os.path.exists(vpath):
                nc.delete_files([vpath], log=audit)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            audit.write("temp_dir_cleaned", url=url, cleaned=True)

    if args.keep_features:
        feat_cache.write_text(
            json.dumps({"videos_data": videos_data, "skipped_videos": skipped_videos}),
            encoding="utf-8",
        )

    out, eval_events = build_final_json(args.person, videos_data, skipped_videos, params, args.au12_thr, args.au06_thr)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    (out_dir / "detected_events_for_eval.json").write_text(json.dumps(eval_events, indent=2), encoding="utf-8")

    # Export 5-clip hand-labelling checklist spread across all analysed videos
    hl_path = out_dir / "hand_label_template.csv"
    picks = pick_five_check_clips(videos_data)
    if picks and not hl_path.exists():
        with hl_path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(picks[0].keys()))
            wr.writeheader()
            wr.writerows(picks)
    elif picks:
        hl_suggested = out_dir / "hand_label_template_v2.csv"
        with hl_suggested.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(picks[0].keys()))
            wr.writeheader()
            wr.writerows(picks)
        hl_path = hl_suggested

    audit.write("pipeline_done", output=str(out_path), total_minutes=out["nonverbal"]["minutes_analysed"])
    print(f"\nDONE! Saved: {out_path} ({out['nonverbal']['minutes_analysed']} min across {out['nonverbal']['sources']} videos)")
    print(f"5-clip hand-label template: {hl_path}")


if __name__ == "__main__":
    main()