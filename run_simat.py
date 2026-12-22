"""
SIMAT Nonverbal Video Analysis Module — End-to-End GPU Pipeline
----------------------------------------------------------------
CLI Usage:
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --only 2   # test 1 video first
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --delete-raw  # Rule 4 cleanup

Pipeline:
  1. Recruitment-off switch check (Rule 2)
  2. Extract 16kHz mono WAV using imageio-ffmpeg (no global ffmpeg needed)
  3. Transcribe with word-level timestamps (faster-whisper on CUDA)
  4. Speaker diarisation (pyannote 3.1 on CUDA, in-memory waveform to bypass Windows torchcodec)
  5. Auto-identify target speaker using ArcFace R50 cosine similarity vs --ref photo
  6. Extract body/hand landmarks (MediaPipe Holistic @ 10 fps) + AU06/AU12 (py-feat @ 1 fps)
     ONLY during the target speaker's turns where identity matches (cuts GPU work ~60-80%)
  7. Immediately discard all emotion columns (EU AI Act Rule 1)
  8. Compute core metrics + 25th-75th percentile ranges + evidence URLs + topic congruence (stretch)
  9. Write JSON output, audit log, GPU timing benchmarks, and 5-clip hand-label template
"""

import argparse
import csv
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
import soundfile as sf
import torch

# Fix PyTorch 2.6-2.11 weights_only=True breaking change for trusted pyannote 3.1 checkpoints
_orig_torch_load = torch.load
torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})

from faster_whisper import WhisperModel
from feat import Detectorv2
from pyannote.audio import Pipeline

import nonverbal_core as nc

# ---------------------------------------------------------------------------
# Configurable thresholds (tune against your 5 hand-labelled clips)
# ---------------------------------------------------------------------------
FACE_MATCH_THRESHOLD = 0.38   # ArcFace R50 cosine similarity threshold
MIN_FACE_WIDTH_PX = 40        # Drop tiny/background faces
HOLISTIC_FPS = 10.0           # Fast hand gestures need >= 10 fps
AU_SAMPLE_FPS = 1.0           # Smiles last 1-3s; 1 fps saves 10x GPU time
AU_BATCH_SIZE = 24            # Safe batch size for 8 GB RTX 5060 VRAM
AU12_SMILE_THRESHOLD = 0.50   # Will verify against logged AU06/AU12 distribution
AU06_EYE_THRESHOLD = 0.45
SMILE_MERGE_GAP_S = 1.5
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
    """Optional URL ingest via yt-dlp when local MP4 isn't provided."""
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
        raise FileNotFoundError(f"yt-dlp did not produce an MP4 for {url}")
    return str(mp4s[0])


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def get_id_cols(df) -> list[str]:
    return sorted([c for c in df.columns if str(c).startswith("Identity_")], key=lambda x: int(str(x).split("_")[1]))


def detect_aus_and_identity(det: Detectorv2, img_paths: list[str], tmp_tag: str) -> list[dict]:
    """Runs py-feat Detectorv2 on image paths. IMMEDIATELY drops all emotion columns (Rule 1)."""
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
    rows = detect_aus_and_identity(det, [ref_path], "ref")
    if not rows or rows[0]["emb"] is None:
        raise RuntimeError(f"Could not extract ArcFace reference embedding from {ref_path}")
    # Pick largest face in reference photo
    best = max(rows, key=lambda r: r["face_w"])
    return best["emb"]


def mp_point(lm, w: int, h: int, min_vis: float):
    """Pixel coordinates, or None if hidden/low-confidence or outside frame (prevents hip guessing)."""
    if lm.visibility < min_vis or not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
        return None
    return [round(lm.x * w, 1), round(lm.y * h, 1)]


# ---------------------------------------------------------------------------
# Stage 1 & 2: Audio Transcription + Speaker Diarisation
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
    """Loads audio via soundfile into a torch tensor to bypass broken Windows torchcodec DLL."""
    audio_np, sr = sf.read(wav_path, dtype="float32")
    if audio_np.ndim == 1:
        audio_np = audio_np[None, :]
    else:
        audio_np = audio_np.T
    waveform = torch.from_numpy(audio_np)
    diar_out = diar_pipe({"waveform": waveform, "sample_rate": sr})
    ann = getattr(diar_out, "speaker_diarization", diar_out)
    turns = []
    for seg, _, spk in ann.itertracks(yield_label=True):
        if seg.end - seg.start >= 1.5:
            turns.append({"speaker": str(spk), "start": float(seg.start), "end": float(seg.end)})
    return turns


# ---------------------------------------------------------------------------
# Stage 3: Match pyannote Speaker ID -> Target Person via Face Recognition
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

    for spk, turns in by_spk.items():
        # Sample up to 12 timestamps spread across this speaker's longest turns
        turns_sorted = sorted(turns, key=lambda x: x["end"] - x["start"], reverse=True)[:8]
        sample_ts = []
        for tr in turns_sorted:
            dur = tr["end"] - tr["start"]
            sample_ts.append(tr["start"] + dur * 0.35)
            if dur > 8.0:
                sample_ts.append(tr["start"] + dur * 0.70)
        sample_ts = sample_ts[:12]

        img_paths = []
        for i, ts in enumerate(sample_ts):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            p = os.path.join(tmp_dir, f"id_{spk}_{i}.jpg")
            cv2.imwrite(p, frame)
            img_paths.append(p)

        dets = detect_aus_and_identity(det, img_paths, "id")
        # For each sampled frame, keep the best matching face against target ref_emb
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

    cap.release()

    # Pick speaker with highest hit_rate (tie-break by median similarity)
    candidates = [
        (spk, s) for spk, s in scores_by_spk.items()
        if s["hits"] >= 2 and s["median_sim"] >= FACE_MATCH_THRESHOLD
    ]
    if not candidates:
        return None, 0.0, scores_by_spk
    best_spk, best_stats = max(candidates, key=lambda x: (x[1]["hit_rate"], x[1]["median_sim"]))
    return best_spk, best_stats["hit_rate"], scores_by_spk


# ---------------------------------------------------------------------------
# Stage 4: Extract Holistic (10 fps) + AU06/AU12 (1 fps) ONLY on Target Turns
# ---------------------------------------------------------------------------
def extract_target_features(
    video_path: str,
    target_turns: list[dict],
    det: Detectorv2,
    ref_emb: np.ndarray,
    tmp_dir: str,
) -> tuple[list[dict], list[dict], dict]:
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    h_step = max(1, round(src_fps / HOLISTIC_FPS))
    au_every = max(1, round(HOLISTIC_FPS / AU_SAMPLE_FPS))

    frames = []
    au_job_paths = []
    au_job_meta = []
    prev_thumb = None
    sample_idx = 0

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
            pending_cut = True  # Always break velocity across separate speaking turns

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

                # Save 1 fps frames for batched GPU AU06/AU12 + identity verification
                if sample_idx % au_every == 0:
                    p = os.path.join(tmp_dir, f"au_{tr_idx}_{f_idx}.jpg")
                    cv2.imwrite(p, img)
                    au_job_paths.append(p)
                    au_job_meta.append({"file": os.path.basename(p), "t": t, "url": tr["url"], "turn_idx": tr_idx})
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

    cap.release()

    # Batched GPU face verification + AU06/AU12 extraction (drops emotion cols inside helper)
    meta_by_file = {m["file"]: m for m in au_job_meta}
    raw_dets = detect_aus_and_identity(det, au_job_paths, "au")

    # Group detections by image and keep ONLY the face matching the target person
    dets_by_file = defaultdict(list)
    for d in raw_dets:
        dets_by_file[os.path.basename(d["input"])].append(d)

    verified_au = []
    skipped_unmatched = 0
    total_checked = len(au_job_meta)
    au06_vals, au12_vals = [], []
    matched_turn_times = set()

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
        matched_turn_times.add(round(m["t"], 0))
        if best["au06"] is not None and best["au12"] is not None:
            au06_vals.append(best["au06"])
            au12_vals.append(best["au12"])
            verified_au.append({
                "url": m["url"],
                "t": m["t"],
                "turn_idx": m["turn_idx"],
                "au06": best["au06"],
                "au12": best["au12"],
                "sim": round(best_sim, 3),
            })

    # Keep Holistic frames only inside 1-second buckets where target face was verified (prevents panellist leak!)
    verified_frames = [fr for fr in frames if round(fr["t"], 0) in matched_turn_times]

    diag = {
        "holistic_frames_raw": len(frames),
        "holistic_frames_verified": len(verified_frames),
        "au_frames_checked": total_checked,
        "au_frames_verified": len(verified_au),
        "au_frames_skipped_unmatched_or_occluded": skipped_unmatched,
        "au06_range": [round(min(au06_vals), 3), round(max(au06_vals), 3)] if au06_vals else None,
        "au12_range": [round(min(au12_vals), 3), round(max(au12_vals), 3)] if au12_vals else None,
    }
    return verified_frames, verified_au, diag


# ---------------------------------------------------------------------------
# Smile & Topic Congruence Metrics (Behaviour only — ZERO emotion words!)
# ---------------------------------------------------------------------------
def compute_smile_metrics(all_au: list[dict], target_turns: list[dict]) -> list[dict]:
    if not all_au:
        return []
    # Auto-detect py-feat scale: 0..1 probabilities vs 0..5 intensities
    max_au12 = max(a["au12"] for a in all_au)
    if max_au12 > 1.5:
        t12, t06 = 1.5, 1.0
        scale_note = "intensity_0_5"
    else:
        t12, t06 = AU12_SMILE_THRESHOLD, AU06_EYE_THRESHOLD
        scale_note = "prob_0_1"

    smiles = [a for a in all_au if a["au12"] >= t12]
    if not smiles:
        return [{
            "id": "smile_type_eye_engaged",
            "value": 0.0,
            "range": [0.0, 0.0],
            "turns_used": 0,
            "evidence": [],
            "reading": f"No AU12 smile frames exceeded threshold ({t12}) across {len(all_au)} verified frames ({scale_note})",
        }]

    eye_engaged = [a for a in smiles if a["au06"] >= t06]
    mouth_only = [a for a in smiles if a["au06"] < t06]
    val_eye = len(eye_engaged) / len(smiles)
    val_mouth = len(mouth_only) / len(smiles)

    # Per-turn shares for 25th-75th percentile range
    by_turn = defaultdict(list)
    for s in smiles:
        by_turn[(s["url"], s["turn_idx"])].append(s)
    turn_eye_shares = [
        sum(1 for x in grp if x["au06"] >= t06) / len(grp)
        for grp in by_turn.values() if len(grp) >= 2
    ]
    turn_mouth_shares = [1.0 - v for v in turn_eye_shares]

    def _rng(vals, fallback):
        if len(vals) >= 3:
            return [round(float(np.percentile(vals, 25)), 3), round(float(np.percentile(vals, 75)), 3)]
        if vals:
            return [round(min(vals), 3), round(max(vals), 3)]
        return [round(fallback, 3), round(fallback, 3)]

    def _ev(items):
        if not items:
            return []
        idx = np.linspace(0, len(items) - 1, min(3, len(items))).round().astype(int)
        return [{"url": items[i]["url"], "t": nc.fmt_t(items[i]["t"])} for i in sorted(set(idx))]

    return [
        {
            "id": "smile_type_eye_engaged",
            "value": round(val_eye, 3),
            "range": _rng(turn_eye_shares, val_eye),
            "turns_used": len(turn_eye_shares),
            "evidence": _ev(eye_engaged),
            "reading": f"AU6 + AU12 eye-engaged movement in {val_eye * 100:.0f}% of {len(smiles)} AU12 smile frames",
        },
        {
            "id": "smile_type_mouth_only",
            "value": round(val_mouth, 3),
            "range": _rng(turn_mouth_shares, val_mouth),
            "turns_used": len(turn_mouth_shares),
            "evidence": _ev(mouth_only),
            "reading": f"AU12 mouth-only movement in {val_mouth * 100:.0f}% of {len(smiles)} AU12 smile frames",
        },
    ]


def compute_topic_congruence(all_results: list[dict], all_words_by_url: dict) -> list[dict]:
    elig = [r for r in all_results if r["rate"] is not None]
    if not elig:
        return []
    overall_rate = sum(r["n_gestures"] for r in elig) / (sum(r["cover_s"] for r in elig) / 60)
    if overall_rate <= 0:
        return []

    by_topic = defaultdict(list)
    for r in elig:
        words = [w["word"].lower().strip(".,!?") for w in all_words_by_url.get(r["url"], []) if r["start"] <= w["start"] < r["end"]]
        text_set = set(words)
        for topic, kws in TOPIC_KEYWORDS.items():
            if text_set.intersection(kws):
                by_topic[topic].append(r)

    out = []
    for topic, rs in by_topic.items():
        if len(rs) < 2:
            continue
        t_rate = sum(r["n_gestures"] for r in rs) / (sum(r["cover_s"] for r in rs) / 60)
        change = (t_rate - overall_rate) / overall_rate
        out.append({"topic": topic, "metric": "gesture_rate", "change": round(change, 2), "turns": len(rs)})
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="sources.json", help="JSON list of {file, url, title}")
    ap.add_argument("--ref", default="pic.jpg", help="Target person reference photo")
    ap.add_argument("--person", default="george-hojeige")
    ap.add_argument("--out", default="output/george-hojeige.json")
    ap.add_argument("--only", type=int, default=None, help="Run only one video index (0, 1, or 2)")
    ap.add_argument("--caller", default=None, help="Caller feature name for recruitment-off switch check")
    ap.add_argument("--delete-raw", action="store_true", help="Rule 4: delete source videos after run")
    ap.add_argument("--whisper-model", default="base")
    args = ap.parse_args()

    # Rule 2: Recruitment off-switch
    if not nc.module_enabled(args.caller):
        raise SystemExit(f"Module disabled for caller={args.caller!r} (EU AI Act recruitment rule).")

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("Missing HF_TOKEN environment variable for pyannote diarisation.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit = nc.AuditLog(str(out_path.parent / "nonverbal_audit.jsonl"))

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    if args.only is not None:
        sources = [sources[args.only]]

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== SIMAT Nonverbal Pipeline | device={device_str} | videos={len(sources)} ===")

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
            "pose": "mediapipe-0.10.14-holistic",
        },
    )

    all_results = []
    all_au = []
    all_target_turns = []
    all_words_by_url = {}
    timings = []
    id_rates = []
    hand_label_rows = []
    videos_to_delete = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for s_idx, src in enumerate(sources):
            url = src["url"]
            title = src.get("title", url)
            vpath = src.get("file")
            if not vpath or not os.path.exists(vpath):
                print(f"\n[{s_idx + 1}/{len(sources)}] Downloading {url} ...")
                vpath = download_video(url, tmp_dir)
            print(f"\n[{s_idx + 1}/{len(sources)}] Processing: {title}")

            tm = {"title": title, "url": url, "device": device_str}
            wav_path = os.path.join(tmp_dir, f"audio_{s_idx}.wav")

            t0 = time.time()
            extract_wav(vpath, wav_path)
            tm["ffmpeg_wav_s"] = round(time.time() - t0, 2)

            t0 = time.time()
            words = transcribe_words(whisper_model, wav_path)
            all_words_by_url[url] = words
            tm["whisper_s"] = round(time.time() - t0, 2)
            print(f"  Whisper: {len(words)} words ({tm['whisper_s']}s)")

            t0 = time.time()
            diar_turns = diarize_speakers(diar_pipe, wav_path)
            tm["diarize_s"] = round(time.time() - t0, 2)
            print(f"  Diarisation: {len(diar_turns)} raw speaker turns ({tm['diarize_s']}s)")

            t0 = time.time()
            target_spk, hit_rate, spk_scores = identify_target_speaker(vpath, diar_turns, det, ref_emb, tmp_dir)
            tm["speaker_id_s"] = round(time.time() - t0, 2)
            print(f"  Target speaker: {target_spk} (face match hit_rate={hit_rate:.2f}) | {spk_scores}")

            if target_spk is None:
                audit.write("video_skipped_no_target", url=url, scores=spk_scores)
                timings.append(tm)
                continue

            id_rates.append(hit_rate)
            target_turns = [
                {"url": url, "start": t["start"], "end": t["end"]}
                for t in diar_turns if t["speaker"] == target_spk
            ]
            all_target_turns.extend(target_turns)

            # Save up to 2 sample 1-minute clips from this video for hand-labelling
            for tr in sorted(target_turns, key=lambda x: x["end"] - x["start"], reverse=True)[:2]:
                hand_label_rows.append({
                    "video_title": title,
                    "url": url,
                    "start_mmss": nc.fmt_t(tr["start"]),
                    "end_mmss": nc.fmt_t(min(tr["end"], tr["start"] + 60)),
                    "george_on_screen_s": "",
                    "gesture_count": "",
                    "height_below_waist": "",
                    "height_navel": "",
                    "height_chest_plus": "",
                    "eye_engaged_smiles": "",
                    "mouth_only_smiles": "",
                })

            t0 = time.time()
            frames, au_rows, diag = extract_target_features(vpath, target_turns, det, ref_emb, tmp_dir)
            tm["holistic_and_au_s"] = round(time.time() - t0, 2)
            print(f"  Vision: {diag} ({tm['holistic_and_au_s']}s)")

            results = nc.analyse_turns(frames, target_turns, words)
            all_results.extend(results)
            all_au.extend(au_rows)

            audit.write("video_done", url=url, target_speaker=target_spk, match_hit_rate=hit_rate,
                        target_turns=len(target_turns), diag=diag, timings=tm)
            timings.append(tm)
            if args.delete_raw and os.path.exists(vpath):
                videos_to_delete.append(vpath)

            # Delete WAV immediately after processing this video
            nc.delete_files([wav_path], log=audit)

    # Build final JSON
    avg_id = float(np.mean(id_rates)) if id_rates else None
    out = nc.build_output(args.person, all_results, identity_match=avg_id)

    # Patch Rule 4 edge case: if 100% of gestures lacked visible hips, still report partial gesture_height
    has_height = any(m["id"].startswith("gesture_height_") for m in out["nonverbal"]["metrics"])
    all_g = [g for r in all_results for g in r["gestures"]]
    if all_g and not has_height:
        out["nonverbal"]["metrics"].append({
            "id": "gesture_height_partial",
            "value": None,
            "range": None,
            "partial": True,
            "coverage": 0.0,
            "evidence": [{"url": all_g[0]["url"], "t": nc.fmt_t(all_g[0]["t"])}],
            "reading": "Lower body out of frame across analysed segments; gesture height marked partial",
        })

    # Add AU6/AU12 smile metrics + stretch topic congruence
    smile_metrics = compute_smile_metrics(all_au, all_target_turns)
    out["nonverbal"]["metrics"].extend(smile_metrics)
    out["nonverbal"]["topic_congruence"] = compute_topic_congruence(all_results, all_words_by_url)

    # Rule 1 final guard across entire JSON (including smile & topic_congruence)
    nc.assert_no_emotion_language(out)

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_path.parent / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

    # Export 5-clip hand-labelling checklist template
    hl_path = out_path.parent / "hand_label_template.csv"
    if hand_label_rows:
        with hl_path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(hand_label_rows[0].keys()))
            wr.writeheader()
            wr.writerows(hand_label_rows[:5])

    # Rule 4: delete raw videos if --delete-raw passed
    if videos_to_delete:
        nc.delete_files(videos_to_delete, log=audit)

    audit.write("pipeline_done", output=str(out_path), total_minutes=out["nonverbal"]["minutes_analysed"])
    print(f"\nDONE! Saved: {out_path}")
    print(f"Audit log:   {out_path.parent / 'nonverbal_audit.jsonl'}")
    print(f"GPU timings: {out_path.parent / 'timings.json'}")
    print(f"Hand labels: {hl_path}")


if __name__ == "__main__":
    main()