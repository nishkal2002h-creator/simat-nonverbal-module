# SIMAT Nonverbal Video Analysis Module

Standalone Python CLI prototype that extracts observable nonverbal behavioural metrics from public videos for SIMAT's future **"How [name] moves"** panel.

> **Golden rule:** Behaviour only — never emotion, intent, truthfulness, or psychological states.  
> Every metric carries the `"AI estimate"` label and `"Read from public video, not a test. Use it as a hypothesis."`

---

## Quick Start

    # 1. Activate Python 3.11 venv (use python -m pip on managed Windows PCs)
    venv\Scripts\activate
    $env:HF_TOKEN = "<your-huggingface-read-token>"

    # 2. Install CUDA 12.8 PyTorch (required for RTX 50-series sm_120) + dependencies
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    python -m pip install yt-dlp imageio-ffmpeg faster-whisper mediapipe==0.10.14 soundfile py-feat
    python -m pip install "pyannote.audio==4.0.1" "protobuf==4.25.9"
    python -m pip install --no-deps facenet-pytorch

    # 3. Run unit tests (synthetic data)
    python test_nonverbal_core.py

    # 4. Run full end-to-end pipeline
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige

Use `--delete-raw` in production runs to automatically delete source video files after processing (Rule 4). Use `--caller role_fit_scorer` to verify the EU AI Act recruitment off-switch blocks execution (Rule 2).

## Methodology (6-Step Pipeline)

1. **Ingest:** Accepts local MP4s or public URLs (`yt-dlp` fallback). Extracts 16 kHz mono WAV via `imageio-ffmpeg`.
2. **Transcribe & Diarise (Audio-First Gating):** `faster-whisper` (`base`, CUDA float16) produces word-level timestamps; `pyannote/speaker-diarization-3.1` clusters speaker turns. Audio is loaded into memory via `soundfile` + PyTorch tensor to bypass Windows `torchcodec` DLL failures.
3. **Target Speaker Isolation:** Samples up to 12 frames per speaker cluster and compares ArcFace R50 embeddings against the reference photo (`pic.jpg`, cosine similarity >= 0.38, minimum face width 40 px). Clusters failing to match are skipped (Rule 5).
4. **Feature Extraction (Target Turns Only):**
   - Body & hands (MediaPipe Holistic @ 10 fps, `smooth_landmarks=False`): Off-frame coordinates are rejected so hidden hips are never guessed. Scene-cut detection (mean thumb diff > 30) resets velocity across cuts.
   - Smile Action Units (`py-feat` 2.1.5 Detectorv2 @ 1 fps, CUDA): Extracts AU06 (eye engagement) and AU12 (lip-corner pull). All emotion columns are dropped immediately in memory (Rule 1).
   - Speech pace & pauses: Computed directly from word-level transcript timestamps (pauses >= 0.25s).
5. **Segmentation & Aggregation (`nonverbal_core.py`):** Per-turn metrics, overall pooled value, 25th-75th percentile range, median-representative timestamped evidence URLs, plain-English readings, placeholder per-metric confidence scores, and stretch `topic_congruence` (keyword-bucket gesture rate delta vs overall average).
6. **Compliance Output & Audit Log:** Runs `assert_no_emotion_language()` regex guard on the final JSON, writes `output/george-hojeige.json`, logs model versions/segments/timings to `output/nonverbal_audit.jsonl`, and deletes intermediate WAV/frame files.

## Gesture & Smile Definitions

- **Gesture:** Wrist speed > 0.8 shoulder-widths/sec for >= 0.25s during target speaking turns; overlapping movements within 0.30s merge into one gesture; resets on camera cuts.
- **Gesture height:** Measured relative to the body's own hip and shoulder lines (`below_waist`, `navel`, `chest_or_above`); marked partial when hips are not reliably visible.
- **Smile type:** AU12 >= 0.50 defines smile frames; AU06 >= 0.45 splits eye-engaged (AU6 + AU12) vs mouth-only (AU12 alone).

## Model Selection

| Stage | Model / Tool | Reason |
| --- | --- | --- |
| Transcription | `faster-whisper` (base, float16) | Word-level timestamps; 48x faster than real-time on RTX 5060 |
| Speaker Diarisation | `pyannote/speaker-diarization-3.1` | Industry-standard multi-speaker turn separation |
| Identity + AUs | `py-feat` 2.1.5 Detectorv2 (RetinaFace + ArcFace R50 + multitask_v2) | Single GPU pass for both target face matching and AU06/AU12 |
| Pose & Hands | MediaPipe Holistic (0.10.14) | Lightweight landmark extraction; pinned because newer versions removed `mp.solutions` |
| Media I/O | `imageio-ffmpeg` | Bundles ffmpeg inside the Python venv without system installers |

## Sample Output Summary (`output/george-hojeige.json`)

Test case: George Hojeige (3 public videos attempted, 21.6 verified speaking minutes included across 2 videos; 1 multi-speaker panel skipped under Rule 5).

- Gesture rate: 17.2 / min (IQR [8.4, 28.5], 41 turns)
- Gesture height: 79% navel, 21% chest or above, 0% below waist (marked partial, hips visible on only 3.4% of gestures)
- Speaking pace: 222.8 wpm (IQR [203.9, 248.9], 73 turns)
- Average pause length: 0.55 s (IQR [0.35, 0.64], 93 turns)
- Smile type: 50% eye-engaged (AU6 + AU12) / 50% mouth-only (AU12 alone) across 14 detected AU12 frames
- Topic congruence (stretch): `ai_and_tech` +12%, `pricing_and_money` +1%, `growth_and_market` -4%, `team_and_hiring` -8%

Cross-check with existing SIMAT brief (descriptive only — never overrides text):
His existing brief describes George as a high-Extraversion, high-Influence persuader (DISC 76). Observed gesture rate (~17/min), brisk speaking pace (~223 wpm across tight turn boundaries), and balanced upper/navel gesturing are consistent with an active speaking style on camera. These figures are behavioural observations from public guest videos only and are not proof of personality traits.

## Processing Time (RTX 5060 Laptop GPU, 8 GB VRAM)

| Video | Duration | Whisper (CUDA) | pyannote (CUDA) | Speaker ID (CUDA) | Holistic CPU + AU CUDA | Target Match |
| --- | --- | --- | --- | --- | --- | --- |
| Capital Club Panel (9 clusters) | 65m 33s | 81.5s | 169.4s | ~35s | Skipped (Rule 5) | None (max median sim 0.249) |
| Paradigm Podcast S2E3 | 37m 29s | 112.5s | 85.5s | ~12s | 2,037.9s (17,855 frames) | SPEAKER_01 (9/12, 0.453) |
| Dubai Eye 103.8 | 8m 32s | 28.4s | 21.1s | ~14s | 657.6s (3,698 frames) | SPEAKER_01 (12/12, 0.497) |

Key GPU inference finding: Whisper, pyannote, and py-feat Detectorv2 run fast on CUDA. MediaPipe Holistic runs on CPU (XNNPACK delegate) and accounted for ~75% of total runtime. Replacing `cap.set()` seeking with sequential `cap.grab()` gave negligible speedup (611.6s vs 657.6s on Dubai Eye), proving CPU MediaPipe inference — not video decoding — is the real bottleneck.

## Scaling to All 48 Recordings (26.5 hrs: 10 Guest / 38 Host)

- Current single-laptop throughput: ~1.0x real-time on included videos (~25-30 hrs sequentially for 26.5 hrs of source footage).
- Recommended production scaling:
  - Job queue + parallel workers: One worker per video writing independent per-video JSONs (so a failure on video #37 never loses #1-#36).
  - Add `"role": "guest" | "host"` & `"context"` metadata in `sources.json` to aggregate and compare guest vs host distributions cleanly.
  - Sample Holistic at 5 fps or migrate pose to GPU (YOLOv8-pose / RTMPose) — cuts processing time ~3-5x; across 8 parallel workers, all 48 videos complete in ~1-2 hours.

## Limitations, Dependency Conflicts & Next Steps

- Multi-speaker panel recall (`video_1`): On the 5-person panel, pyannote produced 9 speaker clusters and the camera often showed other panellists while George spoke off-camera. Rule 5 correctly skipped it (`median_sim < 0.38`). Fix: Scan face matches across the full panel at 0.5 fps and intersect with diarisation turns instead of sampling only 12 frames per cluster.
- Boom microphone occlusion (`video_3`): On Dubai Eye 103.8, the studio mic blocks George's mouth (AU12), yielding only 6 smile frames across 360 verified frames. Next step: explicit lower-face occlusion detection.
- Seated framing (partial gesture height): Hips were visible for only 3.4% of gestures across the two included guest videos.
- Speaking pace inflation (222.8 wpm): Tight pyannote turn boundaries trim silence around short interjections, pushing WPM above typical long-monologue pace (~140-170 wpm). Needs validation against hand-labelled turns.
- Conservative AU thresholds & placeholder confidence: AU12 >= 0.50 yielded only 14 smile frames across 1,740 verified frames; per-metric confidence weights are placeholder heuristics awaiting full calibration.
- Hand-labelled check set: `output/hand_label_template.csv` is generated with suggested timestamps for 1-minute manual accuracy checks (>=95% identity, <=20% count gap); full manual labelling of all 5 clips is the next validation step before production tuning.
- Windows / dependency conflicts encountered:
  - RTX 5060 (`sm_120`) requires `torch>=2.9` CUDA 12.8 (`cu128`).
  - `pyannote.audio` 4.0.2+ pins `torch==2.8.0` (breaks `sm_120`), so pinned `pyannote.audio==4.0.1`.
  - `torch` 2.6+ defaults `weights_only=True`, breaking pyannote 3.1 checkpoint loading (wrapped `torch.load(..., weights_only=False)`).
  - `torchcodec` DLL fails on Windows (bypassed via `soundfile` in-memory waveform).
  - `pyannote` telemetry upgrades `protobuf` to 7.x, conflicting with `mediapipe` 0.10.14 (`protobuf<5`); pinned `protobuf==4.25.9`.
  - `facenet-pytorch` requires `--no-deps` to avoid downgrading `torch`.
  - Bare `pip.exe` blocked by Windows Application Control (used `python -m pip`).
- Legal notes: Face matching constitutes biometric processing under GDPR even on public video; YouTube downloads should use a company-approved ingestion path in production. Raw video, WAV, and face frames are never committed to Git and are deleted when `--delete-raw` is enabled.

## Repository Contents

- `run_simat.py` — End-to-end GPU CLI pipeline
- `nonverbal_core.py` — Metric math, partial handling, emotion-word guard, recruitment off-switch, audit log
- `test_nonverbal_core.py` — Synthetic unit tests
- `extract_landmarks.py` — Earlier single-person Holistic prototype
- `video_analyzer.py`, `posture_monitor.py`, `calibrate.py` — Earlier local CV exploration
- `sources.json` — Video URL & filename mapping
- `output/george-hojeige.json` — Final JSON output with per-metric confidence & evidence URLs
- `output/timings.json` — Real RTX 5060 step timings
- `output/nonverbal_audit.jsonl` — GDPR / SOC 2 model & segment audit log
- `output/hand_label_template.csv` — Template for manual 1-minute clip validation
