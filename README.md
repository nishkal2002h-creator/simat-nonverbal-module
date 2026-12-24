# SIMAT Nonverbal Video Analysis Module (v2 - Reproducible & Validated)

Standalone Python CLI module extracting observable nonverbal behavioural metrics from public videos for SIMAT's future **"How [name] moves"** panel.

> **Golden rule:** Behaviour only - never emotion, intent, truthfulness, or psychological states.  
> Every metric carries `"AI estimate"`, `"Read from public video, not a test. Use it as a hypothesis."`, per-metric confidence, IQR ranges, and clickable evidence URLs.

See **[`HANDOVER_NOTES.md`](HANDOVER_NOTES.md)** for full accuracy validation results, smile-threshold sweep diagnostics, hard cases, and production scaling recommendations.

## Quick Setup (Windows Python 3.11 + RTX 50-Series GPU)

    venv\Scripts\activate
    .\setup_env.ps1
    $env:HF_TOKEN = "<your-huggingface-read-token>"

## Usage

    # Unit tests (synthetic data, <1s)
    python test_nonverbal_core.py

    # Full reproducible end-to-end run (all 3 videos, try/finally cleanup)
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --gesture-speed 0.4 --gesture-min-dur 0.15 --au12-thr 0.35 --au06-thr 0.30

    # Production mode (deletes raw video files even on failed/skipped runs)
    python run_simat.py --sources sources.json --ref pic.jpg --person george-hojeige --delete-raw

    # Verify EU AI Act recruitment off-switch (Rule 2)
    python run_simat.py --caller role_fit_scorer

    # Validate accuracy against 5 hand-labelled clips
    python validate_accuracy.py output/hand_label_template_v2.csv

## Key Results (`output/george-hojeige.json`)
- **Videos included:** 3/3 (`27.3` verified speaking minutes: 2 `guest`, 1 `host`)
- **Identity accuracy (5 clips, 141s):** **`100.0%` [PASS]** (target >= 95%)
- **Gesture count error (5 clips):** **`9.2%` (`59/65`) [PASS]** (target <= 20%, calibrated `speed=0.4, min_dur=0.15`)
- **Smile event error (5 clips, n=4 subtle smiles):** **`0/4` at `au12_thr=0.35`** (0 false positives on non-smile clips; speech-articulation overlap documented in `HANDOVER_NOTES.md`)
- **Cleanup verified:** `--delete-raw` executed end-to-end in production mode and automatically deleted all 3 raw MP4 files and temp WAV/JPEG directories inside `try/finally`, logged in `output/nonverbal_audit.jsonl`.
- **Processing speed (RTX 5060 Laptop GPU, 72 min source video):**
  - *Cold run:* ~33 min total (~`0.46x` real-time)
  - *Warm-cache run:* **~13.8 min total (~`0.19x` real-time, >5x faster than real-time)** ? Paradigm Podcast: Whisper `30.6s`, pyannote `70.7s`, Holistic CPU `312.3s`, py-feat CUDA `180.0s`; Dubai Eye: Whisper `7.7s`, pyannote `15.7s`, Holistic CPU `66.2s`, py-feat CUDA `45.5s`; Tech Forum: Whisper `19.5s`, pyannote `49.2s`, Holistic CPU `44.7s`, py-feat CUDA `31.7s`.
- **48-video scaling (26.5 hrs, 10 guest / 38 host):** `context_summary.by_role` tracks guest vs. host metrics directly; ~5 hrs sequential on 1 warm RTX 5060 laptop or ~40 min across 8 parallel workers.

## Per-Metric Confidence Formula (Reproducible Inside `run_simat.py`)

    confidence = round(100 * (0.45 * id_quality + 0.30 * coverage + 0.25 * sample_factor))

- `id_quality`: mean ArcFace R50 speaker-match hit rate across included videos (`0.937`)
- `coverage`: hip-visible gesture share for `gesture_height_*` (`0.173`), `1.0` otherwise
- `sample_factor`: `min(turns_used / 10, 1.0)` (or `min(total_smile_events / 10, 1.0)` for smile events)
- Note: heuristic weights are documented clearly as pre-calibration estimates.

## Repository Files
- `run_simat.py` ? End-to-end GPU CLI pipeline (with `try/finally` cleanup, discrete smile events, per-metric confidence, `by_role` summary, `--recompute-only`)
- `nonverbal_core.py` ? Core gesture/pace/pause math, `partial` handling, emotion-word guard, recruitment off-switch, audit log
- `validate_accuracy.py` ? Automated scorer comparing `hand_label_template_v2.csv` against detected events
- `test_nonverbal_core.py` ? Synthetic unit tests
- `setup_env.ps1` & `requirements.txt` ? Reproducible Windows + CUDA 12.8 setup
- `HANDOVER_NOTES.md` ? Final accuracy report, hard cases, dependency fixes & next steps
- `output/george-hojeige.json`, `output/accuracy_report.json`, `output/hand_label_template_v2.csv`, `output/timings.json`, `output/nonverbal_audit.jsonl`
