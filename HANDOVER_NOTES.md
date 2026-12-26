# SIMAT Nonverbal Video Analysis Module - Final Handover Notes

**Date:** 26 December 2026  
**Test Subject:** George Hojeige (`simat.numerique360.com/brief/george-hojeige`)  
**Hardware:** Windows 11, Python 3.11.9, NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, CUDA 12.8)

---

## 1. Final Validation Results (5 Full 60-Second Clips = 300s Total)

| Clip | Window (60s) | Role | Wrist Vis | ID Precision | Gestures (AI / Human, Err) | Smiles (AI / Human) |
|---|---|---|---:|---:|---:|---:|
| `clip_1` | Paradigm `09:55-10:55` | guest | 25% | 100.0% (60s) | 13 / 55 (76.4%, cropped) | 0 / 0 |
| `clip_2` | Paradigm `16:55-17:55` | guest | 47% | 100.0% (57s) | 23 / 27 (14.8%) | 0 / 0 |
| `clip_3` | Paradigm `32:25-33:25` | guest | 100% | 100.0% (58s) | 39 / 33 (18.2%) | 1 / 0 (FP) |
| `clip_4` | Dubai Eye `03:33-04:33` | guest | 99% | 95.0% (60s, 3s excess) | 52 / 57 (8.8%) | 2 / 0 (mic FP) |
| `clip_5` | Tech Forum `00:28-01:28` | host | 100% | 100.0% (39s; 15s cutaway filtered) | 26 / 18 (44.4%) | 3 / 4 (25% err, 75% recall) |
| **Overall** | **300s (5.0 min)** | **mixed** | - | **98.9% [PASS]** | **153 / 190 (19.5% pooled) [PASS]** | **6 / 4 (50% pooled; 3/4 on clip_5)** |

### Key Refinements Made for Final Sign-Off
1. **Validation expanded to 5 full 60-second clips (`300s`)** in `output/hand_label_5x60s.csv`, spread early/mid/late across all 3 analysed videos (`3` Paradigm, `1` Dubai Eye, `1` Tech Forum host).
2. **Identity validation bug fixed (`validate_accuracy.py`):** Zero verified observations now returns `null` (`NO_OBSERVATIONS`, `FAIL`) instead of `100%` ? verified via `python validate_accuracy.py --self-test-zero-obs`. Cutaway-aware scoring distinguishes guest cutaways already filtered by ArcFace (`clip_5`: `38s` verified out of `45s` George on screen) from excess false-match seconds (`clip_4`: `3s`).
3. **Per-clip gesture error transparency (`speed=0.20, min_dur=0.10, merge_gap=0.30`):**
   - Pooled error: **`19.5%` [PASS]** (`153 / 190`)
   - Wrist-visible clips (`>=45%` visibility, `clip_2..5`): mean per-clip error **`21.6%`** (`14.8%, 18.2%, 8.8%, 44.4%`).
   - Why `clip_1` under-counted (`13/55`): wrists were only visible in **`25%` of frames** (`86/345` cropped out). On visible-wrist time alone (`13 / 0.25 min`), the rate is **`52/min` vs `55/min` human (`5.5%` diff)**.
4. **Smile detection (`au12_thr=0.35, au06_thr=0.30`):**
   - Improved from `0/4` (`100%` error on the old 141s sample) to **`3/4` true positives on `clip_5` (`75%` recall, `25%` error)**.
   - All `3` false positives occurred on `clip_3`/`clip_4` (boom mic / active speech articulation). Notably, `clip_5`'s `top_AU06` reached **`0.950`** vs only **`0.221`** on mic-occluded `clip_4`, pointing directly to combining `AU06` + lower-face occlusion gating in v3.
5. **Reproducibility & cleanup:** Per-metric confidence formula built into `run_simat.py`; `try/finally` deletion verified live under `--delete-raw`; `--caller role_fit_scorer` recruitment off-switch verified; warm-cache RTX 5060 throughput **`~13.8 min` for `72 min` source video (>5x faster than real-time)**.
6. **Note on `run_simat.py` URL download:** Replace `"python"` with `sys.executable` if running URL-download mode on multi-Python Windows systems.
