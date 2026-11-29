# First Progress Source Code Snapshot (`v0.1-2026-11`)

## 1. Snapshot Info
- **Date:** 2026-11-30 (First Progress Monthly Source Code Snapshot)
- **Git Tag:** `v0.1-2026-11`
- **Course / Project:** COMP4928 — HKBU Department of Computer Science (AI Concentration, Research Project)
- **Topic:** Long-Tailed Multimodal Emotion Recognition (`LT-MER`), focusing on `Unhappy` minority-class degradation.

---

## 2. Included Scope & Runnable Commands

This archive contains the cleaned source code, configuration, setup instructions, and first-progress exploration artifacts (excluding raw datasets, pretrained model weights, `.venv`, and feature caches):

- `src/lt_mer/` — Core pipeline (`config.py`, `datasets.py`, `models.py`, `losses.py`, `trainer.py`, `multimodal.py`, `metrics.py`, `visualize.py`)
- `run_experiments.py` — Single-modality text & controlled imbalance ratio (`IR`) experiment CLI
- `run_multimodal.py` — MELD trimodal (`Text + Visual + Audio`) ablation & 9-method comparison CLI
- `requirements.txt` — Tested Python 3.11 + CUDA 12.8 dependencies
- `README.md` — Project overview, initial exploration highlights, environment/data setup, and reproduction commands
- `datasets/README.md` — Dataset sources and checksum/extraction notes (data files excluded)
- `outputs/first_progress_1130/` & `outputs/first_progress_1130_ircurve/` — Exploratory CSV/JSON logs, SVG plots, and progress report

Verified runnable commands (once local datasets and weights are placed per `README.md` Section 5):
- Minimal dataset audit (CPU):
  ```powershell
  .\.venv\Scripts\python.exe run_experiments.py --dataset mvsa --audit-only
  ```
- Text benchmarks (`mvsa`, `ecomreviews`, `meld`, `emowoz_multiwoz`), MVSA controlled IR curve (`0.0 20.0 50.0`), and MELD trimodal run via `run_experiments.py` and `run_multimodal.py` (see `README.md` Section 6).

---

## 3. Known Limitations (Work-in-Progress)
1. **Single-Seed Exploration:** Current results in `outputs/first_progress_1130/` and `outputs/first_progress_1130_ircurve/` use a single seed (`seed=42`) for rapid prototyping rather than multi-seed mean ± std.
2. **Adapted Implementations:** `FBL`, `KPS+GA`, `GCL`, and `H2T` are adapted to our L2-normalized cosine-classifier text/multimodal pipeline; they are not verbatim reproductions of the original image-classification codebases.
3. **Stage-2 Fallback on Certain Datasets:** On `EComReviews-BD` and `EmoWOZ-MultiWOZ`, Stage-2 classifier retraining (`H2T` / `VG-H2T`) falls back to Stage-1 checkpoints when validation metrics do not improve; explicit fallback logging (`best_epoch`, `fallback_to_stage1`) is not yet recorded in the output JSONs.
4. **MVSA-Multiple Text-Only:** The original MVSA-Multiple image links are currently unavailable, so the `mvsa` loader uses the CLMLF preprocessed text-only split without images.

---

## 4. Next Milestone Plan (Dec 2026 – Jan 2027 Mid-Point)
- **Method Documentation & Fidelity:** Add `docs/METHODS.md` documenting exact formulations, citations, and differences from original papers; align `KPS+GA` closer to the official formulation (or rename clearly to reflect adaptation).
- **Stronger Baselines & Diagnostics:** Add `cRT` and `Balanced Softmax` baselines; log Stage-2 `best_epoch` and `fallback_to_stage1` flags; save per-run `run_meta.json` (config, CLI command, git commit, environment).
- **Engineering & Verification:** Add a `--limit` smoke-test mode for fast verification and unit tests for metrics and loss/margin shapes.
- **Mid-Point Evaluation:** Run multi-seed (`42`, `52`, `62`) experiments on unified backbones with dual-track (natural + balanced test) evaluation ahead of the Jan 2027 mid-point presentation.
