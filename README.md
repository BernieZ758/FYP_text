# Long-Tailed Multimodal Emotion Recognition (LT-MER)

**HKBU Department of Computer Science · AI Concentration (Research Project — First Progress Source Code)**  
**Focus:** Mitigating `Unhappy` minority-class degradation in imbalanced text and multimodal emotion recognition, building on Prof. Yiu-ming Cheung's long-tailed learning methods.

---

## 1. Motivation & Problem Statement

In real-world affective computing applications—such as restaurant/service review analysis (where positive-review inflation makes negative reviews carry higher diagnostic value) and clinical patient monitoring (where undetected negative emotion poses severe risk)—class distributions are **naturally long-tailed** with `Unhappy` as the rare minority class.

Standard emotion recognition pipelines trained with Cross-Entropy (`CE`) suffer severe recall and F1 collapse on the `Unhappy` tail class. Following supervisor group-meeting feedback (*"The existing emotion estimation methods were investigated. It is found that their performance is significantly degraded when the number of samples across the classes is quite imbalanced. It is suggested that the next step is to focus on the imbalanced datasets."*), this repository builds an end-to-end research testbed to:
1. Quantify `Unhappy` degradation under both natural and controlled imbalance ratios (`IR` up to `50:1`);
2. Benchmark Prof. Cheung's long-tailed learning family (`FBL`, `KPS+GA`, `GCL`, `H2T`) against classical imbalanced baselines (`CE`, `CB-Focal`, `Logit Adjustment`);
3. Explore domain-tailored innovations: **Valence-Guided & Salience-Protected H2T (`VG-H2T`)** and **Modality-Reliability Gated Cross-Modal Fusion** (`Text + Visual + Audio`).

---

## 2. Repository Structure

```text
Final Year Project/
├── run_experiments.py              # CLI for single-modality text & controlled IR experiments
├── run_multimodal.py               # CLI for MELD trimodal ablation & 9-method comparison
├── requirements.txt                # Exact tested CUDA Python 3.11 dependencies
├── src/lt_mer/
│   ├── config.py                   # Unified configuration (RTX 4060 fp16 & DGX Spark bf16-ready)
│   ├── datasets.py                 # Standardized 3-class loaders (Happy/Neutral/Unhappy) & IR controller
│   ├── models.py                   # Fine-tunable TextEmotionModel & GatedMultimodalEmotionModel
│   ├── losses.py                   # CE, CB-Focal, Logit Adj., FBL, KPS+GA, GCL, H2T & VG-H2T
│   ├── trainer.py                  # Two-stage training engine with shared Stage-1 caching
│   ├── multimodal.py               # Aligned Text (MiniLM) + Visual (R3D-18) + Audio (128-d Prosody) loader
│   ├── metrics.py                  # Per-class Recall/Prec/F1, Macro-F1, UAR, G-Mean & Confusion Matrix
│   └── visualize.py                # Zero-dependency SVG comparison & IR degradation curve plots
├── datasets/                       # Local benchmarks (MVSA-Multiple, MELD, EComReviews-BD, EmoWOZ, DailyDialog)
├── experiments/                    # Legacy baseline scripts & local model weights (all-MiniLM-L6-v2, r3d_18)
└── outputs/
    ├── first_progress_1130/        # Single-seed exploration CSVs, JSON logs, SVG charts & report
    └── first_progress_1130_ircurve/# MVSA controlled IR degradation curve (IR=8.71 -> 20 -> 50)
```

---

## 3. Explored Methods

| Group | Method Key | Reference / Description |
| :--- | :--- | :--- |
| **Baselines** | `ce` | Standard Cross-Entropy on L2-normalized cosine classifier |
| | `cb_focal` | Class-Balanced Focal Loss (Cui et al., CVPR 2019) |
| | `logit_adj` | Logit Adjustment with training log-priors (Menon et al., ICLR 2021) |
| **Cheung Lab Family** | `fbl` | Feature-Balanced Loss with progressive frequency stimulus (Li, Cheung & Jiang, ICME 2022) |
| | `kps` | Key-Point-Sensitive Loss + Gradient Adjustment (Li, Cheung & Hu, IEEE TPAMI 2023) |
| | `gcl` | Gaussian Clouded Logit Adjustment (Li, Cheung & Lu, CVPR 2022 / IEEE TAI 2024) |
| | `ce_h2t` | Stage-1 `CE` + Stage-2 Head-to-Tail feature fusion retraining (Li et al. incl. Cheung, AAAI 2024) |
| **Proposed Explorations** | `gcl_h2t` | Two-stage synergy: Stage-1 `GCL` margin shaping + Stage-2 vanilla `H2T` retraining |
| | `gcl_vgh2t` | **Ours (`GCL + VG-H2T`)**: Stage-1 `GCL` + Stage-2 **Valence-Guided `H2T`** (85% semantic $k$-NN `Neutral` donors to avoid opposite-valence corruption, top-40% affective salience dimension locking, and prototype margin gating) |

> **Implementation Note:** `FBL`, `KPS+GA`, `GCL`, and `H2T` are adapted to the L2-normalized cosine-classifier text/multimodal pipeline; they are not verbatim reproductions of the original image-classification implementations.

---

## 4. First-Progress Exploration Highlights (`seed=42`, RTX 4060 Laptop GPU)

All metrics below are reported on held-out test splits (`Unhappy Recall / Unhappy F1 / Macro-F1` in `%`).

### A. Natural Imbalance Text Benchmarks (End-to-End Fine-Tuned `all-MiniLM-L6-v2`, top 4 layers)

| Dataset (Train `IR`) | `CE` (Baseline) | `Logit Adj.` | `KPS+GA` (Cheung'23) | `GCL` (Cheung'22) | `H2T` (Cheung'24) | `Ours (GCL+VG-H2T)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MVSA-Multiple** (`IR=8.71`) | 37.98 / 42.79 / 53.46 | 66.67 / 46.99 / 55.64 | 48.84 / 45.82 / 56.54 | 54.26 / 45.02 / 55.77 | 37.98 / 42.79 / 53.46 | **60.47 / 48.90 / 56.93** |
| **MELD Text** (`IR=6.90`) | 23.08 / 31.58 / 61.73 | **56.73 / 42.22** / 63.97 | 37.02 / 38.60 / 64.22 | 47.60 / 42.04 / 64.58 | 38.94 / 40.30 / **64.65** | 39.90 / 40.00 / 64.57 |
| **EComReviews-BD** (`IR=4.44`) | 65.58 / 66.45 / 65.88 | **76.95 / 68.80** / 65.92 | 69.48 / 66.46 / 65.91 | 75.32 / 67.34 / 65.98 | 63.96 / 65.67 / **66.17** | 75.32 / 67.34 / 66.06 |
| **EmoWOZ-MultiWOZ** (`IR=21.74`) | 46.38 / 55.98 / 80.79 | 75.36 / 45.81 / 76.09 | **63.29 / 62.53 / 82.83** | 69.57 / 56.58 / 80.57 | 46.38 / 55.98 / 80.79 | 69.57 / 56.58 / 80.57 |

### B. Controlled Imbalance Degradation Stress Test (`MVSA-Multiple`)

| Train `IR` | `CE` (`Rec / F1 / Macro-F1`) | `Logit Adj.` (`Rec / F1 / Macro-F1`) | `GCL` (`Rec / F1 / Macro-F1`) | `Ours (GCL+VG-H2T)` (`Rec / F1 / Macro-F1`) |
| :---: | :---: | :---: | :---: | :---: |
| **8.71** (Natural) | 37.98 / 42.79 / 53.46 | 66.67 / 46.99 / 55.64 | 54.26 / 45.02 / 55.77 | **60.47 / 48.90 / 56.93** |
| **19.99** | 18.60 / 28.92 / 49.05 | 65.12 / 43.30 / 53.24 | **55.81 / 46.30 / 55.76** | **55.81 / 46.30 / 55.76** |
| **50.03** | **7.75 / 14.08 / 44.49** | 53.49 / **44.23** / 55.27 | 31.78 / 39.61 / 54.99 | 47.29 / 43.88 / **55.30** |

### C. MELD Multimodal Ablation & Gated Fusion (`Text + Visual + Audio`, Train `IR=6.90`)

- **Modality Ablation (`CE` $\rightarrow$ `GCL+VG-H2T`)**:
  - `Visual-only` (`R3D-18`): `10.10 / 12.80 / 35.95` $\rightarrow$ `12.98 / 14.40 / 37.95`
  - `Audio-only` (`128-d Prosody`): `0.00 / 0.00 / 32.74` (total tail collapse under `CE`) $\rightarrow$ `22.12 / 18.85 / 37.12`
  - `Text-only` (frozen adapter): `17.31 / 22.57 / 47.67` $\rightarrow$ `30.29 / 32.73 / 53.28`
  - `Text+Visual+Audio (Concat, no gate)`: `16.35 / 23.29 / 48.35` $\rightarrow$ `27.40 / 30.56 / 51.67` (naive concatenation degrades `Text-only`)
  - **`Text+Visual+Audio (Gated Fusion)`**: `28.37 / 31.89 / 51.33` $\rightarrow$ **`40.87 / 37.61 / 53.84`** (highest across all modality settings)
- **Learned Modality Gates**: Under `GCL`, the gating network automatically downweights noisy action-pretrained visual features (`0.2734` $\rightarrow$ `0.2195`) while elevating dialogue text (`0.4952`) and acoustic prosody (`0.2544` $\rightarrow$ `0.2853`; `0.2892` on `Unhappy`).

Visual charts and detailed logs are stored in [`outputs/first_progress_1130/`](outputs/first_progress_1130/) and [`outputs/first_progress_1130_ircurve/`](outputs/first_progress_1130_ircurve/). See [`outputs/first_progress_1130/1130_阶段探索实验报告.md`](outputs/first_progress_1130/1130_阶段探索实验报告.md) for the detailed Chinese analysis.

---

## 5. Environment & Data Setup

### 5.1 Python, CUDA & Dependencies

Tested on **Python 3.11.4** with **CUDA 12.8** (NVIDIA GeForce RTX 4060 Laptop GPU):

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 5.2 Pretrained Model Weights (Offline Loading)

`src/lt_mer/models.py` loads the text backbone with `local_files_only=True`, and `src/lt_mer/config.py` expects pretrained weights at the paths below:

- **Text Backbone (`sentence-transformers/all-MiniLM-L6-v2`):** Download from Hugging Face (`https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2`) into:
  ```text
  experiments/models/all-MiniLM-L6-v2/
  ```
- **Visual Backbone (`r3d_18-b3b3357e.pth`, required only for `run_multimodal.py`):** Download the standard torchvision `r3d_18` Kinetics-400 checkpoint into:
  ```text
  experiments/models/r3d_18-b3b3357e.pth
  ```

### 5.3 Datasets

Raw/preprocessed datasets are excluded from the source snapshot. See [`datasets/README.md`](datasets/README.md) for original download sources and checksums, and place files in the expected structure below:

```text
datasets/
├── MVSA-Multiple/CLMLF/{train,dev,test}.json
├── EComReviews-BD/Product_Reviews_ENGLISH.xlsx
├── EmoWOZ/{data-split.json,emowoz-multiwoz.json,emowoz-dialmage.json}
├── DailyDialog/
│   ├── {train,validation,test}/dialogues_{text,emotion,act}_*.txt
│   └── dialogues_{text,emotion,act,topic}.txt
└── MELD/
    ├── {train,dev,test}_sent_emo.csv
    └── three-class-clips/{train,dev,test}/dia*_utt*.mp4
```

### 5.4 Minimal Verification Command

After placing datasets, run a fast CPU dataset audit to verify paths and splits:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --dataset mvsa --audit-only
```

---

## 6. Reproduction Commands

### Fixed-size text imbalance curves

Place the [RoBERTa-base checkpoint and tokenizer files](https://huggingface.co/FacebookAI/roberta-base/tree/main) in `experiments/models/roberta-base/`. The runner uses CUDA for frozen, mean-pooled target-utterance representations and trains only a cosine head with cross-entropy.

```powershell
python -B run_controlled_text.py --audit-only --output outputs/controlled_text_audit
python -B run_controlled_text.py --output outputs/controlled_text_roberta
```

Each dataset has five conditions with 4,800 distinct training items per condition and seeds 42, 52, and 62. The sampled Unhappy sets are nested within each seed. EmoWOZ sampling preserves source proportions within classes up to rounding. The fixed balanced test uses 250 items per class; the natural test evaluates all retained test items. The runner writes sample IDs, per-seed scores and confusion matrices, and means and standard deviations.

DailyDialog matches dialogues after aligning labeled turns, applying Unicode NFKC normalization and casefolding, deleting characters in Unicode punctuation categories, and collapsing whitespace. The split priority is test, development, then training. Within the highest-priority split for a dialogue, keep one copy when the raw emotion labels agree and discard the group when they conflict. EmoWOZ deduplicates official dialogue IDs within each source using the same priority and excludes empty target sentences.

### Natural long-tail comparison

```powershell
python -B run_natural_text.py --output outputs/natural_roberta
python -B run_natural_text.py --controlled-check --output outputs/controlled_text_top4
python -B run_natural_text.py --datasets meld_video --output outputs/natural_meld_video
```

The text comparison fine-tunes four RoBERTa layers for three epochs with an effective batch size of 32. CE, training-time logit adjustment, and the KPS+GA text adaptation are trained independently. The CE checkpoint also initializes the random oversampling, H2T, VG-H2T, and VG-H2T without gating branches. These branches use the same optimizer, augmentation budget, and unweighted cross-entropy without the legacy anchor penalty. Checkpoints are selected on natural development macro-F1, including the initial head for Stage 2; epoch 0 records an unchanged head. The controlled check uses three fixed epochs and verifies IR 1 and 19.5 without development-based checkpoint selection. MELD uses frozen R3D-18 video features and Joy/Neutral/Sadness labels.

The runner appends per-seed results to `runs.jsonl` and updates `summary.csv` after each completed configuration. Use `--resume` with the same command and output path after an interrupted run.

Using the project's `.venv` Python (`Python 3.11 + CUDA 12.8`):

```powershell
# 1. Text benchmarks (single-seed fast exploration)
.\.venv\Scripts\python.exe run_experiments.py --dataset mvsa --seeds 42 --epochs 4 --tag first_progress_1130
.\.venv\Scripts\python.exe run_experiments.py --dataset ecomreviews --seeds 42 --epochs 4 --tag first_progress_1130
.\.venv\Scripts\python.exe run_experiments.py --dataset meld --seeds 42 --epochs 4 --tag first_progress_1130
.\.venv\Scripts\python.exe run_experiments.py --dataset emowoz_multiwoz --seeds 42 --epochs 3 --batch-size 128 --tag first_progress_1130
.\.venv\Scripts\python.exe run_experiments.py --dataset dailydialog --seeds 42 --epochs 3 --batch-size 128 --tag dailydialog_pilot

# 2. Controlled Imbalance Ratio (IR) degradation curve
.\.venv\Scripts\python.exe run_experiments.py --dataset mvsa --imbalance-ratios 0.0 20.0 50.0 --methods ce logit_adj gcl gcl_h2t gcl_vgh2t --seeds 42 --epochs 4 --tag first_progress_1130_ircurve

# 3. MELD Trimodal (Text + Visual + Audio) ablation & 9-method comparison
.\.venv\Scripts\python.exe run_multimodal.py --seeds 42 --tag first_progress_1130
```
