# Final Year Project — Long-tailed Dialogue Emotion Recognition

HKBU COMP4928 | Three-class text emotion recognition (Happy, Neutral, Unhappy).

The active baseline is a three-class adaptation of CD-ERC (Pereira et al., WASSA 2023), using RoBERTa-base and natural class distributions. The comparison isolates the effect of adding three preceding utterances versus target-only classification.

## Active structure

- `run_cderc_baseline.py`: command-line entry point.
- `src/lt_mer/cderc.py`: raw dialogue history, input packing, training, checkpoint selection, evaluation, and result aggregation.
- `src/lt_mer/datasets.py`, `metrics.py`, `config.py`: shared data loading, evaluation, and paths.
- `docs/CDERC_BASELINE.md`: exact protocol, provenance and results.
- `outputs/phase1_cderc_baseline_fast64/`: completed seed-42 runs, manifests, histories, summary and best checkpoints.
- `datasets/`: original data; `experiments/models/`: local pretrained weights (not tracked in Git).
- `COMP4928_src_2026-11.zip` and `SNAPSHOT.md`: historical first-progress submission, not part of the active implementation.

## Run (PowerShell)

Tested with Python 3.11, torch 2.9.1+cu128, transformers 5.24.1 and an RTX 4060 Laptop GPU.

Place RoBERTa-base weights/tokenizer in `experiments/models/roberta-base/` and extract DailyDialog and EmoWOZ under `datasets/` as described in `datasets/README.md`.

```powershell
.\.venv\Scripts\python.exe -u run_cderc_baseline.py --audit-only
.\.venv\Scripts\python.exe -u run_cderc_baseline.py --seeds 42 52 62
```

The default protocol matches the completed batch-64 runs. Existing completed configurations are skipped, so the second command fills the remaining eight dataset/context/seed combinations. For a different experiment, use a new `--output` directory; incompatible configurations are rejected. See the protocol document for details.

## Seed-42 test results (%)

| Dataset | Previous turns | Natural Macro-F1 | Natural Unhappy-F1 | Balanced Macro-F1 | Balanced Unhappy-F1 |
|---|---:|---:|---:|---:|---:|
| DailyDialog | 0 | 65.35 | 42.44 | 62.44 | 51.46 |
| DailyDialog | 3 | 66.92 | 44.95 | 66.10 | 55.68 |
| EmoWOZ | 0 | 79.07 | 55.00 | 75.57 | 61.99 |
| EmoWOZ | 3 | 85.62 | 72.71 | 84.90 | 81.69 |

These are single-seed observations, not multi-seed means. Balanced test is a fixed 250-per-class subset of the natural test, not a separate training distribution.
