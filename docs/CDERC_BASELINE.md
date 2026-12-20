# CD-ERC baseline: FYP three-class adaptation

Source: Pereira et al., WASSA 2023, https://aclanthology.org/2023.wassa-1.21/ ; official MIT repository https://github.com/patricia-pereira/cd-erc, commit `b5822218fcb8d29616a57584d32defcc85c4dc8b`. This project adapts the baseline in `src/lt_mer/cderc.py`, with `run_cderc_baseline.py` as the entry point.

## Completed protocol (batch 64)

- DailyDialog and EmoWOZ use cleaned three-class train/dev/test splits. Sample IDs, original distributions and fixed balanced test (250 per class, seed 831; EmoWOZ source-stratified) are recorded in the output manifests. History comes from the raw dialogue prior to label filtering, including system/unlabeled turns and excluded emotions. Only the target is supervised; future turns are excluded.
- Compare 0 and 3 preceding utterances. Target first, history in reverse chronological order, native CLS/SEP tokens, 256 tokens per utterance, 512 total (oldest context truncated first).
- RoBERTa-base, last-layer CLS, three-class linear classifier, unweighted categorical cross-entropy. Freeze encoder for epoch 1, then fine-tune every layer. Head LR 5e-5; top encoder LR 1e-5; layer-wise decay .95; AdamW (weight decay 0, eps 1e-6); cosine annealing (T_max=10); clip norm 1; 10 epochs maximum, patience 5. Select best checkpoint by natural validation Macro-F1.
- Effective batch size 64, randomized length bucketing, fused AdamW, padded-token budget 3072 per backward microbatch, FP16. One optimizer update per effective batch. Seeds 42/52/62 are planned; only seed 42 completed so far.
- The paper describes CE, while the released code uses one-hot BCEWithLogitsLoss. The adaptation follows categorical CE by default, retains optional BCE, and fixes source implementation issues identified during adaptation (omitted last encoder layer, skipped final target, truncation/list.extend). This is not byte-identical or a seven-class result reproduction.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -u run_cderc_baseline.py --audit-only
.\.venv\Scripts\python.exe -u run_cderc_baseline.py --seeds 42 52 62
```

Each run saves history.json, result.json and best.pt; summary.csv aggregates results. Completed runs skip on repeat; interrupted runs restart. The seed-42 data and checkpoint selection are unchanged by the integration. New protocol variants must use a separate output directory.

## Seed-42 results

| Dataset | Context | Natural Acc | Natural Macro-F1 | Natural Unhappy F1 | Natural Unhappy Recall | Balanced Macro-F1 | Balanced Unhappy F1 | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DailyDialog | 0 | 85.93 | 65.35 | 42.44 | 35.94 | 62.44 | 51.46 | 6 |
| DailyDialog | 3 | 85.67 | 66.92 | 44.95 | 41.99 | 66.10 | 55.68 | 5 |
| EmoWOZ | 0 | 89.03 | 79.07 | 55.00 | 49.31 | 75.57 | 61.99 | 8 |
| EmoWOZ | 3 | 91.60 | 85.62 | 72.71 | 67.92 | 84.90 | 81.69 | 8 |

All scores are percentages. These are single-seed estimates. In DailyDialog ctx=3, 159/281 unhappy test items are misclassified as Neutral; in EmoWOZ ctx=3, 214/720. The remaining minority-class errors motivate long-tail learning; further seeds are needed to establish the reliability of the context improvement.
