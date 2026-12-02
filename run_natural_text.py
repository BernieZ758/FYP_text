"""Run the natural long-tail comparison with a shared CE feature checkpoint."""
import argparse
from dataclasses import asdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import time

from run_controlled_text import COUNTS, LOADERS, METRICS, ROOT, prepare

STAGE2 = {
    "ce_random_oversampling": "oversampling",
    "ce_h2t": "h2t",
    "ce_vgh2t": "vgh2t",
    "ce_vgh2t_no_gate": "vgh2t_no_gate",
}
BASELINES = ("ce", "logit_adj", "kps")


def export_summary(rows, destination):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["method"]), []).append(row)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        columns = ["dataset", "method", "test_distribution", "seeds",
                   *(f"{metric}_{unit}" for metric in METRICS for unit in ("mean", "sd"))]
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for (dataset, method), runs in groups.items():
            for distribution in ("natural", "balanced"):
                scores = [run["test"].get("balanced_test") if distribution == "balanced" else run["test"]
                          for run in runs]
                if any(score is None for score in scores):
                    continue
                out = dict(dataset=dataset, method=method, test_distribution=distribution, seeds=len(runs))
                for metric in METRICS:
                    values = [score[metric] for score in scores]
                    out[f"{metric}_mean"] = mean(values)
                    out[f"{metric}_sd"] = stdev(values) if len(values) > 1 else ""
                writer.writerow(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=[*LOADERS, "meld_video"], default=list(LOADERS))
    parser.add_argument("--backbone", type=Path, default=ROOT / "experiments/models/roberta-base")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--controlled-check", action="store_true", help="Fine-tune CE at IR 1 and 19.5")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct datasets and seeds")
    if args.controlled_check and "meld_video" in args.datasets:
        parser.error("The controlled check requires text datasets")
    if any(name in LOADERS for name in args.datasets) and not (args.backbone / "config.json").is_file():
        parser.error(f"Missing local checkpoint: {args.backbone}")

    import torch
    from lt_mer.config import TrainConfig
    from lt_mer.datasets import load_meld
    from lt_mer.trainer import (
        _train_stage1_multimodal, _train_stage1_text, run_stage2_retraining, tokenize_splits,
    )

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    logs = args.output / "runs.jsonl"
    all_rows = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()] if logs.exists() else []
    completed = {(row["dataset"], row["seed"], row["method"]) for row in all_rows}

    def save_specification(path, content):
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(content):
            raise ValueError(f"Existing experiment protocol differs: {path}")
        if not path.exists():
            path.write_text(content, encoding="utf-8")

    def record(dataset, seed, method, s1, dev, test, elapsed, stage2=None):
        row = dict(dataset=dataset, seed=seed, method=method, train_counts=s1["class_counts"],
                   stage1_best_epoch=s1.get("best_epoch"), stage2=stage2,
                   seconds=round(elapsed, 2), dev=dev, test=test)
        with logs.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        completed.add((dataset, seed, method))
        all_rows.append(row)
        export_summary(all_rows, args.output / "summary.csv")
        print(f"{dataset} seed={seed} {method}: tail F1={test['unhappy_f1']:.4f}, "
              f"Macro-F1={test['macro_f1']:.4f}", flush=True)

    for name in args.datasets:
        video = name == "meld_video"
        cfg = TrainConfig(dataset=name, modality="visual" if video else "text",
                          text_backbone=str(args.backbone.resolve()), epochs=args.epochs,
                          batch_size=256 if video else 16, gradient_accumulation=1 if video else 2,
                          selection_metric="macro_f1", length_bucketing=not video, seeds=tuple(args.seeds))
        save_specification(args.output / f"{name}_config.json", json.dumps({
            **asdict(cfg), "target_class": "Sadness" if video else "Unhappy",
            "stage2_loss": "plain_cross_entropy", "stage2_effective_lr": 0.0005,
            **({"controlled_check": True} if args.controlled_check else {}),
        }, indent=2))

        balanced = None
        if video:
            from lt_mer.multimodal import _load_or_extract_meld_visual

            splits = load_meld()
            visual = _load_or_extract_meld_visual(splits, cfg.visual_backbone, device)
            labels = {split: torch.tensor([row.label for row in items]) for split, items in splits.items()}
            data = {split: ({"visual": features}, labels[split]) for split, features in visual.items()}
            manifest = {split: [row.sample_id for row in items] for split, items in splits.items()}
            baselines = ("ce", "logit_adj")
            augmentations = {key: STAGE2[key] for key in ("ce_h2t", "ce_vgh2t")}
        else:
            splits, subsets, balanced, manifest = prepare(name, args.seeds)
            if args.controlled_check:
                manifest["train_conditions"] = [row for row in manifest["train_conditions"]
                                                if row["ir"] in (1.0, 19.5)]
            else:
                manifest.pop("train_conditions")
            manifest["natural_train"] = [row.sample_id for row in splits["train"]]
            manifest["natural_dev"] = [row.sample_id for row in splits["dev"]]
            data = tokenize_splits(splits, cfg.text_backbone, cfg.max_length)
            labels = {split: values[2] for split, values in data.items()}
            baselines, augmentations = BASELINES, STAGE2
        save_specification(args.output / f"{name}_samples.json", json.dumps(manifest))

        if args.controlled_check:
            for seed, conditions in subsets.items():
                for sizes, indices in zip(COUNTS, conditions, strict=True):
                    ir = max(sizes[:2]) / sizes[2]
                    method = f"ce_ir_{ir:g}"
                    if ir not in (1.0, 19.5) or (name, seed, method) in completed:
                        continue
                    started = time.perf_counter()
                    subset = {**data, "train": tuple(column[indices] for column in data["train"])}
                    print(f"{name} seed={seed}: starting {method}", flush=True)
                    s1 = _train_stage1_text(subset, "ce", cfg, seed, extract_features=False,
                                            balanced_indices=balanced, select_on_dev=False)
                    record(name, seed, method, s1, s1["dev_metrics"], s1["test_metrics"],
                           time.perf_counter() - started)
            continue

        for seed in args.seeds:
            for loss in baselines:
                pending = {key: mode for key, mode in augmentations.items()
                           if loss == "ce" and (name, seed, key) not in completed}
                done = (name, seed, loss) in completed
                if done and not pending:
                    continue
                started = time.perf_counter()
                print(f"{name} seed={seed}: starting {loss}", flush=True)
                if video:
                    s1 = _train_stage1_multimodal(data, loss, cfg, seed, use_gating=False)
                else:
                    s1 = _train_stage1_text(data, loss, cfg, seed, extract_features=bool(pending),
                                            balanced_indices=balanced)
                if not done:
                    record(name, seed, loss, s1, s1["dev_metrics"], s1["test_metrics"], time.perf_counter() - started)
                if not pending:
                    continue
                train_feats, dev_feats, test_feats = (
                    (s1["tr_z"], s1["dev_z"], s1["test_z"]) if video else
                    (s1["train_feats"], s1["dev_feats"], s1["test_feats"])
                )
                for method, mode in pending.items():
                    started = time.perf_counter()
                    dev, test, meta = run_stage2_retraining(
                        train_feats, labels["train"], dev_feats, labels["dev"], test_feats, labels["test"],
                        s1["init_weight"], mode, cfg, seed, device, plain_ce=True, balanced_indices=balanced,
                    )
                    record(name, seed, method, s1, dev, test, time.perf_counter() - started, meta)


if __name__ == "__main__":
    main()
