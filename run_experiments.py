"""Main CLI entry point for LT-MER Stage-1 & Stage-2 text experiments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lt_mer.config import OUTPUTS_DIR, TrainConfig
from lt_mer.datasets import DATASET_LOADERS, apply_controlled_imbalance, summarize_split_counts
from lt_mer.trainer import ALL_METHODS, run_all_methods_text, tokenize_splits
from lt_mer.visualize import METHOD_LABELS, render_ir_curve_svg, render_method_comparison_svg


def aggregate_results(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["dataset"], r["imbalance_ratio"], r["method"])].append(r)

    summary = []
    for (ds, ir, method), rows in grouped.items():
        def avg(k):
            return mean(float(x["test"][k]) for x in rows)

        def sd(k):
            return stdev(float(x["test"][k]) for x in rows) if len(rows) > 1 else 0.0

        summary.append({
            "dataset": ds,
            "imbalance_ratio": ir,
            "train_counts": rows[0]["train_counts"],
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "n_seeds": len(rows),
            "unhappy_recall": round(avg("unhappy_recall"), 6),
            "unhappy_recall_std": round(sd("unhappy_recall"), 6),
            "unhappy_precision": round(avg("unhappy_precision"), 6),
            "unhappy_f1": round(avg("unhappy_f1"), 6),
            "unhappy_f1_std": round(sd("unhappy_f1"), 6),
            "macro_f1": round(avg("macro_f1"), 6),
            "macro_f1_std": round(sd("macro_f1"), 6),
            "balanced_acc": round(avg("balanced_acc"), 6),
            "g_mean": round(avg("g_mean"), 6),
            "avg_seconds": round(mean(float(x["seconds"]) for x in rows), 2),
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LT-MER Long-Tailed Emotion Experiments")
    parser.add_argument("--dataset", choices=list(DATASET_LOADERS), default="mvsa")
    parser.add_argument("--imbalance-ratios", type=float, nargs="+", default=[0.0])
    parser.add_argument("--methods", nargs="+", choices=list(ALL_METHODS), default=list(ALL_METHODS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--unfreeze-layers", type=int, default=4)
    parser.add_argument("--tag", type=str, default="first_progress_1130")
    parser.add_argument("--audit-only", action="store_true", help="Only inspect dataset statistics on CPU")
    args = parser.parse_args()

    raw_splits = DATASET_LOADERS[args.dataset]()
    natural_stats = summarize_split_counts(raw_splits)
    print(f"\n=== Dataset Audit: {args.dataset} ===")
    print(json.dumps(natural_stats, indent=2))
    if args.audit_only:
        return

    out_dir = OUTPUTS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    for ir in args.imbalance_ratios:
        splits = {
            "train": apply_controlled_imbalance(raw_splits["train"], target_ir=ir, seed=42),
            "dev": raw_splits["dev"],
            "test": raw_splits["test"],
        }
        cur_stats = summarize_split_counts(splits)
        actual_ir = cur_stats["train"]["imbalance_ratio"]
        print(f"\n--- Running {args.dataset} | Target IR={ir} (Actual Train IR={actual_ir}) ---")
        print("Train counts:", cur_stats["train"]["counts"])

        cfg = TrainConfig(
            dataset=args.dataset,
            imbalance_ratio=actual_ir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            unfreeze_layers=args.unfreeze_layers,
            seeds=tuple(args.seeds),
        )
        tokenized = tokenize_splits(splits, cfg.text_backbone, max_length=cfg.max_length)
        records = run_all_methods_text(tokenized, methods=args.methods, cfg=cfg, seeds=cfg.seeds)
        all_records.extend(records)

    raw_json = out_dir / f"{args.dataset}_runs.json"
    raw_json.write_text(json.dumps(all_records, indent=2), encoding="utf-8")

    summary = aggregate_results(all_records)
    csv_path = out_dir / f"{args.dataset}_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    # Render SVG bar chart per IR setting
    by_ir = defaultdict(list)
    for row in summary:
        by_ir[row["imbalance_ratio"]].append(row)
    for actual_ir, rows in by_ir.items():
        svg_path = out_dir / f"{args.dataset}_ir{actual_ir:g}_comparison.svg"
        render_method_comparison_svg(
            summary_rows=rows,
            title=f"{args.dataset} (Train IR={actual_ir:g}) — Tail Unhappy & Overall Comparison",
            out_path=svg_path,
        )

    # Render degradation curve across multiple IR settings if applicable
    if len(by_ir) > 1:
        ir_points = sorted(by_ir.keys())
        for metric_key, metric_label, fname in (
            ("unhappy_recall", "Unhappy Recall (%)", f"{args.dataset}_ir_recall_curve.svg"),
            ("unhappy_f1", "Unhappy F1 (%)", f"{args.dataset}_ir_f1_curve.svg"),
        ):
            series = {}
            for method in args.methods:
                vals = []
                for ir_pt in ir_points:
                    match = next((r for r in by_ir[ir_pt] if r["method"] == method), None)
                    if match is not None:
                        vals.append(float(match[metric_key]))
                if len(vals) == len(ir_points):
                    series[method] = vals
            if series:
                render_ir_curve_svg(
                    ir_points=ir_points,
                    series=series,
                    metric_label=metric_label,
                    title=f"{args.dataset}: {metric_label} Across Escalating Imbalance Ratios",
                    out_path=out_dir / fname,
                )

    print(f"\nSaved detailed logs to {raw_json} and summary to {csv_path}")


if __name__ == "__main__":
    main()
