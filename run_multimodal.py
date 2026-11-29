"""Multimodal MELD exploration CLI: modality ablation + 9-method long-tail comparison."""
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
from lt_mer.multimodal import load_meld_multimodal_features
from lt_mer.trainer import ALL_METHODS, run_all_methods_multimodal, train_and_evaluate_multimodal
from lt_mer.visualize import METHOD_LABELS, render_method_comparison_svg


def _subset_modalities(
    feature_splits: dict,
    modalities: tuple[str, ...],
) -> dict:
    return {
        split: ({m: mods[m] for m in modalities if m in mods}, labels)
        for split, (mods, labels) in feature_splits.items()
    }


def _aggregate_records(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["modality"], r["method"])].append(r)

    summary = []
    for (mod, method), rows in grouped.items():
        def avg(k):
            return mean(float(x["test"][k]) for x in rows)

        def sd(k):
            return stdev(float(x["test"][k]) for x in rows) if len(rows) > 1 else 0.0

        summary.append({
            "dataset": rows[0]["dataset"],
            "modality": mod,
            "imbalance_ratio": rows[0]["imbalance_ratio"],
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
    parser = argparse.ArgumentParser(description="Run LT-MER MELD Multimodal Exploration")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--methods", nargs="+", choices=list(ALL_METHODS), default=list(ALL_METHODS))
    parser.add_argument("--tag", type=str, default="first_progress_1130")
    args = parser.parse_args()

    out_dir = OUTPUTS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        dataset="meld",
        modality="multimodal",
        imbalance_ratio=6.9,
        epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=1e-3,
        dropout=0.25,
        seeds=tuple(args.seeds),
    )

    feature_splits = load_meld_multimodal_features(cfg)
    avail_mods = tuple(feature_splits["train"][0].keys())
    print(f"\n=== MELD Multimodal Loaded | Modalities={avail_mods} ===")

    # Part 1: Modality & Gating Ablation (CE vs Ours GCL+VG-H2T)
    ablation_configs: list[tuple[tuple[str, ...], bool]] = [
        (("visual",), False),
    ]
    if "audio" in avail_mods:
        ablation_configs.append((("audio",), False))
    ablation_configs.extend([
        (("text",), False),
        (("text", "visual"), True),
    ])
    if "audio" in avail_mods:
        ablation_configs.append((("text", "visual", "audio"), False))
        ablation_configs.append((("text", "visual", "audio"), True))

    print("\n--- Part 1: Modality & Gating Ablation (CE vs GCL+VG-H2T) ---")
    ablation_records = []
    for mod_tuple, use_gating in ablation_configs:
        sub = _subset_modalities(feature_splits, mod_tuple)
        for method in ("ce", "gcl_vgh2t"):
            for seed in cfg.seeds:
                res = train_and_evaluate_multimodal(sub, method=method, cfg=cfg, seed=seed, use_gating=use_gating)
                ablation_records.append(res)
                t = res["test"]
                print(
                    f"  [{res['modality']:26s} | {method:10s}] "
                    f"Unhappy Rec={t['unhappy_recall']*100:5.2f}%  "
                    f"Prec={t['unhappy_precision']*100:5.2f}%  "
                    f"F1={t['unhappy_f1']*100:5.2f}%  "
                    f"Macro-F1={t['macro_f1']*100:5.2f}%  "
                    f"G-Mean={t['g_mean']*100:5.2f}%",
                    flush=True,
                )

    ablation_summary = _aggregate_records(ablation_records)
    ablation_csv = out_dir / "meld_multimodal_ablation.csv"
    with ablation_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_summary[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_summary)

    # Part 2: Full 9-method comparison on Gated Multimodal Fusion
    print(f"\n--- Part 2: 9-Method Comparison on Gated { '+'.join(avail_mods) } Fusion ---")
    full_records = run_all_methods_multimodal(
        feature_splits,
        methods=args.methods,
        cfg=cfg,
        seeds=cfg.seeds,
        use_gating=True,
    )

    runs_json = out_dir / "meld_multimodal_runs.json"
    runs_json.write_text(
        json.dumps({"ablation": ablation_records, "full_comparison": full_records}, indent=2),
        encoding="utf-8",
    )

    full_summary = _aggregate_records(full_records)
    summary_csv = out_dir / "meld_multimodal_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(full_summary[0].keys()))
        writer.writeheader()
        writer.writerows(full_summary)

    render_method_comparison_svg(
        summary_rows=full_summary,
        title=f"MELD Multimodal ({'+'.join(avail_mods)}, Train IR=6.9) — Tail Sadness/Unhappy Comparison",
        out_path=out_dir / "meld_multimodal_comparison.svg",
    )

    for rec in full_records:
        if rec["method"] in {"ce", "gcl", "gcl_vgh2t"} and rec.get("modality_gates"):
            print(f"\nLearned Modality Gates ({rec['method']}):", json.dumps(rec["modality_gates"]))

    print(f"\nSaved multimodal outputs to {out_dir}")


if __name__ == "__main__":
    main()
