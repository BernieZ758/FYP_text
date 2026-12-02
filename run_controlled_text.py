"""Fixed-size CE experiment using cached, frozen text representations."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lt_mer.datasets import load_dailydialog, load_emowoz


COUNTS = ((1600, 1600, 1600), (2160, 2160, 480), (2280, 2280, 240), (2340, 2340, 120), (2376, 2376, 48))
LOADERS = {
    "dailydialog": lambda: load_dailydialog(deduplicate_dialogues=True),
    "emowoz": lambda: load_emowoz(target_only=True),
}
METRICS = ("unhappy_f1", "unhappy_recall", "unhappy_precision", "macro_f1", "balanced_acc")


def select_indices(rows, counts, seed, stratified=False):
    rng = random.Random(seed)
    pools = {}
    for label in range(3):
        groups = {}
        for index, row in enumerate(rows):
            if row.label == label:
                source = row.sample_id.split(":", 1)[0] if stratified else ""
                groups.setdefault(source, []).append(index)
        pools[label] = [pool for _, pool in sorted(groups.items())]
        for pool in pools[label]:
            rng.shuffle(pool)

    for condition in counts:
        selected = []
        for label, count in enumerate(condition):
            groups = pools[label]
            available = sum(map(len, groups))
            if count > available or not groups or len(groups) > 2:
                raise ValueError(f"Cannot draw {count} items for label {label} from {list(map(len, groups))}")
            first = count if len(groups) == 1 else round(count * len(groups[0]) / available)
            selected.extend(groups[0][:first])
            if len(groups) == 2:
                selected.extend(groups[1][:count - first])
        yield selected


def prepare(name, seeds):
    splits = LOADERS[name]()
    for split, rows in splits.items():
        if len({row.sample_id for row in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs in {name} {split}")
    train, test = splits["train"], splits["test"]
    balanced, = select_indices(test, [(250, 250, 250)], seed=831, stratified=name == "emowoz")
    subsets = {
        seed: list(select_indices(train, COUNTS, seed, stratified=name == "emowoz"))
        for seed in seeds
    }
    for conditions in subsets.values():
        previous_tail = None
        for indices, expected in zip(conditions, COUNTS, strict=True):
            actual = Counter(train[i].label for i in indices)
            if tuple(actual[i] for i in range(3)) != expected or len(indices) != len(set(indices)):
                raise ValueError(f"Invalid sample for {name}: {actual}")
            tail = {i for i in indices if train[i].label == 2}
            if previous_tail is not None and not tail <= previous_tail:
                raise ValueError(f"Non-nested Unhappy subset for {name}")
            previous_tail = tail
    histograms = {split: Counter(row.label for row in rows) for split, rows in splits.items()}
    counts = {split: [histogram[label] for label in range(3)] for split, histogram in histograms.items()}
    manifest = {
        "class_order": ["happy", "neutral", "unhappy"],
        "natural_counts": counts,
        "natural_test": [row.sample_id for row in test],
        "balanced_test": [test[i].sample_id for i in balanced],
        "train_conditions": [
            {"seed": seed, "counts": sizes, "ir": max(sizes[:2]) / sizes[2],
             "sample_ids": [train[i].sample_id for i in indices]}
            for seed, conditions in subsets.items()
            for sizes, indices in zip(COUNTS, conditions, strict=True)
        ],
    }
    return splits, subsets, balanced, manifest


def encode(splits, backbone, batch_size, cache, name):
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer

    # Hash weights and tokenizer files so replacing a local checkpoint invalidates this cache.
    model_digest = hashlib.sha256()
    for path in sorted(p for p in backbone.iterdir() if p.is_file()):
        model_digest.update(path.name.encode())
        with path.open("rb") as stream:
            model_digest.update(hashlib.file_digest(stream, "sha256").digest())
    identity = model_digest.copy()
    for split in ("train", "test"):
        identity.update(split.encode())
        for row in splits[split]:
            identity.update(json.dumps([row.sample_id, row.text, row.label], ensure_ascii=False).encode())
    path = cache / f"{name}-{backbone.name}-mean128-v1-{identity.hexdigest()[:16]}.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    model = AutoModel.from_pretrained(backbone, local_files_only=True).cuda().eval()
    data = {}
    with torch.inference_mode():
        for split in ("train", "test"):
            rows = splits[split]
            features = torch.empty((len(rows), model.config.hidden_size))
            # Bucketing reduces padding while preserving sample-index alignment.
            order = sorted(range(len(rows)), key=lambda i: len(rows[i].text))
            for step, offset in enumerate(range(0, len(order), batch_size)):
                indices = order[offset:offset + batch_size]
                batch = tokenizer([rows[i].text for i in indices], padding=True, truncation=True,
                                  max_length=128, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    hidden = model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                features[indices] = F.normalize(pooled).cpu()
                if step % 100 == 0:
                    print(f"{name} {split}: encoded {offset + len(indices)}/{len(rows)}", flush=True)
            data[split] = (features, torch.tensor([row.label for row in rows]))
    cache.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    torch.save(data, temporary)
    temporary.replace(path)
    return data


def fit_and_score(data, indices, balanced, seed, epochs):
    import torch
    from torch.nn import functional as F
    from lt_mer.models import CosineClassifier
    from lt_mer.metrics import compute_metrics

    torch.manual_seed(seed)
    features, labels = data["train"]
    x, y = features[indices], labels[indices]
    head = CosineClassifier(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    for _ in range(epochs):
        for selection in torch.randperm(len(x), device="cuda").split(512):
            loss = F.cross_entropy(30 * head(x[selection]), y[selection])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        test_x, test_y = data["test"]
        logits = head(test_x)
        return {
            "balanced": compute_metrics(logits[balanced], test_y[balanced]),
            "natural": compute_metrics(logits, test_y),
        }


def save_summary(records, path):
    grouped = {}
    for row in records:
        grouped.setdefault((row["dataset"], row["ir"], row["test"]), []).append(row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        columns = ["dataset", "ir", "test", "seeds", *(f"{m}_{s}" for m in METRICS for s in ("mean", "sd"))]
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for (dataset, ir, test), rows in sorted(grouped.items()):
            result = dict(dataset=dataset, ir=ir, test=test, seeds=len(rows))
            for metric in METRICS:
                values = [row[metric] for row in rows]
                result[f"{metric}_mean"] = mean(values)
                result[f"{metric}_sd"] = stdev(values) if len(values) > 1 else ""
            writer.writerow(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=LOADERS, default=list(LOADERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    parser.add_argument("--backbone", type=Path, default=ROOT / "experiments/models/roberta-base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or len(args.datasets) != len(set(args.datasets)):
        parser.error("Provide distinct seeds and datasets")
    if args.encode_batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if not args.audit_only:
        if not (args.backbone / "config.json").is_file():
            parser.error(f"Local checkpoint missing: {args.backbone}")
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is required")

    args.output.mkdir(parents=True, exist_ok=False)
    specification = {"backbone": str(args.backbone.resolve()), "seeds": args.seeds, "epochs": args.epochs,
                     "train_batch": 512, "learning_rate": 0.002, "logit_scale": 30, "max_length": 128}
    (args.output / "config.json").write_text(json.dumps(specification, indent=2), encoding="utf-8")
    records = []
    with (args.output / "runs.jsonl").open("w", encoding="utf-8") as stream:
        for name in args.datasets:
            splits, subsets, balanced, manifest = prepare(name, args.seeds)
            (args.output / f"{name}_samples.json").write_text(json.dumps(manifest), encoding="utf-8")
            print(name, manifest["natural_counts"], flush=True)
            if args.audit_only:
                continue
            data = encode(splits, args.backbone, args.encode_batch_size, ROOT / "outputs/cache", name)
            data = {split: (x.cuda(), y.cuda()) for split, (x, y) in data.items()}
            for seed, conditions in subsets.items():
                for counts, indices in zip(COUNTS, conditions, strict=True):
                    ir = max(counts[:2]) / counts[2]
                    for test, metrics in fit_and_score(data, indices, balanced, seed, args.epochs).items():
                        row = dict(dataset=name, ir=ir, seed=seed, test=test, counts=counts, **metrics)
                        stream.write(json.dumps(row) + "\n")
                        records.append(row)
                    stream.flush()
                    balanced_f1 = records[-2]["unhappy_f1"]
                    print(f"{name} seed={seed} IR={ir:g}: balanced Unhappy F1={balanced_f1:.4f}", flush=True)
            save_summary(records, args.output / "summary.csv")


if __name__ == "__main__":
    main()
