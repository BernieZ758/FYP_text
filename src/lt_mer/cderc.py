"""CD-ERC (WASSA 2023), FYP three-class paper-protocol adaptation."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean, stdev
import time

from .config import DATASETS_DIR, PROJECT_ROOT as ROOT
from .datasets import load_dailydialog, load_emowoz

LOADERS = {
    "dailydialog": lambda: load_dailydialog(deduplicate_dialogues=True),
    "emowoz": lambda: load_emowoz(target_only=True),
}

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

SOURCE_COMMIT = "b5822218fcb8d29616a57584d32defcc85c4dc8b"


def load_history(name, splits):
    """Recover history from raw dialogues, not the filtered list of labeled targets."""
    histories = {}
    if name == "dailydialog":
        for split, rows in splits.items():
            sub = "validation" if split == "dev" else split
            path = DATASETS_DIR / "DailyDialog" / sub / f"dialogues_{sub}.txt"
            dialogs = [line.rstrip("\r\n").split("__eou__") for line in
                       path.read_text(encoding="utf-8", errors="replace").splitlines()]
            for row in rows:
                _, _, d, i = row.sample_id.split("_")
                i = int(i)
                turns = dialogs[int(d)]
                assert turns[i].strip() == row.text, row.sample_id
                histories[row.sample_id] = [turns[j].strip() for j in range(i - 1, max(-1, i - 4), -1)]
    elif name == "emowoz":
        folder = DATASETS_DIR / "EmoWOZ"
        docs = {s: json.loads((folder / f"emowoz-{s}.json").read_text(encoding="utf-8-sig"))
                for s in ("dialmage", "multiwoz")}
        for rows in splits.values():
            for row in rows:
                source, dialog, i = row.sample_id.rsplit(":", 2)
                i = int(i)
                turns = docs[source][dialog]["log"]
                assert turns[i].get("text", "").strip() == row.text, row.sample_id
                histories[row.sample_id] = [turns[j].get("text", "").strip()
                                            for j in range(i - 1, max(-1, i - 4), -1)]
    else:
        raise ValueError(name)
    return histories


def load_data(name):
    splits = LOADERS[name]()
    histories = load_history(name, splits)
    balanced, = select_indices(splits["test"], [(250, 250, 250)], seed=831,
                               stratified=name == "emowoz")
    manifest = {"class_order": ["happy", "neutral", "unhappy"],
                "natural_counts": {s: [sum(r.label == k for r in rows) for k in range(3)]
                                   for s, rows in splits.items()},
                **{f"natural_{s}": [r.sample_id for r in rows] for s, rows in splits.items()},
                "balanced_test": [splits["test"][i].sample_id for i in balanced]}
    # Guard against changing the exact sample IDs of the completed CD-ERC protocol.
    previous = ROOT / "outputs/phase1_cderc_baseline_fast64" / f"{name}_samples.json"
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        for key, value in manifest.items():
            if key not in old or old[key] != value:
                raise ValueError(f"Previous manifest differs: {name}/{key}")
    return splits, histories, balanced, manifest


def pack(tokenizer, turns, max_length):
    """Current turn first, then recent-to-old history; real RoBERTa special tokens."""
    result = [tokenizer.cls_token_id]
    for ids in turns:
        result.extend(ids)
        result.append(tokenizer.sep_token_id)
    if len(result) > max_length:
        result = result[:max_length - 1] + [tokenizer.sep_token_id]
    return result


def tokenize(splits, histories, tokenizer, contexts, max_length):
    data = {n: {} for n in contexts}
    for split, rows in splits.items():
        # Encode raw texts once, using the source tokenizer's 256-token turn cap.
        texts = list(dict.fromkeys(t for row in rows for t in [row.text, *histories[row.sample_id]]))
        encoded = {}
        for start in range(0, len(texts), 1024):
            batch = texts[start:start + 1024]
            ids = tokenizer(batch, add_special_tokens=False, truncation=True,
                            max_length=256)["input_ids"]
            encoded.update(zip(batch, ids, strict=True))
        for n in contexts:
            data[n][split] = [(pack(tokenizer, [encoded[row.text], *[encoded[t] for t in
                                   histories[row.sample_id][:n]]], max_length), row.label) for row in rows]
        print(f"  tokenized {split}: {len(rows):,} examples, context={contexts}", flush=True)
    return data


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


class LengthBucketBatchSampler:
    """Randomized sortish batches; every example appears once per epoch."""
    def __init__(self, rows, batch_size, seed):
        self.lengths = [len(ids) for ids, _ in rows]
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = list(range(len(self.lengths)))
        self.rng.shuffle(order)
        width = self.batch_size * 64
        batches = []
        for start in range(0, len(order), width):
            block = sorted(order[start:start + width], key=self.lengths.__getitem__)
            batches.extend(block[i:i + self.batch_size] for i in range(0, len(block), self.batch_size))
        self.rng.shuffle(batches)
        yield from batches


def train(data, balanced, tokenizer, args, name, context, seed, run_dir):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoModel
    from .metrics import compute_metrics

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    amp = args.precision == "fp16"

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(str(args.backbone), local_files_only=True,
                                                    add_pooling_layer=False)
            self.head = nn.Linear(self.encoder.config.hidden_size, 3)

        def forward(self, input_ids, mask):
            return self.head(self.encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state[:, 0])

    def collate(batch):
        size = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), size), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(x)
        for i, (ids, _) in enumerate(batch):
            x[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = 1
        return x, mask, torch.tensor([y for _, y in batch])

    generator = torch.Generator().manual_seed(seed)
    loaders = {s: DataLoader(rows, batch_size=args.batch_size, shuffle=s == "train",
                             generator=generator if s == "train" else None,
                             collate_fn=collate, pin_memory=True) for s, rows in data.items()}
    if getattr(args, "length_bucketing", False):
        loaders["train"] = DataLoader(data["train"],
                                      batch_sampler=LengthBucketBatchSampler(data["train"], args.batch_size, seed),
                                      collate_fn=collate, pin_memory=True)
    model = Model().to(device)
    layers = model.encoder.encoder.layer
    groups = [{"params": model.encoder.embeddings.parameters(), "lr": 1e-5 * 0.95 ** len(layers)}]
    groups += [{"params": layer.parameters(), "lr": 1e-5 * 0.95 ** (len(layers) - 1 - i)}
               for i, layer in enumerate(layers)]
    groups.append({"params": model.head.parameters(), "lr": 5e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, eps=1e-6,
                                  fused=getattr(args, "fused_optimizer", False))
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def loss_fn(logits, labels):
        if args.loss == "bce":
            return F.binary_cross_entropy_with_logits(logits, F.one_hot(labels, 3).float())
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        logits, labels = [], []
        for x, mask, y in loaders[split]:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(x.to(device, non_blocking=True), mask.to(device, non_blocking=True))
            logits.append(out.float().cpu())
            labels.append(y)
        return torch.cat(logits), torch.cat(labels)

    run_dir.mkdir(parents=True, exist_ok=True)
    best, best_epoch, stale, best_state = -1.0, 0, 0, None
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.requires_grad_(epoch > getattr(args, "frozen_epochs", 1))
        loss_sum, examples = torch.zeros((), device=device), 0
        epoch_start = time.perf_counter()
        for step, (x, mask, y) in enumerate(loaders["train"], 1):
            x, mask, y = (t.to(device, non_blocking=True) for t in (x, mask, y))
            optimizer.zero_grad(set_to_none=True)
            # Preserve the effective batch and update count while bounding padded
            # tokens per backward pass for unusually long utterances.
            token_budget = getattr(args, "max_batch_tokens", 0)
            micro = max(1, token_budget // x.size(1)) if token_budget else len(y)
            for i in range(0, len(y), micro):
                end = min(i + micro, len(y))
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = loss_fn(model(x[i:end], mask[i:end]), y[i:end])
                scaler.scale(loss * ((end - i) / len(y))).backward()
                loss_sum += loss.detach() * (end - i)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            examples += len(y)
            if step % args.log_every == 0 or step == len(loaders["train"]):
                avg_loss = float(loss_sum) / examples
                rate = examples / max(time.perf_counter() - epoch_start, 1e-6)
                remaining = (len(data['train']) - examples) / max(rate, 1e-6) / 60
                print(f"[{name} ctx={context} seed={seed}] epoch {epoch}/{args.epochs} "
                      f"step {step}/{len(loaders['train'])} loss={avg_loss:.4f} "
                      f"{rate:.1f} samples/s, epoch ETA={remaining:.1f} min", flush=True)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - epoch_start
        dev_logits, dev_labels = evaluate("dev")
        dev = compute_metrics(dev_logits, dev_labels)
        score = dev["macro_f1"]
        improved = score > best
        if improved:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": float(loss_sum) / examples, "dev": dev,
                        "train_seconds": round(train_seconds, 2), "train_samples_per_second": examples / train_seconds,
                        "best": improved})
        save_json(run_dir / "history.json", history)
        print(f"  dev Macro-F1={score:.4f} Unhappy-F1={dev['unhappy_f1']:.4f} "
              f"best epoch={best_epoch} patience={stale}/{args.patience}", flush=True)
        scheduler.step()
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    test_logits, test_labels = evaluate("test")
    scores = {"natural": compute_metrics(test_logits, test_labels),
              "balanced": compute_metrics(test_logits[balanced], test_labels[balanced])}
    if not args.no_checkpoint:
        torch.save(best_state, run_dir / "best.pt.tmp")
        (run_dir / "best.pt.tmp").replace(run_dir / "best.pt")
    result = {"dataset": name, "context": context, "seed": seed, "best_epoch": best_epoch,
              "dev": history[best_epoch - 1]["dev"], "test": scores,
              "seconds": round(time.perf_counter() - start, 1)}
    save_json(run_dir / "result.json", result)
    print(f"  finished: natural Macro-F1={scores['natural']['macro_f1']:.4f}, "
          f"Unhappy-F1={scores['natural']['unhappy_f1']:.4f}", flush=True)
    return result


def summarize(output):
    groups = defaultdict(list)
    for path in sorted(output.glob("*/ctx*/seed*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        for distribution, score in row["test"].items():
            groups[(row["dataset"], row["context"], distribution)].append(score)
    metrics = ["overall_acc", "macro_f1", "balanced_acc", "unhappy_pr_auc"] + [
        f"{c}_{m}" for c in ("happy", "neutral", "unhappy") for m in ("precision", "recall", "f1")]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "context", "test_distribution", "seeds", *[
            f"{m}_{s}" for m in metrics for s in ("mean", "sd")]])
        for key, rows in sorted(groups.items()):
            values = [[r[m] for r in rows] for m in metrics]
            writer.writerow([*key, len(rows), *[x for v in values for x in
                            (mean(v), stdev(v) if len(v) > 1 else "")]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=LOADERS, default=list(LOADERS))
    p.add_argument("--contexts", nargs="+", type=int, choices=[0, 3], default=[0, 3])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    p.add_argument("--backbone", type=Path, default=ROOT / "experiments/models/roberta-base")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/phase1_cderc_baseline_fast64")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--frozen-epochs", type=int, choices=[0, 1], default=1,
                   help="Encoder frozen at start; use 0 for a one-epoch full-tuning throughput pilot")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True, help="Randomized length-aware training batches")
    p.add_argument("--fused-optimizer", action=argparse.BooleanOptionalAction, default=True, help="CUDA fused AdamW")
    p.add_argument("--max-batch-tokens", type=int, default=3072, help="Cap padded tokens per training microbatch (0 disables)")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--loss", choices=["ce", "bce"], default="ce", help="Paper CE; source code BCE option")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if not (1 <= args.epochs <= 10 and args.patience > 0 and args.batch_size > 0 and
            4 <= args.max_length <= 512 and args.log_every > 0 and args.max_batch_tokens >= 0):
        p.error("Invalid training configuration")
    for x in (args.datasets, args.contexts, args.seeds):
        if len(x) != len(set(x)):
            p.error("Duplicate dataset/context/seed")
    if not (args.backbone / "config.json").exists():
        p.error(f"Missing local model: {args.backbone}")
    if not args.audit_only:
        import torch
        from transformers import AutoTokenizer
        if not torch.cuda.is_available():
            p.error("CUDA GPU required")
        tokenizer = AutoTokenizer.from_pretrained(str(args.backbone), local_files_only=True)
        args.output.mkdir(parents=True, exist_ok=True)
        spec = {"source_commit": SOURCE_COMMIT, "backbone": str(args.backbone.resolve()),
                **{k: getattr(args, k) for k in ("epochs", "patience", "batch_size", "max_length",
                                                "precision", "loss", "no_checkpoint")},
                "encoder_lr": 1e-5, "head_lr": 5e-5, "layerwise_decay": 0.95,
                "optimizer": "AdamW", "scheduler": "CosineAnnealingLR(T_max=10)", "frozen_epochs": args.frozen_epochs}
        if args.length_bucketing:
            spec["length_bucketing"] = True
        if args.fused_optimizer:
            spec["fused_optimizer"] = True
        if args.max_batch_tokens:
            spec["max_batch_tokens"] = args.max_batch_tokens
        config = args.output / "config.json"
        if config.exists() and json.loads(config.read_text(encoding="utf-8")) != spec:
            p.error("Existing output has a different protocol; choose another --output")
        save_json(config, spec)
    for name in args.datasets:
        splits, histories, balanced, manifest = load_data(name)
        print(f"{name}: {manifest['natural_counts']}; balanced test=750; "
              f"history coverage={Counter(len(h) for h in histories.values())}", flush=True)
        if args.audit_only:
            continue
        save_json(args.output / f"{name}_samples.json", manifest)
        pending = [(c, s) for c in args.contexts for s in args.seeds if not
                   (args.output / name / f"ctx{c}" / f"seed{s}" / "result.json").exists()]
        if not pending:
            summarize(args.output)
            continue
        data = tokenize(splits, histories, tokenizer, sorted({c for c, _ in pending}), args.max_length)
        for c, s in pending:
            print(f"Starting {name} context={c} seed={s}", flush=True)
            train(data[c], balanced, tokenizer, args, name, c, s,
                  args.output / name / f"ctx{c}" / f"seed{s}")
            summarize(args.output)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
