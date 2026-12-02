"""Two-stage training and evaluation engine for Text and Multimodal Long-Tailed Emotion Recognition."""
from copy import deepcopy
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from .config import CLASS_NAMES, TrainConfig
from .datasets import EmotionSample
from .losses import LongTailCriterion, synthesize_h2t_features
from .metrics import compute_metrics
from .models import CosineClassifier, GatedMultimodalEmotionModel, TextEmotionModel

ALL_METHODS = (
    "ce",
    "cb_focal",
    "logit_adj",
    "fbl",
    "kps",
    "gcl",
    "ce_h2t",
    "gcl_h2t",
    "gcl_vgh2t",
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stage1_loss_for_method(method: str) -> str:
    if method == "ce_h2t":
        return "ce"
    if method in {"gcl_h2t", "gcl_vgh2t"}:
        return "gcl"
    return method


def tokenize_splits(
    splits: Dict[str, List[EmotionSample]],
    model_path: str,
    max_length: int = 128,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Tokenize train/dev/test once in CPU RAM to avoid redundant tokenization across methods."""
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    encoded_splits = {}
    for split, items in splits.items():
        texts = [x.text for x in items]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([x.label for x in items], dtype=torch.long)
        encoded_splits[split] = (enc["input_ids"], enc["attention_mask"], labels)
    return encoded_splits


@torch.no_grad()
def evaluate_text_model(
    model: TextEmotionModel,
    dataset_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scale: float,
    device: torch.device,
    batch_size: int = 128,
    extract_features: bool = False,
    balanced_indices: list[int] | None = None,
) -> Tuple[Dict[str, object], torch.Tensor | None]:
    model.eval()
    ids, mask, labels = dataset_tensors
    all_logits = []
    all_feats = [] if extract_features else None

    for start in range(0, len(labels), batch_size):
        b_ids = ids[start : start + batch_size].to(device, non_blocking=True)
        b_mask = mask[start : start + batch_size].to(device, non_blocking=True)
        width = int(mask[start : start + batch_size].sum(dim=1).max())
        b_ids, b_mask = b_ids[:, :width], b_mask[:, :width]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            cos_theta, z = model(b_ids, b_mask)
        all_logits.append((scale * cos_theta.float()).cpu())
        if extract_features:
            all_feats.append(z.float().cpu())

    logits_cat = torch.cat(all_logits, dim=0)
    metrics = compute_metrics(logits_cat, labels)
    if balanced_indices is not None:
        metrics["balanced_test"] = compute_metrics(logits_cat[balanced_indices], labels[balanced_indices])
    feats_cat = torch.cat(all_feats, dim=0) if extract_features else None
    return metrics, feats_cat


def run_stage2_retraining(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    dev_feats: torch.Tensor,
    dev_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    init_weight: torch.Tensor,
    h2t_mode: str,
    cfg: TrainConfig,
    seed: int,
    device: torch.device,
    *,
    plain_ce: bool = False,
    balanced_indices: list[int] | None = None,
) -> Tuple[Dict[str, object], Dict[str, object], dict]:
    """Decoupled Stage-2 Classifier Retraining with class-balanced batches & anchor regularization."""
    set_seed(seed + 1000)
    x_tr = train_feats.to(device)
    y_tr = train_labels.to(device)
    x_dev = dev_feats.to(device)
    x_test = test_feats.to(device)

    aug_x, aug_y, aug_info = synthesize_h2t_features(
        features=x_tr,
        labels=y_tr,
        classifier_weight=init_weight.to(device),
        mode=h2t_mode,
        replace_ratio=cfg.h2t_replace_ratio,
        protect_ratio=cfg.vgh2t_protect_ratio,
        tail_target_ratio=cfg.tail_target_ratio,
    )

    head = CosineClassifier(in_dim=x_tr.size(-1), num_classes=3).to(device)
    init_w = init_weight.to(device)
    with torch.no_grad():
        head.weight.copy_(init_w)
    init_w_norm = F.normalize(init_w, dim=-1)

    with torch.no_grad():
        best_dev = compute_metrics((cfg.cosine_scale * head(x_dev)).cpu(), dev_labels)
        best_weight = deepcopy(head.weight.detach())
    best_epoch = 0

    cls_counts = torch.bincount(aug_y, minlength=3).float().clamp_min(1.0)
    cls_w = (cls_counts.max() / cls_counts).pow(0.25)
    cls_w = cls_w / cls_w.mean()
    batch_size = 256
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-4)

    for epoch in range(1, cfg.stage2_epochs + 1):
        head.train()
        perm = torch.randperm(len(aug_y), device=device)
        for batch_idx in perm.split(batch_size):
            logits = cfg.cosine_scale * head(aug_x[batch_idx])
            loss = F.cross_entropy(logits, aug_y[batch_idx], weight=None if plain_ce else cls_w)
            if not plain_ce:
                w_norm = F.normalize(head.weight, dim=-1)
                loss = loss + 0.02 * ((w_norm - init_w_norm) ** 2).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            cur_dev = compute_metrics((cfg.cosine_scale * head(x_dev)).cpu(), dev_labels)
            if cur_dev[cfg.selection_metric] >= best_dev[cfg.selection_metric]:
                best_dev = cur_dev
                best_weight = deepcopy(head.weight.detach())
                best_epoch = epoch

    with torch.no_grad():
        head.weight.copy_(best_weight)
        final_dev = compute_metrics((cfg.cosine_scale * head(x_dev)).cpu(), dev_labels)
        test_logits = (cfg.cosine_scale * head(x_test)).cpu()
        final_test = compute_metrics(test_logits, test_labels)
        if balanced_indices is not None:
            final_test["balanced_test"] = compute_metrics(test_logits[balanced_indices], test_labels[balanced_indices])

    return final_dev, final_test, {**aug_info, "best_epoch": best_epoch}


def _train_stage1_text(
    tokenized_splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    stage1_loss_name: str,
    cfg: TrainConfig,
    seed: int,
    extract_features: bool,
    *,
    balanced_indices: list[int] | None = None,
    select_on_dev: bool = True,
) -> dict:
    """Train Stage-1 text encoder + cosine classifier and optionally extract embeddings."""
    set_seed(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    tr_ids, tr_mask, tr_labels = tokenized_splits["train"]
    class_counts = torch.bincount(tr_labels, minlength=3)

    model = TextEmotionModel(
        model_path=cfg.text_backbone,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        unfreeze_layers=cfg.unfreeze_layers,
    ).to(device)

    criterion = LongTailCriterion(
        method=stage1_loss_name,
        class_counts=class_counts,
        cosine_scale=cfg.cosine_scale,
        total_epochs=cfg.epochs,
    ).to(device)

    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.projector.parameters()) + list(model.classifier.parameters())
    param_groups = [{"params": head_params, "lr": cfg.head_lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": cfg.encoder_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    loader = DataLoader(
        TensorDataset(tr_ids, tr_mask, tr_labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )
    total_steps = max(1, math.ceil(len(loader) / cfg.gradient_accumulation) * cfg.epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_fp16 = (device.type == "cuda") and (cfg.precision == "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_dev_metrics = None
    best_state = None
    lengths = tr_mask.sum(dim=1) if cfg.length_bucketing else None

    for epoch in range(cfg.epochs):
        model.train()
        batches = loader
        if lengths is not None:
            generator = torch.Generator().manual_seed(seed + epoch)
            order = torch.randperm(len(lengths), generator=generator)
            order = order[lengths[order].argsort(stable=True)]
            buckets = order.split(cfg.batch_size)
            batches = (
                (tr_ids[indices], tr_mask[indices], tr_labels[indices])
                for index in torch.randperm(len(buckets), generator=generator)
                for indices in (buckets[index],)
            )
        optimizer.zero_grad(set_to_none=True)
        for step, (b_ids, b_mask, b_y) in enumerate(batches, start=1):
            width = int(b_mask.sum(dim=1).max())
            b_ids = b_ids[:, :width].to(device, non_blocking=True)
            b_mask = b_mask[:, :width].to(device, non_blocking=True)
            b_y = b_y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16, dtype=torch.float16):
                cos_theta, _ = model(b_ids, b_mask)
                loss = criterion(cos_theta.float(), b_y, epoch=epoch)

            remaining = len(loader) - ((step - 1) // cfg.gradient_accumulation) * cfg.gradient_accumulation
            scaler.scale(loss / min(cfg.gradient_accumulation, remaining)).backward()
            if step % cfg.gradient_accumulation and step != len(loader):
                continue
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        dev_metrics, _ = evaluate_text_model(model, tokenized_splits["dev"], cfg.cosine_scale, device)
        if balanced_indices is not None:
            print(f"{cfg.dataset} seed={seed} {stage1_loss_name} epoch={epoch + 1}/{cfg.epochs}: "
                  f"dev Macro-F1={dev_metrics['macro_f1']:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if not select_on_dev or best_dev_metrics is None or dev_metrics[cfg.selection_metric] >= best_dev_metrics[cfg.selection_metric]:
            best_dev_metrics = dev_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1

    model.load_state_dict(best_state)
    dev_final, dev_feats = evaluate_text_model(
        model, tokenized_splits["dev"], cfg.cosine_scale, device, extract_features=extract_features
    )
    test_final, test_feats = evaluate_text_model(
        model, tokenized_splits["test"], cfg.cosine_scale, device, extract_features=extract_features,
        balanced_indices=balanced_indices,
    )
    train_feats = None
    if extract_features:
        _, train_feats = evaluate_text_model(
            model, tokenized_splits["train"], cfg.cosine_scale, device, extract_features=True
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    stage1_seconds = time.perf_counter() - t0

    return {
        "class_counts": class_counts.tolist(),
        "dev_metrics": dev_final,
        "test_metrics": test_final,
        "train_feats": train_feats,
        "dev_feats": dev_feats,
        "test_feats": test_feats,
        "init_weight": model.classifier.weight.detach().cpu().clone(),
        "stage1_seconds": stage1_seconds,
        "best_epoch": best_epoch,
    }


def train_and_evaluate_text(
    tokenized_splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    method: str,
    cfg: TrainConfig,
    seed: int,
) -> Dict[str, object]:
    """Train Stage-1 (and Stage-2 for H2T/VG-H2T methods) on tokenized text splits."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    stage1_loss = _stage1_loss_for_method(method)
    need_stage2 = method in {"ce_h2t", "gcl_h2t", "gcl_vgh2t"}

    s1 = _train_stage1_text(tokenized_splits, stage1_loss, cfg, seed, extract_features=need_stage2)
    dev_final, test_final = s1["dev_metrics"], s1["test_metrics"]
    aug_meta = {"synthesized": 0, "acceptance_rate": None}
    stage2_seconds = 0.0

    if need_stage2:
        t2 = time.perf_counter()
        h2t_mode = "vgh2t" if method == "gcl_vgh2t" else "h2t"
        dev_final, test_final, aug_meta = run_stage2_retraining(
            train_feats=s1["train_feats"],
            train_labels=tokenized_splits["train"][2],
            dev_feats=s1["dev_feats"],
            dev_labels=tokenized_splits["dev"][2],
            test_feats=s1["test_feats"],
            test_labels=tokenized_splits["test"][2],
            init_weight=s1["init_weight"],
            h2t_mode=h2t_mode,
            cfg=cfg,
            seed=seed,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        stage2_seconds = time.perf_counter() - t2

    return {
        "dataset": cfg.dataset,
        "modality": cfg.modality,
        "imbalance_ratio": cfg.imbalance_ratio,
        "train_counts": s1["class_counts"],
        "method": method,
        "seed": seed,
        "seconds": round(s1["stage1_seconds"] + stage2_seconds, 2),
        "synthesized": aug_meta["synthesized"],
        "acceptance_rate": aug_meta["acceptance_rate"],
        "dev": dev_final,
        "test": test_final,
    }


def run_all_methods_text(
    tokenized_splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    methods: Sequence[str],
    cfg: TrainConfig,
    seeds: Sequence[int],
) -> List[Dict[str, object]]:
    """Run all requested text methods while sharing Stage-1 weights/features for H2T/VG-H2T."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    stage1_cache: Dict[Tuple[int, str], dict] = {}
    needed_stage2_parents = {_stage1_loss_for_method(m) for m in methods if m in {"ce_h2t", "gcl_h2t", "gcl_vgh2t"}}
    results: List[Dict[str, object]] = []

    for method in methods:
        stage1_loss = _stage1_loss_for_method(method)
        need_stage2 = method in {"ce_h2t", "gcl_h2t", "gcl_vgh2t"}
        for seed in seeds:
            key = (seed, stage1_loss)
            if key not in stage1_cache:
                extract = stage1_loss in needed_stage2_parents
                stage1_cache[key] = _train_stage1_text(
                    tokenized_splits, stage1_loss, cfg, seed, extract_features=extract
                )
            s1 = stage1_cache[key]
            dev_final, test_final = s1["dev_metrics"], s1["test_metrics"]
            aug_meta = {"synthesized": 0, "acceptance_rate": None}
            stage2_seconds = 0.0

            if need_stage2:
                t2 = time.perf_counter()
                h2t_mode = "vgh2t" if method == "gcl_vgh2t" else "h2t"
                dev_final, test_final, aug_meta = run_stage2_retraining(
                    train_feats=s1["train_feats"],
                    train_labels=tokenized_splits["train"][2],
                    dev_feats=s1["dev_feats"],
                    dev_labels=tokenized_splits["dev"][2],
                    test_feats=s1["test_feats"],
                    test_labels=tokenized_splits["test"][2],
                    init_weight=s1["init_weight"],
                    h2t_mode=h2t_mode,
                    cfg=cfg,
                    seed=seed,
                    device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                stage2_seconds = time.perf_counter() - t2

            res = {
                "dataset": cfg.dataset,
                "modality": cfg.modality,
                "imbalance_ratio": cfg.imbalance_ratio,
                "train_counts": s1["class_counts"],
                "method": method,
                "seed": seed,
                "seconds": round(s1["stage1_seconds"] + stage2_seconds, 2),
                "synthesized": aug_meta["synthesized"],
                "acceptance_rate": aug_meta["acceptance_rate"],
                "dev": dev_final,
                "test": test_final,
            }
            results.append(res)
            t = res["test"]
            print(
                f"  [{method:10s} | seed={seed}] "
                f"Unhappy Rec={t['unhappy_recall']*100:5.2f}%  "
                f"Prec={t['unhappy_precision']*100:5.2f}%  "
                f"F1={t['unhappy_f1']*100:5.2f}%  "
                f"Macro-F1={t['macro_f1']*100:5.2f}%  "
                f"G-Mean={t['g_mean']*100:5.2f}%  ({res['seconds']}s)",
                flush=True,
            )
    return results


def _train_stage1_multimodal(
    feature_splits: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]],
    stage1_loss_name: str,
    cfg: TrainConfig,
    seed: int,
    use_gating: bool = True,
) -> dict:
    """Train Stage-1 multimodal fusion model on cached modality representations."""
    set_seed(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    tr_x_dict, tr_y = feature_splits["train"]
    dev_x_dict, dev_y = feature_splits["dev"]
    test_x_dict, test_y = feature_splits["test"]

    dims = {m: int(t.size(-1)) for m, t in tr_x_dict.items()}
    class_counts = torch.bincount(tr_y, minlength=3)

    model = GatedMultimodalEmotionModel(
        dims=dims,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        use_gating=use_gating,
    ).to(device)
    criterion = LongTailCriterion(
        method=stage1_loss_name,
        class_counts=class_counts,
        cosine_scale=cfg.cosine_scale,
        total_epochs=cfg.epochs,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.head_lr, weight_decay=cfg.weight_decay)

    tr_gpu = {m: v.to(device) for m, v in tr_x_dict.items()}
    tr_y_gpu = tr_y.to(device)
    dev_gpu = {m: v.to(device) for m, v in dev_x_dict.items()}
    test_gpu = {m: v.to(device) for m, v in test_x_dict.items()}

    best_dev = None
    best_state = None

    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(tr_y_gpu), device=device)
        for idx in perm.split(cfg.batch_size):
            batch_d = {m: v[idx] for m, v in tr_gpu.items()}
            cos_theta, _, _ = model(batch_d)
            loss = criterion(cos_theta, tr_y_gpu[idx], epoch=epoch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            dev_cos, _, _ = model(dev_gpu)
            cur_dev = compute_metrics((cfg.cosine_scale * dev_cos).cpu(), dev_y)
            if best_dev is None or cur_dev[cfg.selection_metric] >= best_dev[cfg.selection_metric]:
                best_dev = cur_dev
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch + 1

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, tr_z, _ = model(tr_gpu)
        dev_cos, dev_z, _ = model(dev_gpu)
        test_cos, test_z, test_gates = model(test_gpu)
        dev_final = compute_metrics((cfg.cosine_scale * dev_cos).cpu(), dev_y)
        test_final = compute_metrics((cfg.cosine_scale * test_cos).cpu(), test_y)

    gate_stats = None
    if test_gates is not None:
        gate_stats = {
            "overall": {m: round(float(test_gates[:, i].mean().item()), 4) for i, m in enumerate(dims.keys())},
            "by_class": {},
        }
        test_y_dev = test_y.to(device)
        for c_idx, c_name in enumerate(CLASS_NAMES):
            c_mask = test_y_dev == c_idx
            if c_mask.any():
                gate_stats["by_class"][c_name] = {
                    m: round(float(test_gates[c_mask, i].mean().item()), 4) for i, m in enumerate(dims.keys())
                }

    if device.type == "cuda":
        torch.cuda.synchronize()
    stage1_seconds = time.perf_counter() - t0

    return {
        "modalities": "+".join(dims.keys()),
        "class_counts": class_counts.tolist(),
        "dev_metrics": dev_final,
        "test_metrics": test_final,
        "tr_z": tr_z.cpu(),
        "dev_z": dev_z.cpu(),
        "test_z": test_z.cpu(),
        "tr_y": tr_y,
        "dev_y": dev_y,
        "test_y": test_y,
        "init_weight": model.classifier.weight.detach().cpu().clone(),
        "gate_stats": gate_stats,
        "stage1_seconds": stage1_seconds,
        "best_epoch": best_epoch,
    }


def train_and_evaluate_multimodal(
    feature_splits: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]],
    method: str,
    cfg: TrainConfig,
    seed: int,
    use_gating: bool = True,
) -> Dict[str, object]:
    """Train Gated Multimodal (or unimodal feature) network with Stage-1 + optional Stage-2 H2T/VG-H2T."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    stage1_loss = _stage1_loss_for_method(method)
    s1 = _train_stage1_multimodal(feature_splits, stage1_loss, cfg, seed, use_gating=use_gating)

    dev_final, test_final = s1["dev_metrics"], s1["test_metrics"]
    aug_meta = {"synthesized": 0, "acceptance_rate": None}
    stage2_seconds = 0.0

    if method in {"ce_h2t", "gcl_h2t", "gcl_vgh2t"}:
        t2 = time.perf_counter()
        h2t_mode = "vgh2t" if method == "gcl_vgh2t" else "h2t"
        dev_final, test_final, aug_meta = run_stage2_retraining(
            train_feats=s1["tr_z"],
            train_labels=s1["tr_y"],
            dev_feats=s1["dev_z"],
            dev_labels=s1["dev_y"],
            test_feats=s1["test_z"],
            test_labels=s1["test_y"],
            init_weight=s1["init_weight"],
            h2t_mode=h2t_mode,
            cfg=cfg,
            seed=seed,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        stage2_seconds = time.perf_counter() - t2

    return {
        "dataset": cfg.dataset,
        "modality": s1["modalities"] if (use_gating or "+" not in s1["modalities"]) else f"{s1['modalities']}(concat)",
        "imbalance_ratio": cfg.imbalance_ratio,
        "train_counts": s1["class_counts"],
        "method": method,
        "seed": seed,
        "seconds": round(s1["stage1_seconds"] + stage2_seconds, 2),
        "synthesized": aug_meta["synthesized"],
        "acceptance_rate": aug_meta["acceptance_rate"],
        "modality_gates": s1["gate_stats"],
        "dev": dev_final,
        "test": test_final,
    }


def run_all_methods_multimodal(
    feature_splits: Dict[str, Tuple[Dict[str, torch.Tensor], torch.Tensor]],
    methods: Sequence[str],
    cfg: TrainConfig,
    seeds: Sequence[int],
    use_gating: bool = True,
) -> List[Dict[str, object]]:
    """Run multimodal methods while sharing Stage-1 fusion features for H2T/VG-H2T."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    stage1_cache: Dict[Tuple[int, str], dict] = {}
    results: List[Dict[str, object]] = []

    for method in methods:
        stage1_loss = _stage1_loss_for_method(method)
        for seed in seeds:
            key = (seed, stage1_loss)
            if key not in stage1_cache:
                stage1_cache[key] = _train_stage1_multimodal(
                    feature_splits, stage1_loss, cfg, seed, use_gating=use_gating
                )
            s1 = stage1_cache[key]
            dev_final, test_final = s1["dev_metrics"], s1["test_metrics"]
            aug_meta = {"synthesized": 0, "acceptance_rate": None}
            stage2_seconds = 0.0

            if method in {"ce_h2t", "gcl_h2t", "gcl_vgh2t"}:
                t2 = time.perf_counter()
                h2t_mode = "vgh2t" if method == "gcl_vgh2t" else "h2t"
                dev_final, test_final, aug_meta = run_stage2_retraining(
                    train_feats=s1["tr_z"],
                    train_labels=s1["tr_y"],
                    dev_feats=s1["dev_z"],
                    dev_labels=s1["dev_y"],
                    test_feats=s1["test_z"],
                    test_labels=s1["test_y"],
                    init_weight=s1["init_weight"],
                    h2t_mode=h2t_mode,
                    cfg=cfg,
                    seed=seed,
                    device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                stage2_seconds = time.perf_counter() - t2

            mod_tag = s1["modalities"] if (use_gating or "+" not in s1["modalities"]) else f"{s1['modalities']}(concat)"
            res = {
                "dataset": cfg.dataset,
                "modality": mod_tag,
                "imbalance_ratio": cfg.imbalance_ratio,
                "train_counts": s1["class_counts"],
                "method": method,
                "seed": seed,
                "seconds": round(s1["stage1_seconds"] + stage2_seconds, 2),
                "synthesized": aug_meta["synthesized"],
                "acceptance_rate": aug_meta["acceptance_rate"],
                "modality_gates": s1["gate_stats"],
                "dev": dev_final,
                "test": test_final,
            }
            results.append(res)
            t = res["test"]
            print(
                f"  [{mod_tag:20s} | {method:10s} | seed={seed}] "
                f"Unhappy Rec={t['unhappy_recall']*100:5.2f}%  "
                f"Prec={t['unhappy_precision']*100:5.2f}%  "
                f"F1={t['unhappy_f1']*100:5.2f}%  "
                f"Macro-F1={t['macro_f1']*100:5.2f}%  "
                f"G-Mean={t['g_mean']*100:5.2f}%  ({res['seconds']}s)",
                flush=True,
            )
    return results
