"""Evaluation metrics tailored to imbalanced 3-class emotion recognition."""
from typing import Dict
import numpy as np
import torch


def _binary_average_precision(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Compute exact threshold-free Average Precision (PR-AUC) for a binary positive mask."""
    total_pos = int(pos_mask.sum())
    if total_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_pos = pos_mask[order].astype(np.float64)
    tp_cumsum = np.cumsum(sorted_pos)
    ranks = np.arange(1, len(sorted_pos) + 1, dtype=np.float64)
    precisions = tp_cumsum / ranks
    return float(precisions[sorted_pos > 0].mean())


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, object]:
    """Compute per-class Recall/Precision/F1, Macro-F1, UAR (Balanced Acc), G-Mean, PR-AUC, and Confusion Matrix."""
    logits_np = logits.detach().float().cpu().numpy()
    preds = logits_np.argmax(axis=-1)
    targets = labels.detach().cpu().numpy()

    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)

    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    macro_f1 = float(np.mean(f1))
    uar = float(np.mean(recall))
    g_mean = float(np.power(np.prod(np.maximum(recall, 1e-6)), 1.0 / 3.0))
    acc = float(tp.sum() / max(1.0, cm.sum()))

    # Composite validation score balancing overall Macro-F1 and tail Unhappy-F1 without collapsing head classes
    composite_dev_score = 0.55 * macro_f1 + 0.45 * float(f1[2])
    tail_score = logits_np[:, 2] - np.logaddexp(logits_np[:, 0], logits_np[:, 1])
    unhappy_pr_auc = _binary_average_precision(tail_score, targets == 2)

    return {
        "overall_acc": acc,
        "macro_f1": macro_f1,
        "balanced_acc": uar,
        "g_mean": g_mean,
        "composite_score": composite_dev_score,
        "unhappy_pr_auc": unhappy_pr_auc,
        "happy_recall": float(recall[0]),
        "happy_precision": float(precision[0]),
        "happy_f1": float(f1[0]),
        "neutral_recall": float(recall[1]),
        "neutral_precision": float(precision[1]),
        "neutral_f1": float(f1[1]),
        "unhappy_recall": float(recall[2]),
        "unhappy_precision": float(precision[2]),
        "unhappy_f1": float(f1[2]),
        "confusion_matrix": cm.tolist(),
    }
