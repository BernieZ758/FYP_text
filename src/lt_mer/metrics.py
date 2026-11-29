"""Evaluation metrics tailored to imbalanced 3-class emotion recognition."""
from typing import Dict
import numpy as np
import torch


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, object]:
    """Compute per-class Recall/Precision/F1, Macro-F1, UAR (Balanced Acc), G-Mean, and Confusion Matrix."""
    preds = logits.argmax(dim=-1).detach().cpu().numpy()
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

    return {
        "overall_acc": acc,
        "macro_f1": macro_f1,
        "balanced_acc": uar,
        "g_mean": g_mean,
        "composite_score": composite_dev_score,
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
