"""Métriques de classification par classe, score « classes rares » et IC par bootstrap sur le test."""
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, rare: list[int]) -> dict[str, Any]:
    """Métriques globales, rappel et F1 par classe, moyennes sur les classes rares, matrice de confusion."""
    n_classes = probs.shape[1]
    classes = list(range(n_classes))
    y_pred = probs.argmax(axis=1)
    recall = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    out: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": float(f1.mean()),
        "auc_macro": _auc_macro(y_true, probs),
        "rare_recall": float(recall[rare].mean()),
        "rare_f1": float(f1[rare].mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }
    for c in classes:
        out[f"recall_c{c}"] = float(recall[c])
        out[f"f1_c{c}"] = float(f1[c])
    return out


def _auc_macro(y_true: np.ndarray, probs: np.ndarray) -> float:
    """AUC macro un-contre-tous ; NaN si une classe est absente (petit sous-ensemble de debug)."""
    if len(np.unique(y_true)) < probs.shape[1]:
        return float("nan")
    return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))


def bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    rare: list[int],
    keys: list[str],
    n_samples: int,
    level: float,
    seed: int,
) -> dict[str, float]:
    """IC par percentile : on retire le test avec remise `n_samples` fois et on recalcule `keys`
    (`macro_f1`, `rare_recall`, `rare_f1`, `balanced_accuracy`)."""
    rng = np.random.default_rng(seed)
    y_pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    values: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_samples):
        idx = rng.integers(0, len(y_true), len(y_true))
        cm = np.bincount(y_true[idx] * n_classes + y_pred[idx], minlength=n_classes**2).reshape(n_classes, n_classes)
        sample = _scores_from_confusion(cm, rare)
        for k in keys:
            values[k].append(sample[k])
    alpha = (1 - level) / 2
    out = {}
    for k, v in values.items():
        out[f"{k}_ci_low"], out[f"{k}_ci_high"] = (float(q) for q in np.quantile(v, [alpha, 1 - alpha]))
    return out


def _scores_from_confusion(cm: np.ndarray, rare: list[int]) -> dict[str, float]:
    """Scores calculés depuis une matrice de confusion (mêmes conventions que sklearn, zero_division=0)."""
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "macro_f1": float(f1.mean()),
        "rare_recall": float(recall[rare].mean()),
        "rare_f1": float(f1[rare].mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
    }
