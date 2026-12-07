from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, roc_auc_score

from .masks import compute_raw_mask_cost


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return value


def keras_auc_value_np(
    y_true: np.ndarray, y_score: np.ndarray, curve: str
) -> float | None:
    """Match the legacy eval scripts' tf.keras.metrics.AUC convention."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    if y_true.size == 0:
        return None
    try:
        metric = tf.keras.metrics.AUC(curve=curve)
        metric.update_state(y_true, y_score)
        result = metric.result()
        if hasattr(result, "numpy"):
            return safe_float(result.numpy())
        return safe_float(tf.keras.backend.get_value(result))
    except Exception:
        return None


def legacy_multilabel_keras_auc_np(
    y_true: np.ndarray, y_score: np.ndarray, curve: str
) -> float | None:
    """Legacy ADNI/KLG eval used Keras multi-label AUC; average per label for TF1 compatibility."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    if y_true.size == 0 or y_true.ndim != 2:
        return None
    values = []
    for label_idx in range(y_true.shape[1]):
        value = keras_auc_value_np(
            y_true[:, label_idx], y_score[:, label_idx], curve=curve
        )
        if value is not None:
            values.append(value)
    if not values:
        return None
    return safe_float(np.mean(values))


def compute_metrics(
    dataset: str,
    logits: np.ndarray,
    y_test_np: np.ndarray,
    prediction_mask: np.ndarray,
    mod_cost: Iterable[float],
    acquired_masks: np.ndarray | None = None,
) -> dict[str, Any]:
    valid = (np.sum(y_test_np, axis=-1) > 0) & prediction_mask.astype(bool)
    y_valid = y_test_np[valid]
    pred_valid = logits[valid]

    metrics: dict[str, Any] = {
        "accuracy": None,
        "ap": None,
        "auroc": None,
        "auprc": None,
    }
    if y_valid.size:
        if dataset == "synthetic":
            metrics["accuracy"] = float(
                np.mean(np.argmax(pred_valid, axis=-1) == np.argmax(y_valid, axis=-1))
            )
        elif dataset == "womac":
            y_pos = y_valid[:, 1] if y_valid.shape[1] > 1 else y_valid[:, 0]
            p_pos = pred_valid[:, 1] if pred_valid.shape[1] > 1 else pred_valid[:, 0]
            try:
                metrics["ap"] = safe_float(average_precision_score(y_pos, p_pos))
            except Exception:
                metrics["ap"] = None
            metrics["auroc"] = keras_auc_value_np(y_pos, p_pos, curve="ROC")
            metrics["auprc"] = keras_auc_value_np(y_pos, p_pos, curve="PR")
        elif dataset == "iliadd":
            y_class = np.argmax(y_valid, axis=-1)
            pred_class = np.argmax(pred_valid, axis=-1)
            metrics["accuracy"] = safe_float(np.mean(pred_class == y_class))
            try:
                metrics["auroc"] = safe_float(
                    roc_auc_score(
                        y_class, pred_valid, multi_class="ovr", average="macro"
                    )
                )
            except Exception:
                metrics["auroc"] = None
            try:
                ap = safe_float(
                    average_precision_score(y_valid, pred_valid, average="macro")
                )
                metrics["auprc"] = ap
                metrics["ap"] = ap
            except Exception:
                metrics["auprc"] = None
                metrics["ap"] = None
        else:
            try:
                metrics["ap"] = safe_float(
                    average_precision_score(y_valid, pred_valid, average="micro")
                )
            except Exception:
                metrics["ap"] = None
            metrics["auroc"] = legacy_multilabel_keras_auc_np(
                y_valid, pred_valid, curve="ROC"
            )
            metrics["auprc"] = legacy_multilabel_keras_auc_np(
                y_valid, pred_valid, curve="PR"
            )

    if acquired_masks is not None:
        metrics["avg_cost"] = compute_raw_mask_cost(acquired_masks, mod_cost)
    metrics["n_test"] = int(y_test_np.shape[0])
    return metrics
