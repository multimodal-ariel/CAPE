from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf


def predict_all_ts(x_rep, mask_rep, num_ts, num_modal, classifier):
    """Predict every target time using only features available up to that time."""
    batch_size = tf.shape(x_rep)[0]
    feature_count = tf.shape(x_rep)[1]

    tri = tf.sequence_mask(tf.range(1, num_ts + 1), num_ts, dtype=x_rep.dtype)
    time_mask = tf.tile(tri, [1, num_modal])

    x_full = tf.tile(x_rep[:, None, :], [1, num_ts, 1])
    mask_full = tf.tile(mask_rep[:, None, :], [1, num_ts, 1])
    time_mask = tf.broadcast_to(time_mask, [batch_size, num_ts, feature_count])

    masked_x = x_full * mask_full * time_mask
    t_feat = tf.range(num_ts, dtype=x_rep.dtype)[None, :, None]
    t_feat = tf.tile(t_feat, [batch_size, 1, 1])
    inp = tf.concat([masked_x, t_feat], axis=-1)

    logits = classifier(tf.reshape(inp, [-1, tf.shape(inp)[-1]]), training=False)
    return tf.reshape(logits, [batch_size, num_ts, -1])


def predict_all_ts_batched(
    X_np: np.ndarray,
    masks_np: np.ndarray,
    num_time: int,
    num_modalities: int,
    classifier,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    for start in range(0, X_np.shape[0], batch_size):
        stop = min(start + batch_size, X_np.shape[0])
        logits = predict_all_ts(
            tf.convert_to_tensor(X_np[start:stop], dtype=tf.float32),
            tf.convert_to_tensor(masks_np[start:stop], dtype=tf.float32),
            num_time,
            num_modalities,
            classifier,
        )
        outputs.append(logits.numpy().astype(np.float32))
    return (
        np.concatenate(outputs, axis=0)
        if outputs
        else np.empty((0, num_time, 0), dtype=np.float32)
    )


def compute_embeddings_batched(
    X_np: np.ndarray,
    masks_np: np.ndarray,
    emb_tower,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    for start in range(0, X_np.shape[0], batch_size):
        stop = min(start + batch_size, X_np.shape[0])
        masked = (X_np[start:stop] * masks_np[start:stop]).astype(np.float32)
        emb = emb_tower(tf.convert_to_tensor(masked, dtype=tf.float32), training=False)
        outputs.append(emb.numpy().astype(np.float32))
    return (
        np.concatenate(outputs, axis=0)
        if outputs
        else np.empty((0, 0), dtype=np.float32)
    )


def fit_embedding_transform(embeddings: np.ndarray, mode: str) -> dict[str, Any]:
    mode = str(mode)
    if mode not in {"none", "standardize", "l2", "standardize_l2"}:
        raise ValueError("Unsupported embedding_normalization={}".format(mode))
    payload: dict[str, Any] = {
        "embedding_normalization": mode,
        "standardize": bool("standardize" in mode),
        "l2": bool("l2" in mode),
        "embedding_mean": None,
        "embedding_std": None,
    }
    transformed = embeddings.astype(np.float32, copy=True)
    if payload["standardize"]:
        mean = transformed.mean(axis=0).astype(np.float32)
        std = transformed.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        transformed = ((transformed - mean[None, :]) / std[None, :]).astype(np.float32)
        payload["embedding_mean"] = mean
        payload["embedding_std"] = std
    if payload["l2"]:
        norm = np.linalg.norm(transformed, axis=1, keepdims=True)
        norm = np.maximum(norm, 1e-12)
        transformed = (transformed / norm).astype(np.float32)
    payload["transformed_embeddings"] = transformed
    return payload


def apply_embedding_transform(
    embeddings: np.ndarray, transform_payload: dict[str, Any]
) -> np.ndarray:
    transformed = embeddings.astype(np.float32, copy=True)
    if bool(transform_payload.get("standardize", False)):
        mean = np.asarray(transform_payload["embedding_mean"], dtype=np.float32)
        std = np.asarray(transform_payload["embedding_std"], dtype=np.float32)
        transformed = ((transformed - mean[None, :]) / std[None, :]).astype(np.float32)
    if bool(transform_payload.get("l2", False)):
        norm = np.linalg.norm(transformed, axis=1, keepdims=True)
        norm = np.maximum(norm, 1e-12)
        transformed = (transformed / norm).astype(np.float32)
    return transformed
