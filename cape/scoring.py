"""Batched plug-in NOCT statistics for a partition with a shared future plan."""

from functools import lru_cache

import numpy as np
import tensorflow as tf


@lru_cache(maxsize=8)
def scoring_graph(classifier, visits, modalities, costs):
    width = visits * modalities
    feature_time = tf.tile(tf.range(visits), [modalities])
    prefix = feature_time[None, :] <= tf.range(visits)[:, None]
    cost = tf.constant(np.repeat(costs, visits), dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def score(x, y, past, available, plans, visit):
        new = plans[:, None] & ~past[None] & available[None]
        new &= feature_time >= visit
        effective = (past[None] | new) & available[None]
        masked = x[None, :, None, :] * tf.cast(
            effective[:, :, None] & prefix, tf.float32
        )
        shape = tf.shape(masked)
        time = tf.broadcast_to(
            tf.cast(tf.range(visits), tf.float32)[None, None, :, None],
            [shape[0], shape[1], visits, 1],
        )
        inputs = tf.reshape(tf.concat([masked, time], axis=-1), [-1, width + 1])
        output = tf.reshape(
            classifier(inputs, training=False), [shape[0], shape[1], visits, -1]
        )
        # The original NOCT scorer applies log-softmax to predictor outputs,
        # including predictors with a softmax final layer.
        log_prob = tf.nn.log_softmax(tf.cast(output, tf.float64))
        loss = -tf.reduce_sum(log_prob * tf.cast(y[None], tf.float64), axis=-1)
        valid = (tf.reduce_sum(y, axis=-1) > 0) & (tf.range(visits) >= visit)
        valid = tf.cast(valid, tf.float64)
        ce = tf.math.divide_no_nan(
            tf.reduce_sum(loss * valid, axis=-1), tf.reduce_sum(valid, axis=-1)
        )
        return ce, tf.reduce_sum(tf.cast(new, tf.float64) * cost, axis=-1)

    return score


def score_plans(plans, x, y, past, available, classifier, visit, costs):
    score = scoring_graph(classifier, y.shape[1], len(costs), tuple(costs))
    # Bound temporary prefix tensors, including on large clinical partitions.
    elements = max(1, len(x) * y.shape[1] * (x.shape[1] + y.shape[-1]))
    chunk = max(1, min(256, 8_000_000 // elements))
    ce, raw = [], []
    for start in range(0, len(plans), chunk):
        a, b = score(
            x,
            y,
            past.astype(bool),
            available,
            plans[start : start + chunk].astype(bool),
            tf.constant(visit),
        )
        ce.append(a.numpy())
        raw.append(b.numpy())
    return np.concatenate(ce), np.concatenate(raw)
