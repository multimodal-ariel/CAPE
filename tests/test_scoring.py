import unittest

import numpy as np
import tensorflow as tf

from cape.scoring import score_plans


class CandidateScores(unittest.TestCase):
    def test_prefix_mean_ce_and_incremental_cost(self):
        # One modality, three visits, two sequences with different availability.
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(
                    2,
                    input_shape=(4,),
                    activation="softmax",
                    kernel_initializer="zeros",
                    bias_initializer="zeros",
                )
            ]
        )
        kernel = np.array(
            [[1, -1], [0.5, 1.5], [-0.4, 0.2], [0.3, -0.3]], dtype=np.float32
        )
        model.layers[0].set_weights([kernel, np.zeros(2, np.float32)])
        x = np.array([[1, 2, 3], [2, 1, 4]], np.float32)
        y = np.array([[[0, 1], [1, 0], [0, 1]], [[0, 1], [1, 0], [0, 0]]], np.float32)
        past = np.array([[1, 0, 0], [1, 0, 0]], bool)
        available = np.array([[1, 1, 1], [1, 0, 1]], bool)
        plans = np.array([[1, 1, 1], [0, 0, 0]], bool)
        ce, cost = score_plans(plans, x, y, past, available, model, 1, [0.5])
        np.testing.assert_array_equal(cost, [[1.0, 0.5], [0.0, 0.0]])
        for i, plan in enumerate(plans):
            for j in range(len(x)):
                losses = []
                for t in [1, 2]:
                    if not y[j, t].any():
                        continue
                    observed = (past[j] | plan) & available[j] & (np.arange(3) <= t)
                    inputs = np.r_[x[j] * observed, t]
                    logits = inputs @ kernel
                    probs = np.exp(logits - logits.max())
                    probs /= probs.sum()
                    scores = probs - np.logaddexp.reduce(probs)
                    losses.append(-scores[y[j, t].argmax()])
                self.assertAlmostEqual(ce[i, j], np.mean(losses), places=6)
