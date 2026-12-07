import tempfile
import unittest
from pathlib import Path

import numpy as np

from cape.embedding import create_base_embedding_model
from cape.policy import evaluate, load_policy, save_policy
from cape.predictor import create_mlp


class PolicyRollout(unittest.TestCase):
    def test_held_out_acquisitions_after_cache_reload(self):
        # Feature-major plans over three visits. The second measurement is
        # acquired at visit 1. The empty plan stops acquisition at visit 2.
        def region(plan):
            return {
                "centroids": np.zeros((1, 2), dtype=np.float32),
                "embedding_mean": np.zeros(2, dtype=np.float32),
                "embedding_std": np.ones(2, dtype=np.float32),
                "clusters": [{"top_plan_templates": np.array([plan], dtype=np.int8)}],
            }

        alpha = 0.03
        cache = {
            "num_time": 3,
            "alpha_used_in_objective": alpha,
            "by_time": {1: region([0, 0, 0, 0, 1, 0]), 2: region([0] * 6)},
        }
        config = {"mod_cost": [1, 1], "first_mod": [1, 0]}
        classifier = create_mlp(7, 4, 2)
        encoder = create_base_embedding_model((6,), 4, 2)
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            np.savez(data / "test.npz", x=np.ones((2, 3, 2)), y=[[0, 0, 0], [1, 1, 1]])
            path = data / "policy.npz"
            identity = {"dataset": "synthetic", **config}
            save_policy(path, cache, identity)
            metrics, masks, predictions = evaluate(
                "synthetic",
                data,
                config,
                classifier,
                encoder,
                load_policy(path, alpha, identity),
            )
        np.testing.assert_array_equal(masks, [[1, 0, 0, 0, 1, 0]] * 2)
        self.assertEqual(metrics["avg_cost"], 2.0)
        self.assertEqual(predictions.shape, (2, 3, 2))
