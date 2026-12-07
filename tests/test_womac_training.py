import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from cape.predictor import create_mlp
from cape.train import masked_examples, train_predictor


class WomacPredictor(unittest.TestCase):
    def test_missing_measurements_and_validation_time_pointer(self):
        # One feature, measured at visit 0 only. Its visit-1 value is missing.
        x = np.array([[[3], [0]]], dtype=np.float32)
        labels = np.array([[[1, 0], [0, 1]]], dtype=np.float32)
        with patch("cape.train.sample_random_subset_masks") as sample:
            sample.return_value = np.array([[0, 1], [1, 0]], dtype=np.float32)
            rows, targets = masked_examples(x, labels, 1, observed_only=True)
            sample.assert_called_once_with(2, 2, 2)
            np.testing.assert_array_equal(rows, [[3, 0, 1]])
            np.testing.assert_array_equal(targets, [[0, 1]])

        with patch("cape.train.sample_random_subset_masks") as sample:
            sample.return_value = np.array([[0, 0, 1], [1, 0, 0]], dtype=np.float32)
            rows, targets = masked_examples(
                x, labels, 1, observed_only=True, mask_time_pointer=True
            )
            sample.assert_called_once_with(2, 3, 3)
            np.testing.assert_array_equal(rows, [[3, 0, 0]])
            np.testing.assert_array_equal(targets, [[0, 1]])

    def test_predictor_selection_and_class_weights(self):
        config = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/womac.json").read_text()
        )
        self.assertEqual((config["masksper_train"], config["masksper_val"]), (232, 5))
        model = create_mlp(3, config["hidden_dim"], 2, config["predictor_dropout"])
        self.assertEqual(
            [
                layer.units if isinstance(layer, tf.keras.layers.Dense) else layer.rate
                for layer in model.layers
            ],
            [32, 0.5, 32, 0.5, 2],
        )
        x = np.ones((2, 2, 1), dtype=np.float32)
        labels = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 0]]], dtype=np.float32)
        args = SimpleNamespace(dataset="womac", masks=1, epochs=1, output="example.h5")
        with (
            patch("cape.train.create_mlp", return_value=model),
            patch.object(model, "fit") as fit,
            patch.object(model, "compile", wraps=model.compile) as compile_model,
        ):
            train_predictor((x, labels), (x, labels), config, args)
        self.assertEqual(fit.call_args.kwargs["class_weight"], {0: 0.75, 1: 1.5})
        for callback in fit.call_args.kwargs["callbacks"]:
            self.assertEqual(callback.monitor, "val_positive_pr_auc")
        (metric,) = compile_model.call_args.kwargs["metrics"]
        reference = tf.keras.metrics.AUC(curve="PR")
        labels = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1]])
        scores = np.array([[0.2, 0.8], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.4, 0.6]])
        for batch in (slice(0, 2), slice(2, 5)):
            metric.update_state(labels[batch], scores[batch])
            reference.update_state(labels[batch, 1], scores[batch, 1])
        self.assertAlmostEqual(
            float(metric.result()), float(reference.result()), places=6
        )
