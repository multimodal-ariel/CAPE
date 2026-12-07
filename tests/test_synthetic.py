import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cape.curve import write_summary
from cape.synthetic import generate, running_labels


class SyntheticData(unittest.TestCase):
    def test_paper_example(self):
        digits, counts, expected = (
            np.array(list(value), dtype=int)
            for value in ("1010220110", "2101021010", "0011333444")
        )
        np.testing.assert_array_equal(running_labels(digits, counts), expected)

    def test_archived_split_contents_and_order(self):
        hashes = {
            "train": "286be7cb868239d32354ee9c7660ac1355364cb2e278b213aa7b1a190bbdac1c",
            "val": "deb9a84b7b43b6a33c7a994b180dc9c7b62fed3788777a49eefba29e5ce65117",
            "test": "b2d669f27dab77325917d210c12b315a2bc51f6596aee00422cd4acea4d3fa61",
        }
        with tempfile.TemporaryDirectory() as directory:
            generate(Path(directory))
            for split, expected in hashes.items():
                with (
                    self.subTest(split=split),
                    np.load(Path(directory) / f"{split}.npz") as data,
                ):
                    hash_value = hashlib.sha256(data["x"].astype("<f8").tobytes())
                    hash_value.update(data["y"].astype("<i8").tobytes())
                    self.assertEqual(hash_value.hexdigest(), expected)

    def test_default_splits_and_countdowns(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/synthetic.json"
        config = json.loads(config_path.read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generate(root)
            meta = json.loads((root / "generator.json").read_text())
            self.assertEqual(meta, {"mode": "archive", "seed": 42, "classes": 10})
            self.assertEqual(config["classes"], 10)
            for split, count in (("train", 5600), ("val", 1200), ("test", 1200)):
                with self.subTest(split=split), np.load(root / f"{split}.npz") as data:
                    raw = data["x_raw"]
                    self.assertEqual(raw.shape, (count, 10, 2))
                    digits, counter = raw[:, :, 0], raw[:, :, 1]
                    # A countdown starts at visit zero and immediately after each zero.
                    starts = np.column_stack(
                        (np.ones(count, dtype=bool), counter[:, :-1] == 0)
                    )
                    np.testing.assert_allclose(
                        np.bincount(digits.ravel()) / digits.size,
                        [1 / 3] * 3,
                        atol=0.025,
                    )
                    reset = counter[starts]
                    np.testing.assert_allclose(
                        np.bincount(reset, minlength=3) / reset.size,
                        [0, 0.5, 0.5],
                        atol=0.025,
                    )
                    self.assertFalse(
                        np.any((counter[:, :-1] == 0) & (counter[:, 1:] == 0))
                    )
                    continuing = counter[:, :-1] > 0
                    np.testing.assert_array_equal(
                        counter[:, 1:][continuing], counter[:, :-1][continuing] - 1
                    )
                    np.testing.assert_array_equal(
                        data["y"], np.cumsum(digits * (counter == 0), axis=1)
                    )
                    if split == "train":
                        mean, std = raw.mean(), raw.std()
                    np.testing.assert_allclose(data["x"], (raw - mean) / std)

    def test_synthetic_networks_and_operating_points(self):
        from tensorflow.keras.layers import Dense
        from cape.embedding import create_siamese_model
        from cape.predictor import create_mlp

        config = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/synthetic.json").read_text()
        )
        self.assertNotIn("first_mod", config)
        self.assertEqual(config["mod_cost"], [1, 1])
        self.assertEqual(
            config["alphas"], [0.0009, 0.002, 0.006, 0.008, 0.01, 0.02, 0.03]
        )
        predictor = create_mlp(21, config["hidden_dim"], config["classes"])
        tower = create_siamese_model(
            20,
            config["embedding_dim"],
            config["embedding_dim"],
            hidden_layers=config["embedding_hidden_layers"],
            activation=config["embedding_activation"],
        ).get_layer("BaseEmbeddingModel")

        def dense_layers(model):
            return [
                (layer.units, layer.activation.__name__)
                for layer in model.layers
                if isinstance(layer, Dense)
            ]

        self.assertEqual(
            dense_layers(predictor), [(10, "relu"), (10, "relu"), (10, "softmax")]
        )
        self.assertEqual(dense_layers(tower), [(32, "relu")] * 4 + [(32, "linear")])


class SyntheticCurve(unittest.TestCase):
    def test_five_distinct_seeds_per_alpha(self):
        rows = [
            dict(partition_seed=seed, avg_cost=seed, accuracy=seed / 4, alpha=alpha)
            for alpha in (0.006, 0.03)
            for seed in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curve.csv"
            for incomplete in (rows[:-1], rows[:-1] + [rows[-2]]):
                with self.assertRaisesRegex(ValueError, "five distinct"):
                    write_summary(incomplete, path)
                self.assertFalse(path.exists())
            write_summary(rows, path)
            with path.open() as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(len(summary), 2)
            for row in summary:
                self.assertEqual(int(row["runs"]), 5)
                self.assertEqual(float(row["accuracy"]), 0.5)
                self.assertEqual(float(row["mean_cost"]), 2)
                self.assertAlmostEqual(float(row["accuracy_se"]), np.sqrt(0.5) / 4)
                self.assertAlmostEqual(float(row["cost_se"]), np.sqrt(0.5))
