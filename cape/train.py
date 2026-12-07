"""Fit the masked predictor or one alpha-specific acquisition embedding."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import flatten, one_hot, read_split
from .embedding import (
    compute_similarity,
    create_siamese_model,
    pair_generator,
    soft_contrastive_loss,
)
from .models import load_keras_compat_model
from .predictor import add_time_pointer, create_mlp
from .profiles import (
    get_potential_features_optimized,
    sample_random_subset_masks,
    x_masked,
)


def masked_examples(x, labels, repeats, observed_only=False, mask_time_pointer=False):
    x, labels = add_time_pointer(x, labels, x.shape[1])
    width = x.shape[1] if mask_time_pointer else x.shape[1] - 1
    # Build in blocks to bound the temporary mask allocation.
    blocks, targets = [], []
    for _ in range(repeats):
        mask = sample_random_subset_masks(len(x), width, width)
        if observed_only:
            mask *= x[:, :width] != 0
        keep = mask.any(axis=1)
        block = x[keep].astype(np.float32)
        block[:, :width] *= mask[keep]
        blocks.append(block)
        targets.append(labels[keep])
    return np.concatenate(blocks), np.concatenate(targets)


def train_predictor(train, val, config, args):
    repeats = args.masks or config["masksper_train"]
    womac = args.dataset == "womac"
    x, labels = masked_examples(*train, repeats, observed_only=womac)
    # The WOMAC validation notebook also samples the time-pointer column.
    valid = masked_examples(
        *val, config["masksper_val"], observed_only=womac, mask_time_pointer=womac
    )
    model = create_mlp(
        x.shape[1],
        config["hidden_dim"],
        labels.shape[-1],
        config.get("predictor_dropout", 0.0),
    )
    class_weight = None
    if args.dataset == "synthetic":
        metric, monitor = "accuracy", "val_accuracy"
    elif womac:
        # Compute balanced weights from valid visits before mask augmentation.
        counts = train[1].sum(axis=(0, 1))
        class_weight = {
            i: float(counts.sum() / (np.count_nonzero(counts) * n)) if n else 0.0
            for i, n in enumerate(counts)
        }
        metric = tf.keras.metrics.AUC(
            name="positive_pr_auc",
            curve="PR",
            multi_label=True,
            num_labels=2,
            label_weights=[0.0, 1.0],
        )
        monitor = "val_positive_pr_auc"
    else:
        metric = tf.keras.metrics.AUC(name="auc", multi_label=True)
        monitor = "val_auc"
    # On CPU, submit multiple synthetic minibatches per call to the TensorFlow runtime.
    cpu_synthetic = args.dataset == "synthetic" and not tf.config.list_physical_devices(
        "GPU"
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=[metric],
        steps_per_execution=128 if cpu_synthetic else 1,
    )
    model.fit(
        x,
        labels,
        validation_data=valid,
        class_weight=class_weight,
        epochs=args.epochs or config.get("predictor_epochs", config["epochs"]),
        batch_size=config.get("predictor_batch_size", config["batch_size"]),
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="max", patience=10),
            tf.keras.callbacks.ModelCheckpoint(
                str(args.output), monitor=monitor, mode="max", save_best_only=True
            ),
        ],
    )


def training_pairs(x, labels, predictor, config, alpha):
    visits = labels.shape[1]
    costs = config["mod_cost"]
    x, mask = x_masked(
        x, x.shape[1], visits, len(costs), mask_ratio=config["mask_ratio"]
    )
    profiles = get_potential_features_optimized(
        x,
        labels,
        predictor,
        mask,
        alpha,
        d=x.shape[1],
        num_masks=config["embedding_num_masks"],
        topk=5,
        num_timestamps=visits,
        num_modalities=len(costs),
        mod_cost=costs,
        mask_ratio=config["mask_ratio"],
    )
    partners, _, paired_profiles = pair_generator(x, labels, profiles)
    return (x * mask, partners * mask), compute_similarity(profiles, paired_profiles)


def train_embedding(train, val, config, args):
    predictor = load_keras_compat_model(args.predictor)
    model = create_siamese_model(
        flatten(train[0]).shape[1],
        config["embedding_dim"],
        config["embedding_dim"],
        hidden_layers=config.get("embedding_hidden_layers", 3),
        activation=config.get("embedding_activation", "leaky_relu"),
    )
    optimizer = tf.keras.optimizers.Adam()
    batch_size = config["batch_size"]

    @tf.function(reduce_retracing=True)
    def update(inputs, similarity):
        with tf.GradientTape() as tape:
            first, second = model(inputs, training=True)
            loss = soft_contrastive_loss(first, second, similarity)
        optimizer.apply_gradients(
            zip(
                tape.gradient(loss, model.trainable_variables),
                model.trainable_variables,
            )
        )

    dataset = (
        tf.data.Dataset.from_tensor_slices((flatten(train[0]), train[1]))
        .shuffle(10000)
        .batch(batch_size)
    )
    validation = tf.data.Dataset.from_tensor_slices((flatten(val[0]), val[1])).batch(
        batch_size
    )
    fixed_validation = []
    best = np.inf
    for epoch in range(args.epochs or config["epochs"]):
        for x, labels in dataset:
            update(*training_pairs(x, labels, predictor, config, args.alpha))
        if not fixed_validation:
            fixed_validation = [
                training_pairs(x, labels, predictor, config, args.alpha)
                for x, labels in validation
            ]
        loss = np.mean(
            [
                soft_contrastive_loss(
                    *model(inputs, training=False), similarity
                ).numpy()
                for inputs, similarity in fixed_validation
            ]
        )
        if loss < best:
            model.save(args.output, include_optimizer=False)
            best = loss
        print(f"Epoch {epoch + 1}, validation contrastive loss {loss:.7f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predictor", "embedding"))
    parser.add_argument(
        "dataset", choices=("synthetic", "adni", "womac", "klg", "iliadd")
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--masks", type=int, help="Override training mask count for a smoke run"
    )
    parser.add_argument(
        "--limit", type=int, help="Use the first N training and validation examples"
    )
    args = parser.parse_args()
    if args.stage == "embedding" and (args.predictor is None or args.alpha is None):
        parser.error("embedding training requires --predictor and --alpha")
    tf.keras.utils.set_random_seed(args.seed)
    config = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs" / f"{args.dataset}.json"
        ).read_text()
    )
    if args.masks:
        config["embedding_num_masks"] = args.masks
    data = args.data or Path("data") / args.dataset
    if args.dataset == "synthetic" and (data / "generator.json").is_file():
        config["classes"] = json.loads((data / "generator.json").read_text())["classes"]
    splits = []
    for split in ("train", "val"):
        x, y, _ = read_split(args.dataset, data, split)
        splits.append((x[: args.limit], one_hot(y[: args.limit], config["classes"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    train = train_predictor if args.stage == "predictor" else train_embedding
    train(*splits, config, args)


if __name__ == "__main__":
    main()
