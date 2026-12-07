"""Construct a partition policy or evaluate a saved policy on held-out sequences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import flatten, one_hot, read_split
from .deployment import deploy
from .initial_acquisition import select_initial_modalities
from .metrics import compute_metrics
from .models import load_keras_compat_model, load_siamese_embedding_tower
from .partition import build_cluster_cache

ROOT = Path(__file__).resolve().parent.parent


def settings(dataset, alpha):
    config = json.loads((ROOT / "configs" / f"{dataset}.json").read_text())
    config["acquisition_cost"] = alpha
    return config


def random_masks(width, count):
    """Match the archived permutation-of-identity sampler and final row shuffle."""

    def sample(_):
        rows = np.empty((count, width), dtype=np.int8)
        for row in rows:
            permutation = np.random.permutation(width)
            row[:] = permutation < np.random.randint(width)
        return rows[np.random.permutation(count)]

    return sample


def policy_identity(
    dataset, config, predictor, embedding, partition_seed, embedding_seed
):
    return {
        "dataset": dataset,
        **({"first_mod": config["first_mod"]} if "first_mod" in config else {}),
        "mod_cost": config["mod_cost"],
        "partition_seed": partition_seed,
        "embedding_seed": embedding_seed,
        "predictor_sha256": hashlib.sha256(predictor.read_bytes()).hexdigest(),
        "embedding_sha256": hashlib.sha256(embedding.read_bytes()).hexdigest(),
    }


def save_policy(path, cache, identity):
    arrays = {"num_time": cache["num_time"], "alpha": cache["alpha_used_in_objective"]}
    arrays["identity"] = json.dumps(identity, sort_keys=True)
    for visit, state in cache["by_time"].items():
        for key in ("centroids", "embedding_mean", "embedding_std"):
            arrays[f"{visit}_{key}"] = state[key]
        plans = [item["top_plan_templates"] for item in state["clusters"]]
        arrays[f"{visit}_counts"] = [len(row) for row in plans]
        arrays[f"{visit}_plans"] = np.concatenate(plans)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_policy(path, alpha, identity):
    with np.load(path) as arrays:
        if float(arrays["alpha"]) != alpha:
            raise ValueError("Cache alpha differs from the requested policy")
        saved = json.loads(str(arrays["identity"]))
        first_mod = saved.get("first_mod")
        if (
            not isinstance(first_mod, list)
            or len(first_mod) != len(identity["mod_cost"])
            or any(bit not in (0, 1) for bit in first_mod)
        ):
            raise ValueError("Invalid initial modalities in saved policy")
        if saved != {"first_mod": first_mod, **identity}:
            raise ValueError(
                "Cache model weights, dataset, costs, initial mask or seeds differ"
            )
        cache = {
            "num_time": int(arrays["num_time"]),
            "by_time": {},
            "first_mod": first_mod,
        }
        for visit in range(1, cache["num_time"]):
            prefix = f"{visit}_"
            if prefix + "centroids" not in arrays:
                continue
            state = {
                key: arrays[prefix + key]
                for key in ("centroids", "embedding_mean", "embedding_std")
            }
            counts = arrays[prefix + "counts"]
            groups = np.split(arrays[prefix + "plans"], np.cumsum(counts)[:-1])
            state.update(
                standardize=True,
                l2=True,
                clusters=[{"top_plan_templates": g} for g in groups],
            )
            cache["by_time"][visit] = state
    return cache


def fit(dataset, data, config, classifier, tower, seed, plans):
    splits = [read_split(dataset, data, phase) for phase in ("train", "val")]
    config["first_mod"] = select_initial_modalities(
        *splits, classifier, tower, config, seed
    )
    x, labels, available = [np.concatenate(arrays) for arrays in zip(*splits)]
    x = flatten(x)
    return build_cluster_cache(
        x,
        one_hot(labels, classifier.output_shape[-1]),
        flatten(available),
        tower,
        classifier,
        random_masks(x.shape[1], plans),
        0,
        config,
        config["clusters"],
        plans,
        512,
        seed,
        10,
        "standardize_l2",
    )


def evaluate(dataset, data, config, classifier, tower, cache):
    x, labels, available = read_split(dataset, data, "test")
    labels = one_hot(labels, classifier.output_shape[-1])
    masks, predictions, events = deploy(
        dict(
            config=config,
            config_payload={},
            x_test=flatten(x),
            availability_test=flatten(available),
            emb_tower=tower,
            classifier=classifier,
            cluster_cache=cache,
            initial_feature=0,
        )
    )
    metrics = compute_metrics(
        dataset,
        predictions,
        labels,
        np.ones(labels.shape[:2], dtype=bool),
        config["mod_cost"],
        masks,
    )
    return metrics, masks, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=("synthetic", "adni", "womac", "klg", "iliadd")
    )
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--embedding-seed", type=int, default=2)
    parser.add_argument(
        "--seed", type=int, default=0, help="Partition and candidate seed"
    )
    parser.add_argument("--plans", type=int, default=5000)
    parser.add_argument(
        "--cache", type=Path, help="Evaluate an existing policy without refitting"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    data = args.data or Path("data") / args.dataset
    config = settings(args.dataset, args.alpha)
    base = Path("checkpoints") / args.dataset
    predictor = args.predictor or base / "predictor.h5"
    embedding = args.embedding or base / f"siamese_{args.dataset}_{args.alpha}.h5"
    for model_path, option in ((predictor, "--predictor"), (embedding, "--embedding")):
        if not model_path.is_file():
            parser.error(
                f"Missing {model_path}. Pass {option} with a locally trained model."
            )
    identity = policy_identity(
        args.dataset, config, predictor, embedding, args.seed, args.embedding_seed
    )
    classifier = load_keras_compat_model(predictor)
    tower = load_siamese_embedding_tower(embedding)
    output = (
        args.output
        / args.dataset
        / f"embedding_{args.embedding_seed}"
        / f"seed_{args.seed}"
        / str(args.alpha)
    )
    output.mkdir(parents=True, exist_ok=True)
    if args.cache:
        cache = load_policy(args.cache, args.alpha, identity)
        config["first_mod"] = cache["first_mod"]
    else:
        cache = fit(
            args.dataset, data, config, classifier, tower, args.seed, args.plans
        )
        identity["first_mod"] = config["first_mod"]
        save_policy(output / "policy.npz", cache, identity)
    metrics, _, _ = evaluate(args.dataset, data, config, classifier, tower, cache)
    metrics.update(
        alpha=args.alpha, partition_seed=args.seed, embedding_seed=args.embedding_seed
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
