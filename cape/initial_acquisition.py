"""Choose first-visit modalities using validation queries and training neighbors."""

import numpy as np

from .data import flatten, one_hot
from .representations import compute_embeddings_batched
from .scoring import score_plans


def sample_plans(rng, count, width, ratio):
    sizes = rng.randint(max(1, int(width * ratio)), size=count)
    order = rng.random_sample((count, width)).argsort(axis=1)
    plans = np.empty((count, width), dtype=bool)
    np.put_along_axis(plans, order, np.arange(width) < sizes[:, None], axis=1)
    return plans


def select_initial_modalities(train, validation, classifier, tower, config, seed):
    """Minimize mean best continuation objective over first-visit validation queries."""
    x, labels, available = train
    visits = x.shape[1]
    costs = config["mod_cost"]
    modalities = len(costs)
    x, available = flatten(x), flatten(available)
    y = one_hot(labels, classifier.output_shape[-1])
    limit = config["initial_search_queries"]
    queries = flatten(validation[0][:limit])
    query_available = flatten(validation[2][:limit])
    if not len(x) or not len(queries):
        raise ValueError(
            "Initial acquisition search needs training and validation examples"
        )
    rng = np.random.RandomState(seed)
    candidates = np.unique(rng.randint(2, size=(50, modalities)), axis=0)
    best_value = np.inf
    for candidate in candidates:
        start = np.zeros((1, x.shape[1]), dtype=bool)
        start[:, ::visits] = candidate
        reference = compute_embeddings_batched(x, start & available, tower, 512)
        embedded = compute_embeddings_batched(
            queries, start & query_available, tower, 512
        )
        minima = []
        for query, observed in zip(embedded, query_available):
            distances = np.sum(np.square(reference - query), axis=1)
            neighbors = np.argsort(distances, kind="stable")[:5]
            plans = sample_plans(
                rng, config["initial_search_plans"], x.shape[1], config["mask_ratio"]
            )
            plans[0] = False  # The initial measurements alone are also a candidate.
            plans[:, ::visits] = candidate
            plans = np.unique(plans & observed, axis=0)
            usable = available[neighbors]
            loss, cost = score_plans(
                plans,
                x[neighbors],
                y[neighbors],
                np.zeros_like(usable),
                usable,
                classifier,
                0,
                costs,
            )
            minima.append((loss + config["acquisition_cost"] * cost).mean(axis=1).min())
        value = np.mean(minima)
        if value < best_value:
            best_value, best = value, candidate
    if not np.isfinite(best_value):
        raise ValueError("Initial acquisition search produced no finite objective")
    return best.tolist()
