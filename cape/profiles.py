from functools import lru_cache

import numpy as np
import tensorflow as tf

_CURRENT_GRAPH_CACHE = {}
_LAZY_CANDIDATE_GRAPH_CACHE = {}


def sample_random_subset_masks(num_rows, width, max_subset_size_exclusive):
    """Vectorized uniform subset sampler (same size/subset distribution)."""
    subset_sizes = np.random.randint(max_subset_size_exclusive, size=num_rows)
    permutation = np.argsort(
        np.random.random_sample((num_rows, width)),
        axis=1,
    )
    ranks = np.empty_like(permutation, dtype=np.int32)
    rows = np.arange(num_rows, dtype=np.int32)[:, None]
    ranks[rows, permutation] = np.arange(width, dtype=np.int32)[None, :]
    return (ranks < subset_sizes[:, None]).astype(np.float32, copy=False)


def x_masked(
    x, d, num_timestamps, num_modalities, max_mask_features=None, mask_ratio=1.0
):
    # make sure x is numpy for mask generation
    if isinstance(x, tf.Tensor):
        x_np = x.numpy()
    else:
        x_np = np.asarray(x)
    N = x_np.shape[0]

    max_subset_size = max(1, int(d * (3 / 5)))
    ratio_cap = max(0.0, float(mask_ratio))
    ratio_subset_size = max(1, int(d * ratio_cap))
    max_subset_size = min(max_subset_size, ratio_subset_size)
    if max_mask_features is not None:
        max_subset_size = min(max_subset_size, int(max_mask_features) + 1)

    def sample_masks(num_rows):
        masks = sample_random_subset_masks(
            num_rows=num_rows,
            width=d,
            max_subset_size_exclusive=max_subset_size,
        )
        # ensure there is no 1 at the last timestep of each modality
        masks[:, num_timestamps - 1 :: num_timestamps] = 0.0
        return masks

    masks = sample_masks(N)
    masks_zero = np.sum(masks * x_np, axis=1) == 0

    # Rejection sampling row-wise preserves the same per-row distribution and avoids
    # regenerating masks that were already valid.
    eligible = x_np.reshape(N, num_modalities, num_timestamps)[:, :, :-1].any(
        axis=(1, 2)
    )
    if max_subset_size == 1:
        return x_np.copy(), tf.convert_to_tensor(masks, dtype=tf.float32)
    while np.any(masks_zero & eligible):
        masks_zero &= eligible
        masks[masks_zero] = sample_masks(int(masks_zero.sum()))
        masks_zero = np.sum(masks * x_np, axis=1) == 0

    return x_np.copy(), tf.convert_to_tensor(masks, dtype=tf.float32)


@lru_cache(maxsize=None)
def get_temporal_helpers(num_timestamps, num_modalities):
    ts = np.arange(num_timestamps, dtype=np.int64)
    time_indices = np.tile(ts, num_modalities)
    prefix_time_mask = ts[:, None] >= time_indices[None, :]
    return ts, prefix_time_mask


def profiles_from_lazy_candidate_losses(
    current_loss,
    future_loss,
    new_masks,
    prev_masks,
    final_last_index,
    batch_size,
    num_masks,
    d,
    topk,
    num_timestamps,
    num_modalities,
):
    """Construct ζ while materializing only the few masks selected by NOCT."""
    distributions = np.empty((batch_size, d + 1), dtype=np.float32)
    future_loss_matrix = np.asarray(future_loss).reshape(batch_size, num_masks)
    new_segments = np.asarray(new_masks).reshape(
        num_masks,
        num_modalities,
        num_timestamps,
    )
    previous_segments = np.asarray(prev_masks).reshape(
        batch_size,
        num_modalities,
        num_timestamps,
    )
    time_axis = np.arange(num_timestamps, dtype=np.int32)
    orders = np.argsort(future_loss_matrix, axis=1)
    suffix_ids = {}
    for visit in np.unique(final_last_index):
        future_bits = new_segments[:, :, time_axis > visit].reshape(num_masks, -1)
        packed = np.packbits(future_bits.astype(bool), axis=1)
        suffix_ids[visit] = np.unique(packed, axis=0, return_inverse=True)[1]
    for i, order in enumerate(orders):
        visit = final_last_index[i]
        min_current_loss = current_loss[i]
        ids = suffix_ids[visit][order]
        _, positions = np.unique(ids, return_index=True)
        chosen = order[np.sort(positions)[:topk]]
        unique_min_k_subsets = np.where(
            time_axis > visit, new_segments[chosen], previous_segments[i]
        ).reshape(-1, d)
        unique_min_k_future_loss = future_loss_matrix[i, chosen]

        if unique_min_k_subsets.shape[0] <= 1:
            topk_min = topk
            if np.equal(unique_min_k_subsets[0], prev_masks[i]).all():
                termination = np.ones(topk)
                unique_min_k_subsets = np.repeat(
                    prev_masks[i][None, :],
                    topk,
                    axis=0,
                )
                subset_losses = np.ones(topk) * min_current_loss
            else:
                if unique_min_k_future_loss[0] >= min_current_loss:
                    termination = np.ones(topk)
                    unique_min_k_subsets = np.repeat(
                        prev_masks[i][None, :],
                        topk,
                        axis=0,
                    )
                    subset_losses = np.ones(topk) * min_current_loss
                else:
                    termination = np.zeros(topk)
                    unique_min_k_subsets = np.repeat(
                        unique_min_k_subsets[0][None, :],
                        topk,
                        axis=0,
                    )
                    subset_losses = np.repeat(
                        unique_min_k_future_loss[0],
                        topk,
                    )
        else:
            topk_min = min(topk, unique_min_k_subsets.shape[0])
            termination = np.zeros(topk_min)
            subset_losses = unique_min_k_future_loss[:topk_min]
            terminate_candidates = np.round(
                unique_min_k_future_loss[:topk_min], 5
            ) > np.round(min_current_loss, 5)
            termination[terminate_candidates] = 1
            unique_min_k_subsets[:topk_min][terminate_candidates] = prev_masks[i]

        unique_min_k_subsets = unique_min_k_subsets[:topk_min]
        unique_min_k_subsets[:, :d] -= prev_masks[i]
        unique_min_k_subsets = np.concatenate(
            [unique_min_k_subsets, termination[:, None]],
            axis=1,
        )
        denominator = np.sum(
            unique_min_k_subsets,
            axis=1,
            keepdims=True,
        )
        denominator[denominator < 1e-12] = 1e-12
        unique_min_k_subsets /= denominator
        subset_losses = subset_losses[:topk_min]
        weights = np.exp(-subset_losses)
        weights /= np.sum(weights)
        distributions[i] = np.sum(
            unique_min_k_subsets * weights[:, None],
            axis=0,
        )

    distributions = tf.convert_to_tensor(distributions, dtype=tf.float32)
    return distributions / (tf.reduce_sum(distributions, axis=1, keepdims=True) + 1e-12)


def _current_loss_graph(
    classifier,
    acquisition_cost,
    mod_cost,
    num_timestamps,
    num_modalities,
    feature_count,
):
    """Build one non-XLA current-mask scoring graph per fixed configuration."""
    mod_cost_np = np.asarray(mod_cost, dtype=np.float32)
    cache_key = (
        id(classifier),
        float(acquisition_cost),
        mod_cost_np.tobytes(),
        int(num_timestamps),
        int(num_modalities),
        int(feature_count),
    )
    cached = _CURRENT_GRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    _, prefix_time_mask = get_temporal_helpers(num_timestamps, num_modalities)
    prefix_tensor = tf.constant(prefix_time_mask, dtype=tf.float32)
    weighted_mod_cost = tf.constant(
        float(acquisition_cost) * mod_cost_np,
        dtype=tf.float32,
    )
    timestamps = tf.cast(tf.range(num_timestamps), tf.float32)

    @tf.function(autograph=False, reduce_retracing=True, jit_compile=False)
    def score(y_tensor, x_tensor, mask_tensor):
        sample_count = tf.shape(x_tensor)[0]
        masked = (
            x_tensor[:, None, :] * mask_tensor[:, None, :] * prefix_tensor[None, :, :]
        )
        time_feature = tf.broadcast_to(
            timestamps[None, :, None],
            (sample_count, num_timestamps, 1),
        )
        classifier_inputs = tf.concat([masked, time_feature], axis=-1)
        flat_inputs = tf.reshape(
            classifier_inputs,
            (-1, feature_count + 1),
        )
        flat_predictions = classifier(flat_inputs, training=False)
        predictions = tf.reshape(
            flat_predictions,
            (sample_count, num_timestamps, -1),
        )
        per_timestep = tf.nn.softmax_cross_entropy_with_logits(
            labels=y_tensor,
            logits=predictions,
        )
        valid = tf.cast(tf.reduce_sum(y_tensor, axis=-1) != 0, tf.float32)
        prediction_loss = tf.reduce_sum(
            per_timestep * valid,
            axis=-1,
        ) / tf.maximum(
            tf.reduce_sum(valid, axis=-1),
            1.0,
        )
        mask_3d = tf.reshape(
            mask_tensor,
            (-1, num_modalities, num_timestamps),
        )
        per_modality = tf.reduce_sum(mask_3d, axis=2)
        acquisition_loss = tf.reduce_sum(
            per_modality * weighted_mod_cost[None, :],
            axis=1,
        )
        return prediction_loss + acquisition_loss

    _CURRENT_GRAPH_CACHE[cache_key] = score
    return score


def compute_loss_timestep_tensorflow(
    y_true,
    x_data,
    mask,
    classifier,
    acquisition_cost,
    mod_cost,
    num_timestamps,
    num_modalities,
    predict_batch_size,
):
    """Score the current masks in a cached TensorFlow graph without XLA."""
    del predict_batch_size
    x_tensor = tf.convert_to_tensor(x_data, dtype=tf.float32)
    mask_tensor = tf.convert_to_tensor(mask, dtype=tf.float32)
    y_tensor = tf.convert_to_tensor(y_true, dtype=tf.float32)
    scorer = _current_loss_graph(
        classifier,
        acquisition_cost,
        mod_cost,
        num_timestamps,
        num_modalities,
        int(x_tensor.shape[-1]),
    )
    return scorer(y_tensor, x_tensor, mask_tensor).numpy()


def _lazy_candidate_loss_graph(
    classifier,
    acquisition_cost,
    mod_cost,
    num_timestamps,
    num_modalities,
    feature_count,
):
    """Build candidates and score them in one non-XLA device graph."""
    mod_cost_np = np.asarray(mod_cost, dtype=np.float32)
    cache_key = (
        id(classifier),
        float(acquisition_cost),
        mod_cost_np.tobytes(),
        int(num_timestamps),
        int(num_modalities),
        int(feature_count),
    )
    cached = _LAZY_CANDIDATE_GRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    _, prefix_time_mask = get_temporal_helpers(num_timestamps, num_modalities)
    prefix_tensor = tf.constant(prefix_time_mask, dtype=tf.float32)
    weighted_mod_cost = tf.constant(
        float(acquisition_cost) * mod_cost_np,
        dtype=tf.float32,
    )
    timestamps = tf.cast(tf.range(num_timestamps), tf.float32)
    discrete_timestamps = tf.range(num_timestamps, dtype=tf.int32)

    @tf.function(autograph=False, reduce_retracing=True, jit_compile=False)
    def score(
        y_tensor,
        x_tensor,
        prev_masks_tensor,
        new_masks_tensor,
        final_last_index_tensor,
    ):
        batch_size = tf.shape(x_tensor)[0]
        candidate_count = tf.shape(new_masks_tensor)[0]
        previous_segments = tf.reshape(
            prev_masks_tensor,
            (batch_size, num_modalities, num_timestamps),
        )
        new_segments = tf.reshape(
            new_masks_tensor,
            (candidate_count, num_modalities, num_timestamps),
        )
        future_time = (
            discrete_timestamps[None, None, None, :]
            > final_last_index_tensor[:, None, None, None]
        )
        mask_4d = tf.where(
            future_time,
            new_segments[None, :, :, :],
            previous_segments[:, None, :, :],
        )
        masks_tensor = tf.reshape(
            mask_4d,
            (batch_size, candidate_count, feature_count),
        )
        masked = (
            x_tensor[:, None, None, :]
            * masks_tensor[:, :, None, :]
            * prefix_tensor[None, None, :, :]
        )
        time_feature = tf.broadcast_to(
            timestamps[None, None, :, None],
            (batch_size, candidate_count, num_timestamps, 1),
        )
        flat_inputs = tf.reshape(
            tf.concat([masked, time_feature], axis=-1),
            (-1, feature_count + 1),
        )
        flat_predictions = classifier(flat_inputs, training=False)
        predictions = tf.reshape(
            flat_predictions,
            (batch_size, candidate_count, num_timestamps, -1),
        )
        labels = tf.broadcast_to(
            y_tensor[:, None, :, :],
            tf.shape(predictions),
        )
        per_timestep = tf.nn.softmax_cross_entropy_with_logits(
            labels=labels,
            logits=predictions,
        )
        valid = tf.cast(tf.reduce_sum(y_tensor, axis=-1) != 0, tf.float32)
        prediction_loss = tf.reduce_sum(
            per_timestep * valid[:, None, :],
            axis=-1,
        ) / tf.maximum(
            tf.reduce_sum(valid, axis=-1)[:, None],
            1.0,
        )
        per_modality = tf.reduce_sum(mask_4d, axis=-1)
        acquisition_loss = tf.reduce_sum(
            per_modality * weighted_mod_cost[None, None, :],
            axis=-1,
        )
        return prediction_loss + acquisition_loss

    _LAZY_CANDIDATE_GRAPH_CACHE[cache_key] = score
    return score


def compute_lazy_candidate_losses_tensorflow(
    y_true,
    x_data,
    prev_masks,
    new_masks,
    final_last_index,
    classifier,
    acquisition_cost,
    mod_cost,
    num_timestamps,
    num_modalities,
):
    x_tensor = tf.convert_to_tensor(x_data, dtype=tf.float32)
    scorer = _lazy_candidate_loss_graph(
        classifier,
        acquisition_cost,
        mod_cost,
        num_timestamps,
        num_modalities,
        int(x_tensor.shape[-1]),
    )
    return scorer(
        tf.convert_to_tensor(y_true, dtype=tf.float32),
        x_tensor,
        tf.convert_to_tensor(prev_masks, dtype=tf.float32),
        tf.convert_to_tensor(new_masks, dtype=tf.float32),
        tf.convert_to_tensor(final_last_index, dtype=tf.int32),
    ).numpy()


def get_potential_features_optimized(
    x,
    y,
    classifier,
    prev_masks,
    acquisition_cost,
    d=None,
    num_masks=1000,
    topk=5,
    num_timestamps=None,
    num_modalities=None,
    mod_cost=None,
    predict_batch_size=8192,
    max_mask_features=None,
    mask_ratio=1.0,
    candidate_chunk_size=64,
):
    """Chunk candidate scoring on GPU without repeating x/y for every plan."""
    x_np = np.asarray(x, dtype=np.float32)
    y_np = np.asarray(y, dtype=np.float32)
    prev_masks_np = np.asarray(prev_masks, dtype=np.float32)
    batch_size = int(x_np.shape[0])
    candidate_max_subset_size = max(1, int(d))
    ratio_subset_size = max(1, int(int(d) * max(0.0, float(mask_ratio))))
    candidate_max_subset_size = min(candidate_max_subset_size, ratio_subset_size)
    if max_mask_features is not None:
        candidate_max_subset_size = min(
            candidate_max_subset_size, int(max_mask_features) + 1
        )
    new_masks = sample_random_subset_masks(
        num_rows=int(num_masks),
        width=int(d),
        max_subset_size_exclusive=candidate_max_subset_size,
    )

    previous_segments = prev_masks_np.reshape(
        batch_size, num_modalities, num_timestamps
    )
    time_axis = np.arange(num_timestamps, dtype=np.int32)
    last_indices = np.where(previous_segments == 1, time_axis[None, None, :], -1)
    final_last_index = np.max(last_indices, axis=(1, 2))

    current_loss = compute_loss_timestep_tensorflow(
        y_np,
        x_np,
        prev_masks_np,
        classifier,
        acquisition_cost,
        mod_cost,
        num_timestamps,
        num_modalities,
        predict_batch_size,
    )

    candidate_losses = compute_lazy_candidate_losses_tensorflow(
        y_np,
        x_np,
        prev_masks_np,
        new_masks,
        final_last_index,
        classifier,
        acquisition_cost,
        mod_cost,
        num_timestamps,
        num_modalities,
    )
    return profiles_from_lazy_candidate_losses(
        current_loss=current_loss,
        future_loss=candidate_losses,
        new_masks=new_masks,
        prev_masks=prev_masks_np,
        final_last_index=final_last_index,
        batch_size=batch_size,
        num_masks=int(num_masks),
        d=int(d),
        topk=int(topk),
        num_timestamps=int(num_timestamps),
        num_modalities=int(num_modalities),
    )
