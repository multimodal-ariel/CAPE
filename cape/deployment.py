import numpy as np

from .masks import initial_masks, time_index_vector
from .representations import (
    apply_embedding_transform,
    compute_embeddings_batched,
    predict_all_ts_batched,
)


def has_remaining_future_batch(
    masks: np.ndarray,
    current_times: np.ndarray,
    time_index: np.ndarray,
    availability: np.ndarray,
) -> np.ndarray:
    future = time_index[None, :] >= current_times[:, None]
    return np.any(future & availability & (masks == 0), axis=1)


def vectorized_time_payloads(
    context: dict[str, object], time_index: np.ndarray
) -> dict[int, dict[str, object]]:
    cached = context.get("_vectorized_time_payloads")
    if cached is not None:
        return cached

    prepared: dict[int, dict[str, object]] = {}
    cluster_cache = context["cluster_cache"]
    for current_time, time_payload in cluster_cache["by_time"].items():
        clusters = time_payload["clusters"]
        template_rows = []
        max_plans = 0
        for cluster_payload in clusters:
            if "top_plan_templates" in cluster_payload:
                rows = np.asarray(cluster_payload["top_plan_templates"], dtype=np.int8)
            else:
                rows = np.asarray(
                    cluster_payload["plan_template"][None, :], dtype=np.int8
                )
            template_rows.append(rows)
            max_plans = max(max_plans, int(rows.shape[0]))

        feature_count = int(time_index.size)
        templates = np.zeros((len(clusters), max_plans, feature_count), dtype=np.int8)
        valid_plan = np.zeros((len(clusters), max_plans), dtype=bool)
        stop_plan = np.zeros((len(clusters), max_plans), dtype=bool)
        future = time_index >= int(current_time)
        for cluster_idx, rows in enumerate(template_rows):
            count = int(rows.shape[0])
            templates[cluster_idx, :count, :] = rows
            valid_plan[cluster_idx, :count] = True
            stop_plan[cluster_idx, :count] = ~np.any(
                (rows > 0) & future[None, :], axis=1
            )

        prepared[int(current_time)] = {
            "raw": time_payload,
            "centroids": np.asarray(time_payload["centroids"], dtype=np.float32),
            "centroid_norm2": np.sum(
                np.asarray(time_payload["centroids"], dtype=np.float32) ** 2, axis=1
            ),
            "templates": templates,
            "valid_plan": valid_plan,
            "stop_plan": stop_plan,
        }

    context["_vectorized_time_payloads"] = prepared
    return prepared


def vectorized_select_plan_batch(
    prepared_payload: dict[str, object],
    embeddings: np.ndarray,
    masks_before: np.ndarray,
    current_time: int,
    time_index: np.ndarray,
    num_time: int,
    nearest_cluster_fallbacks: int,
    availability: np.ndarray,
) -> dict[str, np.ndarray]:
    batch_size = int(masks_before.shape[0])
    centroids = prepared_payload["centroids"]
    templates = prepared_payload["templates"]
    valid_plan = prepared_payload["valid_plan"]
    stop_plan = prepared_payload["stop_plan"]

    embeddings = np.asarray(embeddings, dtype=np.float32)
    # Subtraction and stable sorting preserve the scalar reference tie break.
    dist2 = np.sum((embeddings[:, None] - centroids[None, :]) ** 2, axis=2)
    max_clusters = min(max(int(nearest_cluster_fallbacks), 1), len(centroids))
    cluster_order = np.argsort(dist2, axis=1, kind="stable")[:, :max_clusters]
    selected = np.zeros(batch_size, dtype=bool)
    event_code = np.zeros(
        batch_size, dtype=np.int8
    )  # 0=no_valid_action, 1=normal_action, 2=stop_plan
    has_new = np.zeros(batch_size, dtype=bool)
    done_after_step = np.ones(batch_size, dtype=bool)
    next_times = np.full(batch_size, int(current_time), dtype=np.int32)
    masks_after = masks_before.copy()
    future = time_index >= int(current_time)

    max_plans = int(templates.shape[1])
    for cluster_rank in range(max_clusters):
        if bool(np.all(selected)):
            break
        cluster_ids = cluster_order[:, cluster_rank]
        for plan_rank in range(max_plans):
            pending = ~selected
            if not bool(np.any(pending)):
                break
            valid = pending & valid_plan[cluster_ids, plan_rank]
            if not bool(np.any(valid)):
                continue

            row_indices = np.where(valid)[0]
            row_clusters = cluster_ids[row_indices]
            plan_batch = templates[row_clusters, plan_rank, :]
            row_stop = stop_plan[row_clusters, plan_rank]
            row_masks = masks_before[row_indices]
            row_availability = availability[row_indices]
            new_feature_mask = (
                (plan_batch > row_masks) & future[None, :] & row_availability
            )
            row_has_new = np.any(new_feature_mask, axis=1)
            choose = row_stop | row_has_new
            if not bool(np.any(choose)):
                continue

            chosen_indices = row_indices[choose]
            selected[chosen_indices] = True

            stop_local = choose & row_stop
            if bool(np.any(stop_local)):
                stop_indices = row_indices[stop_local]
                event_code[stop_indices] = 2

            normal_local = choose & (~row_stop) & row_has_new
            if bool(np.any(normal_local)):
                normal_indices = row_indices[normal_local]
                normal_new = new_feature_mask[normal_local]
                earliest = np.min(
                    np.where(normal_new, time_index[None, :], int(num_time) + 1),
                    axis=1,
                ).astype(np.int32)
                action_mask = normal_new & (time_index[None, :] == earliest[:, None])
                updated_masks = masks_before[normal_indices].copy()
                updated_masks[action_mask] = 1
                masks_after[normal_indices] = updated_masks
                next_for_rows = earliest + 1
                next_times[normal_indices] = next_for_rows
                remaining = (
                    (time_index[None, :] >= next_for_rows[:, None])
                    & availability[normal_indices]
                    & (updated_masks == 0)
                )
                done_after_step[normal_indices] = (
                    next_for_rows >= int(num_time)
                ) | ~np.any(remaining, axis=1)
                has_new[normal_indices] = True
                event_code[normal_indices] = 1

    return {
        "mask_after": masks_after.astype(np.int8),
        "next_time": next_times,
        "done_after_step": done_after_step,
        "has_new": has_new,
        "event_code": event_code,
    }


def deploy(context):
    config = context["config"]
    config_payload = context["config_payload"]
    x_test = context["x_test"]
    num_time = context["cluster_cache"]["num_time"]
    availability_test = context["availability_test"]
    emb_tower = context["emb_tower"]
    classifier = context["classifier"]
    cluster_cache = context["cluster_cache"]

    feature_count = int(x_test.shape[1])

    num_modalities = feature_count // num_time
    time_index = time_index_vector(num_time, num_modalities)
    prepared_payloads = vectorized_time_payloads(context, time_index)
    availability = (
        (x_test != 0)
        if availability_test is None
        else np.asarray(availability_test, dtype=bool)
    )
    masks = initial_masks(
        x_test,
        np.asarray(config["first_mod"], dtype=np.int32),
        int(context["initial_feature"]),
        num_time,
        num_modalities,
        availability_np=availability,
    )

    current_times = np.ones(x_test.shape[0], dtype=np.int32)
    done = ~has_remaining_future_batch(masks, current_times, time_index, availability)
    embedding_batch_size = int(config_payload.get("embedding_batch_size", 512))
    nearest_cluster_fallbacks = int(config_payload.get("nearest_cluster_fallbacks", 5))
    event_counts = {
        "num_missing_cache_time_events": 0,
        "num_no_valid_action_events": 0,
        "num_stop_plan_events": 0,
        "num_normal_action_events": 0,
    }

    while True:
        active = np.where(~done & (current_times < num_time))[0]
        if active.size == 0:
            break
        current_time = int(np.min(current_times[active]))
        active_at_time = active[current_times[active] == current_time]
        time_payload = cluster_cache["by_time"].get(current_time)
        if time_payload is None:
            event_counts["num_missing_cache_time_events"] += int(active_at_time.size)
            done[active_at_time] = True
            continue

        embeddings = compute_embeddings_batched(
            x_test[active_at_time],
            masks[active_at_time],
            emb_tower=emb_tower,
            batch_size=embedding_batch_size,
        )
        embeddings = apply_embedding_transform(embeddings, time_payload)
        selection = vectorized_select_plan_batch(
            prepared_payloads[current_time],
            embeddings,
            masks[active_at_time],
            current_time,
            time_index,
            num_time,
            nearest_cluster_fallbacks,
            availability[active_at_time],
        )

        masks[active_at_time] = selection["mask_after"]
        current_times[active_at_time] = selection["next_time"]
        has_new = selection["has_new"]
        done[active_at_time] = selection["done_after_step"] | ~has_new
        event_codes = selection["event_code"]
        event_counts["num_normal_action_events"] += int(np.sum(event_codes == 1))
        event_counts["num_stop_plan_events"] += int(np.sum(event_codes == 2))
        event_counts["num_no_valid_action_events"] += int(np.sum(event_codes == 0))

    predictions = predict_all_ts_batched(
        x_test,
        masks,
        num_time,
        num_modalities,
        classifier,
        batch_size=int(config_payload.get("eval_batch_size", 2048)),
    )

    return masks.astype(np.int8), predictions, event_counts
