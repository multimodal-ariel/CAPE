from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from .candidates import generate_candidate_templates, score_candidate_templates
from .masks import (
    execute_plan_for_instance,
    initial_masks,
    remaining_future_vector,
    time_index_vector,
)
from .representations import compute_embeddings_batched, fit_embedding_transform


def build_cluster_cache(
    X_train_np: np.ndarray,
    y_train_np: np.ndarray,
    availability_train_np: np.ndarray | None,
    emb_tower,
    classifier,
    mask_generator,
    initial_feature: int,
    config: dict[str, Any],
    k_clusters: int,
    num_candidate_plans: int,
    embedding_batch_size: int,
    seed: int,
    top_plans_per_cluster: int,
    embedding_normalization: str,
) -> dict[str, Any]:
    feature_count = int(X_train_np.shape[1])
    num_time = int(y_train_np.shape[1])
    num_modalities = feature_count // num_time
    first_mod = np.asarray(config["first_mod"], dtype=np.int32)
    acquisition_cost = float(config["acquisition_cost"])
    mod_cost = np.asarray(config["mod_cost"], dtype=np.float32)
    time_index = time_index_vector(num_time, num_modalities)
    availability_train_np = (
        (X_train_np != 0)
        if availability_train_np is None
        else np.asarray(availability_train_np, dtype=bool)
    )

    train_masks = initial_masks(
        X_train_np,
        first_mod,
        initial_feature,
        num_time,
        num_modalities,
        availability_np=availability_train_np,
    )
    current_times = np.ones(X_train_np.shape[0], dtype=np.int32)
    done = ~remaining_future_vector(
        X_train_np,
        train_masks,
        current_times,
        time_index,
        availability_np=availability_train_np,
    )

    cache: dict[str, Any] = {
        "method": "CAPE",
        "k_requested": int(k_clusters),
        "num_candidate_plans": int(num_candidate_plans),
        "top_plans_per_cluster": int(top_plans_per_cluster),
        "candidate_generation_mode": "mixed",
        "ce_reduction": "mean_valid",
        "embedding_normalization": str(embedding_normalization),
        "alpha_used_in_objective": float(acquisition_cost),
        "mod_cost": mod_cost.astype(float),
        "num_time": int(num_time),
        "num_modalities": int(num_modalities),
        "feature_count": int(feature_count),
        "by_time": {},
    }

    while True:
        active = np.where(~done & (current_times < num_time))[0]
        if active.size == 0:
            break
        current_time = int(np.min(current_times[active]))
        active_at_time = active[current_times[active] == current_time]
        print(
            "[cache] time={} active={} requested_K={}".format(
                current_time, int(active_at_time.size), int(k_clusters)
            )
        )

        embeddings = compute_embeddings_batched(
            X_train_np[active_at_time],
            train_masks[active_at_time],
            emb_tower=emb_tower,
            batch_size=embedding_batch_size,
        )
        transform_payload = fit_embedding_transform(embeddings, embedding_normalization)
        embeddings_for_cluster = transform_payload.pop("transformed_embeddings")
        actual_k = min(int(k_clusters), int(active_at_time.size))
        if actual_k <= 0:
            break

        if actual_k == 1:
            labels = np.zeros(active_at_time.shape[0], dtype=np.int32)
            centroids = embeddings_for_cluster.mean(axis=0, keepdims=True)
        else:
            kmeans = KMeans(
                n_clusters=actual_k, random_state=seed + current_time, n_init=5
            )
            labels = kmeans.fit_predict(embeddings_for_cluster).astype(np.int32)
            centroids = kmeans.cluster_centers_.astype(np.float32)
            used_labels = np.unique(labels)
            if used_labels.size != actual_k:
                remap = {
                    int(old_label): new_label
                    for new_label, old_label in enumerate(used_labels)
                }
                labels = np.asarray(
                    [remap[int(label)] for label in labels], dtype=np.int32
                )
                centroids = centroids[used_labels].astype(np.float32)
                actual_k = int(used_labels.size)

        cluster_payloads = []
        for cluster_id in range(actual_k):
            local_member_positions = np.where(labels == cluster_id)[0]
            member_indices = active_at_time[local_member_positions]
            member_embeddings = embeddings_for_cluster[local_member_positions]
            dist2 = np.sum(
                (member_embeddings - centroids[cluster_id][None, :]) ** 2, axis=1
            )
            scored_member_indices = member_indices
            cap = config.get("nearest_members", 0)
            if cap and member_indices.size > cap:
                scored_member_indices = member_indices[
                    np.argsort(dist2, kind="mergesort")[:cap]
                ]
            candidate_templates, _ = generate_candidate_templates(
                current_time=current_time,
                time_index=time_index,
                mask_generator=mask_generator,
                feature_count=feature_count,
                num_candidate_plans=num_candidate_plans,
                seed=seed + 100003 * current_time + 7919 * cluster_id,
                num_time=num_time,
                num_modalities=num_modalities,
                mod_cost=mod_cost,
                candidate_generation_mode="mixed",
                random_candidate_fraction=0.65,
                sparse_candidate_fraction=0.20,
                structured_candidate_fraction=0.15,
            )
            score_payload = score_candidate_templates(
                candidate_templates=candidate_templates,
                member_indices=scored_member_indices,
                X_train_np=X_train_np,
                y_train_np=y_train_np,
                train_masks=train_masks,
                classifier=classifier,
                alpha_used_in_objective=acquisition_cost,
                mod_cost=mod_cost,
                current_time=current_time,
                time_index=time_index,
                num_time=num_time,
                num_modalities=num_modalities,
                top_plans_per_cluster=int(top_plans_per_cluster),
                availability_train_np=availability_train_np,
            )
            top_indices = score_payload["top_indices"]
            ranked_plans = candidate_templates[top_indices]
            best_template = ranked_plans[0]
            cluster_payloads.append({"top_plan_templates": ranked_plans})

            for train_index in member_indices:
                _, _, mask_after, next_time, is_done, has_new = (
                    execute_plan_for_instance(
                        best_template,
                        X_train_np[train_index],
                        train_masks[train_index],
                        current_time=current_time,
                        time_index=time_index,
                        num_time=num_time,
                        availability_row=availability_train_np[train_index],
                    )
                )
                train_masks[train_index] = mask_after
                current_times[train_index] = int(next_time)
                done[train_index] = bool(is_done or not has_new)

        time_payload = {
            "current_time": int(current_time),
            "actual_k": int(actual_k),
            "active_train_count": int(active_at_time.size),
            "feature_count": int(feature_count),
            "centroids": centroids.astype(np.float32),
            **transform_payload,
            "clusters": cluster_payloads,
        }
        cache["by_time"][int(current_time)] = time_payload

    return cache
