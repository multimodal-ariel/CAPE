from __future__ import annotations

from typing import Any

import numpy as np

from .masks import unique_rows_preserve_order
from .scoring import score_plans


def generate_candidate_templates(
    current_time: int,
    time_index: np.ndarray,
    mask_generator,
    feature_count: int,
    num_candidate_plans: int,
    seed: int,
    num_time: int,
    num_modalities: int,
    mod_cost: np.ndarray,
    candidate_generation_mode: str,
    random_candidate_fraction: float,
    sparse_candidate_fraction: float,
    structured_candidate_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    num_candidate_plans = max(int(num_candidate_plans), 1)
    candidate_generation_mode = str(candidate_generation_mode)
    if candidate_generation_mode not in {"random", "mixed"}:
        raise ValueError(
            "Unsupported candidate_generation_mode={}".format(candidate_generation_mode)
        )
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    future_indices = np.where(time_index >= int(current_time))[0].astype(np.int32)
    mod_cost = np.asarray(mod_cost, dtype=np.float64)

    component_rows: list[np.ndarray] = []
    counts = {
        "candidate_count_stop": 1,
        "candidate_count_random": 0,
        "candidate_count_sparse": 0,
        "candidate_count_single": 0,
        "candidate_count_low_cost": 0,
        "candidate_count_bundle": 0,
        "candidate_count_mutation": 0,
    }
    stop_template = np.zeros((1, feature_count), dtype=np.int8)
    component_rows.append(stop_template)

    remaining = max(num_candidate_plans - 1, 0)
    if candidate_generation_mode == "random":
        random_count = remaining
        sparse_count = 0
        structured_count = 0
    else:
        random_count = int(round(remaining * float(random_candidate_fraction)))
        sparse_count = int(round(remaining * float(sparse_candidate_fraction)))
        structured_count = int(round(remaining * float(structured_candidate_fraction)))
        random_count = max(random_count, 0)
        sparse_count = max(sparse_count, 0)
        structured_count = max(structured_count, 0)

    generator_input = np.zeros((1, feature_count), dtype=np.float32)
    random_masks = mask_generator(generator_input)
    random_masks = np.asarray(random_masks).astype(np.int8)
    if random_masks.ndim != 2:
        random_masks = random_masks.reshape(-1, feature_count)
    random_masks = random_masks[:random_count].copy()

    if random_masks.size:
        random_masks[:, time_index < int(current_time)] = 0
        component_rows.append(random_masks)
        counts["candidate_count_random"] = int(random_masks.shape[0])

    if candidate_generation_mode == "mixed" and future_indices.size:
        sparse_rows = []
        low_density = min(0.08, max(1.0 / max(float(future_indices.size), 1.0), 0.01))
        for _ in range(sparse_count):
            row = np.zeros(feature_count, dtype=np.int8)
            selected = rng.random(future_indices.size) < low_density
            if not np.any(selected):
                selected[int(rng.integers(0, future_indices.size))] = True
            row[future_indices[selected]] = 1
            sparse_rows.append(row)
        if sparse_rows:
            sparse_arr = np.asarray(sparse_rows, dtype=np.int8)
            component_rows.append(sparse_arr)
            counts["candidate_count_sparse"] = int(sparse_arr.shape[0])

        single_rows = []
        for idx in future_indices:
            row = np.zeros(feature_count, dtype=np.int8)
            row[int(idx)] = 1
            single_rows.append(row)
        if single_rows:
            single_arr = np.asarray(single_rows, dtype=np.int8)
            component_rows.append(single_arr)
            counts["candidate_count_single"] = int(single_arr.shape[0])

        low_cost_rows = []
        sorted_modalities = np.argsort(mod_cost, kind="mergesort")
        low_cost_modalities = sorted_modalities[: min(5, sorted_modalities.size)]
        for time_value in range(int(current_time), num_time):
            for modal_idx in low_cost_modalities:
                feature_idx = int(modal_idx) * num_time + int(time_value)
                row = np.zeros(feature_count, dtype=np.int8)
                row[feature_idx] = 1
                low_cost_rows.append(row)
        if low_cost_rows:
            low_cost_arr = np.asarray(low_cost_rows, dtype=np.int8)
            component_rows.append(low_cost_arr)
            counts["candidate_count_low_cost"] = int(low_cost_arr.shape[0])

        bundle_rows = []
        for time_value in range(int(current_time), num_time):
            for bundle_size in [2, 3]:
                if sorted_modalities.size < bundle_size:
                    continue
                row = np.zeros(feature_count, dtype=np.int8)
                for modal_idx in sorted_modalities[:bundle_size]:
                    row[int(modal_idx) * num_time + int(time_value)] = 1
                bundle_rows.append(row)
        if bundle_rows:
            bundle_arr = np.asarray(bundle_rows, dtype=np.int8)
            component_rows.append(bundle_arr)
            counts["candidate_count_bundle"] = int(bundle_arr.shape[0])

        mutation_source = []
        if random_masks.size:
            mutation_source.extend(random_masks[: min(64, random_masks.shape[0])])
        if single_rows:
            mutation_source.extend(single_rows[: min(64, len(single_rows))])
        mutation_rows = []
        mutation_budget = structured_count
        if mutation_budget <= 0:
            mutation_budget = max(0, remaining - random_count - sparse_count)
        mutation_budget = min(mutation_budget, 256)
        for base in mutation_source[:mutation_budget]:
            row = np.asarray(base, dtype=np.int8).copy()
            flip_idx = int(future_indices[int(rng.integers(0, future_indices.size))])
            row[flip_idx] = 1 - row[flip_idx]
            row[time_index < int(current_time)] = 0
            mutation_rows.append(row)
        if mutation_rows:
            mutation_arr = np.asarray(mutation_rows, dtype=np.int8)
            component_rows.append(mutation_arr)
            counts["candidate_count_mutation"] = int(mutation_arr.shape[0])

    candidates = np.concatenate(component_rows, axis=0)
    candidates[:, time_index < int(current_time)] = 0
    before_filter = int(candidates.shape[0])
    candidates = unique_rows_preserve_order(candidates).astype(np.int8)
    if candidates.shape[0] > num_candidate_plans:
        candidates = candidates[:num_candidate_plans].copy()
    metadata = {
        "candidate_generation_mode": "{}_future_structure_no_anchor_missingness".format(
            candidate_generation_mode
        ),
        **counts,
        "candidate_count_before_filter": before_filter,
        "candidate_count_after_filter": int(candidates.shape[0]),
    }
    return candidates, metadata


def score_candidate_templates(
    candidate_templates: np.ndarray,
    member_indices: np.ndarray,
    X_train_np: np.ndarray,
    y_train_np: np.ndarray,
    train_masks: np.ndarray,
    classifier,
    alpha_used_in_objective: float,
    mod_cost: np.ndarray,
    current_time: int,
    time_index: np.ndarray,
    num_time: int,
    num_modalities: int,
    top_plans_per_cluster: int,
    availability_train_np: np.ndarray | None = None,
) -> dict[str, Any]:
    member_indices = np.asarray(member_indices, dtype=np.int32)
    x_members = X_train_np[member_indices].astype(np.float32)
    y_members = y_train_np[member_indices].astype(np.float32)
    mask_members = train_masks[member_indices].astype(np.int8)
    if availability_train_np is None:
        availability_members = x_members != 0
    else:
        availability_members = np.asarray(availability_train_np, dtype=bool)[
            member_indices
        ]
    ce_matrix, raw_cost_matrix = score_plans(
        candidate_templates,
        x_members,
        y_members,
        mask_members,
        availability_members,
        classifier,
        current_time,
        mod_cost,
    )
    future_ce = ce_matrix.mean(axis=1)
    raw_cost = raw_cost_matrix.mean(axis=1)
    objectives = (ce_matrix + alpha_used_in_objective * raw_cost_matrix).mean(axis=1)
    order = np.argsort(objectives, kind="stable")[:top_plans_per_cluster]
    return dict(
        objectives=objectives, future_ce=future_ce, raw_cost=raw_cost, top_indices=order
    )
