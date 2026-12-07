from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def unique_rows_preserve_order(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows)
    seen = set()
    kept = []
    for row in rows:
        key = row.astype(np.int8, copy=False).tobytes()
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    if not kept:
        return np.empty((0, rows.shape[1]), dtype=rows.dtype)
    return np.asarray(kept, dtype=rows.dtype)


def time_index_vector(num_time: int, num_modalities: int) -> np.ndarray:
    return np.tile(np.arange(num_time, dtype=np.int32), num_modalities)


def initial_masks(
    X_np: np.ndarray,
    first_mod: np.ndarray,
    initial_feature: int,
    num_time: int,
    num_modalities: int,
    availability_np: np.ndarray | None = None,
) -> np.ndarray:
    masks = np.zeros_like(X_np, dtype=np.int8)
    availability_np = (
        (X_np != 0)
        if availability_np is None
        else np.asarray(availability_np, dtype=bool)
    )
    for modal_idx in range(num_modalities):
        if modal_idx < first_mod.size and int(first_mod[modal_idx]) == 1:
            feature_idx = initial_feature + modal_idx * num_time
            masks[:, feature_idx] = availability_np[:, feature_idx].astype(np.int8)
    return masks


def has_remaining_future_features(
    x_row: np.ndarray,
    mask_row: np.ndarray,
    current_time: int,
    time_index: np.ndarray,
    availability_row: np.ndarray | None = None,
) -> bool:
    if current_time >= int(time_index.max()) + 1:
        return False
    availability = (
        (x_row != 0)
        if availability_row is None
        else np.asarray(availability_row, dtype=bool)
    )
    available = (time_index >= current_time) & availability & (mask_row == 0)
    return bool(np.any(available))


def remaining_future_vector(
    X_np: np.ndarray,
    masks: np.ndarray,
    current_times: np.ndarray,
    time_index: np.ndarray,
    availability_np: np.ndarray | None = None,
) -> np.ndarray:
    out = np.zeros(X_np.shape[0], dtype=bool)
    availability_np = (
        (X_np != 0)
        if availability_np is None
        else np.asarray(availability_np, dtype=bool)
    )
    for idx in range(X_np.shape[0]):
        out[idx] = has_remaining_future_features(
            X_np[idx],
            masks[idx],
            int(current_times[idx]),
            time_index,
            availability_row=availability_np[idx],
        )
    return out


def execute_plan_for_instance(
    plan_template: np.ndarray,
    x_row: np.ndarray,
    mask_before: np.ndarray,
    current_time: int,
    time_index: np.ndarray,
    num_time: int,
    availability_row: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool, bool]:
    availability = (
        (x_row != 0)
        if availability_row is None
        else np.asarray(availability_row, dtype=bool)
    )
    selected_plan = np.maximum(
        plan_template.astype(np.int8), mask_before.astype(np.int8)
    )
    selected_plan = np.where(availability, selected_plan, 0).astype(np.int8)
    selected_plan[time_index < current_time] = mask_before[time_index < current_time]

    new_feature_mask = (
        (selected_plan > mask_before) & (time_index >= current_time) & availability
    )
    executed_action = np.zeros_like(mask_before, dtype=np.int8)
    if not np.any(new_feature_mask):
        done = True
        return (
            selected_plan,
            executed_action,
            mask_before.copy(),
            current_time,
            done,
            False,
        )

    earliest_time = int(np.min(time_index[new_feature_mask]))
    action_idx = np.where(new_feature_mask & (time_index == earliest_time))[0]
    executed_action[action_idx] = 1
    mask_after = mask_before.copy()
    mask_after[action_idx] = 1
    next_time = earliest_time + 1
    done = next_time >= num_time or not has_remaining_future_features(
        x_row,
        mask_after,
        next_time,
        time_index,
        availability_row=availability,
    )
    return (
        selected_plan,
        executed_action,
        mask_after.astype(np.int8),
        next_time,
        bool(done),
        True,
    )


def compute_raw_mask_cost(masks: np.ndarray, mod_cost: Iterable[float]) -> float:
    mod_cost_arr = np.asarray(list(mod_cost), dtype=np.float64)
    if masks.size == 0:
        return 0.0
    mask_3d = masks.reshape(masks.shape[0], mod_cost_arr.size, -1)
    return float(np.sum(np.mean(np.sum(mask_3d, axis=2), axis=0) * mod_cost_arr))
