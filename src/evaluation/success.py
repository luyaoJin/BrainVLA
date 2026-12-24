"""Task success criteria; thresholds are in configs/evaluation.json."""
from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

ACTION_COLUMNS = ("x", "y", "z", "roll", "pinch", "scoop", "thumb_abduction")


def wrap_angle_error(value: float) -> float:
    return float(abs((value + np.pi) % (2.0 * np.pi) - np.pi))


def select_closure_signal(pose: np.ndarray, instruction: str) -> float:
    text = instruction.lower()
    if "scoop" in text:
        return float(pose[5])
    if "pinch" in text:
        return float(pose[4])
    return float(max(pose[4], pose[5]))


def select_shape_dim(instruction: str, gt_delta: np.ndarray) -> int:
    text = instruction.lower()
    if "pinch" in text:
        return 4
    if "scoop" in text:
        return 5
    if "thumb" in text:
        return 6
    local_idx = int(np.argmax(np.abs(gt_delta[4:7])))
    return 4 + local_idx


def finite_values(measurements: Iterable[Dict[str, Optional[float]]], key: str) -> List[float]:
    values = []
    for measurement in measurements:
        value = measurement.get(key)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    return values


def summarize_measurements(measurements: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for key in (
        "item_distance",
        "item_orientation_error",
        "target_distance",
        "target_orientation_error",
        "roll_error_to_gt_final",
        "closure",
    ):
        values = finite_values(measurements, key)
        out[f"min_{key}"] = min(values) if values else None
        out[f"final_{key}"] = values[-1] if values else None
    return out


def evaluate_success(
    primary_tag: str,
    instruction: str,
    initial_pose: np.ndarray,
    final_pose: np.ndarray,
    gt_final_pose: np.ndarray,
    measurement_summary: Dict[str, Optional[float]],
    args: argparse.Namespace,
) -> Tuple[Optional[bool], str]:
    tag = "".join(ch for ch in primary_tag.lower() if ch.isalnum())
    min_item_dist = measurement_summary.get("min_item_distance")
    final_item_dist = measurement_summary.get("final_item_distance")
    final_target_dist = measurement_summary.get("final_target_distance")
    final_roll_error = measurement_summary.get("final_roll_error_to_gt_final")
    final_closure = measurement_summary.get("final_closure")

    if tag == "reach":
        success = min_item_dist is not None and min_item_dist <= args.reach_threshold
        return success, f"min item distance <= {args.reach_threshold}"

    if tag == "orient":
        success = (
            final_item_dist is not None
            and final_roll_error is not None
            and final_item_dist <= args.orient_distance_threshold
            and final_roll_error <= args.orient_roll_threshold
        )
        return success, f"final item distance <= {args.orient_distance_threshold} and roll error <= {args.orient_roll_threshold}"

    if tag == "shape":
        gt_delta = gt_final_pose - initial_pose
        dim = select_shape_dim(instruction, gt_delta)
        pred_delta = final_pose[dim] - initial_pose[dim]
        direction_ok = abs(gt_delta[dim]) < args.shape_delta_threshold or np.sign(pred_delta) == np.sign(gt_delta[dim])
        abs_error = abs(final_pose[dim] - gt_final_pose[dim])
        success = bool(direction_ok and abs_error <= args.shape_abs_threshold)
        return success, f"{ACTION_COLUMNS[dim]} direction follows GT and final abs error <= {args.shape_abs_threshold}"

    if tag == "grasp":
        success = (
            min_item_dist is not None
            and final_closure is not None
            and min_item_dist <= args.grasp_distance_threshold
            and final_closure >= args.grasp_closure_threshold
        )
        return success, f"min item distance <= {args.grasp_distance_threshold} and closure >= {args.grasp_closure_threshold}"

    if tag == "carry":
        success = (
            final_target_dist is not None
            and final_closure is not None
            and final_target_dist <= args.carry_target_threshold
            and final_closure >= args.grasp_closure_threshold
        )
        return success, f"final target distance <= {args.carry_target_threshold} while grasp remains closed"

    if tag == "orient2":
        success = (
            final_target_dist is not None
            and final_roll_error is not None
            and final_target_dist <= args.carry_target_threshold
            and final_roll_error <= args.orient_roll_threshold
        )
        return success, f"final target distance <= {args.carry_target_threshold} and roll error <= {args.orient_roll_threshold}"

    if tag == "release":
        success = (
            final_target_dist is not None
            and final_closure is not None
            and final_target_dist <= args.release_target_threshold
            and final_closure <= args.release_open_threshold
        )
        return success, f"final target distance <= {args.release_target_threshold} and closure <= {args.release_open_threshold}"

    return None, "No automatic success rule for this task tag."
