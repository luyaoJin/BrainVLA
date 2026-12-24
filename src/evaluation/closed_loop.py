"""Closed-loop kinematic MuJoCo evaluation, adapted from the recorded evaluator."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tqdm import tqdm

from evaluation.success import (
    ACTION_COLUMNS, evaluate_success, select_closure_signal,
    summarize_measurements, wrap_angle_error,
)

FINGER_SLICE = slice(4, 7)


def action_values_from_row(row: Dict[str, object]) -> np.ndarray:
    return np.asarray([float(row[col]) for col in ACTION_COLUMNS], dtype=np.float64)


def pose_to_qpos(
    pose: np.ndarray,
    pose0: np.ndarray,
    gt_qpos_start: np.ndarray,
    effective_xyz_scale: float,
    roll_scale: float,
    velocity_roll_multiplier: float,
) -> np.ndarray:
    qpos = np.zeros_like(gt_qpos_start, dtype=np.float64)
    qpos[:3] = np.asarray(gt_qpos_start[:3], dtype=np.float64) + (
        np.asarray(pose[:3], dtype=np.float64) - np.asarray(pose0[:3], dtype=np.float64)
    ) * float(effective_xyz_scale)
    qpos[3] = float(gt_qpos_start[3]) + (
        float(pose[3]) - float(pose0[3])
    ) * float(roll_scale) * float(velocity_roll_multiplier)

    pinch, scoop, thumb = np.clip(np.asarray(pose[4:7], dtype=np.float64), 0.0, 1.0)
    qpos[4] = -0.5 + thumb
    qpos[5] = 1.10 * pinch
    qpos[6] = 1.10 * scoop

    qpos[0] = np.clip(qpos[0], -0.55, 0.55)
    qpos[1] = np.clip(qpos[1], -0.35, 0.35)
    qpos[2] = np.clip(qpos[2], -0.35, 0.35)
    qpos[3] = np.clip(qpos[3], 0.35, 3.14)
    qpos[4] = np.clip(qpos[4], -0.5, 0.5)
    qpos[5] = np.clip(qpos[5], 0.0, 1.10)
    qpos[6] = np.clip(qpos[6], 0.0, 1.10)
    return qpos


def quaternion_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = quat / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_angle(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    rel = np.asarray(a, dtype=np.float64).T @ np.asarray(b, dtype=np.float64)
    cosine = np.clip((float(np.trace(rel)) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


@dataclass
class TaskObjectState:
    phase: str
    item_pos: np.ndarray
    item_rot: np.ndarray
    target_pos: np.ndarray
    target_rot: np.ndarray
    show_item: bool
    show_target: bool
    attached: bool = False
    released: bool = False
    allow_pre_pick_attach: bool = False

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Optional[Dict[str, object]],
        phase: str,
        allow_pre_pick_attach: bool = False,
    ) -> "TaskObjectState":
        if snapshot is None:
            return cls(
                phase=phase,
                item_pos=np.zeros(3, dtype=np.float64),
                item_rot=np.eye(3, dtype=np.float64),
                target_pos=np.zeros(3, dtype=np.float64),
                target_rot=np.eye(3, dtype=np.float64),
                show_item=False,
                show_target=False,
                attached=phase in {"in_hand", "release"},
                allow_pre_pick_attach=allow_pre_pick_attach,
            )

        return cls(
            phase=phase,
            item_pos=np.asarray(snapshot["item_world_pos"], dtype=np.float64),
            item_rot=quaternion_to_matrix(np.asarray(snapshot["item_world_quat"], dtype=np.float64)),
            target_pos=np.asarray(snapshot["target_world_pos"], dtype=np.float64),
            target_rot=quaternion_to_matrix(np.asarray(snapshot["target_world_quat"], dtype=np.float64)),
            show_item=bool(snapshot.get("show_item", False)),
            show_target=bool(snapshot.get("show_target", False)),
            attached=phase in {"in_hand", "release"},
            allow_pre_pick_attach=allow_pre_pick_attach,
        )

    def update(
        self,
        hand_pos: np.ndarray,
        hand_rot: np.ndarray,
        hand_item_pos: np.ndarray,
        hand_item_rot: np.ndarray,
        closure: float,
        item_distance: Optional[float],
        grasp_distance_threshold: float,
        grasp_closure_threshold: float,
        release_open_threshold: float,
    ) -> None:
        if self.phase == "in_hand":
            self.attached = True
        elif self.phase == "release" and self.attached and closure <= release_open_threshold:
            self.released = True
            self.attached = False
        elif self.phase == "pre_pick" and self.allow_pre_pick_attach and not self.attached:
            if item_distance is not None and item_distance <= grasp_distance_threshold and closure >= grasp_closure_threshold:
                self.attached = True

        if self.attached:
            self.item_pos = np.asarray(hand_item_pos, dtype=np.float64)
            self.item_rot = np.asarray(hand_item_rot, dtype=np.float64)

    def snapshot(self, rotation_matrix_to_quaternion) -> Dict[str, object]:
        return {
            "phase": self.phase,
            "item_world_pos": np.asarray(self.item_pos, dtype=np.float64),
            "item_world_quat": rotation_matrix_to_quaternion(self.item_rot),
            "target_world_pos": np.asarray(self.target_pos, dtype=np.float64),
            "target_world_quat": rotation_matrix_to_quaternion(self.target_rot),
            "show_item": self.show_item,
            "show_target": self.show_target,
        }


def get_body_pose(mujoco, model, data, body_name: str) -> Tuple[np.ndarray, np.ndarray]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body {body_name!r} not found in scene.")
    return (
        np.asarray(data.xpos[body_id], dtype=np.float64).copy(),
        np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3).copy(),
    )


def make_measurement(
    pose: np.ndarray,
    instruction: str,
    hand_item_pos: np.ndarray,
    hand_item_rot: np.ndarray,
    object_state: TaskObjectState,
    gt_final_pose: np.ndarray,
) -> Dict[str, Optional[float]]:
    item_distance = None
    item_orientation_error = None
    if object_state.show_item:
        item_distance = float(np.linalg.norm(hand_item_pos - object_state.item_pos))
        item_orientation_error = rotation_angle(hand_item_rot, object_state.item_rot)

    target_distance = None
    target_orientation_error = None
    if object_state.show_target:
        target_distance = float(np.linalg.norm(object_state.item_pos - object_state.target_pos))
        target_orientation_error = rotation_angle(object_state.item_rot, object_state.target_rot)

    return {
        "item_distance": item_distance,
        "item_orientation_error": item_orientation_error,
        "target_distance": target_distance,
        "target_orientation_error": target_orientation_error,
        "roll_error_to_gt_final": wrap_angle_error(float(pose[3] - gt_final_pose[3])),
        "closure": select_closure_signal(pose, instruction),
    }


def make_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [make_jsonable(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): make_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(v) for v in value]
    return value


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(make_jsonable(payload), f, indent=2)


def write_manifest_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = [
        "sample_stem",
        "epoch_index",
        "primary_task_tag",
        "num_frames",
        "success",
        "success_rule",
        "video_path",
        "trajectory_path",
        "min_item_distance",
        "final_item_distance",
        "final_target_distance",
        "final_roll_error_to_gt_final",
        "final_closure",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def selected_sample_stems(
    args: argparse.Namespace,
    gt_map: Dict[str, Dict[str, object]],
    epoch_sort_key,
) -> List[str]:
    if args.sample_stems:
        requested = [stem.strip() for stem in args.sample_stems.split(",") if stem.strip()]
        missing = [stem for stem in requested if stem not in gt_map]
        if missing:
            raise KeyError(f"Requested sample stems not found in reference poses: {missing}")
        return requested

    return sorted(gt_map.keys(), key=epoch_sort_key)


def run(args: argparse.Namespace) -> None:
    if args.query_every < 1:
        raise ValueError("--query_every must be >= 1")
    if args.query_start_frame < 0:
        raise ValueError("--query_start_frame must be >= 0")
    if not 0.0 <= args.action_ema < 1.0:
        raise ValueError("--action_ema must be in [0, 1)")

    from evaluation.rendering import epoch_sort_key, resolve_gl_backend
    from evaluation.rlds_context import load_context
    from evaluation.neural_policy import build_model_bundle, predict as predict_model_action

    from evaluation.rendering import (
        ITEM_POSITION_OFFSET_LOCAL,
        ITEM_ROTATION_OFFSET_EULER,
        POSE_SOURCE_BODY_NAME,
        apply_task_object_snapshot,
        build_row_object_snapshots,
        compute_body_pose_sequence,
        compute_xyz_mapping,
        compose_world_pose,
        configure_gl_backend,
        convert_rows_to_qpos,
        create_renderer_or_raise,
        discover_task_object_layout,
        euler_xyz_to_matrix,
        phase_for_task_tag,
        rotation_matrix_to_quaternion,
    )

    scene_path = Path(args.scene).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    videos_dir = out_dir / "videos"
    trajectories_dir = out_dir / "trajectories"
    videos_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir.mkdir(parents=True, exist_ok=True)

    all_gt_rows, gt_epoch_groups, gt_map, manifest = load_context(args.neural_data_path)
    sample_stems = selected_sample_stems(args, gt_map, epoch_sort_key)
    if args.max_episodes is not None:
        sample_stems = sample_stems[: args.max_episodes]

    global_gt_qpos_seq = convert_rows_to_qpos(
        all_gt_rows,
        xyz_scale=args.xyz_scale,
        roll_scale=args.roll_scale,
        roll_base=args.roll_base,
        x_offset=args.x_offset,
        y_offset=args.y_offset,
        z_offset=args.z_offset,
        auto_fit_xyz=args.auto_fit_xyz,
    )
    global_xyz_mapping = compute_xyz_mapping(
        all_gt_rows,
        xyz_scale=args.xyz_scale,
        x_offset=args.x_offset,
        y_offset=args.y_offset,
        z_offset=args.z_offset,
        auto_fit_xyz=args.auto_fit_xyz,
    )
    effective_xyz_scale = float(global_xyz_mapping["effective_xyz_scale"]) * float(args.velocity_xyz_multiplier)

    resolved_gl_backend = resolve_gl_backend(
        scene_path=scene_path,
        width=args.width,
        height=args.height,
        requested=args.gl_backend,
    )
    configure_gl_backend(resolved_gl_backend)
    mujoco, model, data, gl_ctx, renderer = create_renderer_or_raise(
        scene_path, width=args.width, height=args.height
    )

    model_bundle = build_model_bundle(args) if args.policy_mode == "model" else None
    if model_bundle is not None:
        available = {(int(ep["row_start"]), int(ep["row_stop"]))
                     for ep in model_bundle["neural_provider"].episodes}
        for stem in sample_stems:
            ctx = gt_map[stem]
            if (ctx["row_start"], ctx["row_stop"]) not in available:
                raise ValueError(f"Reference row range does not match neural RLDS metadata for {stem}")
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    if camera_id < 0:
        raise ValueError(f"Camera {args.camera!r} not found in {scene_path}.")

    object_layout = discover_task_object_layout(mujoco, model, data)
    if object_layout is not None:
        hand_world_pos_seq, hand_world_rot_seq = compute_body_pose_sequence(
            mujoco,
            model,
            data,
            global_gt_qpos_seq,
            body_name=POSE_SOURCE_BODY_NAME,
        )
        global_object_snapshots = build_row_object_snapshots(
            gt_epoch_groups,
            hand_world_pos_seq,
            hand_world_rot_seq,
        )
    else:
        global_object_snapshots = [None] * len(all_gt_rows)

    item_local_rot = euler_xyz_to_matrix(ITEM_ROTATION_OFFSET_EULER)
    manifest_rows: List[Dict[str, Any]] = []
    episode_summaries: List[Dict[str, Any]] = []

    try:
        for sample_stem in tqdm(sample_stems, desc="Closed-loop MuJoCo eval", unit="episode"):
            gt_ctx = gt_map[sample_stem]
            gt_rows = gt_ctx["rows"]
            row_start = int(gt_ctx["row_start"])
            primary_tag = str(gt_ctx["primary_tag"])
            epoch_index = str(gt_ctx["epoch_index"])
            instruction = manifest[sample_stem]["instruction"]
            normalized_tag = "".join(ch for ch in primary_tag.lower() if ch.isalnum())
            phase = phase_for_task_tag(normalized_tag)

            num_frames = len(gt_rows)
            if args.max_frames_per_episode is not None:
                num_frames = min(num_frames, args.max_frames_per_episode)
            if num_frames <= 0:
                continue

            initial_pose = action_values_from_row(gt_rows[0])
            gt_final_pose = action_values_from_row(gt_rows[min(num_frames, len(gt_rows)) - 1])
            pose = initial_pose.copy()
            render_start = gt_ctx["render_start"]
            gt_qpos_start = global_gt_qpos_seq[render_start]
            initial_snapshot = global_object_snapshots[render_start]
            object_state = TaskObjectState.from_snapshot(
                initial_snapshot,
                phase,
                allow_pre_pick_attach=normalized_tag == "grasp",
            )

            video_path = videos_dir / f"{sample_stem}.mp4"
            trajectory_path = trajectories_dir / f"{sample_stem}.jsonl"
            writer = None
            if args.write_videos:
                import imageio.v2 as imageio

                writer = imageio.get_writer(
                    video_path,
                    fps=args.fps,
                    codec="libx264",
                    macro_block_size=None,
                )

            trajectory_file = trajectory_path.open("w")
            measurements: List[Dict[str, Optional[float]]] = []
            action_queue: List[np.ndarray] = []
            previous_action: Optional[np.ndarray] = None

            try:
                for frame_idx in range(num_frames):
                    qpos = pose_to_qpos(
                        pose=pose,
                        pose0=initial_pose,
                        gt_qpos_start=gt_qpos_start,
                        effective_xyz_scale=effective_xyz_scale,
                        roll_scale=args.roll_scale,
                        velocity_roll_multiplier=args.velocity_roll_multiplier,
                    )
                    data.qpos[:] = qpos
                    mujoco.mj_forward(model, data)
                    hand_pos, hand_rot = get_body_pose(mujoco, model, data, POSE_SOURCE_BODY_NAME)
                    hand_item_pos, hand_item_rot = compose_world_pose(
                        hand_pos,
                        hand_rot,
                        ITEM_POSITION_OFFSET_LOCAL,
                        item_local_rot,
                    )

                    pre_measurement = make_measurement(
                        pose=pose,
                        instruction=instruction,
                        hand_item_pos=hand_item_pos,
                        hand_item_rot=hand_item_rot,
                        object_state=object_state,
                        gt_final_pose=gt_final_pose,
                    )
                    object_state.update(
                        hand_pos=hand_pos,
                        hand_rot=hand_rot,
                        hand_item_pos=hand_item_pos,
                        hand_item_rot=hand_item_rot,
                        closure=float(pre_measurement["closure"] or 0.0),
                        item_distance=pre_measurement["item_distance"],
                        grasp_distance_threshold=args.grasp_distance_threshold,
                        grasp_closure_threshold=args.grasp_closure_threshold,
                        release_open_threshold=args.release_open_threshold,
                    )
                    snapshot = object_state.snapshot(rotation_matrix_to_quaternion)
                    apply_task_object_snapshot(mujoco, model, data, object_layout, snapshot)
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera_id)
                    image = renderer.render()
                    if writer is not None:
                        writer.append_data(image)

                    measurement = make_measurement(
                        pose=pose,
                        instruction=instruction,
                        hand_item_pos=hand_item_pos,
                        hand_item_rot=hand_item_rot,
                        object_state=object_state,
                        gt_final_pose=gt_final_pose,
                    )
                    measurements.append(measurement)

                    if args.policy_mode == "model" and frame_idx < args.query_start_frame:
                        action = np.zeros(len(ACTION_COLUMNS), dtype=np.float64)
                    elif args.policy_mode == "model":
                        if not action_queue:
                            pred_chunk = predict_model_action(
                                model_bundle,
                                image,
                                pose,
                                instruction,
                                row_index=row_start + frame_idx,
                            )
                            if pred_chunk.ndim == 1:
                                pred_chunk = pred_chunk[None, :]
                            chunk_len = min(args.query_every, pred_chunk.shape[0])
                            action_queue = [np.asarray(pred_chunk[i], dtype=np.float64) for i in range(chunk_len)]
                        action = action_queue.pop(0)
                    elif args.policy_mode == "gt_velocity":
                        action = np.asarray(gt_ctx["actions"][frame_idx], dtype=np.float64)
                    else:
                        action = np.zeros(len(ACTION_COLUMNS), dtype=np.float64)

                    if previous_action is not None and args.action_ema > 0.0:
                        action = args.action_ema * previous_action + (1.0 - args.action_ema) * action
                    previous_action = action.copy()

                    next_pose = pose + action * float(args.integration_scale)
                    next_pose[FINGER_SLICE] = np.clip(next_pose[FINGER_SLICE], 0.0, 1.0)

                    trajectory_file.write(
                        json.dumps(
                            make_jsonable(
                                {
                                    "sample_stem": sample_stem,
                                    "frame_idx": frame_idx,
                                    "primary_task_tag": primary_tag,
                                    "instruction": instruction,
                                    "pose": pose,
                                    "predicted_action": action,
                                    "next_pose": next_pose,
                                    "measurement": measurement,
                                }
                            )
                        )
                        + "\n"
                    )
                    pose = next_pose

                final_pose = pose.copy()
                qpos = pose_to_qpos(
                    pose=final_pose,
                    pose0=initial_pose,
                    gt_qpos_start=gt_qpos_start,
                    effective_xyz_scale=effective_xyz_scale,
                    roll_scale=args.roll_scale,
                    velocity_roll_multiplier=args.velocity_roll_multiplier,
                )
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                hand_pos, hand_rot = get_body_pose(mujoco, model, data, POSE_SOURCE_BODY_NAME)
                hand_item_pos, hand_item_rot = compose_world_pose(
                    hand_pos,
                    hand_rot,
                    ITEM_POSITION_OFFSET_LOCAL,
                    item_local_rot,
                )
                pre_final_measurement = make_measurement(
                    pose=final_pose,
                    instruction=instruction,
                    hand_item_pos=hand_item_pos,
                    hand_item_rot=hand_item_rot,
                    object_state=object_state,
                    gt_final_pose=gt_final_pose,
                )
                object_state.update(
                    hand_pos=hand_pos,
                    hand_rot=hand_rot,
                    hand_item_pos=hand_item_pos,
                    hand_item_rot=hand_item_rot,
                    closure=float(pre_final_measurement["closure"] or 0.0),
                    item_distance=pre_final_measurement["item_distance"],
                    grasp_distance_threshold=args.grasp_distance_threshold,
                    grasp_closure_threshold=args.grasp_closure_threshold,
                    release_open_threshold=args.release_open_threshold,
                )
                final_measurement = make_measurement(
                    pose=final_pose,
                    instruction=instruction,
                    hand_item_pos=hand_item_pos,
                    hand_item_rot=hand_item_rot,
                    object_state=object_state,
                    gt_final_pose=gt_final_pose,
                )
                measurements.append(final_measurement)
                if writer is not None:
                    snapshot = object_state.snapshot(rotation_matrix_to_quaternion)
                    apply_task_object_snapshot(mujoco, model, data, object_layout, snapshot)
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera_id)
                    writer.append_data(renderer.render())
            finally:
                trajectory_file.close()
                if writer is not None:
                    writer.close()

            measurement_summary = summarize_measurements(measurements)
            success, success_rule = evaluate_success(
                primary_tag=primary_tag,
                instruction=instruction,
                initial_pose=initial_pose,
                final_pose=final_pose,
                gt_final_pose=gt_final_pose,
                measurement_summary=measurement_summary,
                args=args,
            )
            summary_row = {
                "sample_stem": sample_stem,
                "epoch_index": epoch_index,
                "primary_task_tag": primary_tag,
                "instruction": instruction,
                "num_frames": num_frames,
                "success": success,
                "success_rule": success_rule,
                "video_path": str(video_path) if args.write_videos else "",
                "trajectory_path": str(trajectory_path),
                **measurement_summary,
            }
            manifest_rows.append(summary_row)
            episode_summaries.append(summary_row)
    finally:
        if renderer is not None:
            renderer.close()
        if gl_ctx is not None:
            gl_ctx.free()

    by_task: Dict[str, Dict[str, Any]] = {}
    scored_successes = []
    for row in episode_summaries:
        tag = str(row["primary_task_tag"])
        bucket = by_task.setdefault(tag, {"num_episodes": 0, "num_scored": 0, "num_success": 0, "success_rate": None})
        bucket["num_episodes"] += 1
        if row["success"] is not None:
            bucket["num_scored"] += 1
            bucket["num_success"] += int(bool(row["success"]))
            scored_successes.append(bool(row["success"]))

    for bucket in by_task.values():
        if bucket["num_scored"]:
            bucket["success_rate"] = bucket["num_success"] / bucket["num_scored"]

    result = {
        "checkpoint": args.pretrained_checkpoint if args.policy_mode == "model" else None,
        "policy_mode": args.policy_mode,
        "neural_prompt_mode": args.neural_prompt_mode,
        "neural_language_checkpoint": args.neural_language_checkpoint,
        "input_preprocessing": args.input_preprocessing,
        "center_crop": bool(args.center_crop) if args.input_preprocessing == "policy" else False,
        "proprio_normalized": bool(args.use_proprio) and args.input_preprocessing == "policy",
        "dataset_name": args.dataset_name,
        "neural_data_path": str(args.neural_data_path),
        "scene": str(scene_path),
        "out_dir": str(out_dir),
        "camera": args.camera,
        "render_size": [args.width, args.height],
        "integration_scale": args.integration_scale,
        "query_every": args.query_every,
        "query_start_frame": args.query_start_frame,
        "effective_xyz_scale": effective_xyz_scale,
        "num_episodes": len(episode_summaries),
        "num_scored": len(scored_successes),
        "success_rate": (sum(scored_successes) / len(scored_successes)) if scored_successes else None,
        "by_task": by_task,
        "thresholds": {
            "reach_threshold": args.reach_threshold,
            "orient_distance_threshold": args.orient_distance_threshold,
            "orient_roll_threshold": args.orient_roll_threshold,
            "shape_abs_threshold": args.shape_abs_threshold,
            "shape_delta_threshold": args.shape_delta_threshold,
            "grasp_distance_threshold": args.grasp_distance_threshold,
            "grasp_closure_threshold": args.grasp_closure_threshold,
            "carry_target_threshold": args.carry_target_threshold,
            "release_target_threshold": args.release_target_threshold,
            "release_open_threshold": args.release_open_threshold,
        },
        "episodes": episode_summaries,
    }

    write_json(out_dir / "summary.json", result)
    write_manifest_csv(out_dir / "manifest.csv", manifest_rows)

    print(f"Wrote closed-loop summary to {out_dir / 'summary.json'}")
    print(f"Wrote rollout manifest to {out_dir / 'manifest.csv'}")
    print(f"Trajectories: {trajectories_dir}")
    if args.write_videos:
        print(f"Videos: {videos_dir}")
    print(f"Episodes: {len(episode_summaries)}")
    print(f"Scored success rate: {result['success_rate']}")
