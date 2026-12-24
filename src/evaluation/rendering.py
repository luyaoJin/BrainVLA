"""Required geometry/rendering helpers extracted from the original dataset scripts.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np


EXPECTED_COLUMNS = [
    "time",
    "x",
    "y",
    "z",
    "roll",
    "pinch",
    "scoop",
    "thumb_abduction",
]


GL_BACKENDS = ("egl", "osmesa", "glx")


PRE_PICK_TASK_TAGS = {"reach", "orient", "shape", "grasp"}


IN_HAND_TASK_TAGS = {"carry", "orient2"}


RELEASING_TASK_TAGS = {"release"}


NO_TARGET_TASK_TAGS = {"reach", "grasp", "orient", "shape"}


SOURCE_ACTIVE_RGBA = np.array([0.88, 0.12, 0.12, 1.00], dtype=np.float64)


TARGET_ACTIVE_RGBA = np.array([0.18, 0.78, 0.28, 1.00], dtype=np.float64)


PLACED_ACTIVE_RGBA = np.array([0.88, 0.12, 0.12, 0.92], dtype=np.float64)


HIDDEN_RGBA = np.array([0.00, 0.00, 0.00, 0.00], dtype=np.float64)


POSE_SOURCE_BODY_NAME = "palm_frame"


ITEM_POSITION_OFFSET_LOCAL = np.array([-0.05, 0.00, -0.02], dtype=np.float64)


TARGET_POSITION_OFFSET_LOCAL = np.array([-0.05, 0.00, -0.02], dtype=np.float64)


ITEM_ROTATION_OFFSET_EULER = np.array([np.pi / 2.0, 0.00, 0.00], dtype=np.float64)


TARGET_ROTATION_OFFSET_EULER = np.array([0.00, 0.00, 0.00], dtype=np.float64)


def normalize_unit_interval(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def euler_xyz_to_matrix(euler_xyz: np.ndarray) -> np.ndarray:
    rx, ry, rz = [float(v) for v in euler_xyz]
    cx, cy, cz = np.cos([rx, ry, rz])
    sx, sy, sz = np.sin([rx, ry, rz])

    rot_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
        dtype=np.float64,
    )
    rot_y = np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=np.float64,
    )
    rot_z = np.array(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rot_z @ rot_y @ rot_x


def rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    quat = np.zeros(4, dtype=np.float64)

    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quat[0] = 0.25 * s
        quat[1] = (rotation[2, 1] - rotation[1, 2]) / s
        quat[2] = (rotation[0, 2] - rotation[2, 0]) / s
        quat[3] = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        quat[0] = (rotation[2, 1] - rotation[1, 2]) / s
        quat[1] = 0.25 * s
        quat[2] = (rotation[0, 1] + rotation[1, 0]) / s
        quat[3] = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        quat[0] = (rotation[0, 2] - rotation[2, 0]) / s
        quat[1] = (rotation[0, 1] + rotation[1, 0]) / s
        quat[2] = 0.25 * s
        quat[3] = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        quat[0] = (rotation[1, 0] - rotation[0, 1]) / s
        quat[1] = (rotation[0, 2] + rotation[2, 0]) / s
        quat[2] = (rotation[1, 2] + rotation[2, 1]) / s
        quat[3] = 0.25 * s

    quat /= np.linalg.norm(quat)
    return quat


def compose_world_pose(
    base_pos: np.ndarray,
    base_rot: np.ndarray,
    local_pos_offset: np.ndarray,
    local_rot_offset: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    world_pos = np.array(base_pos, dtype=np.float64, copy=True) + base_rot @ local_pos_offset
    world_rot = np.array(base_rot, dtype=np.float64, copy=True) @ local_rot_offset
    return world_pos, world_rot


def configure_gl_backend(backend: str) -> None:
    # Honor the CLI flag even if the shell already exported a different backend.
    os.environ["MUJOCO_GL"] = backend
    os.environ["PYOPENGL_PLATFORM"] = backend


def patch_glcontext_cleanup(mujoco) -> None:
    gl_context_cls = getattr(mujoco, "GLContext", None)
    if gl_context_cls is None or getattr(gl_context_cls, "_replay_safe_cleanup", False):
        return

    original_free = getattr(gl_context_cls, "free", None)
    if callable(original_free):
        def safe_free(self):
            if not hasattr(self, "_context"):
                self._context = None
                return None
            return original_free(self)

        gl_context_cls.free = safe_free

    def safe_del(self):
        try:
            free = getattr(self, "free", None)
            if callable(free):
                free()
        except Exception:
            pass

    gl_context_cls.__del__ = safe_del
    gl_context_cls._replay_safe_cleanup = True


def patch_renderer_cleanup(mujoco) -> None:
    renderer_cls = getattr(mujoco, "Renderer", None)
    if renderer_cls is None or getattr(renderer_cls, "_replay_safe_cleanup", False):
        return

    original_close = getattr(renderer_cls, "close", None)
    if callable(original_close):
        def safe_close(self):
            if not hasattr(self, "_gl_context"):
                self._gl_context = None
            if not hasattr(self, "_mjr_context"):
                self._mjr_context = None
            return original_close(self)

        renderer_cls.close = safe_close

    def safe_del(self):
        try:
            close = getattr(self, "close", None)
            if callable(close):
                close()
        except Exception:
            pass

    renderer_cls.__del__ = safe_del
    renderer_cls._replay_safe_cleanup = True


def compute_xyz_mapping(
    rows: list[dict[str, object]],
    xyz_scale: float,
    x_offset: float,
    y_offset: float,
    z_offset: float,
    auto_fit_xyz: bool = True,
) -> dict[str, object]:
    raw_xyz = np.column_stack(
        [
            np.array([row["x"] for row in rows], dtype=np.float64),
            np.array([row["y"] for row in rows], dtype=np.float64),
            np.array([row["z"] for row in rows], dtype=np.float64),
        ]
    )
    # centered_xyz = raw_xyz - raw_xyz[0]
    raw_xyz_offset = [0.518, -0.278, 0.00026]
    centered_xyz = raw_xyz - raw_xyz_offset

    effective_xyz_scale = float(xyz_scale)
    if auto_fit_xyz:
        limits = [(-0.55, 0.55), (-0.35, 0.35), (-0.35, 0.35)]
        offsets = [x_offset, y_offset, z_offset]
        caps = []
        for axis in range(3):
            lower, upper = limits[axis]
            offset = offsets[axis]
            margin = min(offset - lower, upper - offset)
            max_delta = float(np.max(np.abs(centered_xyz[:, axis])))
            if margin > 0 and max_delta > 1e-12:
                caps.append(0.98 * (margin / max_delta))
        if caps:
            effective_xyz_scale = min(effective_xyz_scale, min(caps))

    mapped_xyz = centered_xyz * effective_xyz_scale
    mapped_xyz[:, 0] += x_offset
    mapped_xyz[:, 1] += y_offset
    mapped_xyz[:, 2] += z_offset

    clipped_xyz = mapped_xyz.copy()
    clipped_xyz[:, 0] = np.clip(clipped_xyz[:, 0], -0.55, 0.55)
    clipped_xyz[:, 1] = np.clip(clipped_xyz[:, 1], -0.35, 0.35)
    clipped_xyz[:, 2] = np.clip(clipped_xyz[:, 2], -0.35, 0.35)

    return {
        "raw_xyz": raw_xyz,
        "centered_xyz": centered_xyz,
        "effective_xyz_scale": effective_xyz_scale,
        "mapped_xyz": mapped_xyz,
        "clipped_xyz": clipped_xyz,
    }


def convert_rows_to_qpos(
    rows: list[dict[str, object]],
    xyz_scale: float,
    roll_scale: float,
    roll_base: float,
    x_offset: float,
    y_offset: float,
    z_offset: float,
    auto_fit_xyz: bool = True,
) -> np.ndarray:
    qpos = np.zeros((len(rows), 7), dtype=np.float64)
    xyz_mapping = compute_xyz_mapping(
        rows,
        xyz_scale=xyz_scale,
        x_offset=x_offset,
        y_offset=y_offset,
        z_offset=z_offset,
        auto_fit_xyz=auto_fit_xyz,
    )
    clipped_xyz = xyz_mapping["clipped_xyz"]
    qpos[:, 0] = clipped_xyz[:, 0]
    qpos[:, 1] = clipped_xyz[:, 1]
    qpos[:, 2] = clipped_xyz[:, 2]

    raw_roll = np.array([float(row["roll"]) for row in rows], dtype=np.float64)
    qpos[:, 3] = roll_base + (raw_roll - raw_roll[0]) * roll_scale

    pinch = normalize_unit_interval(
        np.array([float(row["pinch"]) for row in rows], dtype=np.float64)
    )
    scoop = normalize_unit_interval(
        np.array([float(row["scoop"]) for row in rows], dtype=np.float64)
    )
    thumb = normalize_unit_interval(
        np.array([float(row["thumb_abduction"]) for row in rows], dtype=np.float64)
    )

    # print()

    # # MuJoCo joint ranges are set in scene.xml, so we scale into those ranges here.
    # qpos[:, 4] = 1.10 * pinch
    # qpos[:, 5] = 1.10 * scoop
    # qpos[:, 6] = -0.45 + 0.90 * thumb
    # MuJoCo joint ranges are set in scene.xml, so we scale into those ranges here.
    qpos[:, 4] = -0.5 + thumb   # thumb_abd 0.90 *
    qpos[:, 5] = 1.10 * pinch           # pinch
    qpos[:, 6] = 1.10 * scoop           # scoop

    # Guard against large cross-epoch drifts: keep replayed values in joint limits.
    qpos[:, 0] = np.clip(qpos[:, 0], -0.55, 0.55)   # x_slide
    qpos[:, 1] = np.clip(qpos[:, 1], -0.35, 0.35)   # y_slide
    qpos[:, 2] = np.clip(qpos[:, 2], -0.35, 0.35)   # z_slide
    qpos[:, 3] = np.clip(qpos[:, 3], 0.35, 3.14)    # roll_hinge
    # qpos[:, 4] = np.clip(qpos[:, 4], 0.0, 1.10)     # pinch
    # qpos[:, 5] = np.clip(qpos[:, 5], 0.0, 1.10)     # scoop
    # qpos[:, 6] = np.clip(qpos[:, 6], -0.45, 0.45)   # thumb_abd
    qpos[:, 4] = np.clip(qpos[:, 4], -0.5, 0.5)   # thumb_abd
    qpos[:, 5] = np.clip(qpos[:, 5], 0.0, 1.10)     # pinch
    qpos[:, 6] = np.clip(qpos[:, 6], 0.0, 1.10)     # scoop
    return qpos


def normalize_task_tag(tag: str) -> str:
    return "".join(ch for ch in tag.lower() if ch.isalnum())


def phase_for_task_tag(tag: str) -> str:
    if tag in PRE_PICK_TASK_TAGS:
        return "pre_pick"
    if tag in IN_HAND_TASK_TAGS:
        return "in_hand"
    if tag in RELEASING_TASK_TAGS:
        return "release"
    return "idle"


def compute_body_pose_sequence(
    mujoco,
    model,
    data,
    qpos_seq: np.ndarray,
    body_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body {body_name!r} not found in the scene.")

    original_qpos = np.array(data.qpos, dtype=np.float64, copy=True)
    positions = np.zeros((len(qpos_seq), 3), dtype=np.float64)
    rotations = np.zeros((len(qpos_seq), 3, 3), dtype=np.float64)

    try:
        for frame_idx, qpos in enumerate(qpos_seq):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            positions[frame_idx] = np.array(data.xpos[body_id], dtype=np.float64)
            rotations[frame_idx] = np.array(
                data.xmat[body_id], dtype=np.float64
            ).reshape(3, 3)
    finally:
        data.qpos[:] = original_qpos
        mujoco.mj_forward(model, data)

    return positions, rotations


def build_row_object_snapshots(
    epoch_groups: list[tuple[str, str, list[dict[str, object]]]],
    hand_world_pos_seq: np.ndarray,
    hand_world_rot_seq: np.ndarray,
) -> list[dict[str, object] | None]:
    row_snapshots: list[dict[str, object] | None] = []
    row_cursor = 0
    item_local_rot = euler_xyz_to_matrix(ITEM_ROTATION_OFFSET_EULER)
    target_local_rot = euler_xyz_to_matrix(TARGET_ROTATION_OFFSET_EULER)

    for _epoch_index, primary_tag, epoch_rows in epoch_groups:
        normalized_tag = normalize_task_tag(primary_tag)
        phase = phase_for_task_tag(normalized_tag)
        show_target = normalized_tag not in NO_TARGET_TASK_TAGS
        epoch_len = len(epoch_rows)
        epoch_hand_world_pos = hand_world_pos_seq[row_cursor : row_cursor + epoch_len]
        epoch_hand_world_rot = hand_world_rot_seq[row_cursor : row_cursor + epoch_len]
        if len(epoch_hand_world_pos) != epoch_len or len(epoch_hand_world_rot) != epoch_len:
            raise ValueError("Hand pose sequence does not align with epoch grouping.")
        if epoch_len == 0:
            continue

        endpoint_pos = np.array(epoch_hand_world_pos[-1], dtype=np.float64, copy=True)
        endpoint_rot = np.array(epoch_hand_world_rot[-1], dtype=np.float64, copy=True)
        target_world_pos, target_world_rot = compose_world_pose(
            endpoint_pos,
            endpoint_rot,
            TARGET_POSITION_OFFSET_LOCAL,
            target_local_rot,
        )
        target_world_quat = rotation_matrix_to_quaternion(target_world_rot)

        for hand_world_pos, hand_world_rot in zip(epoch_hand_world_pos, epoch_hand_world_rot):
            if phase in {"in_hand", "release"}:
                base_pos = np.array(hand_world_pos, dtype=np.float64, copy=True)
                base_rot = np.array(hand_world_rot, dtype=np.float64, copy=True)
            else:
                base_pos = endpoint_pos
                base_rot = endpoint_rot

            item_world_pos, item_world_rot = compose_world_pose(
                base_pos,
                base_rot,
                ITEM_POSITION_OFFSET_LOCAL,
                item_local_rot,
            )

            row_snapshots.append(
                {
                    "phase": phase,
                    "item_world_pos": item_world_pos,
                    "item_world_quat": rotation_matrix_to_quaternion(item_world_rot),
                    "target_world_pos": np.array(
                        target_world_pos, dtype=np.float64, copy=True
                    ),
                    "target_world_quat": np.array(
                        target_world_quat, dtype=np.float64, copy=True
                    ),
                    "show_item": phase != "idle",
                    "show_target": phase != "idle" and show_target,
                }
            )

        row_cursor += epoch_len

    if row_cursor != len(hand_world_pos_seq):
        raise ValueError("Epoch grouping did not cover the full hand pose sequence.")

    return row_snapshots


def discover_task_object_layout(mujoco, model, data) -> dict[str, object] | None:
    legacy_geom_ids: list[int] = []
    pair_index = 0

    while True:
        source_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"pickup_source_{pair_index}"
        )
        target_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"pickup_target_{pair_index}"
        )
        placed_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"pickup_placed_{pair_index}"
        )
        if source_geom_id < 0 or target_geom_id < 0 or placed_geom_id < 0:
            break

        legacy_geom_ids.extend(
            [int(source_geom_id), int(target_geom_id), int(placed_geom_id)]
        )
        pair_index += 1

    active_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "active_pickup_body"
    )
    active_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "active_pickup_geom"
    )
    target_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "active_target_body"
    )
    target_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "active_target_geom"
    )
    palm_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm_frame")
    if (
        active_body_id < 0
        or active_geom_id < 0
        or target_body_id < 0
        or target_geom_id < 0
        or palm_body_id < 0
    ):
        return None

    active_mocap_id = int(model.body_mocapid[int(active_body_id)])
    target_mocap_id = int(model.body_mocapid[int(target_body_id)])
    if active_mocap_id < 0 or target_mocap_id < 0:
        return None

    mujoco.mj_forward(model, data)

    return {
        "pair_count": pair_index,
        "legacy_geom_ids": legacy_geom_ids,
        "active_geom_id": int(active_geom_id),
        "active_mocap_id": active_mocap_id,
        "target_geom_id": int(target_geom_id),
        "target_mocap_id": target_mocap_id,
        "palm_body_id": int(palm_body_id),
    }


def set_geom_rgba(model, geom_id: int, rgba: np.ndarray) -> None:
    model.geom_rgba[geom_id] = rgba


def apply_task_object_snapshot(
    mujoco,
    model,
    data,
    object_layout: dict[str, object] | None,
    snapshot: dict[str, object] | None,
) -> None:
    if object_layout is None or snapshot is None:
        return

    for geom_id in object_layout["legacy_geom_ids"]:
        set_geom_rgba(model, int(geom_id), HIDDEN_RGBA)

    phase = str(snapshot["phase"])
    active_geom_id = int(object_layout["active_geom_id"])
    active_mocap_id = int(object_layout["active_mocap_id"])
    target_geom_id = int(object_layout["target_geom_id"])
    target_mocap_id = int(object_layout["target_mocap_id"])

    if bool(snapshot.get("show_item", False)):
        data.mocap_pos[active_mocap_id] = np.array(
            snapshot["item_world_pos"], dtype=np.float64
        )
        data.mocap_quat[active_mocap_id] = np.array(
            snapshot["item_world_quat"], dtype=np.float64
        )
        set_geom_rgba(
            model,
            active_geom_id,
            SOURCE_ACTIVE_RGBA if phase != "release" else PLACED_ACTIVE_RGBA,
        )
    else:
        set_geom_rgba(model, active_geom_id, HIDDEN_RGBA)

    if bool(snapshot.get("show_target", False)):
        data.mocap_pos[target_mocap_id] = np.array(
            snapshot["target_world_pos"], dtype=np.float64
        )
        data.mocap_quat[target_mocap_id] = np.array(
            snapshot["target_world_quat"], dtype=np.float64
        )
        set_geom_rgba(model, target_geom_id, TARGET_ACTIVE_RGBA)
    else:
        set_geom_rgba(model, target_geom_id, HIDDEN_RGBA)


def create_renderer_or_raise(scene_path: Path, width: int, height: int):
    import mujoco

    patch_glcontext_cleanup(mujoco)
    patch_renderer_cleanup(mujoco)

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    gl_ctx = None
    renderer = None

    try:
        gl_ctx = mujoco.GLContext(width, height)
        gl_ctx.make_current()
        renderer = mujoco.Renderer(model, width=width, height=height)
        return mujoco, model, data, gl_ctx, renderer
    except Exception as exc:
        backend = os.environ.get("MUJOCO_GL", "<unset>")
        raise RuntimeError(
            "Failed to create a MuJoCo OpenGL context for offscreen rendering. "
            f"Current MUJOCO_GL={backend!r}. Reason: {type(exc).__name__}: {exc}. On headless Linux, try "
            "`--gl-backend egl` if you have GPU/EGL support, or "
            "`--gl-backend osmesa` for CPU software rendering."
        ) from exc


def resolve_gl_backend(scene_path: Path, width: int, height: int, requested: str) -> str:
    if requested != "auto":
        return requested

    failures: list[tuple[str, str]] = []
    for backend in GL_BACKENDS:
        try:
            configure_gl_backend(backend)
            _mujoco, _model, _data, gl_ctx, renderer = create_renderer_or_raise(
                scene_path, width=width, height=height
            )
            if renderer is not None:
                renderer.close()
            if gl_ctx is not None:
                gl_ctx.free()
            print(f"Auto-selected OpenGL backend: {backend}")
            return backend
        except Exception as exc:
            failures.append((backend, f"{type(exc).__name__}: {exc}"))

    details = "\n".join(f"  - {backend}: {reason}" for backend, reason in failures)
    raise RuntimeError(
        "Unable to find a working MuJoCo OpenGL backend with `--gl-backend auto`.\n"
        f"Tried backends:\n{details}"
    )


ACTION_COLUMNS = (
    "x",
    "y",
    "z",
    "roll",
    "pinch",
    "scoop",
    "thumb_abduction",
)


def parse_sample_stem(sample_stem: str) -> tuple[str, str]:
    stem = sample_stem.strip()
    if stem.startswith("epoch_"):
        stem = stem[len("epoch_") :]
    epoch_part, sep, primary_tag = stem.partition("_")
    if not sep:
        return epoch_part, ""
    return epoch_part, primary_tag


def epoch_sort_key(sample_stem: str) -> tuple[int, str]:
    epoch_index, primary_tag = parse_sample_stem(sample_stem)
    if epoch_index.isdigit():
        return int(epoch_index), primary_tag
    return 10**9, sample_stem


def make_sample_stem(epoch_index: str, primary_tag: str) -> str:
    epoch_part = epoch_index.strip()
    tag_part = primary_tag.strip()
    if epoch_part.isdigit():
        epoch_part = f"{int(epoch_part):04d}"
    if tag_part:
        return f"epoch_{epoch_part}_{tag_part}"
    return f"epoch_{epoch_part}"
