"""Render the same 256x256 front camera used for BrainVLA's H1 demonstrations."""

import numpy as np

from evaluation import rendering as scene

from .source import HERE, Split


def poses(data: Split):
    rows = [dict(zip(scene.EXPECTED_COLUMNS[1:], position)) for position in data.pos]
    return scene.convert_rows_to_qpos(
        rows,
        xyz_scale=320.0,
        roll_scale=0.5,
        roll_base=1.5,
        x_offset=0.24,
        y_offset=-0.10,
        z_offset=0.07,
    )


def render_epochs(data: Split, backend: str):
    scene.configure_gl_backend(backend)
    import mujoco as mj

    qpos = poses(data)
    model = mj.MjModel.from_xml_path(str(HERE / "scene_D1.xml"))
    state = mj.MjData(model)
    layout = scene.discover_task_object_layout(mj, model, state)
    if layout is None:
        raise ValueError("Missing task objects in scene_D1.xml")
    with mj.Renderer(model, height=256, width=256) as renderer:
        for epoch in data.epochs:
            trajectory = qpos[epoch.rows]
            xyz, rot = scene.compute_body_pose_sequence(
                mj, model, state, trajectory, scene.POSE_SOURCE_BODY_NAME
            )
            snapshots = scene.build_row_object_snapshots(
                [(str(epoch.index), epoch.tag, trajectory)], xyz, rot
            )
            images = np.empty((len(trajectory), 256, 256, 3), dtype=np.uint8)
            for i, (pose, snapshot) in enumerate(zip(trajectory, snapshots)):
                state.qpos[:] = pose
                scene.apply_task_object_snapshot(mj, model, state, layout, snapshot)
                mj.mj_forward(model, state)
                renderer.update_scene(state, camera="front")
                renderer.render(out=images[i])
            yield epoch, images
