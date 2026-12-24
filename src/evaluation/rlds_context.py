"""Reconstruct evaluation trajectories from paired D1 RLDS."""
from pathlib import Path

import numpy as np

from evaluation.rendering import ACTION_COLUMNS, make_sample_stem


def load_context(dataset_dir: str | Path):
    import tensorflow_datasets as tfds

    from neural.train_spike_neural_encoder import version_dir

    builder = tfds.builder_from_directory(str(version_dir(dataset_dir)))
    dataset = builder.as_dataset(
        split="train", shuffle_files=False, decoders={"steps": tfds.decode.SkipDecoding()}
    )
    return context_from_examples(tfds.as_numpy(dataset))


def context_from_examples(examples):
    mapping, manifest = {}, {}
    for example in examples:
        meta, steps = example["episode_metadata"], example["steps"]
        stem = meta["sample_stem"].decode()
        tag = meta["primary_task_tag"].decode()
        index = str(int(meta["episode_index"]))
        start, stop = int(meta["row_start"]), int(meta["row_stop"])
        poses = steps["observation"]["proprio"]
        times = steps["observation"]["time"]
        actions = steps["action"]
        if stem in mapping or stem != make_sample_stem(index, tag):
            raise ValueError(f"Duplicate or inconsistent D1 sample ID: {stem}")
        if not (0 <= start < stop and stop - start == len(poses) == len(times) == int(meta["num_steps"])):
            raise ValueError(f"Inconsistent D1 frame range for {stem}")
        if poses.shape[1:] != (7,) or not np.isfinite(poses).all():
            raise ValueError(f"Invalid reference pose for {stem}")
        if actions.shape != poses.shape or not np.isfinite(actions).all():
            raise ValueError(f"Invalid reference action for {stem}")
        rows = [dict(zip(ACTION_COLUMNS, pose), time=float(t)) for pose, t in zip(poses, times)]
        mapping[stem] = {
            "epoch_index": index,
            "primary_tag": tag,
            "rows": rows,
            "actions": actions,
            "row_start": start,
            "row_stop": stop,
        }
        manifest[stem] = {"instruction": steps["language_instruction"][0].decode()}

    # TFDS shuffles episodes. Restore their original order for the global scene fit.
    # Omitted epochs leave gaps in neural row indices but not in the rendered arrays.
    all_rows, groups = [], []
    last_stop = 0
    for ctx in sorted(mapping.values(), key=lambda x: x["row_start"]):
        if ctx["row_start"] < last_stop:
            raise ValueError("Overlapping D1 neural row ranges")
        last_stop = ctx["row_stop"]
        ctx["render_start"] = len(all_rows)
        all_rows.extend(ctx["rows"])
        groups.append((ctx["epoch_index"], ctx["primary_tag"], ctx["rows"]))
    if not all_rows:
        raise ValueError("No D1 episodes available for evaluation")
    return all_rows, groups, mapping, manifest
