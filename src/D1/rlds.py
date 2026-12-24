"""TFDS builders for the existing BrainVLA paired neural RLDS schema."""

from __future__ import annotations

import numpy as np
import tensorflow_datasets as tfds
from tensorflow_datasets.core.utils import gcs_utils

from .render import render_epochs
from .source import Epoch, Split

# The only remote input is the explicit DANDI download in source.py.
gcs_utils._is_gcs_disabled = True
UNIT_IDS = [f"unit_{i:03d}" for i in range(176)]


def episode(data: Split, pair: int, epoch: Epoch, images: np.ndarray):
    rows = epoch.rows
    n = rows.stop - rows.start
    if len(images) != n:
        raise ValueError(f"Incorrect frame count for {epoch.stem}")
    steps = []
    for i, image in enumerate(images):
        j = rows.start + i
        steps.append(
            {
                "observation": {
                    "image": image,
                    "proprio": data.pos[j].astype(np.float32),
                    "time": np.float32(data.time[j]),
                },
                "action": data.vel[j].astype(np.float32),
                "language_instruction": epoch.instruction,
                "is_first": i == 0,
                "is_last": i == n - 1,
                "is_terminal": i == n - 1,
            }
        )
    start, end = np.float32(epoch.start), np.float32(epoch.end)
    return {
        "steps": steps,
        "neural": {
            "spike_unit_index": epoch.units,
            "spike_timestamps": epoch.timestamps,
            "unit_ids": UNIT_IDS,
            "start": start,
            "end": end,
        },
        "episode_metadata": {
            "pair_index": pair,
            "episode_index": epoch.index,
            "sample_stem": epoch.stem,
            "primary_task_tag": epoch.tag,
            "task_tags": epoch.tag,
            # configs/split_manifest.json uses these historical logical session IDs.
            "session_file": epoch.path.with_suffix(".h5").name,
            "session_path": "/".join(epoch.path.parts[-2:]),
            "session_epoch_index": epoch.session_index,
            "cursor_epoch_index": epoch.index,
            "row_start": rows.start,
            "row_stop": rows.stop,
            "num_steps": n,
            "neural_start": start,
            "neural_end": end,
        },
    }


class TrainNeuralRldsDataset(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")

    def __init__(self, *, source, backend, videos=None, **kwargs):
        self.source = source
        self.backend = backend
        self.videos = videos
        super().__init__(**kwargs)

    def _info(self):
        f = tfds.features
        return self.dataset_info_from_configs(
            description="BrainVLA FALCON H1 calibration episodes with raw spikes from DANDI 000954.",
            homepage="https://dandiarchive.org/dandiset/000954",
            features=f.FeaturesDict(
                {
                    "steps": f.Dataset(
                        {
                            "observation": f.FeaturesDict(
                                {
                                    "image": f.Image(shape=(256, 256, 3), encoding_format="png"),
                                    "proprio": f.Tensor(shape=(7,), dtype=np.float32),
                                    "time": np.float32,
                                }
                            ),
                            "action": f.Tensor(shape=(7,), dtype=np.float32),
                            "language_instruction": f.Text(),
                            "is_first": np.bool_,
                            "is_last": np.bool_,
                            "is_terminal": np.bool_,
                        }
                    ),
                    "neural": f.FeaturesDict(
                        {
                            "spike_unit_index": f.Tensor(shape=(None,), dtype=np.int32),
                            "spike_timestamps": f.Tensor(shape=(None,), dtype=np.float32),
                            "unit_ids": f.Sequence(f.Text()),
                            "start": np.float32,
                            "end": np.float32,
                        }
                    ),
                    "episode_metadata": f.FeaturesDict(
                        {
                            **{
                                key: np.int64
                                for key in (
                                    "pair_index",
                                    "episode_index",
                                    "session_epoch_index",
                                    "cursor_epoch_index",
                                    "row_start",
                                    "row_stop",
                                    "num_steps",
                                )
                            },
                            **{
                                key: f.Text()
                                for key in (
                                    "sample_stem",
                                    "primary_task_tag",
                                    "task_tags",
                                    "session_file",
                                    "session_path",
                                )
                            },
                            "neural_start": np.float32,
                            "neural_end": np.float32,
                        }
                    ),
                }
            ),
        )

    def _split_generators(self, dl_manager):
        # Each dataset has its own directory. Both readers expect split="train".
        return {"train": self._generate_examples()}

    def _generate_examples(self):
        for i, (epoch, frames) in enumerate(render_epochs(self.source, self.backend)):
            if self.videos is not None:
                import imageio.v2 as imageio

                self.videos.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(
                    self.videos / f"{epoch.stem}.mp4",
                    frames,
                    fps=50,
                    codec="libx264",
                    ffmpeg_log_level="error",
                )
            yield epoch.stem, episode(self.source, i, epoch, frames)


class TestNeuralRldsDataset(TrainNeuralRldsDataset):
    """Held-out calibration recordings."""
