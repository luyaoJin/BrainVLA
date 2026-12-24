"""Read the annotated DANDI 000954 calibration sessions directly from NWB."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import h5py
import numpy as np

HERE = Path(__file__).parent
GROUPS = {"train": "sub-HumanPitt-held-in-calib", "test": "sub-HumanPitt-held-out-calib"}
ACTIONS = {"Reach", "Orient", "Shape", "Grasp", "Carry", "Orient2", "Release"}


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Check the NWB version or use a fresh download directory."
        )


def fetch(path, asset):
    """Cache complete, verified NWBs only. DANDI draft asset IDs are pinned."""
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://api.dandiarchive.org/api/assets/{asset['asset_id']}/download/"
    for attempt in range(3):
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            partial = Path(tmp.name)
            try:
                with urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close()
                verify(partial, asset["sha256"])
                partial.replace(path)
                return
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                partial.unlink(missing_ok=True)


def sources(root: Path, split: str, download: bool):
    manifest = json.loads((HERE / f"{split}.json").read_text())
    for name, asset in sorted(manifest.items()):
        path = root / GROUPS[split] / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"Missing {path}. Pass --download or set --nwb-root to DANDI 000954."
                )
            print(f"Downloading {name}", flush=True)
            fetch(path, asset)
        else:
            verify(path, asset["sha256"])
        yield path, asset["instructions"]


@dataclass
class Epoch:
    path: Path
    index: int
    session_index: int
    tag: str
    instruction: str
    rows: slice
    start: float
    end: float
    timestamps: np.ndarray
    units: np.ndarray

    @property
    def stem(self):
        return f"epoch_{self.index:04d}_{self.tag}"


def spikes(f):
    # NWB stores a ragged vector of times per unit. Keep equal-time events stable.
    times = f["units/spike_times"][:]
    ends = f["units/spike_times_index"][:].astype(np.int64)
    if len(ends) != 176 or ends[-1] != len(times):
        raise ValueError(f"Unexpected H1 unit table in {f.filename}")
    units = np.repeat(np.arange(len(ends), dtype=np.int32), np.diff(ends, prepend=0))
    order = np.argsort(times, kind="stable")
    return times[order], units[order]


@dataclass
class Split:
    epochs: list[Epoch]
    pos: np.ndarray
    vel: np.ndarray
    time: np.ndarray


def load_split(root: Path, split: str, download: bool = False) -> Split:
    """Retain the original split-wide coordinate fit and inclusive frame boundaries."""
    epochs, pos, vel, time_axis = [], [], [], []
    offset = 0.0
    index = row = 0
    for path, labels in sources(root, split, download):
        with h5py.File(path, "r") as f:
            acq = f["acquisition"]
            position = acq["OpenLoopKinematics/data"][:]
            velocity = acq["OpenLoopKinematicsVelocity/data"][:]
            valid = acq["eval_mask/data"][:].astype(bool)
            # These H1 files put seconds per sample in the NWB rate attribute.
            dt = float(acq["OpenLoopKinematics/starting_time"].attrs["rate"])
            if dt != 0.02 or position.shape != velocity.shape or position.shape != (len(valid), 7):
                raise ValueError(f"Unexpected H1 kinematics in {path}")
            clock = np.arange(len(valid)) * dt + offset
            times, units = spikes(f)
            table = f["intervals/epochs"]
            ids = table["id"][:]
            if not np.array_equal(table["tags_index"][:], np.arange(1, len(ids) + 1)):
                raise ValueError(f"Expected one task tag per H1 interval in {path}")
            session_index = 0
            pending = labels.copy()
            for eid, tag, start, end in zip(
                ids, table["tags"].asstr()[:], table["start_time"][:], table["stop_time"][:]
            ):
                if tag not in ACTIONS:
                    continue
                index += 1
                # All valid motion contributes to the scene fit, including unlabelled rows.
                mask = valid & (clock >= start + offset) & (clock <= end + offset)
                count = int(mask.sum())
                if not count:
                    continue
                rows = slice(row, row + count)
                row += count
                pos.append(position[mask])
                vel.append(velocity[mask])
                time_axis.append(clock[mask])
                if str(eid) not in pending:
                    continue
                expected, instruction = pending.pop(str(eid))
                if expected != tag or not instruction.strip():
                    raise ValueError(f"Invalid annotation for {path.name}, NWB epoch {eid}")
                session_index += 1
                left, right = np.searchsorted(times, [start, end], side="left")
                epochs.append(
                    Epoch(
                        path,
                        index,
                        session_index,
                        tag,
                        instruction,
                        rows,
                        start,
                        end,
                        times[left:right].astype(np.float32),
                        units[left:right].copy(),
                    )
                )
            if pending:
                raise ValueError(f"Unmatched annotations in {path.name}: {list(pending)}")
            offset = clock[-1] + dt
    return Split(epochs, np.concatenate(pos), np.concatenate(vel), np.concatenate(time_axis))
