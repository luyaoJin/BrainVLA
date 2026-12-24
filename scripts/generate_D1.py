"""Build BrainVLA paired Neural RLDS directly from DANDI 000954."""

import argparse
from pathlib import Path

from _bootstrap import ROOT

from D1.source import GROUPS, load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["both", *GROUPS], default="both")
    parser.add_argument(
        "--nwb-root",
        type=Path,
        default=ROOT / "data/000954",
        help="DANDI 000954 directory containing the two calibration folders",
    )
    parser.add_argument("--download", action="store_true", help="Fetch missing NWBs from DANDI")
    parser.add_argument("--output", type=Path, default=ROOT / "data", help="TFDS data root")
    parser.add_argument("--gl-backend", choices=["egl", "osmesa", "glx"], default="egl")
    parser.add_argument("--videos", action="store_true", help="Also save each RGB episode as MP4")
    parser.add_argument(
        "--check-only", action="store_true", help="Check inputs and pairing without rendering"
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    splits = list(GROUPS) if args.split == "both" else [args.split]
    if not args.check_only:
        for split in splits:
            targets = [output / f"{split}_neural_rlds_dataset" / "1.0.0"]
            if args.videos:
                targets.append(output / "videos" / split)
            for target in targets:
                if target.exists():
                    parser.error(f"{target} already exists. Choose a fresh --output directory.")
    for split in splits:
        source = load_split(args.nwb_root.expanduser(), split, args.download)
        steps = sum(e.rows.stop - e.rows.start for e in source.epochs)
        spikes = sum(len(e.timestamps) for e in source.epochs)
        print(f"{split}: {len(source.epochs)} episodes, {steps} steps, {spikes} spikes", flush=True)
        if args.check_only:
            continue
        import tensorflow as tf
        import tensorflow_datasets as tfds

        from D1.rlds import TestNeuralRldsDataset, TrainNeuralRldsDataset

        tf.config.set_visible_devices([], "GPU")  # Leave GPU rendering to MuJoCo.
        builder_cls = TrainNeuralRldsDataset if split == "train" else TestNeuralRldsDataset
        builder = builder_cls(
            source=source,
            backend=args.gl_backend,
            data_dir=str(output),
            videos=output / "videos" / split if args.videos else None,
        )
        builder.download_and_prepare(
            download_config=tfds.download.DownloadConfig(try_download_gcs=False)
        )
        if builder.info.splits["train"].num_examples != len(source.epochs):
            raise RuntimeError(f"Unexpected episode count in {builder.data_path}")
        print(f"Saved {builder.data_path}")


if __name__ == "__main__":
    main()
