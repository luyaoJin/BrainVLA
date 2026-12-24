"""Evaluate the trained neural encoder with its frozen brain-conditioned OpenVLA policy."""
import argparse
import json
from pathlib import Path
from _bootstrap import ROOT, within_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-checkpoint', type=Path)
    parser.add_argument('--bridge-checkpoint', type=Path, default=ROOT/'outputs/neural_encoder/best.pt')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/test_neural_rlds_dataset')
    parser.add_argument('--unnorm-key', default='auto', help='Use the sole policy statistics key, or specify it explicitly')
    parser.add_argument('--out-dir', type=Path, default=ROOT/'outputs/closed_loop')
    parser.add_argument('--sample-stems', default='', help='Comma-separated episode IDs; retain the complete input dataset')
    parser.add_argument('--max-episodes', type=int)
    parser.add_argument('--write-videos', action='store_true')
    parser.add_argument('--gl-backend', choices=['egl', 'osmesa', 'glx', 'auto'], default='egl')
    parser.add_argument('--neural-device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='One episode, 16 frames; only a pipeline check')
    parser.add_argument('--dry-run', action='store_true', help='Print settings without loading inputs or models')
    opts = parser.parse_args()
    stage1 = json.loads((ROOT/'configs/finetune_openvla.json').read_text())
    policy = (opts.policy_checkpoint or ROOT/'outputs/openvla'/
              (stage1['run_id_override']+'--50000_chkpt')).expanduser().resolve()
    data = opts.data_dir.expanduser().resolve()
    bridge = opts.bridge_checkpoint.expanduser().resolve()
    output = within_bundle(opts.out_dir)
    cfg = json.loads((ROOT/'configs/evaluation.json').read_text())
    cfg.update(
        pretrained_checkpoint=str(policy), neural_language_checkpoint=str(bridge),
        neural_data_path=str(data), dataset_name=data.name,
        scene=str(ROOT/'src/evaluation/scene_D1.xml'), out_dir=str(output),
        unnorm_key=opts.unnorm_key, sample_stems=opts.sample_stems,
        max_episodes=opts.max_episodes, write_videos=opts.write_videos,
        gl_backend=opts.gl_backend, neural_device=opts.neural_device,
    )
    if opts.smoke:
        cfg.update(max_episodes=1, max_frames_per_episode=16)
    if cfg['max_episodes'] is not None and cfg['max_episodes'] < 1:
        parser.error('--max-episodes must be positive')
    if opts.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    inputs = [policy/'config.json', policy/'dataset_statistics.json', bridge, Path(cfg['scene'])]
    for path in inputs:
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    if not data.is_dir():
        parser.error(f'Missing neural RLDS dataset: {data}')
    if output.exists() and any(output.iterdir()):
        parser.error(f'Refusing to overwrite an existing evaluation: {output}')
    output.mkdir(parents=True, exist_ok=True)
    (output/'evaluation_config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    from evaluation.closed_loop import run
    run(argparse.Namespace(**cfg))


if __name__ == '__main__':
    main()
