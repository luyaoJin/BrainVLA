"""Freeze the stage-1 policy and train the neural encoder."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from _bootstrap import ROOT, within_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-checkpoint', type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/train_neural_rlds_dataset')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Two batches and a small validation subset')
    parser.add_argument('--dry-run', action='store_true')
    opts = parser.parse_args()
    stage1 = json.loads((ROOT/'configs/finetune_openvla.json').read_text())
    policy = (opts.policy_checkpoint or ROOT/'outputs/openvla'/
              (stage1['run_id_override']+'--50000_chkpt')).expanduser().resolve()
    data = opts.data_dir.expanduser().resolve()
    output = within_bundle(opts.out_dir or ROOT/'outputs'/('smoke_neural_encoder' if opts.smoke else 'neural_encoder'))
    command = [sys.executable, str(ROOT/'experiment/train.py'), '--policy-checkpoint', str(policy),
               '--data-dir', str(data), '--out-dir', str(output)]
    if opts.smoke:
        command.append('--smoke')
    print(shlex.join(command), flush=True)
    if opts.dry_run:
        return
    for filename in ('config.json', 'dataset_statistics.json', 'model.safetensors.index.json'):
        if not (policy/filename).is_file():
            parser.error(f'Expected a merged stage-1 policy: missing {policy/filename}')
    index = json.loads((policy/'model.safetensors.index.json').read_text())
    if any(not (policy/name).is_file() for name in set(index['weight_map'].values())):
        parser.error('Stage-1 policy is missing a model shard')
    for component in ('action_head', 'proprio_projector'):
        if len(list(policy.glob(component+'--*_checkpoint.pt'))) != 1:
            parser.error(f'Expected exactly one {component} checkpoint under {policy}')
    if not data.is_dir():
        parser.error(f'Missing neural RLDS dataset: {data}')
    if output.exists() and any(output.iterdir()):
        parser.error(f'Refusing to append to an existing training run: {output}')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join([str(ROOT/'src'), str(ROOT/'src/openvla_oft')]))
    subprocess.run(command, cwd=ROOT/'src/openvla_oft', env=env, check=True)


if __name__ == '__main__':
    main()
