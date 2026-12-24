"""OpenVLA-OFT LoRA fine-tuning script."""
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
    parser.add_argument('--base-model', type=Path, default=ROOT/'pretrained/openvla-7b')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Small run; save unmerged adapter/head checkpoints')
    parser.add_argument('--dry-run', action='store_true', help='Print the command without data, weights, or GPU')
    opts = parser.parse_args()
    cfg = json.loads((ROOT/'configs/finetune_openvla.json').read_text())
    output = within_bundle(opts.out_dir or ROOT/'outputs'/('smoke_openvla' if opts.smoke else 'openvla'))
    cfg.update(vla_path=str(opts.base_model.expanduser().resolve()),
               data_root_dir=str(opts.data_root.expanduser().resolve()), run_root_dir=str(output))
    if opts.smoke:
        cfg.update(batch_size=1, max_steps=2, save_freq=1, shuffle_buffer_size=64,
                   merge_lora_during_training=False, run_id_override='stage1_smoke')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               '--nproc-per-node=1', str(ROOT/'src/openvla_oft/vla-scripts/finetune.py')]
    for key, value in cfg.items():
        command.extend(['--'+key, str(value)])
    print(shlex.join(command), flush=True)
    if opts.dry_run:
        return
    model = Path(cfg['vla_path'])
    data = Path(cfg['data_root_dir'])/cfg['dataset_name']
    if not (model/'config.json').is_file():
        parser.error(f'Provide a local OpenVLA base model with --base-model: {model}')
    if not data.is_dir():
        parser.error(f'Provide the RLDS dataset under --data-root: {data}')
    if output.exists() and any(output.iterdir()):
        parser.error(f'Refusing to overwrite an existing output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    (output/'resolved_finetune_config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join([str(ROOT/'src'), str(ROOT/'src/openvla_oft')]))
    subprocess.run(command, cwd=ROOT/'src/openvla_oft', env=env, check=True)


if __name__ == '__main__':
    main()
