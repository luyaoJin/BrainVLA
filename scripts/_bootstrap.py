"""Resolve all runtime code and caches inside this relocatable bundle."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/openvla_oft')]
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('HF_HOME', str(ROOT / 'outputs/.cache/huggingface'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs/.cache/matplotlib'))
os.environ.setdefault('TORCH_HOME', str(ROOT / 'outputs/.cache/torch'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'outputs/.cache'))
os.environ.setdefault('PYTHONUNBUFFERED', '1')
os.environ.setdefault('WANDB_DIR', str(ROOT / 'outputs/.cache/wandb'))
os.environ.setdefault('RLDS_STATS_CACHE', str(ROOT / 'outputs/.cache/rlds'))
os.environ['OPENVLA_ROBOT_PLATFORM'] = 'HAND'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    value = os.environ.get(key, '')
    if not value.isdigit() or int(value) < 1:
        os.environ[key] = '8'


def within_bundle(path):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Output or writable checkpoint must be inside the bundle: {path}')
    return path
