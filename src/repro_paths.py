"""Paths relative to the exported bundle; never use the original workstation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle_output(path):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Refusing to write outside the reproduction bundle: {path}')
    return path
