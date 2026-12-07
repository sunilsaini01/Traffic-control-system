"""Load yaml configs and resolve file paths from the project root."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def project_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def config_hash(cfg: dict) -> str:
    """Short hash of the config so every run records which settings it used."""
    text = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]
