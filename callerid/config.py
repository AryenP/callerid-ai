from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Run config = configs/_base.yaml merged with the run file; the run file wins key by key."""
    base = yaml.safe_load((CONFIG_DIR / "_base.yaml").read_text()) or {}
    run = yaml.safe_load(Path(path).read_text()) or {}
    cfg = _merge(base, run)
    if "run" not in cfg:
        raise ValueError(f"{path} has no 'run' key")
    return cfg


def run_dirs(cfg: dict, root: Path | None = None) -> dict[str, Path]:
    root = root or Path(__file__).resolve().parents[1]
    return {
        "checkpoints": root / "checkpoints" / cfg["run"],
        "scores": root / "scores" / cfg["run"],
        "results": root / "results",
        "logs": root / "results" / "logs" / cfg["run"],
    }
