"""Carregamento de configs YAML e paths do projeto."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: Path | None = None) -> Path:
    """Sobe diretórios até achar pyproject.toml."""
    cur = (start or Path.cwd()).resolve()
    for p in [cur, *cur.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return cur


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    raw: Path
    processed: Path
    samples: Path
    artifacts: Path
    configs: Path


def get_paths(root: Path | None = None) -> ProjectPaths:
    root = (root or find_project_root()).resolve()
    paths_cfg = load_yaml(root / "configs" / "paths.yaml")
    return ProjectPaths(
        root=root,
        raw=root / paths_cfg.get("data_raw", "data/raw"),
        processed=root / paths_cfg.get("data_processed", "data/processed"),
        samples=root / paths_cfg.get("data_samples", "data/samples"),
        artifacts=root / paths_cfg.get("artifacts", "artifacts"),
        configs=root / "configs",
    )


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=8)
def load_config(name: str = "model") -> dict[str, Any]:
    """Carrega configs/{name}.yaml (sem extensão no argumento)."""
    paths = get_paths()
    return load_yaml(paths.configs / f"{name}.yaml")


def load_all_configs() -> dict[str, dict[str, Any]]:
    return {
        "paths": load_yaml(get_paths().configs / "paths.yaml"),
        "model": load_config("model"),
        "features": load_config("features"),
        "policy": load_config("policy"),
    }
