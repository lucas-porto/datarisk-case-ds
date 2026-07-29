"""Persistência de modelo e manifestos."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from credit_risk.config import get_paths


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or (isinstance(obj, float) and np.isnan(obj)):
        return None
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def save_model(model, path: Path | None = None) -> Path:
    paths = get_paths()
    path = path or (paths.artifacts / "model.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    # alias legado
    legacy = paths.artifacts / "modelo_fpd5_lgbm_calibrado.joblib"
    if path.resolve() != legacy.resolve():
        joblib.dump(model, legacy)
    return path


def load_model(path: Path | None = None):
    paths = get_paths()
    path = path or (paths.artifacts / "model.joblib")
    if not path.exists():
        path = paths.artifacts / "modelo_fpd5_lgbm_calibrado.joblib"
    return joblib.load(path)


def save_json(obj: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_builtin(obj), f, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_artifacts_bundle(
    *,
    model,
    feature_schema: dict,
    policy: dict,
    metrics: dict | None = None,
    manifest_extra: dict | None = None,
) -> dict[str, Path]:
    """Salva model.joblib, feature_schema.json, policy.json, metrics.json, manifest."""
    paths = get_paths()
    art = paths.artifacts
    out = {
        "model": save_model(model, art / "model.joblib"),
        "feature_schema": save_json(feature_schema, art / "feature_schema.json"),
        "policy": save_json(policy, art / "policy.json"),
    }
    # aliases
    save_json(feature_schema, art / "features.json")
    save_json(policy, art / "politica_credito.json")
    if metrics is not None:
        out["metrics"] = save_json(metrics, art / "metrics.json")
    manifest = {
        "target": policy.get("target", "FPD5"),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "notebook": "notebooks/02_pipeline_execution.ipynb",
        "versao_codigo": "credit_risk-v1",
        **(manifest_extra or {}),
    }
    if metrics is not None:
        manifest["metricas"] = metrics
    out["manifest"] = save_json(manifest, art / "manifest_modelo.json")
    return out
