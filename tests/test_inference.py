"""Testes de inferência com modelo persistido."""
from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.config import get_paths
from credit_risk.modeling.persistence import load_model


def test_load_model_artifact():
    art = get_paths().artifacts
    has = (art / "model.joblib").exists() or (
        art / "modelo_fpd5_lgbm_calibrado.joblib"
    ).exists()
    if not has:
        pytest.skip("artefato de modelo ainda não gerado")
    model = load_model()
    assert hasattr(model, "predict_proba")
