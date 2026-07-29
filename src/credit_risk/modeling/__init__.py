"""Modelagem, métricas, calibração e persistência."""
from credit_risk.modeling.calibration import fit_calibrators
from credit_risk.modeling.metrics import evaluate_model, metrics
from credit_risk.modeling.persistence import load_model, save_artifacts_bundle, save_model
from credit_risk.modeling.preprocess import build_preprocessor, split_X_y
from credit_risk.modeling.train import (
    train_lgbm,
    train_lgbm_sem_early_stopping,
    train_logreg,
    train_prevalence,
)
from credit_risk.modeling.pipeline import (
    run_official_training,
    sync_canonical_artifacts,
    train_and_persist_from_existing,
)

__all__ = [
    "build_preprocessor",
    "split_X_y",
    "train_prevalence",
    "train_logreg",
    "train_lgbm",
    "train_lgbm_sem_early_stopping",
    "metrics",
    "evaluate_model",
    "fit_calibrators",
    "save_model",
    "load_model",
    "save_artifacts_bundle",
    "run_official_training",
    "sync_canonical_artifacts",
    "train_and_persist_from_existing",
]
