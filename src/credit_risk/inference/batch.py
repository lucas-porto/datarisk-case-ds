"""Scoring em lote."""
from __future__ import annotations

from typing import Any

import pandas as pd

from credit_risk.modeling.persistence import load_model
from credit_risk.modeling.preprocess import split_X_y
from credit_risk.policy.rules import apply_cutoff, load_policy_config
from credit_risk.schemas.application import FEATURE_CAT_COLS, FEATURE_NUM_COLS


def score_batch(
    feat_df: pd.DataFrame,
    model=None,
    cutoff: float | None = None,
    apply_policy: bool = True,
) -> pd.DataFrame:
    """Gera proba_calibrada (+ rejected/approved se apply_policy)."""
    model = model or load_model()
    # split_X_y usa NUM_COLS/CAT_COLS do namespace de treino — alinhar via features
    from credit_risk.features.builder import CAT_COLS, NUM_COLS

    num = [c for c in NUM_COLS if c in feat_df.columns]
    cat = [c for c in CAT_COLS if c in feat_df.columns]
    X = feat_df[num + cat].copy()
    for c in cat:
        X[c] = X[c].fillna("OUTROS").astype(str)
    out = feat_df.copy()
    out["proba_calibrada"] = model.predict_proba(X)[:, 1]
    if apply_policy:
        if cutoff is None:
            cutoff = float(load_policy_config().get("cutoff"))
        out = apply_cutoff(out, "proba_calibrada", cutoff)
    return out
