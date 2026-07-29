"""Preprocessor e split X/y."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.features.builder import CAT_COLS, NUM_COLS


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale: bool = False,
    drop_cat: str | None = None,
) -> ColumnTransformer:
    """OHE com drop_cat='first' evita dummies redundantes."""
    num_steps: list = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scl", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    enc_kwargs = {
        "handle_unknown": "ignore",
        "min_frequency": 0.01,
        "sparse_output": False,
    }
    if drop_cat is not None:
        enc_kwargs["drop"] = drop_cat
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="constant", fill_value="OUTROS")),
            ("enc", OneHotEncoder(**enc_kwargs)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def split_X_y(df: pd.DataFrame, target_col: str | None = None):
    num = [c for c in NUM_COLS if c in df.columns]
    cat = [c for c in CAT_COLS if c in df.columns]
    X = df[num + cat].copy()
    for c in cat:
        X[c] = X[c].fillna("OUTROS").astype(str)
    y = df[target_col].values if target_col and target_col in df.columns else None
    return X, num, cat, y
