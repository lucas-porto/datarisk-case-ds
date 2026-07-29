"""Treino de modelos (prevalence, LogReg, LightGBM)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.modeling.preprocess import build_preprocessor


class PrevalenceModel:
    """Baseline ingenua: score constante = bad rate do treino."""

    def __init__(self, base_rate: float):
        self.base_rate = float(base_rate)

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        p = np.full(n, self.base_rate, dtype=float)
        return np.column_stack([1.0 - p, p])



def train_prevalence(y_tr: np.ndarray) -> PrevalenceModel:
    return PrevalenceModel(base_rate=float(np.mean(y_tr)))


def train_logreg(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    C: float = 1.0,
    seed: int = 42,
) -> Pipeline:
    # drop='first': coeficientes relativos a uma categoria de referencia (evita OHE completo)
    pre = build_preprocessor(num_cols, cat_cols, scale=True, drop_cat="first")
    # L2: l1_ratio=0 (API sklearn >=1.8; penalty='l2' deprecated)
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        C=C,
        l1_ratio=0.0,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)]).fit(X_tr, y_tr)


def train_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict | None = None,
    seed: int = 42,
) -> Pipeline:
    """LGBM com early stopping; best_iteration_ em pipe.named_steps['clf']."""
    params = dict(params or {})
    n_est = params.pop("n_estimators", 500)
    pre = build_preprocessor(num_cols, cat_cols, scale=False)
    clf = lgb.LGBMClassifier(
        n_estimators=n_est,
        random_state=seed,
        verbose=-1,
        **params,
    )
    Xt = pre.fit_transform(X_tr)
    Xv = pre.transform(X_val)
    clf.fit(
        Xt,
        y_tr,
        eval_X=Xv,
        eval_y=y_val,
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(30, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def train_lgbm_sem_early_stopping(
    X: pd.DataFrame,
    y: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    params: dict | None = None,
    seed: int = 42,
) -> Pipeline:
    """LGBM com n_estimators já fixado (ex.: mediana de best_iteration_ nos folds)."""
    params = dict(params or {})
    n_est = int(params.pop("n_estimators", 500))
    pre = build_preprocessor(num_cols, cat_cols, scale=False)
    clf = lgb.LGBMClassifier(
        n_estimators=n_est,
        random_state=seed,
        verbose=-1,
        **params,
    )
    Xt = pre.fit_transform(X)
    clf.fit(Xt, y)
    return Pipeline([("pre", pre), ("clf", clf)])


