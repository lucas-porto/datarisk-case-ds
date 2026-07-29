"""Calibração de probabilidades."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression as _LogRegCalib

from credit_risk.modeling.metrics import metrics


def calibration_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Faixas por quantis de score (rank) — equilibradas mesmo com PD baixa."""
    df = pd.DataFrame({
        "target": np.asarray(y_true).astype(int),
        "proba": np.asarray(proba, dtype=float),
    })
    df["faixa"] = pd.qcut(
        df["proba"].rank(method="first"),
        q=n_bins,
        labels=False,
    ) + 1
    return (
        df.groupby("faixa", observed=True)
        .agg(
            n=("target", "size"),
            maus=("target", "sum"),
            proba_media=("proba", "mean"),
            bad_rate=("target", "mean"),
            proba_min=("proba", "min"),
            proba_max=("proba", "max"),
        )
        .reset_index()
        .assign(gap=lambda d: d["proba_media"] - d["bad_rate"])
    )


def calibration_slope_intercept(y_true, proba, eps: float = 1e-6) -> dict:
    """y ~ logit(p): slope ideal ~1, intercepto ideal ~0."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba, dtype=float), eps, 1 - eps)
    if len(np.unique(y)) < 2:
        return {"slope": np.nan, "intercept": np.nan}
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = _LogRegCalib(C=np.inf, solver="lbfgs", max_iter=1000)
    lr.fit(logit, y)
    return {
        "slope": float(lr.coef_.ravel()[0]),
        "intercept": float(lr.intercept_[0]),
    }


def eval_calibration(name: str, y_true, proba) -> dict:
    m = metrics(y_true, proba)
    si = calibration_slope_intercept(y_true, proba)
    return {
        "versao": name,
        "n": m["n"],
        "bad_rate": m["bad_rate"],
        "mean_pred": float(np.mean(proba)),
        "brier": m["brier"],
        "logloss": m["logloss"],
        "roc_auc": m["roc_auc"],
        "pr_auc": m["pr_auc"],
        "ks": m["ks"],
        "slope": si["slope"],
        "intercept": si["intercept"],
    }


def fit_calibrators(
    pipe,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    n_folds: int = 3,
) -> dict[str, Any]:
    """Ajusta sigmoid (operacional) e isotonic (exploratório) com FrozenEstimator."""
    calibrador_sigmoid = CalibratedClassifierCV(
        estimator=FrozenEstimator(pipe),
        method="sigmoid",
        cv=n_folds,
    )
    calibrador_sigmoid.fit(X_cal, y_cal)

    calibrador_isotonic = CalibratedClassifierCV(
        estimator=FrozenEstimator(pipe),
        method="isotonic",
        cv=n_folds,
    )
    calibrador_isotonic.fit(X_cal, y_cal)

    proba_bruta = pipe.predict_proba(X_cal)[:, 1]
    proba_sigmoid = calibrador_sigmoid.predict_proba(X_cal)[:, 1]
    cmp = pd.DataFrame([
        eval_calibration("bruto", y_cal, proba_bruta),
        eval_calibration("sigmoid", y_cal, proba_sigmoid),
        eval_calibration(
            "isotonic", y_cal, calibrador_isotonic.predict_proba(X_cal)[:, 1]
        ),
    ])
    row_sig = cmp.set_index("versao").loc["sigmoid"]
    row_bru = cmp.set_index("versao").loc["bruto"]
    use_sigmoid = row_sig["brier"] <= row_bru["brier"] * 1.05
    versao = "sigmoid" if use_sigmoid else "bruto"
    return {
        "versao": versao,
        "pipe_calibrado": calibrador_sigmoid if use_sigmoid else pipe,
        "calibrador_sigmoid": calibrador_sigmoid,
        "calibrador_isotonic": calibrador_isotonic,
        "cmp_calibracao": cmp,
    }
