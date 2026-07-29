"""Métricas de ranking e calibração probabilística."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def capture_at(y_true, y_score, pct: float) -> float:
    """% dos maus capturados no topo pct (score alto = mais risco)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan")
    k = max(1, int(np.ceil(n * pct)))
    order = np.argsort(-y_score, kind="mergesort")
    tot_maus = int(y_true.sum())
    if tot_maus == 0:
        return float("nan")
    return float(y_true[order[:k]].sum() / tot_maus)


def lift_at(y_true, y_score, pct: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n == 0:
        return float("nan")
    k = max(1, int(np.ceil(n * pct)))
    order = np.argsort(-y_score, kind="mergesort")
    top_rate = float(y_true[order[:k]].mean())
    base = float(y_true.mean())
    if base == 0:
        return float("nan")
    return float(top_rate / base)


def ks_stat(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """KS com empates tratados: agrega por score (score constante => KS=0)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if pd.Series(y_score).nunique(dropna=False) <= 1:
        return 0.0

    df = pd.DataFrame({"y": y_true, "s": y_score})
    g = (
        df.groupby("s", sort=True)
        .agg(bads=("y", "sum"), n=("y", "size"))
        .assign(goods=lambda d: d["n"] - d["bads"])
    )
    p, n = float(g["bads"].sum()), float(g["goods"].sum())
    if p == 0 or n == 0:
        return float("nan")
    cp = g["bads"].cumsum() / p
    cn = g["goods"].cumsum() / n
    return float((cp - cn).abs().max())


def metrics(y_true, y_score) -> dict[str, float | int]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    bad_rate = float(y_true.mean()) if len(y_true) else np.nan
    out: dict[str, float | int] = {
        "n": int(len(y_true)),
        "bad_rate": bad_rate,
    }
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        out.update({
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "pr_auc_norm": np.nan,
            "ks": np.nan,
            "brier": np.nan,
            "logloss": np.nan,
            "capture@5%": np.nan,
            "capture@10%": np.nan,
            "capture@20%": np.nan,
            "lift@10%": np.nan,
            "lift@20%": np.nan,
        })
        return out

    y_clip = np.clip(y_score, 1e-9, 1 - 1e-9)
    pr_auc = float(average_precision_score(y_true, y_score))
    # Normaliza pelo bad rate do split: random/prevalencia ~ 1.0; >1 = ganho vs piso
    pr_auc_norm = float(pr_auc / bad_rate) if bad_rate and bad_rate > 0 else np.nan
    out.update({
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": pr_auc,
        "pr_auc_norm": pr_auc_norm,
        "ks": ks_stat(y_true, y_score),
        "brier": float(brier_score_loss(y_true, y_score)),
        "logloss": float(log_loss(y_true, y_clip)),
        "capture@5%": capture_at(y_true, y_score, 0.05),
        "capture@10%": capture_at(y_true, y_score, 0.10),
        "capture@20%": capture_at(y_true, y_score, 0.20),
        "lift@10%": lift_at(y_true, y_score, 0.10),
        "lift@20%": lift_at(y_true, y_score, 0.20),
    })
    return out


def evaluate_model(
    name: str,
    proba_by_split: dict[str, np.ndarray],
    y_by_split: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for split_name, y in y_by_split.items():
        if split_name not in proba_by_split:
            continue
        rows.append({
            "modelo": name,
            "split": split_name,
            **metrics(y, proba_by_split[split_name]),
        })
    return pd.DataFrame(rows)


def decile_table(y_true, y_score) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score)})
    df["decil"] = pd.qcut(df["s"].rank(method="first"), q=10, labels=False) + 1
    g = df.groupby("decil").agg(n=("y", "size"), bads=("y", "sum"), score_mean=("s", "mean"))
    g["bad_rate"] = g["bads"] / g["n"]
    return g.reset_index()


