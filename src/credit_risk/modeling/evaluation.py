"""Avaliação OOT, bootstrap, PSI/KS, estabilidade."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_frozen_cutoff(df: pd.DataFrame, proba_col: str, cutoff: float) -> pd.Series:
    """True = recusado (score >= cutoff congelado em calib_2023)."""
    return df[proba_col] >= cutoff


def bootstrap_ci(
    y,
    score,
    stat_fn,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """IC percentil bootstrap para uma estatística (AUC / KS / PR-AUC)."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, sb = y[idx], score[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            vals.append(float(stat_fn(yb, sb)))
        except Exception:
            continue
    if not vals:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_boot_ok": 0}
    arr = np.asarray(vals)
    return {
        "estimate": float(np.median(arr)),
        "ci_low": float(np.quantile(arr, alpha / 2)),
        "ci_high": float(np.quantile(arr, 1 - alpha / 2)),
        "n_boot_ok": int(len(arr)),
    }


def psi_score(ref_scores, act_scores, bin_edges: np.ndarray, eps: float = 1e-6) -> float:
    """PSI com bins congelados (ex.: decis de calib_2023)."""
    ref = np.asarray(ref_scores, dtype=float)
    act = np.asarray(act_scores, dtype=float)
    edges = np.asarray(bin_edges, dtype=float).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_c = np.histogram(ref, bins=edges)[0].astype(float)
    act_c = np.histogram(act, bins=edges)[0].astype(float)
    ref_p = np.clip(ref_c / ref_c.sum(), eps, None)
    act_p = np.clip(act_c / act_c.sum(), eps, None)
    ref_p = ref_p / ref_p.sum()
    act_p = act_p / act_p.sum()
    return float(np.sum((act_p - ref_p) * np.log(act_p / ref_p)))


def ks_two_samples(a, b) -> float:
    """KS entre duas distribuições de score (empírico)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    grid = np.unique(np.concatenate([a, b]))
    if len(grid) == 0:
        return np.nan
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def evaluate_policy_oot(
    test_df: pd.DataFrame,
    cutoff: float,
    *,
    proba_col: str = "proba_calibrada",
    target_col: str = "target",
    valor_col: str = "valor_credito",
    cenario: str | None = None,
    rejection_rate_target: float | None = None,
) -> dict:
    """Métricas de política com cutoff absoluto congelado."""
    rejected = apply_frozen_cutoff(test_df, proba_col, cutoff)
    approved = ~rejected
    total_bads = float(test_df[target_col].sum())
    return {
        "cenario": cenario,
        "cutoff_score": cutoff,
        "rejection_rate_target_2023": rejection_rate_target,
        "rejection_rate_obs": float(rejected.mean()),
        "approval_rate": float(approved.mean()),
        "approved_n": int(approved.sum()),
        "rejected_n": int(rejected.sum()),
        "approved_bad_rate": (
            float(test_df.loc[approved, target_col].mean()) if approved.any() else np.nan
        ),
        "maus_evitados": int(test_df.loc[rejected, target_col].sum()),
        "maus_evitados_pct": (
            float(test_df.loc[rejected, target_col].sum()) / total_bads
            if total_bads
            else np.nan
        ),
        "bons_recusados": int((test_df.loc[rejected, target_col] == 0).sum()),
        "volume_credito_aprovado": (
            float(test_df.loc[approved, valor_col].sum()) if approved.any() else 0.0
        ),
        "ticket_medio_aprovado": (
            float(test_df.loc[approved, valor_col].mean()) if approved.any() else np.nan
        ),
    }
