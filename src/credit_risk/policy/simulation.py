"""Simulação de políticas de rejeição / faixas."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_rejection_policy(
    df: pd.DataFrame,
    score_col: str,
    target_col: str,
    rejection_rate: float,
    valor_col: str = "valor_credito",
) -> dict:
    """Recusa o top rejection_rate de maior score (PD)."""
    cutoff = df[score_col].quantile(1 - rejection_rate)
    rejected = df[score_col] >= cutoff
    approved = ~rejected

    total_bads = float(df[target_col].sum())
    rejected_bads = float(df.loc[rejected, target_col].sum())
    base_bad_rate = float(df[target_col].mean()) if len(df) else np.nan
    approved_br = float(df.loc[approved, target_col].mean()) if approved.any() else np.nan
    rejected_br = float(df.loc[rejected, target_col].mean()) if rejected.any() else np.nan
    lift_rej = (
        rejected_br / base_bad_rate
        if base_bad_rate and base_bad_rate > 0
        else np.nan
    )
    vol_aprov = float(df.loc[approved, valor_col].sum()) if approved.any() else 0.0
    ticket_aprov = float(df.loc[approved, valor_col].mean()) if approved.any() else np.nan

    return {
        "rejection_rate_target": rejection_rate,
        "rejection_rate_obs": float(rejected.mean()),
        "approval_rate": float(approved.mean()),
        "approved_n": int(approved.sum()),
        "rejected_n": int(rejected.sum()),
        "approved_bad_rate": approved_br,
        "rejected_bad_rate": rejected_br,
        "bad_capture_rejected": (
            rejected_bads / total_bads if total_bads > 0 else np.nan
        ),
        "good_clients_rejected": int((df.loc[rejected, target_col] == 0).sum()),
        "lift_rejected": lift_rej,
        "volume_credito_aprovado": vol_aprov,
        "ticket_medio_aprovado": ticket_aprov,
        "reducao_relativa_maus": (
            1 - (approved_br / base_bad_rate)
            if base_bad_rate and base_bad_rate > 0 and not np.isnan(approved_br)
            else np.nan
        ),
        "cutoff_score": float(cutoff),
    }


def summarize_faixas(
    df: pd.DataFrame,
    faixa_col: str,
    score_col: str = "proba_calibrada",
    target_col: str = "target",
    valor_col: str = "valor_credito",
) -> pd.DataFrame:
    g = (
        df.groupby(faixa_col, observed=True)
        .agg(
            n=(target_col, "size"),
            maus=(target_col, "sum"),
            bad_rate=(target_col, "mean"),
            proba_media=(score_col, "mean"),
            proba_min=(score_col, "min"),
            proba_max=(score_col, "max"),
            volume=(valor_col, "sum"),
            ticket_medio=(valor_col, "mean"),
        )
        .reset_index()
    )
    g["aderencia_abs"] = (g["proba_media"] - g["bad_rate"]).abs()
    return g
