"""Labels FPD / EVER / OVER_ACUM."""
from __future__ import annotations

import pandas as pd

from credit_risk.target.performance import DAYS_PER_MONTH


def _apply_seasoning(
    base: pd.DataFrame,
    obs_date: pd.Timestamp,
    seasoning_days: int,
) -> pd.Series:
    return (base["ancora_contrato"] + pd.Timedelta(days=seasoning_days)) <= obs_date


def build_fpd_target(
    base: pd.DataFrame,
    parcelas_perf: pd.DataFrame,
    dpd_threshold: int,
    obs_date: pd.Timestamp,
    mat_dias: int = 30,
) -> pd.DataFrame:
    """FPD: atraso na 1ª parcela > dpd_threshold, com maturação mínima."""
    first = parcelas_perf.loc[
        parcelas_perf["numero_parcela"] == 1,
        ["id_contrato", "data_prevista_pagamento", "dpd"],
    ].rename(columns={"dpd": "dpd_primeira"})

    out = base.merge(first, on="id_contrato", how="inner")
    seasoning_days = max(dpd_threshold, mat_dias)
    out["elegivel"] = _apply_seasoning(out, obs_date, seasoning_days)
    out["target"] = (out["dpd_primeira"] > dpd_threshold).astype(int)
    out["target_name"] = f"FPD{dpd_threshold}"
    return out


def build_ever_target(
    base: pd.DataFrame,
    parcelas_perf: pd.DataFrame,
    dpd_threshold: int,
    mob_months: int,
    obs_date: pd.Timestamp,
) -> pd.DataFrame:
    """EVER: qualquer parcela com DPD > limiar nas parcelas 1..mob_months."""
    window = parcelas_perf.loc[
        parcelas_perf["numero_parcela"].between(1, mob_months)
    ]
    maus = set(window.loc[window["dpd"] > dpd_threshold, "id_contrato"].unique())

    out = base.copy()
    seasoning_days = int(mob_months * DAYS_PER_MONTH) + dpd_threshold
    out["elegivel"] = _apply_seasoning(out, obs_date, seasoning_days)
    out["target"] = out["id_contrato"].isin(maus).astype(int)
    out["target_name"] = f"EVER{dpd_threshold}MOB{mob_months:02d}"
    return out


def build_over_target(
    base: pd.DataFrame,
    parcelas_perf: pd.DataFrame,
    dpd_threshold: int,
    mob_months: int,
    obs_date: pd.Timestamp,
) -> pd.DataFrame:
    """OVER_ACUM: soma do DPD das parcelas 1..N > limiar."""
    window = parcelas_perf.loc[
        parcelas_perf["numero_parcela"].between(1, mob_months)
    ]
    dpd_acumulado = window.groupby("id_contrato")["dpd"].sum()
    maus = set(dpd_acumulado[dpd_acumulado > dpd_threshold].index)

    out = base.copy()
    seasoning_days = int(mob_months * DAYS_PER_MONTH) + dpd_threshold
    out["elegivel"] = _apply_seasoning(out, obs_date, seasoning_days)
    out["target"] = out["id_contrato"].isin(maus).astype(int)
    out["target_name"] = f"OVER_ACUM{dpd_threshold}_MOB{mob_months:02d}"
    return out
