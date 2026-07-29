"""Performance de parcelas e base contratual."""
from __future__ import annotations

from typing import Iterable

import pandas as pd

DAYS_PER_MONTH: float = 30.0


def prepare_parcelas_performance(
    parcelas: pd.DataFrame,
    keep_version: str = "last",
    obs_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Prepara parcelas com DPD e MOB a partir da 1ª data prevista do contrato.

    NaN em ``data_real_pagamento`` = parcela em aberto na data de observação;
    DPD é medido até ``obs_date`` (não imputar DPD = 0).
    """
    required = {
        "id_contrato",
        "numero_parcela",
        "versao_parcela",
        "data_prevista_pagamento",
        "data_real_pagamento",
    }
    missing = required - set(parcelas.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em parcelas: {missing}")

    if keep_version not in {"last", "first"}:
        raise ValueError("keep_version deve ser 'last' ou 'first'")

    parc = parcelas.sort_values(
        ["id_contrato", "numero_parcela", "versao_parcela"]
    ).copy()

    parcela_key = ["id_contrato", "numero_parcela"]
    if "id_cliente" in parc.columns:
        parcela_key = ["id_cliente", "id_contrato", "numero_parcela"]

    if keep_version == "last":
        parc = parc.groupby(parcela_key, as_index=False).tail(1)
    else:
        parc = parc.groupby(parcela_key, as_index=False).head(1)

    if obs_date is None:
        obs_date = pd.Timestamp(parc["data_real_pagamento"].max())
    else:
        obs_date = pd.Timestamp(obs_date)
    data_fim = parc["data_real_pagamento"].fillna(obs_date)
    parc["atraso_dias"] = (data_fim - parc["data_prevista_pagamento"]).dt.days
    parc["dpd"] = parc["atraso_dias"].clip(lower=0).astype(int)

    ancora = (
        parc.groupby("id_contrato")["data_prevista_pagamento"]
        .min()
        .rename("ancora_contrato")
    )
    parc = parc.merge(ancora, on="id_contrato", how="left")
    parc["mob"] = (
        (parc["data_prevista_pagamento"] - parc["ancora_contrato"]).dt.days
        / DAYS_PER_MONTH
    )
    return parc


def build_contract_base(
    emprestimo: pd.DataFrame,
    parcelas_perf: pd.DataFrame,
    status_validos: Iterable[str] = ("Approved",),
) -> pd.DataFrame:
    """Base contratual elegível à construção de target (aprovados com parcelas)."""
    ancora = (
        parcelas_perf[["id_contrato", "ancora_contrato"]].drop_duplicates("id_contrato")
    )
    base = (
        emprestimo.loc[
            emprestimo["status_contrato"].isin(list(status_validos)),
            ["id_contrato", "id_cliente", "tipo_contrato", "status_contrato", "data_decisao"],
        ]
        .merge(ancora, on="id_contrato", how="inner")
        .copy()
    )
    return base
