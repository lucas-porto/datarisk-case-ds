"""Features da solicitação / aplicação."""
from __future__ import annotations

import numpy as np
import pandas as pd


def features_solicitacao(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["razao_credito_renda_ano"] = (
        df["valor_credito"] / df["renda_anual"].replace(0, np.nan)
    )
    df["razao_credito_renda_mes"] = (
        df["valor_credito"] / df["renda_mes"].replace(0, np.nan)
    )
    df["comprometimento_parcela"] = (
        df["valor_parcela"] / df["renda_mes"].replace(0, np.nan)
    )
    df["prazo_implicito"] = (
        df["valor_credito"] / df["valor_parcela"].replace(0, np.nan)
    )
    df["razao_credito_bem"] = (
        df["valor_credito"] / df["valor_bem"].replace(0, np.nan)
    )
    df["bem_nao_informado"] = df["valor_bem"].isna().astype(int)
    df["credito_acima_bem"] = (
        df["valor_credito"] > df["valor_bem"].fillna(np.inf)
    ).astype(int)

    tipo = df["tipo_contrato"].astype(str)
    df["is_revolving"] = (tipo == "Revolving loans").astype(int)
    df["is_consumer"] = (tipo == "Consumer loans").astype(int)
    df["is_cash"] = (tipo == "Cash loans").astype(int)

    if "hora_solicitacao" in df.columns:
        df["periodo_solicitacao"] = pd.cut(
            df["hora_solicitacao"],
            bins=[-1, 5, 11, 17, 23],
            labels=["madrugada", "manha", "tarde", "noite"],
        ).astype(str)
    if "dia_semana_solicitacao" in df.columns:
        df["pedido_fim_semana"] = (
            df["dia_semana_solicitacao"].astype(str).str.upper().isin(
                ["SATURDAY", "SUNDAY", "SABADO", "DOMINGO"]
            )
        ).astype(int)
    return df


