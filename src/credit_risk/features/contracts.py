"""Features de histórico de contratos (PIT)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def features_historico_contratos(df: pd.DataFrame, emp_df: pd.DataFrame) -> pd.DataFrame:
    # Agrega histórico com data_decisao < ref_date; exclui id_contrato atual; nunique
    keys = df[["id_cliente", "ref_date", "id_contrato"]].drop_duplicates().rename(
        columns={"id_contrato": "id_contrato_app"}
    )
    emp_g = emp_df[
        ["id_cliente", "id_contrato", "data_decisao", "status_contrato",
         "valor_credito", "valor_parcela", "tipo_contrato", "motivo_recusa"]
    ].rename(columns={"id_contrato": "id_contrato_hist"}).copy()
    emp_g["data_decisao"] = pd.to_datetime(emp_g["data_decisao"])

    join = keys.merge(emp_g, on="id_cliente", how="left")
    valid = (
        join["data_decisao"].notna()
        & (join["data_decisao"] < join["ref_date"])
        & (join["id_contrato_hist"] != join["id_contrato_app"])
    )
    h = join.loc[valid].copy()

    empty_defaults = {
        "n_pedidos_anteriores": 0,
        "n_aprovacoes_anteriores": 0,
        "n_recusas_anteriores": 0,
        "n_cancelamentos_anteriores": 0,
        "n_pedidos_6m": 0,
        "n_pedidos_12m": 0,
        "taxa_aprovacao_passada": np.nan,
        "taxa_recusa_passada": np.nan,
        "credito_max_passado": np.nan,
        "credito_medio_passado": np.nan,
        "parcela_media_passada": np.nan,
        "dias_ultimo_pedido": np.nan,
        "dias_primeiro_pedido": np.nan,
        "cliente_sem_historico": 1,
    }

    keys_out = df[["id_cliente", "ref_date"]].drop_duplicates()

    if h.empty:
        feat = keys_out.copy()
        for c, v in empty_defaults.items():
            feat[c] = v
    else:
        h["is_approved"] = (h["status_contrato"] == "Approved").astype(int)
        h["is_refused"] = (h["status_contrato"] == "Refused").astype(int)
        h["is_canceled"] = (h["status_contrato"] == "Canceled").astype(int)
        h["dias_antes"] = (h["ref_date"] - h["data_decisao"]).dt.days
        h["em_6m"] = (h["dias_antes"] <= 180).astype(int)
        h["em_12m"] = (h["dias_antes"] <= 365).astype(int)

        h_one = (
            h.sort_values("dias_antes")
            .drop_duplicates(["id_cliente", "ref_date", "id_contrato_hist"], keep="first")
        )

        feat = (
            h_one.groupby(["id_cliente", "ref_date"], dropna=False)
            .agg(
                n_pedidos_anteriores=("id_contrato_hist", "nunique"),
                n_aprovacoes_anteriores=("is_approved", "sum"),
                n_recusas_anteriores=("is_refused", "sum"),
                n_cancelamentos_anteriores=("is_canceled", "sum"),
                n_pedidos_6m=("em_6m", "sum"),
                n_pedidos_12m=("em_12m", "sum"),
                credito_max_passado=("valor_credito", "max"),
                credito_medio_passado=("valor_credito", "mean"),
                parcela_media_passada=("valor_parcela", "mean"),
                dias_ultimo_pedido=("dias_antes", "min"),
                dias_primeiro_pedido=("dias_antes", "max"),
            )
            .reset_index()
        )
        n = feat["n_pedidos_anteriores"].replace(0, np.nan)
        feat["taxa_aprovacao_passada"] = feat["n_aprovacoes_anteriores"] / n
        feat["taxa_recusa_passada"] = feat["n_recusas_anteriores"] / n
        feat["cliente_sem_historico"] = 0
        feat = keys_out.merge(feat, on=["id_cliente", "ref_date"], how="left")

        for c in [
            "n_pedidos_anteriores", "n_aprovacoes_anteriores", "n_recusas_anteriores",
            "n_cancelamentos_anteriores", "n_pedidos_6m", "n_pedidos_12m",
        ]:
            feat[c] = feat[c].fillna(0).astype(int)
        feat["cliente_sem_historico"] = feat["cliente_sem_historico"].fillna(1).astype(int)

    return df.merge(feat, on=["id_cliente", "ref_date"], how="left")


