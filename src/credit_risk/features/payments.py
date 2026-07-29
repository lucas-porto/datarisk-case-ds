"""Features de pagamentos PIT.

Nota (melhoria futura): flags is_revolving/is_consumer/is_cash
duplicam cat__tipo_contrato_* — não removidas nesta versão congelada.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def features_pagamentos(
    df: pd.DataFrame,
    emp_df: pd.DataFrame,
    par_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Pagamentos point-in-time em ref_date (= data_decisao do app).

    dias_atraso_ref:
      - pagamento conhecido até ref_date -> fim = data_real_pagamento
      - senão (NaN ou real > ref) -> fim = ref_date (parcela vencida aberta)
      - clip(fim - prevista, lower=0)
    adiantado_ref: só se pagamento conhecido e real < prevista.
    """
    keys = df[["id_cliente", "ref_date", "id_contrato"]].drop_duplicates().rename(
        columns={"id_contrato": "id_contrato_app"}
    )
    emp_g = emp_df[["id_cliente", "id_contrato", "data_decisao"]].rename(
        columns={"id_contrato": "id_contrato_hist"}
    ).copy()
    emp_g["data_decisao"] = pd.to_datetime(emp_g["data_decisao"])

    pj = par_df[
        ["id_contrato", "id_cliente", "data_prevista_pagamento", "data_real_pagamento"]
    ].rename(columns={"id_contrato": "id_contrato_hist"})
    pj = pj.merge(emp_g, on=["id_contrato_hist", "id_cliente"], how="left")

    join = keys.merge(pj, on="id_cliente", how="left")
    valid = (
        join["data_decisao"].notna()
        & (join["data_decisao"] < join["ref_date"])
        & (join["id_contrato_hist"] != join["id_contrato_app"])
        & join["data_prevista_pagamento"].notna()
        & (join["data_prevista_pagamento"] < join["ref_date"])
    )
    h = join.loc[valid].copy()
    keys_out = df[["id_cliente", "ref_date"]].drop_duplicates()

    if h.empty:
        feat = keys_out.copy()
        feat["atraso_max_dias"] = np.nan
        feat["atraso_medio_dias"] = np.nan
        feat["n_parcelas_atraso_15"] = 0
        feat["n_parcelas_atraso_30"] = 0
        feat["pct_parcelas_atraso_15"] = np.nan
        feat["pct_parcelas_atraso_30"] = np.nan
        feat["pct_parcelas_adiantadas"] = np.nan
        feat["perfil_paga_adiantado"] = 0
        feat["ja_atrasou_15"] = 0
        feat["sem_historico_pagamento"] = 1
    else:
        paga_conhecido = h["data_real_pagamento"].notna() & (
            h["data_real_pagamento"] <= h["ref_date"]
        )
        fim = h["ref_date"].where(~paga_conhecido, h["data_real_pagamento"])
        h["dias_atraso_ref"] = (
            (fim - h["data_prevista_pagamento"]).dt.days.clip(lower=0).astype(float)
        )
        h["adiantado_ref"] = (
            paga_conhecido & (h["data_real_pagamento"] < h["data_prevista_pagamento"])
        ).astype(float)
        h["atraso_15"] = (h["dias_atraso_ref"] > 15).astype(float)
        h["atraso_30"] = (h["dias_atraso_ref"] > 30).astype(float)

        feat = (
            h.groupby(["id_cliente", "ref_date"], dropna=False)
            .agg(
                atraso_max_dias=("dias_atraso_ref", "max"),
                atraso_medio_dias=("dias_atraso_ref", "mean"),
                n_parcelas_atraso_15=("atraso_15", "sum"),
                n_parcelas_atraso_30=("atraso_30", "sum"),
                n_parcelas_obs=("dias_atraso_ref", "size"),
                n_adiantadas=("adiantado_ref", "sum"),
            )
            .reset_index()
        )
        n = feat["n_parcelas_obs"].replace(0, np.nan)
        feat["pct_parcelas_atraso_15"] = feat["n_parcelas_atraso_15"] / n
        feat["pct_parcelas_atraso_30"] = feat["n_parcelas_atraso_30"] / n
        feat["pct_parcelas_adiantadas"] = feat["n_adiantadas"] / n
        feat["perfil_paga_adiantado"] = (feat["pct_parcelas_adiantadas"] > 0.8).astype(int)
        feat["ja_atrasou_15"] = (feat["n_parcelas_atraso_15"] > 0).astype(int)
        feat["sem_historico_pagamento"] = 0
        feat = feat.drop(columns=["n_parcelas_obs", "n_adiantadas"])
        feat = keys_out.merge(feat, on=["id_cliente", "ref_date"], how="left")

        for c in [
            "n_parcelas_atraso_15", "n_parcelas_atraso_30",
            "perfil_paga_adiantado", "ja_atrasou_15",
        ]:
            feat[c] = feat[c].fillna(0).astype(int)
        feat["sem_historico_pagamento"] = feat["sem_historico_pagamento"].fillna(1).astype(int)

    return df.merge(feat, on=["id_cliente", "ref_date"], how="left")


