"""Features cadastrais (PIT por ref_date = data_decisao)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def features_cadastrais(cad_df: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    cols_cad = [
        "id_cliente", "sexo", "tipo_renda", "ocupacao", "tipo_organizacao",
        "nivel_educacao", "estado_civil", "tipo_moradia", "possui_carro",
        "possui_imovel", "data_nascimento", "qtd_filhos", "qtd_membros_familia",
        "renda_anual", "nota_regiao_cliente", "nota_regiao_cliente_cidade",
    ]
    cols_cad = [c for c in cols_cad if c in cad_df.columns]
    df = apps.merge(cad_df[cols_cad], on="id_cliente", how="left")
    ref = pd.to_datetime(df["ref_date"])

    df["idade_anos"] = (ref - df["data_nascimento"]).dt.days / 365.25
    df["faixa_etaria"] = pd.cut(
        df["idade_anos"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=["ate_25", "26_35", "36_45", "46_55", "56_65", "65_mais"],
    ).astype(str)
    df["renda_mes"] = df["renda_anual"] / 12.0
    df["n_dependentes"] = (df["qtd_membros_familia"] - 1).clip(lower=0)
    df["carga_dependentes_renda"] = (
        df["n_dependentes"] / df["renda_mes"].replace(0, np.nan)
    )
    df["razao_filhos_familia"] = (
        df["qtd_filhos"] / df["qtd_membros_familia"].replace(0, np.nan)
    )
    df["tem_patrimonio"] = (
        (df["possui_carro"].fillna("N") == "Y") | (df["possui_imovel"].fillna("N") == "Y")
    ).astype(int)
    df["ocupacao_ausente"] = df["ocupacao"].isna().astype(int)
    df["ocupacao"] = df["ocupacao"].fillna("OUTROS")
    df["idade_fora_faixa"] = (
        (df["idade_anos"] < 18) | (df["idade_anos"] > 75)
    ).astype(int)

    if "nota_regiao_cliente" in df.columns and "nota_regiao_cliente_cidade" in df.columns:
        df["gap_nota_regiao"] = (
            df["nota_regiao_cliente"] - df["nota_regiao_cliente_cidade"]
        )
    return df


