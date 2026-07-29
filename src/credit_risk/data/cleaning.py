"""Limpeza e tipagem das bases."""
from __future__ import annotations

import pandas as pd

DROP_MISSING_THRESHOLD = 90
COLS_NUNCA_DROPAR = {"id_cliente", "id_contrato", "tipo_contrato"}


def transform_types(
    df: pd.DataFrame,
    id_cols: list[str],
    date_cols: list[str],
) -> pd.DataFrame:
    df = df.copy()
    for col in id_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def missing_report(
    df: pd.DataFrame,
    nome: str,
    threshold_pct: float = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    report = (
        pd.DataFrame(
            {
                "base": nome,
                "coluna": df.columns,
                "dtype": df.dtypes.astype(str).values,
                "missing": df.isna().sum().values,
                "pct_missing": (df.isna().mean() * 100).round(2).values,
            }
        )
        .query("missing > 0")
        .sort_values("pct_missing", ascending=False)
        .reset_index(drop=True)
    )
    problematicas = report.query("pct_missing >= @threshold_pct")
    return report, problematicas


def drop_high_missing_cols(
    df: pd.DataFrame,
    threshold_pct: float = 90,
    exclude_cols: set[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    exclude_cols = exclude_cols or set()
    pct_missing = df.isna().mean() * 100
    cols_drop = [
        col
        for col in pct_missing[pct_missing > threshold_pct].index
        if col not in exclude_cols
    ]
    return df.drop(columns=cols_drop), cols_drop


def treat_tipo_contrato(
    df: pd.DataFrame,
    col: str = "tipo_contrato",
    drop_xna: bool = True,
) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    if col not in df.columns:
        return df, 0
    n_xna = int((df[col] == "XNA").sum())
    if drop_xna and n_xna > 0:
        df = df[df[col] != "XNA"].copy()
    df[col] = pd.Categorical(
        df[col],
        categories=["Cash loans", "Consumer loans", "Revolving loans"],
        ordered=False,
    )
    return df, n_xna


def clean_datasets(
    datasets: dict[str, pd.DataFrame],
    id_cols: list[str],
    date_cols: list[str],
    drop_threshold: float = DROP_MISSING_THRESHOLD,
) -> dict[str, pd.DataFrame]:
    """Tipagem + drop missing alto + treat tipo_contrato."""
    out = {
        name: transform_types(df, id_cols, date_cols)
        for name, df in datasets.items()
        if name != "dicionario"
    }
    cleaned: dict[str, pd.DataFrame] = {}
    for nome, df in out.items():
        df_clean, _ = drop_high_missing_cols(
            df, threshold_pct=drop_threshold, exclude_cols=COLS_NUNCA_DROPAR
        )
        cleaned[nome] = df_clean
    for nome in ("emprestimo", "submissao"):
        if nome in cleaned:
            cleaned[nome], _ = treat_tipo_contrato(cleaned[nome])
    if "dicionario" in datasets:
        cleaned["dicionario"] = datasets["dicionario"]
    return cleaned
