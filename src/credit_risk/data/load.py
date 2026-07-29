"""Carga das bases raw."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from credit_risk.config import ProjectPaths, get_paths

COLUMN_OBJECT = ["id_cliente", "id_contrato"]
COLUMN_DATE = [
    "data_nascimento",
    "data_solicitacao",
    "data_decisao",
    "data_liberacao",
    "data_primeiro_vencimento",
    "data_ultimo_vencimento_original",
    "data_ultimo_vencimento",
    "data_encerramento",
    "data_prevista_pagamento",
    "data_real_pagamento",
]


def load_raw_tables(paths: ProjectPaths | None = None) -> dict[str, pd.DataFrame]:
    """Carrega cadastral, emprestimo, parcelas, submissao e dicionario."""
    paths = paths or get_paths()
    raw = paths.raw
    return {
        "cadastral": pd.read_parquet(raw / "base_cadastral.parquet"),
        "emprestimo": pd.read_parquet(raw / "historico_emprestimos.parquet"),
        "parcelas": pd.read_parquet(raw / "historico_parcelas.parquet"),
        "submissao": pd.read_parquet(raw / "base_submissao.parquet"),
        "dicionario": pd.read_csv(raw / "dicionario_dados.csv", sep=";"),
    }
