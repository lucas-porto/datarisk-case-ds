"""Validações básicas das bases raw."""
from __future__ import annotations

import pandas as pd

REQUIRED = {
    "cadastral": {"id_cliente"},
    "emprestimo": {"id_contrato", "id_cliente", "data_decisao", "status_contrato"},
    "parcelas": {
        "id_contrato",
        "numero_parcela",
        "versao_parcela",
        "data_prevista_pagamento",
        "data_real_pagamento",
    },
    "submissao": {"id_cliente", "data_solicitacao", "tipo_contrato"},
}


def validate_raw_tables(tables: dict[str, pd.DataFrame]) -> None:
    for name, cols in REQUIRED.items():
        if name not in tables:
            raise KeyError(f"Tabela ausente: {name}")
        missing = cols - set(tables[name].columns)
        if missing:
            raise ValueError(f"{name}: colunas ausentes {missing}")
        if len(tables[name]) == 0:
            raise ValueError(f"{name}: tabela vazia")
