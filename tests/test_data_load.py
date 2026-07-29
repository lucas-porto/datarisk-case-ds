"""Testes de carga de dados."""
from __future__ import annotations

from credit_risk.config import get_paths
from credit_risk.data import clean_datasets, load_raw_tables, validate_raw_tables
from credit_risk.data.load import COLUMN_DATE, COLUMN_OBJECT


def test_raw_paths_exist():
    raw = get_paths().raw
    assert (raw / "base_cadastral.parquet").exists()
    assert (raw / "historico_emprestimos.parquet").exists()


def test_load_raw_tables_shapes():
    tables = load_raw_tables()
    validate_raw_tables(tables)
    assert len(tables["cadastral"]) > 0
    assert len(tables["emprestimo"]) > 0
    assert len(tables["parcelas"]) > 0


def test_clean_datasets_runs():
    tables = load_raw_tables()
    cleaned = clean_datasets(
        {k: v for k, v in tables.items()},
        COLUMN_OBJECT,
        COLUMN_DATE,
    )
    assert "emprestimo" in cleaned
    assert len(cleaned["emprestimo"]) > 0
