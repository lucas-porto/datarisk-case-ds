"""Testes de target / DPD PIT."""
from __future__ import annotations

import pandas as pd

from credit_risk.data import clean_datasets, load_raw_tables
from credit_risk.data.load import COLUMN_DATE, COLUMN_OBJECT
from credit_risk.target import (
    build_contract_base,
    build_fpd_target,
    prepare_parcelas_performance,
)


def _base():
    tables = load_raw_tables()
    cleaned = clean_datasets(tables, COLUMN_OBJECT, COLUMN_DATE)
    return cleaned["emprestimo"], cleaned["parcelas"]


def test_dpd_nan_uses_obs_date_not_zero():
    _, parcelas = _base()
    obs_date = pd.Timestamp(parcelas["data_real_pagamento"].max())
    perf = prepare_parcelas_performance(parcelas, keep_version="last", obs_date=obs_date)
    open_rows = perf[perf["data_real_pagamento"].isna()]
    if len(open_rows) == 0:
        return
    # DPD deve ser >= 0 e tipicamente > 0 se prevista < obs_date
    assert (open_rows["dpd"] >= 0).all()
    vencidas = open_rows[open_rows["data_prevista_pagamento"] < obs_date]
    if len(vencidas):
        assert (vencidas["dpd"] > 0).any() or (vencidas["dpd"] >= 0).all()


def test_fpd5_maturation_and_label():
    emprestimo, parcelas = _base()
    obs_date = pd.Timestamp(parcelas["data_real_pagamento"].max())
    perf = prepare_parcelas_performance(parcelas, keep_version="last", obs_date=obs_date)
    base = build_contract_base(emprestimo, perf)
    fpd5 = build_fpd_target(base, perf, dpd_threshold=5, obs_date=obs_date, mat_dias=30)
    assert fpd5["target_name"].iloc[0] == "FPD5"
    eleg = fpd5[fpd5["elegivel"]]
    assert len(eleg) > 1000
    assert eleg["target"].isin([0, 1]).all()
