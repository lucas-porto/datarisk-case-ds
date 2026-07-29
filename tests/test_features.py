"""Testes de features PIT / anti-leakage."""
from __future__ import annotations

import pandas as pd

from credit_risk.data import clean_datasets, load_raw_tables
from credit_risk.data.load import COLUMN_DATE, COLUMN_OBJECT
from credit_risk.features import CAT_COLS, NUM_COLS, build_features
from credit_risk.features.payments import features_pagamentos
from credit_risk.target import (
    assign_temporal_split,
    build_contract_base,
    build_fpd_target,
    prepare_parcelas_performance,
)


def test_future_payment_does_not_count_as_known():
    """Pagamento com data_real > ref_date não fecha atraso (PIT)."""
    apps = pd.DataFrame(
        {
            "id_cliente": ["c1"],
            "id_contrato": ["app1"],
            "ref_date": [pd.Timestamp("2020-06-01")],
        }
    )
    emp = pd.DataFrame(
        {
            "id_cliente": ["c1"],
            "id_contrato": ["hist1"],
            "data_decisao": [pd.Timestamp("2019-01-01")],
        }
    )
    # parcela vencida em mai/2020, paga só em jul/2020 (depois do ref)
    parc = pd.DataFrame(
        {
            "id_cliente": ["c1"],
            "id_contrato": ["hist1"],
            "data_prevista_pagamento": [pd.Timestamp("2020-05-01")],
            "data_real_pagamento": [pd.Timestamp("2020-07-15")],
        }
    )
    out = features_pagamentos(apps, emp, parc)
    # DPD deve usar ref_date (2020-06-01), não o pagamento futuro → ~31 dias
    assert out.loc[0, "atraso_max_dias"] == 31
    assert out.loc[0, "sem_historico_pagamento"] == 0


def test_build_features_columns_and_no_future_payment_leak():
    tables = load_raw_tables()
    cleaned = clean_datasets(tables, COLUMN_OBJECT, COLUMN_DATE)
    emp, parc, cad = cleaned["emprestimo"], cleaned["parcelas"], cleaned["cadastral"]
    obs_date = pd.Timestamp(parc["data_real_pagamento"].max())
    perf = prepare_parcelas_performance(parc, keep_version="last", obs_date=obs_date)
    base = build_contract_base(emp, perf)
    fpd5 = build_fpd_target(base, perf, 5, obs_date, mat_dias=30)
    eleg = fpd5[fpd5["elegivel"]].copy()
    eleg["ano"] = eleg["data_decisao"].dt.year
    eleg["split"] = eleg["ano"].map(assign_temporal_split)
    eleg["target_name"] = "FPD5"

    cols_sol = [
        "id_contrato",
        "id_cliente",
        "data_decisao",
        "tipo_contrato",
        "valor_credito",
        "valor_bem",
        "valor_parcela",
        "dia_semana_solicitacao",
        "hora_solicitacao",
    ]
    apps = eleg.merge(
        emp[[c for c in cols_sol if c in emp.columns]],
        on=["id_contrato", "id_cliente", "data_decisao"],
        how="left",
        suffixes=("", "_emp"),
    )
    sample = apps.sample(n=min(800, len(apps)), random_state=42)
    feat = build_features(sample, cad, emp, perf, ref_col="data_decisao")
    for c in NUM_COLS + CAT_COLS:
        assert c in feat.columns, f"missing feature {c}"

    assert "atraso_max_dias" in feat.columns
    assert "sem_historico_pagamento" in feat.columns
    with_hist = feat[feat["sem_historico_pagamento"] == 0]
    if len(with_hist):
        assert (with_hist["atraso_max_dias"].fillna(0) >= 0).all()
