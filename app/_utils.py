"""Helpers compartilhados do app Streamlit."""
from __future__ import annotations

import sys
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from credit_risk.config import get_paths
from credit_risk.data import clean_datasets, load_raw_tables, validate_raw_tables
from credit_risk.data.load import COLUMN_DATE, COLUMN_OBJECT
from credit_risk.features.builder import CAT_COLS, NUM_COLS, build_features
from credit_risk.inference import score_batch
from credit_risk.modeling.persistence import load_json, load_model
from credit_risk.policy.rules import load_policy_config
from credit_risk.target.performance import prepare_parcelas_performance


def log_console(msg: str) -> None:
    """Log só no terminal onde o Streamlit está rodando."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[scoring {ts}] {msg}", file=sys.stderr, flush=True)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_policy() -> dict[str, Any]:
    return load_policy_config()


@st.cache_data
def get_metrics() -> dict[str, Any]:
    path = get_paths().artifacts / "metrics.json"
    return load_json(path) if path.exists() else {}


@st.cache_data
def get_manifest() -> dict[str, Any]:
    path = get_paths().artifacts / "manifest_modelo.json"
    return load_json(path) if path.exists() else {}


@st.cache_data
def get_feature_schema() -> dict[str, Any]:
    path = get_paths().artifacts / "feature_schema.json"
    if path.exists():
        schema = load_json(path)
        num = schema.get("num_cols") or NUM_COLS
        cat = schema.get("cat_cols") or CAT_COLS
        return {"num_cols": num, "cat_cols": cat}
    return {"num_cols": list(NUM_COLS), "cat_cols": list(CAT_COLS)}


def align_features_df(df: pd.DataFrame, schema: dict[str, Any] | None = None) -> pd.DataFrame:
    """Garante colunas do schema; faltantes → 0 / OUTROS."""
    schema = schema or get_feature_schema()
    out = df.copy()
    for c in schema["num_cols"]:
        if c not in out.columns:
            out[c] = 0.0
    for c in schema["cat_cols"]:
        if c not in out.columns:
            out[c] = "OUTROS"
        out[c] = out[c].fillna("OUTROS").astype(str)
    return out


def run_score_batch(df: pd.DataFrame) -> pd.DataFrame:
    schema = get_feature_schema()
    aligned = align_features_df(df, schema)
    model = get_model()
    cutoff = float(get_policy().get("cutoff"))
    log_console(f"batch start n={len(aligned)} cols={aligned.shape[1]} cutoff={cutoff:.6f}")
    scored = score_batch(aligned, model=model, cutoff=cutoff, apply_policy=True)
    rej = float(scored["rejected"].mean()) if len(scored) else float("nan")
    log_console(
        f"batch done n={len(scored)} rejeicao={rej:.4f} "
        f"pd_mean={float(scored['proba_calibrada'].mean()):.6f}"
    )
    return scored


@st.cache_resource(show_spinner="Carregando bases históricas (cadastro, empréstimos, parcelas)…")
def get_raw_context() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carrega/limpa cadastral, empréstimos e performance de parcelas (1x por sessão).

    Mesma preparação usada no treino/submissão (notebook 02 / pipeline.py),
    para que o scoring individual use a receita PIT real, não uma aproximação.
    """
    tables = load_raw_tables()
    validate_raw_tables(tables)
    cleaned = clean_datasets(tables, COLUMN_OBJECT, COLUMN_DATE)
    cad = cleaned["cadastral"]
    emp = cleaned["emprestimo"]
    parc = cleaned["parcelas"]
    perf = prepare_parcelas_performance(parc, keep_version="last")
    return cad, emp, perf


def find_client(id_cliente: str) -> dict[str, Any] | None:
    """Busca cadastro + resumo de histórico de um id_cliente existente nas bases."""
    id_cliente = str(id_cliente).strip()
    if not id_cliente:
        return None
    cad, emp, _ = get_raw_context()
    row = cad.loc[cad["id_cliente"] == id_cliente]
    if row.empty:
        return None
    info = row.iloc[0].to_dict()
    hist = emp.loc[emp["id_cliente"] == id_cliente].sort_values("data_decisao")
    info["n_contratos_historico"] = int(hist["id_contrato"].nunique())
    info["ultimo_status"] = hist["status_contrato"].iloc[-1] if len(hist) else None
    return info


def build_live_feature_row(
    id_cliente: str,
    solicitacao: dict[str, Any],
    cadastral_novo: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Monta 1 linha de features PIT via build_features — mesma receita do treino/submissão.

    Se `id_cliente` existir nas bases, usa o histórico real de contratos/pagamentos.
    Caso contrário, injeta um cadastro sintético (`cadastral_novo`) e o cliente é
    tratado como sem histórico pelas próprias funções de feature engineering
    (mesmo comportamento de um solicitante novo no mundo real).
    """
    cad, emp, perf = get_raw_context()
    id_cliente = str(id_cliente).strip() or "NOVO_SIMULACAO"

    if not (cad["id_cliente"] == id_cliente).any():
        novo = {**(cadastral_novo or {}), "id_cliente": id_cliente}
        cad = pd.concat([cad, pd.DataFrame([novo])], ignore_index=True)

    agora = pd.Timestamp.now().normalize()
    app_row = {
        "id_cliente": id_cliente,
        "id_contrato": f"SIM_{id_cliente}_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S%f')}",
        "data_decisao": agora,
        "dia_semana_solicitacao": agora.day_name().upper(),
        **solicitacao,
    }
    apps_df = pd.DataFrame([app_row])
    return build_features(apps_df, cad, emp, perf, ref_col="data_decisao")


RESULT_COLS = ["proba_calibrada", "rejected", "approved", "cutoff_score"]
