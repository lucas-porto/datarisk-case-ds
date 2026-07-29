"""Helpers compartilhados do app Streamlit."""
from __future__ import annotations

import sys
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from credit_risk.config import get_paths
from credit_risk.features.builder import CAT_COLS, NUM_COLS
from credit_risk.inference import score_batch, score_single
from credit_risk.modeling.persistence import load_json, load_model
from credit_risk.policy.rules import load_policy_config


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


def empty_feature_row(schema: dict[str, Any] | None = None) -> dict[str, Any]:
    schema = schema or get_feature_schema()
    row = {c: 0.0 for c in schema["num_cols"]}
    row.update({c: "OUTROS" for c in schema["cat_cols"]})
    return row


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


def enrich_application_features(row: dict[str, Any]) -> dict[str, Any]:
    """Atualiza flags/razões derivadas a partir dos campos do formulário.

    Sem isso, mudar só valor_credito/renda deixa razao_* e is_* em 0/default
    e a PD parece constante.
    """
    out = dict(row)

    def _f(key: str, default: float = 0.0) -> float:
        try:
            v = out.get(key, default)
            return float(v) if v is not None and v != "" else default
        except (TypeError, ValueError):
            return default

    credito = _f("valor_credito")
    bem = _f("valor_bem")
    parcela = _f("valor_parcela")
    renda_ano = _f("renda_anual")
    renda_mes = _f("renda_mes")

    out["razao_credito_renda_ano"] = credito / renda_ano if renda_ano else 0.0
    out["razao_credito_renda_mes"] = credito / renda_mes if renda_mes else 0.0
    out["comprometimento_parcela"] = parcela / renda_mes if renda_mes else 0.0
    out["prazo_implicito"] = credito / parcela if parcela else 0.0
    out["razao_credito_bem"] = credito / bem if bem else 0.0
    out["bem_nao_informado"] = 1.0 if bem <= 0 else 0.0
    out["credito_acima_bem"] = 1.0 if bem > 0 and credito > bem else 0.0

    tipo = str(out.get("tipo_contrato") or "OUTROS")
    out["is_revolving"] = 1.0 if tipo == "Revolving loans" else 0.0
    out["is_consumer"] = 1.0 if tipo == "Consumer loans" else 0.0
    out["is_cash"] = 1.0 if tipo == "Cash loans" else 0.0

    hora = _f("hora_solicitacao", 12.0)
    if hora <= 5:
        out["periodo_solicitacao"] = "madrugada"
    elif hora <= 11:
        out["periodo_solicitacao"] = "manha"
    elif hora <= 17:
        out["periodo_solicitacao"] = "tarde"
    else:
        out["periodo_solicitacao"] = "noite"

    # Sem histórico de pagamento explícito → flag coerente com defaults
    if "sem_historico_pagamento" not in out:
        out["sem_historico_pagamento"] = 1.0
        out["cliente_sem_historico"] = 1.0

    return out


def run_score_single(row: dict[str, Any]) -> dict[str, Any]:
    base = empty_feature_row()
    base.update({k: v for k, v in row.items() if v is not None and v != ""})
    base = enrich_application_features(base)
    model = get_model()
    cutoff = float(get_policy().get("cutoff"))
    keys = (
        "valor_credito",
        "renda_mes",
        "tipo_contrato",
        "atraso_max_dias",
        "sem_historico_pagamento",
        "ja_atrasou_15",
    )
    snap = {k: base.get(k) for k in keys}
    log_console(f"single start input={snap}")
    result = score_single(base, model=model, cutoff=cutoff, apply_policy=True)
    log_console(
        f"single done pd={float(result['proba_calibrada']):.6f} "
        f"rejected={bool(result['rejected'])} cutoff={float(result['cutoff_score']):.6f}"
    )
    return result


RESULT_COLS = ["proba_calibrada", "rejected", "approved", "cutoff_score"]
