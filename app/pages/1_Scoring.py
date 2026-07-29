"""Página de scoring: CSV em lote ou cliente individual."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Permite importar app/_utils.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _utils import (  # noqa: E402
    RESULT_COLS,
    get_feature_schema,
    get_policy,
    log_console,
    run_score_batch,
    run_score_single,
)

st.set_page_config(page_title="Scoring — Credit Risk", layout="wide")
st.title("Scoring")
st.caption(
    "Scoreia matriz de features (schema do modelo). "
    "Feature engineering PIT completo continua no notebook 02. "
    "Logs de execução vão para o **terminal** do Streamlit."
)

schema = get_feature_schema()
policy = get_policy()
cutoff = float(policy.get("cutoff", 0))

st.sidebar.metric("Cutoff política", f"{cutoff:.6f}")
st.sidebar.caption(policy.get("cenario", ""))

tab_csv, tab_one = st.tabs(["Upload CSV", "Cliente individual"])

with tab_csv:
    st.markdown(
        f"Envie um CSV com colunas do schema "
        f"({len(schema['num_cols'])} numéricas + {len(schema['cat_cols'])} categóricas). "
        "Colunas faltantes são preenchidas com `0` / `OUTROS`."
    )
    uploaded = st.file_uploader("CSV de features", type=["csv"])
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        st.write(f"Linhas: **{len(raw):,}** | Colunas: **{raw.shape[1]}**")
        with st.expander("Prévia do input"):
            st.dataframe(raw.head(20), use_container_width=True)

        if st.button("Score batch", type="primary", key="btn_batch"):
            with st.spinner("Calculando PD…"):
                scored = run_score_batch(raw)
            show_cols = [c for c in ("id_cliente", "id_contrato") if c in scored.columns]
            show_cols += [c for c in RESULT_COLS if c in scored.columns]
            out = scored[show_cols]
            st.session_state["batch_out"] = out
            st.session_state["batch_run_n"] = int(st.session_state.get("batch_run_n", 0)) + 1
            st.session_state["batch_run_at"] = datetime.now().strftime("%H:%M:%S")
            log_console(
                f"UI batch run=#{st.session_state['batch_run_n']} "
                f"at={st.session_state['batch_run_at']}"
            )

    if "batch_out" in st.session_state:
        out = st.session_state["batch_out"]
        st.success(
            f"Run #{st.session_state.get('batch_run_n', 1)} "
            f"às {st.session_state.get('batch_run_at', '—')} — "
            f"rejeição: {float(out['rejected'].mean()):.1%} | n={len(out):,}"
        )
        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Baixar resultado CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="score_batch_resultado.csv",
            mime="text/csv",
            key=f"dl_batch_{st.session_state.get('batch_run_n', 0)}",
        )

with tab_one:
    st.markdown(
        "Preencha solicitação + alguns sinais de risco. "
        "Razões (`razao_credito_*`, etc.) e flags `is_*` são **recalculadas** a partir dos campos. "
        "Histórico PIT completo só via CSV/notebook 02."
    )
    with st.form("form_cliente"):
        c1, c2, c3 = st.columns(3)
        with c1:
            idade_anos = st.number_input("Idade (anos)", min_value=18, max_value=100, value=35)
            renda_anual = st.number_input("Renda anual", min_value=0.0, value=60000.0, step=1000.0)
            renda_mes = st.number_input("Renda mês", min_value=0.0, value=5000.0, step=100.0)
            sexo = st.selectbox("Sexo", ["M", "F", "OUTROS"])
        with c2:
            valor_credito = st.number_input("Valor crédito", min_value=0.0, value=50000.0, step=1000.0)
            valor_bem = st.number_input("Valor bem", min_value=0.0, value=80000.0, step=1000.0)
            valor_parcela = st.number_input("Valor parcela", min_value=0.0, value=1500.0, step=50.0)
            hora_solicitacao = st.slider("Hora solicitação", 0, 23, 12)
        with c3:
            tipo_contrato = st.selectbox(
                "Tipo contrato",
                ["Cash loans", "Consumer loans", "Revolving loans", "OUTROS"],
            )
            faixa_etaria = st.selectbox(
                "Faixa etária",
                ["26-35", "18-25", "36-45", "46-55", "56+", "OUTROS"],
            )
            possui_carro = st.selectbox("Possui carro", ["Y", "N", "OUTROS"])
            possui_imovel = st.selectbox("Possui imóvel", ["Y", "N", "OUTROS"])

        st.markdown("**Sinais de histórico / atraso** (mais sensíveis no modelo)")
        h1, h2, h3 = st.columns(3)
        with h1:
            sem_historico = st.checkbox("Sem histórico de pagamento", value=True)
            atraso_max_dias = st.number_input("Atraso máx. (dias)", min_value=0, value=0, step=1)
        with h2:
            n_atraso_30 = st.number_input("Nº parcelas atraso ≥30d", min_value=0, value=0, step=1)
            ja_atrasou_15 = st.checkbox("Já atrasou ≥15d", value=False)
        with h3:
            n_pedidos = st.number_input("Pedidos anteriores", min_value=0, value=0, step=1)
            taxa_recusa = st.slider("Taxa recusa passada", 0.0, 1.0, 0.0, 0.05)

        submitted = st.form_submit_button("Score individual", type="primary")

    if submitted:
        row = {
            "idade_anos": float(idade_anos),
            "renda_anual": float(renda_anual),
            "renda_mes": float(renda_mes),
            "valor_credito": float(valor_credito),
            "valor_bem": float(valor_bem),
            "valor_parcela": float(valor_parcela),
            "hora_solicitacao": float(hora_solicitacao),
            "sexo": sexo,
            "tipo_contrato": tipo_contrato,
            "faixa_etaria": faixa_etaria,
            "possui_carro": possui_carro,
            "possui_imovel": possui_imovel,
            "sem_historico_pagamento": 1.0 if sem_historico else 0.0,
            "cliente_sem_historico": 1.0 if sem_historico and n_pedidos == 0 else 0.0,
            "atraso_max_dias": float(atraso_max_dias),
            "n_parcelas_atraso_30": float(n_atraso_30),
            "ja_atrasou_15": 1.0 if ja_atrasou_15 else 0.0,
            "n_pedidos_anteriores": float(n_pedidos),
            "taxa_recusa_passada": float(taxa_recusa),
        }
        with st.spinner("Calculando PD…"):
            result = run_score_single(row)
        st.session_state["single_result"] = result
        st.session_state["single_run_n"] = int(st.session_state.get("single_run_n", 0)) + 1
        st.session_state["single_run_at"] = datetime.now().strftime("%H:%M:%S")
        log_console(
            f"UI single run=#{st.session_state['single_run_n']} "
            f"at={st.session_state['single_run_at']}"
        )

    if "single_result" in st.session_state:
        result = st.session_state["single_result"]
        pd_val = float(result["proba_calibrada"])
        rejected = bool(result["rejected"])
        st.info(
            f"Última execução: run #{st.session_state.get('single_run_n', 1)} "
            f"às {st.session_state.get('single_run_at', '—')}"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("PD calibrada", f"{pd_val:.6f} ({pd_val:.3%})")
        m2.metric("Decisão", "REJEITADO" if rejected else "APROVADO")
        m3.metric("Cutoff", f"{float(result['cutoff_score']):.6f}")
        st.caption(
            "Se a PD mudar pouco ao alterar só renda/crédito, "
            "varie os sinais de atraso/histórico — o LGBM depende mais deles. "
            "Confira o terminal para logs de cada run."
        )
        st.json({k: result[k] for k in RESULT_COLS if k in result})
