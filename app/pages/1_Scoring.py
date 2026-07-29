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
    build_live_feature_row,
    find_client,
    get_feature_schema,
    get_policy,
    log_console,
    run_score_batch,
)

st.set_page_config(page_title="Scoring — Credit Risk", layout="wide")
st.title("Scoring")
st.caption(
    "**Upload CSV**: espera uma matriz de features já pronta (schema do modelo), "
    "gerada pelo notebook 02. **Cliente individual**: busca `id_cliente` nas bases e "
    "roda a mesma engenharia de features PIT do treino/submissão (`build_features`). "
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
        "Busque um **cliente existente** pelo `id_cliente` para scorar com o histórico real "
        "(mesma engenharia de features PIT do treino/submissão — `build_features`). "
        "Se o cliente não existir nas bases, a simulação trata como **cliente novo** (sem histórico)."
    )

    col_id, col_btn = st.columns([3, 1])
    with col_id:
        id_input = st.text_input("ID do cliente", value="", placeholder="ex.: 156367")
    with col_btn:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        buscar = st.button("Buscar cliente", use_container_width=True)

    if buscar:
        st.session_state["client_lookup_id"] = id_input.strip()
        st.session_state["client_lookup_info"] = find_client(id_input)
        st.session_state.pop("single_result", None)
        log_console(f"UI busca id_cliente={id_input.strip()!r}")

    lookup_id = st.session_state.get("client_lookup_id")
    lookup_info = st.session_state.get("client_lookup_info")
    cadastral_novo = None

    if lookup_id is None:
        st.info("Digite um `id_cliente` e clique em **Buscar cliente** para continuar.")
    elif lookup_info is not None:
        dn = pd.to_datetime(lookup_info.get("data_nascimento"), errors="coerce")
        idade_txt = f"{(pd.Timestamp.now() - dn).days / 365.25:.0f} anos" if pd.notna(dn) else "—"
        st.success(f"Cliente **{lookup_id}** encontrado — histórico real será usado no scoring.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Idade", idade_txt)
        m2.metric("Renda anual", f"{float(lookup_info.get('renda_anual') or 0):,.0f}")
        m3.metric("Contratos anteriores", int(lookup_info.get("n_contratos_historico", 0)))
        m4.metric("Último status", lookup_info.get("ultimo_status") or "—")
    else:
        st.warning(
            f"Cliente **{lookup_id}** não encontrado nas bases — será simulado como "
            "**cliente novo (sem histórico)**. Preencha os dados cadastrais abaixo."
        )
        nc1, nc2 = st.columns(2)
        with nc1:
            idade_novo = st.number_input(
                "Idade (anos)", min_value=18, max_value=100, value=35, key="novo_idade"
            )
            renda_anual_novo = st.number_input(
                "Renda anual", min_value=0.0, value=60000.0, step=1000.0, key="novo_renda"
            )
        with nc2:
            sexo_novo = st.selectbox("Sexo", ["M", "F", "OUTROS"], key="novo_sexo")
            possui_carro_novo = st.selectbox("Possui carro", ["Y", "N", "OUTROS"], key="novo_carro")
            possui_imovel_novo = st.selectbox("Possui imóvel", ["Y", "N", "OUTROS"], key="novo_imovel")
        cadastral_novo = {
            "data_nascimento": pd.Timestamp.now() - pd.Timedelta(days=float(idade_novo) * 365.25),
            "renda_anual": float(renda_anual_novo),
            "sexo": sexo_novo,
            "possui_carro": possui_carro_novo,
            "possui_imovel": possui_imovel_novo,
        }

    if lookup_id is not None:
        with st.form("form_solicitacao"):
            st.markdown("**Dados da nova solicitação** (não vêm do histórico)")
            s1, s2, s3 = st.columns(3)
            with s1:
                valor_credito = st.number_input(
                    "Valor crédito", min_value=0.0, value=50000.0, step=1000.0
                )
                valor_bem = st.number_input("Valor bem", min_value=0.0, value=80000.0, step=1000.0)
            with s2:
                valor_parcela = st.number_input(
                    "Valor parcela", min_value=0.0, value=1500.0, step=50.0
                )
                hora_solicitacao = st.slider("Hora solicitação", 0, 23, 12)
            with s3:
                tipo_contrato = st.selectbox(
                    "Tipo contrato",
                    ["Cash loans", "Consumer loans", "Revolving loans", "OUTROS"],
                )
            submitted = st.form_submit_button("Score individual", type="primary")

        if submitted:
            solicitacao = {
                "tipo_contrato": tipo_contrato,
                "valor_credito": float(valor_credito),
                "valor_bem": float(valor_bem),
                "valor_parcela": float(valor_parcela),
                "hora_solicitacao": float(hora_solicitacao),
            }
            with st.spinner("Calculando features PIT (histórico real) + PD…"):
                feat_row = build_live_feature_row(lookup_id, solicitacao, cadastral_novo)
                scored = run_score_batch(feat_row)
            result = scored.iloc[0].to_dict()
            st.session_state["single_result"] = result
            st.session_state["single_run_n"] = int(st.session_state.get("single_run_n", 0)) + 1
            st.session_state["single_run_at"] = datetime.now().strftime("%H:%M:%S")
            log_console(
                f"UI single run=#{st.session_state['single_run_n']} "
                f"id_cliente={lookup_id} at={st.session_state['single_run_at']}"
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
            "PD calculada com o histórico real do cliente (quando encontrado) via a mesma "
            "engenharia de features PIT do treino/submissão. Confira o terminal para logs de cada run."
        )
        st.json({k: result[k] for k in RESULT_COLS if k in result})
