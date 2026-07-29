"""Home do app Credit Risk — Datarisk."""

import streamlit as st

st.set_page_config(
    page_title="Credit Risk — Datarisk",
    page_icon="📊",
    layout="wide",
)

st.title("Credit Risk — Datarisk")
st.markdown(
    """
App de apoio ao case de **risco de crédito (FPD5)**.

O scoring usa os **artefatos congelados** em `artifacts/`
(modelo calibrado + cutoff de política) — **não retreina**.
"""
)

st.subheader("Páginas")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Scoring**")
    st.caption("Upload de CSV ou formulário de um cliente → PD + decisão.")
with col2:
    st.markdown("**Métricas**")
    st.caption("ROC, PR-AUC, KS, capture e política lidos dos artefatos.")
with col3:
    st.markdown("**Pipeline**")
    st.caption("Fluxo productizado: raw → features → modelo → política → submissão.")

st.info(
    "Use o menu lateral para navegar. "
    "Para gerar a submissão oficial do case, rode o notebook "
    "`02_pipeline_execution.ipynb`."
)
