"""Página de métricas e política (artefatos)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _utils import get_manifest, get_metrics, get_policy  # noqa: E402

st.set_page_config(page_title="Métricas — Credit Risk", layout="wide")
st.title("Métricas do projeto")
st.caption("Valores lidos de `artifacts/` — sem retune neste app.")

metrics = get_metrics()
policy = get_policy()
manifest = get_manifest()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Target", manifest.get("target") or "FPD5")
c2.metric("Calibração", metrics.get("calibracao") or manifest.get("calibracao") or "—")
c3.metric("Cutoff", f"{float(metrics.get('cutoff') or policy.get('cutoff') or 0):.6f}")
c4.metric(
    "Max bad rate aprov.",
    f"{float(metrics.get('max_bad_rate_aprovados') or policy.get('max_bad_rate_aprovados') or 0):.2%}",
)
c5.metric(
    "Rejeição alvo 2023",
    f"{float(metrics.get('rejection_rate_target_2023') or policy.get('rejection_rate_target_2023') or 0):.0%}",
)

st.markdown(f"**Cenário:** `{metrics.get('cenario') or policy.get('cenario') or '—'}`")

st.subheader("Discriminação por split")
rows = []
for split_name in ("valid_2022", "calib_2023", "teste_2024"):
    block = metrics.get(split_name) or {}
    if not block:
        continue
    rows.append({"split": split_name, **block})
if rows:
    tbl = pd.DataFrame(rows)
    fmt = tbl.copy()
    for col in ("roc_auc", "pr_auc", "ks"):
        if col in fmt.columns:
            fmt[col] = fmt[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    if "capture@10%" in fmt.columns:
        fmt["capture@10%"] = fmt["capture@10%"].map(
            lambda x: f"{x:.1%}" if pd.notna(x) else "—"
        )
    st.dataframe(fmt, use_container_width=True, hide_index=True)
else:
    st.warning("Não encontrei blocos valid_2022 / teste_2024 em metrics.json.")

st.subheader("O que cada métrica significa")
st.markdown(
    """
| Métrica | Interpretação |
|---------|----------------|
| **ROC-AUC** | Capacidade de ranquear maus acima de bons (0,5 = aleatório). |
| **PR-AUC** | Precisão × recall no eixo de raridade dos maus (útil com bad rate baixo). |
| **KS** | Máxima separação entre CDFs de maus e bons. |
| **capture@10%** | % dos maus capturados no topo 10% de maior PD. |
| **Cutoff absoluto** | Limiar de PD: `PD ≥ cutoff` → rejeitado. Definido em `calib_2023` (cenário max aprovação com bad rate aprovados ≤ 0,6%) e **não** recalculado por safra no OOT. |
| **FPD5** | Target: atraso > 5 dias na 1ª parcela, com maturação. |
"""
)

with st.expander("Manifest / política (JSON)"):
    st.write("Manifest")
    st.json(manifest)
    st.write("Policy")
    st.json(policy)
    st.write("Metrics")
    st.json(metrics)
