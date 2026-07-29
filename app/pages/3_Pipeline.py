"""Página explicando a execução do pipeline."""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Pipeline — Credit Risk", layout="wide")
st.title("Execução do pipeline")
st.caption("Visão productizada — o app **não** executa treino; só documenta e scoreia artefatos.")

st.markdown(
    """
### Fluxo operacional

```text
data/raw/*.parquet
    → cleaning + target FPD5 (maturação 30d)
    → features PIT (ref_date = data_decisao)
    → LGBM (HPs oficiais do 01, janela 2017–2022)
    → calibração sigmoid (calib_2023)
    → política (cutoff rederivado) → artifacts/
    → score_batch / submissao_case.csv
```
"""
)

st.markdown(
    """
```mermaid
flowchart LR
  raw[data_raw] --> clean[clean_datasets]
  clean --> target[FPD5]
  target --> feat[build_features_PIT]
  feat --> train[LGBM_oficial]
  train --> calib[sigmoid_2023]
  calib --> pol[cutoff_politica]
  pol --> arts[artifacts]
  arts --> score[score_batch]
  score --> submit[submissao_case.csv]
```
"""
)

st.subheader("Papel de cada notebook")
st.markdown(
    """
| Notebook | Papel |
|----------|--------|
| **01** `model_development` | EDA e decisões (target, família, HPs, critério de política). |
| **02** `pipeline_execution` | Executa a receita oficial: treino → calibração → cutoff → artefatos → submissão. |
| **03** `pipeline_validation` | Só carrega artefatos e faz smoke de `score_batch` (sem retreino). |
"""
)

st.subheader("Pacote `credit_risk`")
st.markdown(
    """
Módulos principais usados no fluxo:

- `data` — carga, validação, cleaning  
- `target` — performance de parcelas + FPD5 + split temporal  
- `features` — `build_features` point-in-time  
- `modeling` — preprocess, LGBM, calibração, persistência  
- `policy` — simulação de rejeição + `apply_cutoff`  
- `inference` — `score_batch` / `score_single`  

Configs em `configs/` (`model.yaml`, `policy.yaml`, `paths.yaml`).
"""
)

st.info(
    "Para regenerar modelo e `artifacts/submissao_case.csv`, rode "
    "`notebooks/02_pipeline_execution.ipynb` com o kernel do `.venv` (`uv sync`)."
)
