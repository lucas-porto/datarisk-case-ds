# Case Técnico – Cientista de Dados | Datarisk

## Apresentação

Este repositório contém o case técnico de **risco de crédito (FPD5)** para o processo seletivo de Cientista de Dados na **Datarisk**.

A lógica de modelagem está no pacote instalável `src/credit_risk/`. O notebook `01` documenta EDA/decisões; o `02` executa o pipeline produtizado; o `03` valida artefatos (sem retreino).

## Instalação

> ```bash
> uv sync
> ```

Requer Python ≥ 3.11.

## Estrutura

> ```
> configs/           # model.yaml, features.yaml, policy.yaml, paths.yaml
> data/raw/          # parquets + dicionario_dados.csv
> data/processed/    # intermediários (não versionados)
> artifacts/         # model.joblib, policy.json, feature_schema.json, metrics.json
> src/credit_risk/   # data, target, features, modeling, policy, inference
> notebooks/
>   01_model_development.ipynb
>   02_pipeline_execution.ipynb
>   03_pipeline_validation.ipynb
> app/               # Streamlit (scoring, métricas, pipeline)
> tests/
> ```



## Comandos

> ```bash
> make install   # uv sync
> make test      # uv run pytest -q
> make train     # retreina receita oficial + artefatos + submissão
> make sync      # só aliases: model.joblib / policy.json / feature_schema.json
> make rebundle  # regrava bundle sem retreinar (modelo já existente)
> make validate  # smoke: sync + load_model()
> ```

Alternativa para quem não tem o `make` instalado, use os equivalentes `uv`:

> ```bash
> uv sync
> uv run pytest -q
> uv run python -m credit_risk.cli train
> uv run python -m credit_risk.cli sync
> uv run python -m credit_risk.cli rebundle
> ```



## Fluxo

1. **Raw** (`data/raw`) → cleaning → target FPD5 (maturação 30 dias)
2. **Features PIT** com `ref_date = data_decisao` (sem leakage de pagamento futuro)
3. **Treino/calibração** no notebook 02 ou `uv run python -m credit_risk.cli train` (mesma receita); cutoff rederivado em `calib_2023`
4. **Política**: cutoff absoluto gravado em `policy.json` / `configs/policy.yaml`
5. **Submissão**: gerada no notebook 02 / CLI train → `artifacts/submissao_case.csv`
6. **Validação**: `03_pipeline_validation.ipynb` carrega artefatos e roda `score_batch`



## App Streamlit

> ```bash
> uv sync
> uv run streamlit run app/streamlit_app.py
> ```

Páginas em `app/pages/`:

1. **Scoring** — upload CSV de features ou formulário de 1 cliente (`score_batch` / `score_single`)
2. **Métricas** — ROC, PR-AUC, KS, capture e política a partir de `artifacts/`
3. **Pipeline** — narrativa do fluxo produtizado (notebooks 01→02→03)

O app **não retreina**; usa `model.joblib` e o cutoff em `configs/policy.yaml` / artefatos.

## Bases de Dados

Em `data/raw/`:

- `base_cadastral.parquet`, `historico_emprestimos.parquet`, `historico_parcelas.parquet`, `base_submissao.parquet`
- `dicionario_dados.csv`

Instruções oficiais do case: `Case Técnico DS.pdf`.

## Submissão

Rodar `notebooks/02_pipeline_execution.ipynb` até o fim gera `artifacts/submissao_case.csv`
(`id_cliente`, `probabilidade_inadimplencia`), no formato exigido pelo case.