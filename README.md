# Case Técnico – Cientista de Dados | Datarisk

## Apresentação

Este repositório contém o case técnico de **risco de crédito (FPD5)** para o processo seletivo de Cientista de Dados na **Datarisk**.

A lógica de modelagem está no pacote instalável `src/credit_risk/`. O notebook `01` documenta EDA/decisões; o `02` executa o pipeline produtizado; o `03` valida artefatos (sem retreino).

## Instalação

> ```bash
> uv sync
> ```

Requer Python ≥ 3.11. 

Dependências travadas em `uv.lock`. Para quem não usa `uv`, foi criado um
`requirements.txt` equivalente com `uv export --format requirements-txt --no-hashes -o requirements.txt`
e instale com `pip install -r requirements.txt`.

## Estrutura

> ```
> configs/           # model.yaml, features.yaml, policy.yaml, paths.yaml
> data/raw/          # dicionario_dados.csv (parquets: ver seção "Bases de Dados")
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

1. **Scoring** — upload CSV de features, ou busca de `id_cliente` (histórico real via `build_features`) / cliente novo (sem histórico)
2. **Métricas** — ROC, PR-AUC, KS, capture e política a partir de `artifacts/`
3. **Pipeline** — narrativa do fluxo produtizado (notebooks 01→02→03)

O app **não retreina**; usa `model.joblib` e o cutoff em `configs/policy.yaml` / artefatos.

A aba "Cliente individual" da página Scoring busca o cliente em `data/raw/` (cadastral,
histórico de empréstimos e parcelas) para montar as features PIT reais — por isso o app
também depende dos parquets estarem presentes (ver "Bases de Dados"), não só dos artefatos.

## Bases de Dados

⚠️ **As bases de dados não estão incluídas nesta entrega** (conforme instrução do case).

Para reproduzir o pipeline do zero, copie os 4 arquivos originais do case para `data/raw/`,
mantendo os nomes exatamente como abaixo (o código lê por esses nomes):

> ```
> data/raw/
>   base_cadastral.parquet
>   base_submissao.parquet
>   historico_emprestimos.parquet
>   historico_parcelas.parquet
>   dicionario_dados.csv      
> ```

Com os 4 parquets em `data/raw/`, rode `make install && make train` (ou os equivalentes `uv`
na seção Comandos) para gerar `data/processed/`, `artifacts/` e `artifacts/submissao_case.csv`
do zero. Sem esses arquivos, `make train` falha na etapa de carregamento (`load_raw_tables`).


## Submissão

Rodar `notebooks/02_pipeline_execution.ipynb` até o fim gera `artifacts/submissao_case.csv`
(`id_cliente`, `probabilidade_inadimplencia`), no formato exigido pelo case.