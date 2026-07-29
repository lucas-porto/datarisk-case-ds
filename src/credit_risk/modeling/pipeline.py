"""Orquestra treino oficial e sincronização de artefatos canônicos."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from credit_risk.config import get_paths, load_config
from credit_risk.data import clean_datasets, load_raw_tables, validate_raw_tables
from credit_risk.data.load import COLUMN_DATE, COLUMN_OBJECT
from credit_risk.features.builder import CAT_COLS, NUM_COLS, build_features
from credit_risk.inference.batch import score_batch
from credit_risk.modeling.calibration import fit_calibrators
from credit_risk.modeling.metrics import metrics
from credit_risk.modeling.persistence import load_json, load_model, save_artifacts_bundle, save_json
from credit_risk.modeling.preprocess import split_X_y
from credit_risk.modeling.train import train_lgbm_sem_early_stopping
from credit_risk.policy.rules import apply_cutoff, load_policy_config
from credit_risk.policy.simulation import simulate_rejection_policy
from credit_risk.target import (
    assign_temporal_split,
    build_contract_base,
    build_fpd_target,
    prepare_parcelas_performance,
)

SPLIT_TR = "treino_2017_2021"
SPLIT_VA = "valid_2022"
SPLIT_CA = "calib_2023"
SPLIT_TE = "teste_2024"

COLS_SOL = [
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

CENARIO = "max_aprovacao_com_bad_rate_aprovado_<=0.6pct"


def sync_canonical_artifacts() -> dict[str, Path]:
    """Garante nomes canônicos a partir dos artefatos legados já gerados."""
    art = get_paths().artifacts
    out: dict[str, Path] = {}

    legacy_model = art / "modelo_fpd5_lgbm_calibrado.joblib"
    canon_model = art / "model.joblib"
    if legacy_model.exists() and not canon_model.exists():
        shutil.copy2(legacy_model, canon_model)
    elif canon_model.exists() and not legacy_model.exists():
        shutil.copy2(canon_model, legacy_model)
    if canon_model.exists():
        out["model"] = canon_model

    legacy_pol = art / "politica_credito.json"
    canon_pol = art / "policy.json"
    if legacy_pol.exists():
        pol = load_json(legacy_pol)
        save_json(pol, canon_pol)
        out["policy"] = canon_pol

    legacy_feat = art / "features.json"
    canon_feat = art / "feature_schema.json"
    schema = {
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "feature_reference_date": load_config("model").get(
            "feature_reference_date", "data_decisao"
        ),
    }
    if legacy_feat.exists():
        schema = {**schema, **load_json(legacy_feat)}
    save_json(schema, canon_feat)
    save_json(schema, legacy_feat)
    out["feature_schema"] = canon_feat

    manifest = art / "manifest_modelo.json"
    metrics_path = art / "metrics.json"
    if manifest.exists():
        m = load_json(manifest)
        metrics_payload = m.get("metricas") or {
            k: m[k]
            for k in ("cutoff", "calibracao", "cenario", "max_bad_rate_aprovados")
            if k in m
        }
        save_json(metrics_payload, metrics_path)
        out["metrics"] = metrics_path

    return out


def train_and_persist_from_existing() -> dict[str, Path]:
    """Persiste bundle canônico a partir do modelo já treinado (sem retreinar)."""
    paths = sync_canonical_artifacts()
    model = load_model()
    art = get_paths().artifacts
    policy = (
        load_json(art / "policy.json")
        if (art / "policy.json").exists()
        else load_config("policy")
    )
    schema = load_json(art / "feature_schema.json")
    metrics_payload = (
        load_json(art / "metrics.json") if (art / "metrics.json").exists() else None
    )
    return save_artifacts_bundle(
        model=model,
        feature_schema=schema,
        policy=policy,
        metrics=metrics_payload,
        manifest_extra={"fonte": "sync_existing_artifacts"},
    )


def _derive_cutoff(
    df_cal: pd.DataFrame,
    proba: Any,
    policy_cfg: dict[str, Any],
) -> tuple[float, float, float, pd.DataFrame]:
    """Escolhe cutoff absoluto (max aprovação com bad rate aprovados <= limite)."""
    df_pol = df_cal.copy()
    df_pol["proba_calibrada"] = proba
    max_br = float(policy_cfg.get("max_bad_rate_aprovados", 0.006))
    rates = policy_cfg.get("rejection_rates", [0.05, 0.1, 0.15, 0.2, 0.25])
    politicas = pd.DataFrame(
        [
            simulate_rejection_policy(
                df_pol, "proba_calibrada", "target", rejection_rate=float(rate)
            )
            for rate in rates
        ]
    )
    elegiveis = politicas[politicas["approved_bad_rate"] <= max_br]
    if len(elegiveis) == 0:
        raise ValueError(
            f"Nenhuma taxa em {list(rates)} atinge approved_bad_rate <= {max_br}"
        )
    escolhida = elegiveis.sort_values("approval_rate", ascending=False).iloc[0]
    rejection_rate_target = float(escolhida["rejection_rate_target"])
    cutoff = float(escolhida["cutoff_score"])
    df_pol = apply_cutoff(df_pol, "proba_calibrada", cutoff)
    return cutoff, rejection_rate_target, max_br, df_pol


def run_official_training(
    *,
    write_submission: bool = True,
    update_policy_yaml: bool = True,
) -> dict[str, Any]:
    """Pipeline oficial (receita do notebook 02): retreina, calibra, política, artefatos.

    Fluxo:
      raw → clean → FPD5 → features PIT → LGBM (HPs/config) → sigmoid →
      cutoff (max aprovação c/ bad rate ≤ limite) → save_artifacts_bundle
      → opcional submissao_case.csv
    """
    paths = get_paths()
    cfg_model = load_config("model")
    cfg_policy = load_policy_config()
    ref_col = cfg_model.get("feature_reference_date", "data_decisao")
    mat_dias = int(cfg_model.get("fpd_mat_dias", 30))
    n_folds = int(cfg_model.get("n_folds_calib", 5))
    y0, y1 = cfg_model.get("train_dev_years", [2017, 2022])

    tables = load_raw_tables()
    validate_raw_tables(tables)
    cleaned = clean_datasets(tables, COLUMN_OBJECT, COLUMN_DATE)
    cad = cleaned["cadastral"]
    emp = cleaned["emprestimo"]
    parc = cleaned["parcelas"]
    sub = cleaned["submissao"]

    obs_date = pd.Timestamp(parc["data_real_pagamento"].max())
    perf = prepare_parcelas_performance(parc, keep_version="last", obs_date=obs_date)
    base = build_contract_base(emp, perf)
    fpd5 = build_fpd_target(
        base, perf, dpd_threshold=5, obs_date=obs_date, mat_dias=mat_dias
    )
    eleg = fpd5[fpd5["elegivel"]].copy()
    eleg["ano"] = eleg["data_decisao"].dt.year
    eleg["split"] = eleg["ano"].map(assign_temporal_split)
    eleg["target_name"] = "FPD5"

    apps = eleg.merge(
        emp[[c for c in COLS_SOL if c in emp.columns]],
        on=["id_contrato", "id_cliente", "data_decisao"],
        how="left",
        suffixes=("", "_emp"),
    )
    feat = build_features(apps, cad, emp, perf, ref_col=ref_col)
    feat["split"] = apps["split"].values
    feat["target"] = apps["target"].values
    feat["valor_credito"] = apps["valor_credito"].values

    df_va = feat[feat["split"] == SPLIT_VA]
    df_ca = feat[feat["split"] == SPLIT_CA]
    df_te = feat[feat["split"] == SPLIT_TE]
    X_va, _, _, y_va = split_X_y(df_va, "target")
    X_ca, _, _, y_ca = split_X_y(df_ca, "target")
    X_te, _, _, y_te = split_X_y(df_te, "target")

    feat["ano_decisao"] = pd.to_datetime(feat["data_decisao"]).dt.year
    df_dev = feat[feat["ano_decisao"].between(int(y0), int(y1))].copy()
    X_dev, num_dev, cat_dev, y_dev = split_X_y(df_dev, "target")

    final_params = dict(cfg_model.get("lgbm_params") or {})
    final_params["n_estimators"] = int(cfg_model.get("n_estimators_final", 12))
    pipe = train_lgbm_sem_early_stopping(
        X_dev, y_dev, num_cols=num_dev, cat_cols=cat_dev, params=final_params
    )

    calib = fit_calibrators(pipe, X_ca, y_ca, n_folds=n_folds)
    model = calib["pipe_calibrado"]
    versao_cal = calib["versao"]

    proba_va = model.predict_proba(X_va)[:, 1]
    proba_ca = model.predict_proba(X_ca)[:, 1]
    proba_te = model.predict_proba(X_te)[:, 1]

    cutoff, rejection_rate_target, max_br, _ = _derive_cutoff(
        df_ca, proba_ca, cfg_policy
    )

    feature_schema = {
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "feature_reference_date": ref_col,
    }
    policy_out = dict(cfg_policy)
    policy_out.update(
        {
            "target": cfg_model.get("target", "FPD5"),
            "cutoff": cutoff,
            "cenario": CENARIO,
            "rejection_rate_target_2023": rejection_rate_target,
            "max_bad_rate_aprovados": max_br,
        }
    )

    if update_policy_yaml:
        policy_yaml_path = paths.configs / "policy.yaml"
        with open(policy_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(policy_out, f, sort_keys=False, allow_unicode=True)

    m_va = metrics(y_va, proba_va)
    m_ca = metrics(y_ca, proba_ca)
    m_te = metrics(y_te, proba_te)
    metric_keys = ("roc_auc", "pr_auc", "ks", "capture@10%")
    metrics_out = {
        "cutoff": cutoff,
        "calibracao": versao_cal,
        "cenario": CENARIO,
        "max_bad_rate_aprovados": max_br,
        "rejection_rate_target_2023": rejection_rate_target,
        "valid_2022": {k: m_va[k] for k in metric_keys},
        "calib_2023": {k: m_ca[k] for k in metric_keys},
        "teste_2024": {k: m_te[k] for k in metric_keys},
    }

    saved = save_artifacts_bundle(
        model=model,
        feature_schema=feature_schema,
        policy=policy_out,
        metrics=metrics_out,
        manifest_extra={
            "modelo": "lgbm",
            "calibracao": versao_cal,
            "cutoff": cutoff,
            "cenario": CENARIO,
            "max_bad_rate_aprovados": max_br,
            "rejection_rate_target_2023": rejection_rate_target,
            "n_estimators_final": final_params["n_estimators"],
            "train_dev_years": [int(y0), int(y1)],
            "feature_reference_date": ref_col,
            "fonte": "run_official_training",
            "notebook": "notebooks/02_pipeline_execution.ipynb",
        },
    )

    submission_path: Path | None = None
    if write_submission:
        apps_sub = sub.copy()
        apps_sub["data_decisao"] = pd.to_datetime(apps_sub["data_solicitacao"])
        apps_sub["id_contrato"] = (
            "SUB_"
            + apps_sub["id_cliente"].astype(str)
            + "_"
            + apps_sub["data_decisao"].dt.strftime("%Y%m%d")
        )
        feat_sub = build_features(apps_sub, cad, emp, parc, ref_col="data_decisao")
        scored_sub = score_batch(
            feat_sub, model=model, cutoff=cutoff, apply_policy=True
        )
        out_cols = [
            "id_cliente",
            "proba_calibrada",
            "rejected",
            "approved",
            "cutoff_score",
        ]
        submissao_case = apps_sub[["id_cliente"]].merge(
            scored_sub[out_cols], on="id_cliente", how="left"
        )
        submission_path = paths.artifacts / "submissao_case.csv"
        submissao_case.to_csv(submission_path, index=False)
        saved["submission"] = submission_path

    return {
        "artifacts": saved,
        "cutoff": cutoff,
        "calibracao": versao_cal,
        "rejection_rate_target": rejection_rate_target,
        "n_dev": int(len(df_dev)),
        "n_estimators": int(final_params["n_estimators"]),
        "submission": submission_path,
        "metrics": metrics_out,
    }
