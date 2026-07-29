"""Orquestra o build de features PIT."""
from __future__ import annotations

import pandas as pd

from credit_risk.features.application import features_solicitacao
from credit_risk.features.cadastral import features_cadastrais
from credit_risk.features.contracts import features_historico_contratos
from credit_risk.features.payments import features_pagamentos

NUM_COLS = [
    "idade_anos", "qtd_filhos", "qtd_membros_familia", "renda_anual", "renda_mes",
    "n_dependentes", "carga_dependentes_renda", "razao_filhos_familia",
    "tem_patrimonio", "ocupacao_ausente", "idade_fora_faixa", "gap_nota_regiao",
    "nota_regiao_cliente", "nota_regiao_cliente_cidade",
    "valor_credito", "valor_bem", "valor_parcela", "hora_solicitacao",
    "razao_credito_renda_ano", "razao_credito_renda_mes", "comprometimento_parcela",
    "prazo_implicito", "razao_credito_bem", "bem_nao_informado", "credito_acima_bem",
    "is_revolving", "is_consumer", "is_cash", "pedido_fim_semana",
    "n_pedidos_anteriores", "n_aprovacoes_anteriores", "n_recusas_anteriores",
    "n_cancelamentos_anteriores", "n_pedidos_6m", "n_pedidos_12m",
    "taxa_aprovacao_passada", "taxa_recusa_passada",
    "credito_max_passado", "credito_medio_passado", "parcela_media_passada",
    "dias_ultimo_pedido", "dias_primeiro_pedido", "cliente_sem_historico",
    "atraso_max_dias", "atraso_medio_dias",
    "n_parcelas_atraso_15", "n_parcelas_atraso_30",
    "pct_parcelas_atraso_15", "pct_parcelas_atraso_30", "pct_parcelas_adiantadas",
    "perfil_paga_adiantado", "ja_atrasou_15", "sem_historico_pagamento",
]
CAT_COLS = [
    "sexo", "tipo_renda", "ocupacao", "tipo_organizacao", "nivel_educacao",
    "estado_civil", "tipo_moradia", "possui_carro", "possui_imovel",
    "tipo_contrato", "faixa_etaria", "periodo_solicitacao",
]


def build_features(
    apps: pd.DataFrame,
    cad_df: pd.DataFrame,
    emp_df: pd.DataFrame,
    par_df: pd.DataFrame,
    ref_col: str,
) -> pd.DataFrame:
    df = apps.copy()
    df["ref_date"] = pd.to_datetime(df[ref_col])
    df = features_cadastrais(cad_df, df)
    df = features_solicitacao(df)
    df = features_historico_contratos(df, emp_df)
    df = features_pagamentos(df, emp_df, par_df)
    return df


