"""Regras e cutoff congelado."""
from __future__ import annotations

from typing import Any

import pandas as pd

from credit_risk.config import load_config


def load_policy_config() -> dict[str, Any]:
    return load_config("policy")


def apply_cutoff(
    df: pd.DataFrame,
    proba_col: str = "proba_calibrada",
    cutoff: float | None = None,
) -> pd.DataFrame:
    """Aplica cutoff absoluto; adiciona rejected/approved."""
    out = df.copy()
    if cutoff is None:
        cutoff = float(load_policy_config()["cutoff"])
    out["rejected"] = out[proba_col] >= cutoff
    out["approved"] = ~out["rejected"]
    out["cutoff_score"] = cutoff
    return out
