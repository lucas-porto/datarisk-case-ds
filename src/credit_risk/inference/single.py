"""Scoring de uma aplicação."""
from __future__ import annotations

from typing import Any

import pandas as pd

from credit_risk.inference.batch import score_batch


def score_single(row: dict[str, Any] | pd.Series, **kwargs) -> dict[str, Any]:
    df = pd.DataFrame([dict(row)])
    scored = score_batch(df, **kwargs)
    return scored.iloc[0].to_dict()
