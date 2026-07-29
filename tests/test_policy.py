"""Testes de política e inferência."""
from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk.config import load_config
from credit_risk.policy import apply_cutoff, simulate_rejection_policy
from credit_risk.policy.rules import load_policy_config


def test_policy_config_has_cutoff():
    cfg = load_policy_config()
    assert "cutoff" in cfg
    assert float(cfg["cutoff"]) > 0
    assert float(cfg["max_bad_rate_aprovados"]) == 0.006


def test_simulate_rejection_and_frozen_cutoff():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame(
        {
            "target": (rng.random(n) < 0.01).astype(int),
            "proba_calibrada": rng.random(n) * 0.02,
            "valor_credito": rng.integers(10_000, 100_000, n),
        }
    )
    sim = simulate_rejection_policy(df, "proba_calibrada", "target", 0.10)
    assert 0.05 < sim["rejection_rate_obs"] < 0.15
    scored = apply_cutoff(df, cutoff=float(load_config("policy")["cutoff"]))
    assert "approved" in scored.columns
    assert scored["rejected"].mean() > 0
