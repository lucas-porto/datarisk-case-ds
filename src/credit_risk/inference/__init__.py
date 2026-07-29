"""Pacote de inferência."""
from credit_risk.inference.batch import score_batch
from credit_risk.inference.single import score_single

__all__ = ["score_batch", "score_single"]
