"""CLI do pacote credit_risk."""
from __future__ import annotations

import argparse

from credit_risk.modeling.pipeline import (
    run_official_training,
    sync_canonical_artifacts,
    train_and_persist_from_existing,
)


def train(*, write_submission: bool = True) -> None:
    """Retreina com a receita oficial (notebook 02) e persiste artefatos."""
    result = run_official_training(write_submission=write_submission)
    print("Treino oficial concluído:")
    print(f"  calibracao: {result['calibracao']}")
    print(f"  cutoff: {result['cutoff']}")
    print(f"  rejeicao_alvo: {result['rejection_rate_target']}")
    print(f"  n_dev: {result['n_dev']} | n_estimators: {result['n_estimators']}")
    print("Artefatos:")
    for k, p in result["artifacts"].items():
        print(f"  {k}: {p}")
    if result.get("submission"):
        print(f"  submission: {result['submission']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    sub = parser.add_subparsers(dest="cmd")
    p_train = sub.add_parser(
        "train",
        help="Retreina LGBM oficial + calibração + política + artefatos (+ submissão)",
    )
    p_train.add_argument(
        "--no-submission",
        action="store_true",
        help="Não gera artifacts/submissao_case.csv",
    )
    sub.add_parser("sync", help="Só cria aliases model.joblib / policy.json / etc.")
    sub.add_parser(
        "rebundle",
        help="Regrava bundle canônico sem retreinar (modelo já existente)",
    )
    args = parser.parse_args()
    if args.cmd == "train":
        train(write_submission=not args.no_submission)
    elif args.cmd == "sync":
        for k, p in sync_canonical_artifacts().items():
            print(f"  {k}: {p}")
    elif args.cmd == "rebundle":
        paths = train_and_persist_from_existing()
        print("Bundle regravado (sem retreino):")
        for k, p in paths.items():
            print(f"  {k}: {p}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
