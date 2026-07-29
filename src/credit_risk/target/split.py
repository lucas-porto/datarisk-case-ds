"""Split temporal e comparativos de target."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def assign_temporal_split(ano: int) -> str:
    if ano <= 2021:
        return "treino_2017_2021"
    if ano == 2022:
        return "valid_2022"
    if ano == 2023:
        return "calib_2023"
    if ano == 2024:
        return "teste_2024"
    return "fora_do_escopo"


def summarize_target(df_target: pd.DataFrame) -> dict[str, float | int | str]:
    elegiveis = df_target.loc[df_target["elegivel"]].copy()
    maus = int(elegiveis["target"].sum())
    n_eleg = len(elegiveis)
    bad_rate = (maus / n_eleg * 100) if n_eleg else np.nan
    return {
        "target": (
            elegiveis["target_name"].iloc[0]
            if n_eleg
            else df_target["target_name"].iloc[0]
        ),
        "elegiveis": n_eleg,
        "maus": maus,
        "bons": n_eleg - maus,
        "pct_taxa_maus": round(float(bad_rate), 4) if n_eleg else np.nan,
        "pct_sobre_base_aprovada": (
            round(n_eleg / len(df_target) * 100, 2) if len(df_target) else np.nan
        ),
    }


def compare_targets(targets: list[pd.DataFrame]) -> pd.DataFrame:
    rows = [summarize_target(t) for t in targets]
    return pd.DataFrame(rows).sort_values(["target"]).reset_index(drop=True)


def compare_targets_by_split(
    targets: list[pd.DataFrame],
    date_col: str = "data_decisao",
) -> pd.DataFrame:
    """Comparativo de elegíveis / maus / bad rate por split temporal."""
    rows: list[dict[str, float | int | str]] = []
    split_order = [
        "treino_2017_2021",
        "valid_2022",
        "calib_2023",
        "teste_2024",
        "ALL",
    ]

    for df_target in targets:
        eleg = df_target.loc[df_target["elegivel"]].copy()
        nome = df_target["target_name"].iloc[0]
        eleg["ano"] = eleg[date_col].dt.year
        eleg["split"] = eleg["ano"].map(assign_temporal_split)

        for split_name in split_order:
            subset = eleg if split_name == "ALL" else eleg[eleg["split"] == split_name]
            n_eleg = len(subset)
            maus = int(subset["target"].sum()) if n_eleg else 0
            rows.append(
                {
                    "target": nome,
                    "split": split_name,
                    "elegiveis": n_eleg,
                    "maus": maus,
                    "bons": n_eleg - maus,
                    "pct_taxa_maus": round(maus / n_eleg * 100, 4) if n_eleg else np.nan,
                }
            )

    return (
        pd.DataFrame(rows)
        .assign(
            split=lambda d: pd.Categorical(
                d["split"], categories=split_order, ordered=True
            )
        )
        .sort_values(["target", "split"])
        .reset_index(drop=True)
    )


def target_volume_over_time(
    df_target: pd.DataFrame,
    freq: str = "M",
) -> pd.DataFrame:
    eleg = df_target.loc[df_target["elegivel"]].copy()
    eleg["periodo"] = eleg["ancora_contrato"].dt.to_period(freq).dt.to_timestamp()
    agg = (
        eleg.groupby("periodo", as_index=False)
        .agg(elegiveis=("id_contrato", "count"), maus=("target", "sum"))
    )
    agg["bons"] = agg["elegiveis"] - agg["maus"]
    agg["pct_taxa_maus"] = (agg["maus"] / agg["elegiveis"] * 100).round(4)
    agg["pct_elegiveis_sobre_total"] = (
        agg["elegiveis"] / agg["elegiveis"].sum() * 100
    ).round(2)
    agg["target"] = df_target["target_name"].iloc[0]
    return agg


def plot_target_over_time(vol_df: pd.DataFrame, title: str | None = None) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.bar(vol_df["periodo"], vol_df["elegiveis"], width=20, alpha=0.35, label="Elegíveis")
    ax1.bar(vol_df["periodo"], vol_df["maus"], width=20, alpha=0.8, label="Maus")
    ax1.set_ylabel("Volume")
    ax1.set_xlabel("Período (âncora do contrato)")
    ax2 = ax1.twinx()
    ax2.plot(
        vol_df["periodo"],
        vol_df["pct_taxa_maus"],
        color="black",
        marker="o",
        label="Bad rate %",
    )
    ax2.set_ylabel("Bad rate (%)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title(title or vol_df["target"].iloc[0])
    plt.tight_layout()
    plt.show()
