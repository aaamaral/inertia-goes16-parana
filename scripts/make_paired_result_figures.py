"""Gera figuras canônicas da inferência pareada physical_v1."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEASONS = ["DJF", "MAM", "JJA", "SON"]
COLORS = {
    "DJF": "#D55E00",
    "MAM": "#009E73",
    "JJA": "#0072B2",
    "SON": "#CC79A7",
}
FIGURE_NAMES = (
    "fig02_paired_seasonal_contrast.png",
    "fig03_biophysical_ablation.png",
    "fig04_uncertainty_domain.png",
)
TABLE_NAMES = {
    "contrast": "tab_primary_bootstrap.csv",
    "ablation": "tab_contrast_ablation.csv",
    "uncertainty": "tab_physical_uncertainty.csv",
    "domain": "tab_inversion_domain.csv",
}


def _read_nonempty(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path.name}: zero pixels válidos")
    return frame


def load_figure_data(table_dir: Path) -> dict[str, pd.DataFrame]:
    table_dir = Path(table_dir)
    data = {
        name: _read_nonempty(table_dir / filename)
        for name, filename in TABLE_NAMES.items()
    }
    contrast = data["contrast"]
    required = {
        "season", "estimate", "ci_low", "ci_high", "estimator",
        "n_cities", "n_pairs",
    }
    if not required.issubset(contrast):
        raise ValueError("schema de tab_primary_bootstrap.csv divergente")
    contrast = contrast.loc[
        contrast["estimator"].astype(str).eq("primary_equal_city_mean")
    ].copy()
    if contrast.empty:
        raise ValueError("contraste primário: zero pixels válidos")
    contrast["season"] = pd.Categorical(
        contrast["season"], categories=SEASONS, ordered=True
    )
    data["contrast"] = contrast.sort_values("season").reset_index(drop=True)

    ablation = data["ablation"]
    if not {
        "validation", "model", "metric", "estimate", "ci_low", "ci_high"
    }.issubset(ablation):
        raise ValueError("schema de tab_contrast_ablation.csv divergente")

    uncertainty = data["uncertainty"]
    if not {"claim", "season", "median", "p2_5", "p97_5"}.issubset(
        uncertainty
    ):
        raise ValueError("schema de tab_physical_uncertainty.csv divergente")
    uncertainty = uncertainty.loc[
        uncertainty["claim"].astype(str).eq("paired_contrast")
    ].copy()
    if uncertainty.empty:
        raise ValueError("incerteza pareada: zero pixels válidos")
    uncertainty["season"] = pd.Categorical(
        uncertainty["season"], categories=SEASONS, ordered=True
    )
    data["uncertainty"] = uncertainty.sort_values("season").reset_index(
        drop=True
    )
    if not {"season", "strata", "status", "n"}.issubset(data["domain"]):
        raise ValueError("schema de tab_inversion_domain.csv divergente")
    return data


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _plot_contrast(frame: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    y = np.arange(len(frame))
    estimate = frame["estimate"].to_numpy(float)
    low = frame["ci_low"].to_numpy(float)
    high = frame["ci_high"].to_numpy(float)
    for index, row in frame.iterrows():
        ax.errorbar(
            row["estimate"],
            index,
            xerr=[[row["estimate"] - row["ci_low"]],
                  [row["ci_high"] - row["estimate"]]],
            fmt="o",
            color=COLORS[str(row["season"])],
            markersize=7,
            capsize=4,
            linewidth=2,
        )
    ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
    ax.set_yticks(y, frame["season"].astype(str))
    ax.set_xlabel("Contraste do índice urbano − entorno (TIU)")
    ax.set_ylabel("Estação")
    ax.set_title("Contraste pareado com IC95% BCa")
    ax.grid(axis="x", color="#dddddd", linewidth=0.7)
    ax.invert_yaxis()
    fig.tight_layout()
    return _save(fig, path)


def _plot_ablation(frame: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    validations = ["spatial", "temporal"]
    labels = ["Espacial", "Temporal"]
    r2 = frame.loc[
        frame["metric"].astype(str).eq("R2")
        & frame["model"].isin(["calendar", "combined"])
    ]
    x = np.arange(2)
    width = 0.34
    for offset, (model, label, color) in enumerate(
        [
            ("calendar", "Calendário", "#999999"),
            ("combined", "Combinado", "#0072B2"),
        ]
    ):
        values = [
            float(
                r2.loc[
                    r2["validation"].eq(validation)
                    & r2["model"].eq(model),
                    "estimate",
                ].iloc[0]
            )
            for validation in validations
        ]
        axes[0].bar(
            x + (offset - 0.5) * width,
            values,
            width,
            label=label,
            color=color,
        )
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("$R^2$ fora da amostra")
    axes[0].set_title("(a) Desempenho")
    axes[0].legend(frameon=False)
    axes[0].set_ylim(0, 0.72)

    gain = frame.loc[
        frame["metric"].astype(str).eq("mae_reduction")
        & frame["model"].astype(str).eq("combined_minus_calendar")
    ].set_index("validation")
    values = np.array([float(gain.loc[v, "estimate"]) * 100 for v in validations])
    lows = np.array([float(gain.loc[v, "ci_low"]) * 100 for v in validations])
    highs = np.array([float(gain.loc[v, "ci_high"]) * 100 for v in validations])
    axes[1].errorbar(
        x,
        values,
        yerr=[values - lows, highs - values],
        fmt="o",
        color="#009E73",
        markersize=8,
        capsize=5,
        linewidth=2,
    )
    axes[1].axhline(2, color="#444444", linestyle="--", linewidth=1)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Redução de MAE (%)")
    axes[1].set_title("(b) Ganho do modelo combinado")
    axes[1].grid(axis="y", color="#dddddd", linewidth=0.7)
    fig.tight_layout()
    return _save(fig, path)


def _plot_uncertainty_domain(
    uncertainty: pd.DataFrame, domain: pd.DataFrame, path: Path
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    x = np.arange(len(uncertainty))
    med = uncertainty["median"].to_numpy(float)
    low = uncertainty["p2_5"].to_numpy(float)
    high = uncertainty["p97_5"].to_numpy(float)
    axes[0].errorbar(
        x,
        med,
        yerr=[med - low, high - med],
        fmt="o",
        color="#0072B2",
        markersize=7,
        capsize=4,
        linewidth=2,
    )
    axes[0].axhline(0, color="#444444", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, uncertainty["season"].astype(str))
    axes[0].set_ylabel("Contraste propagado do índice (TIU)")
    axes[0].set_title("(a) Incerteza das entradas e do ajuste")
    axes[0].grid(axis="y", color="#dddddd", linewidth=0.7)

    prepared = domain.loc[
        ~domain["season"].astype(str).eq("TOTAL")
        & ~domain["strata"].astype(str).eq("TOTAL")
    ].copy()
    prepared["valid"] = prepared["status"].astype(str).eq("valid")
    summary = (
        prepared.groupby("season", observed=True)
        .apply(
            lambda group: 100.0
            * group.loc[~group["valid"], "n"].sum()
            / group["n"].sum(),
            include_groups=False,
        )
        .reindex(SEASONS)
        .fillna(0.0)
    )
    axes[1].bar(
        np.arange(4),
        summary.to_numpy(),
        color=[COLORS[season] for season in SEASONS],
    )
    axes[1].axhline(5, color="#444444", linestyle="--", linewidth=1)
    axes[1].set_xticks(np.arange(4), SEASONS)
    axes[1].set_ylabel("Exclusões de domínio (%)")
    axes[1].set_title("(b) Domínio físico")
    axes[1].set_ylim(0, max(5.5, float(summary.max()) * 1.25))
    fig.tight_layout()
    return _save(fig, path)


def make_figures(table_dir: Path, fig_dir: Path) -> list[Path]:
    data = load_figure_data(table_dir)
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [fig_dir / name for name in FIGURE_NAMES]
    return [
        _plot_contrast(data["contrast"], paths[0]),
        _plot_ablation(data["ablation"], paths[1]),
        _plot_uncertainty_domain(
            data["uncertainty"], data["domain"], paths[2]
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = make_figures(args.table_dir, args.fig_dir)
    for path in paths:
        print(f"[OK] {path.name}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
