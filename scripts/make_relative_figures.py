"""Figuras do contraste relativo, do seu mecanismo e da ablação relativa.

* ``fig02_relative_contrast_mechanism.png``:
  (a) contraste relativo urbano/entorno por estação, IC95% BCa, com as variantes
      de pureza e de amplitude observada;
  (b) decomposição do log da razão em termo de amplitude, de fase e de albedo;
  (c) primavera: contraste por cidade contra a fração exposta do entorno agrícola.
* ``fig03_relative_ablation.png``: R² fora da amostra das famílias calendário,
  biofísica e combinada, entre cidades e dentro da cidade.

Nomes novos de propósito: ``figuras_physical_v1`` já tem figuras de mesmo
número com conteúdo absoluto, e nomes homônimos trocariam a figura sem aviso.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from contrast_prediction import load_contrast_domain  # noqa: E402
from figstyle import apply_style, save  # noqa: E402
from paired_contrasts import build_city_month_contrasts, load_analysis_domain  # noqa: E402
from relative_contrasts import _with_extra_columns, relative_from_contrasts  # noqa: E402
from surroundings_state_mechanism import city_season_frame, contrast_terms  # noqa: E402

SEASONS = ["DJF", "MAM", "JJA", "SON"]
COLORS = {"DJF": "#D55E00", "MAM": "#009E73", "JJA": "#0072B2", "SON": "#CC79A7"}
VARIANTS = {
    "purity_90": ("Urban purity ≥90%", "s"),
    "min_2_urban_pixels": ("≥2 urban pixels", "^"),
    "observed_minimum": ("Observed minimum ΔT", "D"),
}


def pct(x):
    return 100 * (np.exp(np.asarray(x, dtype=float)) - 1)


TERMS = [  # cores validadas (Okabe-Ito, sem cinza): ver comentário em figure_mechanism
    ("minus_ln_delta_t", "Amplitude (−ln ΔT)", "#E69F00"),
    ("ln_H", "Phase (ln|H|)", "#0072B2"),
    ("ln_one_minus_albedo", "Albedo (ln(1−α))", "#CC79A7"),
]
MODELS = {"calendar": ("Calendar", "#E69F00"), "biophysics": ("Surroundings", "#009E73"),
          "combined": ("Combined", "#0072B2")}


def panel_letter(ax, letter):
    ax.text(0.015, 0.985, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold")


def panel_contrast(ax, bootstrap, sensitivity):
    primary = bootstrap.loc[bootstrap["estimator"].eq("primary_equal_city_mean")]
    primary = primary.set_index("season").loc[SEASONS]
    x = np.arange(len(SEASONS))
    est, low, high = pct(primary["estimate"]), pct(primary["ci_low"]), pct(primary["ci_high"])
    ax.axhline(0, color="0.55", lw=0.8, ls="--", zorder=1)
    for i, season in enumerate(SEASONS):
        ax.errorbar(i - 0.12, est[i], yerr=[[est[i] - low[i]], [high[i] - est[i]]], fmt="o",
                    color=COLORS[season], ms=7, capsize=3, lw=1.6, zorder=3)
        ax.annotate(f"{est[i]:+.0f}%".replace("-", "−"), (i - 0.12, high[i]), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    for k, (variant, (label, marker)) in enumerate(VARIANTS.items()):
        rows = sensitivity.loc[sensitivity["variant"].eq(variant)].set_index("season")
        ax.scatter(x + 0.12 + 0.1 * k, rows.loc[SEASONS, "relative_pct"], marker=marker,
                   s=22, facecolor="white", edgecolor="0.25", lw=0.9, label=label, zorder=2)
    ax.set_xticks(x, SEASONS)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylabel("Urban relative to\nsurroundings (%)")
    ax.set_ylim(-30, 30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.5,
              handletextpad=0.3, columnspacing=0.8, title="Variants (open symbols)",
              title_fontsize=7.5)
    panel_letter(ax, "a")


def panel_decomposition(ax, decomposition):
    ratio = decomposition.loc[decomposition["analysis"].eq("urban_minus_surroundings")]
    ratio = ratio.set_index("season").loc[SEASONS]
    x = np.arange(len(SEASONS))
    pos = np.zeros(len(SEASONS))
    neg = np.zeros(len(SEASONS))
    for column, label, color in TERMS:
        values = ratio[column].to_numpy()
        bottom = np.where(values >= 0, pos, neg)
        ax.bar(x, values, 0.55, bottom=bottom, color=color, label=label,
               edgecolor="white", lw=1.0, zorder=2)
        pos += np.clip(values, 0, None)
        neg += np.clip(values, None, 0)
    total = ratio["ln_P"].to_numpy()
    ax.scatter(x + 0.4, total, marker="D", s=30, color="black", zorder=3, label="Total (ln ratio)")
    # Sem rótulo em %: o total aqui pondera pares cidade-mês e difere da média por
    # cidade do painel (a); os valores dos termos estão no texto.
    ax.axhline(0, color="0.3", lw=0.8, zorder=1)
    ax.set_xticks(x, SEASONS)
    ax.set_xlim(-0.5, 3.75)
    ax.set_ylabel("Urban − surroundings\n(ln units)")
    ax.set_ylim(-0.32, 0.24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.5,
              handletextpad=0.3, columnspacing=0.8)
    panel_letter(ax, "b")


def panel_spring(ax, frame):
    spring = frame.loc[frame["season"].eq("SON")].groupby("city_id")[["delta", "exposed"]].mean()
    y = pct(spring["delta"])
    ax.axhline(0, color="0.55", lw=0.8, ls="--", zorder=1)
    ax.scatter(spring["exposed"], y, color=COLORS["SON"], s=28, edgecolor="white", lw=0.6, zorder=3)
    slope, intercept = np.polyfit(spring["exposed"], y, 1)
    xs = np.linspace(spring["exposed"].min(), spring["exposed"].max(), 50)
    ax.plot(xs, slope * xs + intercept, color="0.25", lw=1.3, zorder=2)
    rho = spring["exposed"].rank().corr(spring["delta"].rank())
    ax.text(0.07, 0.985, f"Spring (SON), {len(spring)} cities\nSpearman ρ = {rho:.2f}",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_xlabel("Exposed cropland in surroundings (%)")
    ax.set_ylabel("Urban relative to\nsurroundings (%)")
    panel_letter(ax, "c")


def figure_mechanism(table_dir, frame, fig_dir):
    # Desenhada no tamanho de impressão (16 cm): fontes de 8-10 pt sem redução.
    # Paletas checadas com o validador do skill dataviz: estações (4 cores) e
    # termos (laranja/azul/rosa) passam em CVD; o laranja tem contraste < 3:1 com
    # o branco, por isso os totais e as estimativas vêm escritos.
    bootstrap = pd.read_csv(table_dir / "tab_relative_bootstrap.csv")
    sensitivity = pd.read_csv(table_dir / "tab_relative_sensitivity.csv")
    decomposition = pd.read_csv(table_dir / "tab_lnP_decomposition.csv")
    fig = plt.figure(figsize=(6.3, 6.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.38, wspace=0.42)
    panel_contrast(fig.add_subplot(grid[0, 0]), bootstrap, sensitivity)
    panel_decomposition(fig.add_subplot(grid[0, 1]), decomposition)
    panel_spring(fig.add_subplot(grid[1, :]), frame)
    return save(fig, "fig02_relative_contrast_mechanism", dirpath=fig_dir)


def figure_ablation(table_dir, fig_dir):
    table = pd.read_csv(table_dir / "tab_relative_ablation.csv")
    r2 = table.loc[table["metric"].eq("R2")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    labels = {"relative_levels": "Between cities\n(levels)",
              "relative_within": "Within city\n(city mean removed)"}
    width = 0.26
    for ax, validation, tag in zip(axes, ["spatial", "temporal"], ["Spatial CV", "Temporal CV"]):
        sub = r2.loc[r2["validation"].eq(validation)]
        for j, analysis in enumerate(labels):
            for m, (model, (name, color)) in enumerate(MODELS.items()):
                value = sub.loc[sub["analysis"].eq(analysis) & sub["model"].eq(model), "estimate"].iloc[0]
                xpos = j + (m - 1) * width
                ax.bar(xpos, value, width, color=color, edgecolor="white", lw=1.0,
                       label=name if j == 0 else None, zorder=2)
                ax.annotate(f"{value:.2f}", (xpos, value), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks([0, 1], list(labels.values()))
        ax.set_title(tag, fontsize=10)
        ax.axhline(0, color="0.3", lw=0.8)
    axes[0].set_ylabel("Out-of-sample R²")
    axes[0].set_ylim(0, 0.27)
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, fontweight="bold")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
    fig.tight_layout()
    return save(fig, "fig03_relative_ablation", dirpath=fig_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    apply_style(base=9)  # figuras desenhadas no tamanho de impressão
    predictors, _ = load_contrast_domain(args.dataset, args.domain_manifest, args.table_dir)
    domain = _with_extra_columns(load_analysis_domain(args.dataset, args.domain_manifest),
                                 args.dataset)
    relative = relative_from_contrasts(build_city_month_contrasts(domain))
    frame = city_season_frame(relative, contrast_terms(domain), predictors.drop(columns=["delta"]))
    figure_mechanism(args.table_dir, frame, args.fig_dir)
    figure_ablation(args.table_dir, args.fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
