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


def panel_contrast(ax, bootstrap, sensitivity):
    primary = bootstrap.loc[bootstrap["estimator"].eq("primary_equal_city_mean")]
    primary = primary.set_index("season").loc[SEASONS]
    x = np.arange(len(SEASONS))
    est, low, high = pct(primary["estimate"]), pct(primary["ci_low"]), pct(primary["ci_high"])
    for i, season in enumerate(SEASONS):
        ax.errorbar(i, est[i], yerr=[[est[i] - low[i]], [high[i] - est[i]]], fmt="o",
                    color=COLORS[season], ms=9, capsize=5, lw=2, zorder=3)
    for k, (variant, (label, marker)) in enumerate(VARIANTS.items()):
        rows = sensitivity.loc[sensitivity["variant"].eq(variant)].set_index("season")
        ax.scatter(x + 0.18 + 0.08 * k, rows.loc[SEASONS, "relative_pct"], marker=marker,
                   s=26, facecolor="none", edgecolor="0.35", label=label, zorder=2)
    ax.axhline(0, color="0.5", lw=0.9, ls="--")
    ax.set_xticks(x, SEASONS)
    ax.set_ylabel("Urban relative to surroundings (%)")
    ax.set_ylim(-28, 31)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("(a)", loc="left")


def panel_decomposition(ax, decomposition):
    ratio = decomposition.loc[decomposition["analysis"].eq("urban_minus_surroundings")]
    ratio = ratio.set_index("season").loc[SEASONS]
    x = np.arange(len(SEASONS))
    width = 0.26
    ax.bar(x - width, ratio["minus_ln_delta_t"], width, color="#E69F00", label="Amplitude (−ln ΔT)")
    ax.bar(x, ratio["ln_H"], width, color="#56B4E9", label="Phase (ln|H|)")
    ax.bar(x + width, ratio["ln_one_minus_albedo"], width, color="0.7", label="Albedo (ln(1−α))")
    ax.scatter(x, ratio["ln_P"], marker="_", s=600, color="k", lw=2.2, zorder=3, label="Total ln ratio")
    ax.axhline(0, color="0.5", lw=0.9)
    ax.set_xticks(x, SEASONS)
    ax.set_ylabel("Urban − surroundings (ln units)")
    ax.set_ylim(-0.27, 0.30)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("(b)", loc="left")


def panel_spring(ax, frame):
    spring = frame.loc[frame["season"].eq("SON")].groupby("city_id")[["delta", "exposed"]].mean()
    ax.scatter(spring["exposed"], pct(spring["delta"]), color=COLORS["SON"], s=34,
               edgecolor="white", lw=0.5)
    slope, intercept = np.polyfit(spring["exposed"], pct(spring["delta"]), 1)
    xs = np.linspace(spring["exposed"].min(), spring["exposed"].max(), 50)
    ax.plot(xs, slope * xs + intercept, color="0.3", lw=1.2)
    ax.axhline(0, color="0.5", lw=0.9, ls="--")
    ax.set_xlabel("Exposed cropland in surroundings, SON (%)")
    ax.set_ylabel("Urban relative to surroundings (%)")
    ax.set_title("(c)", loc="left")


def figure_mechanism(table_dir, frame, fig_dir):
    bootstrap = pd.read_csv(table_dir / "tab_relative_bootstrap.csv")
    sensitivity = pd.read_csv(table_dir / "tab_relative_sensitivity.csv")
    decomposition = pd.read_csv(table_dir / "tab_lnP_decomposition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    panel_contrast(axes[0], bootstrap, sensitivity)
    panel_decomposition(axes[1], decomposition)
    panel_spring(axes[2], frame)
    fig.tight_layout()
    return save(fig, "fig02_relative_contrast_mechanism", dirpath=fig_dir)


def figure_ablation(table_dir, fig_dir):
    table = pd.read_csv(table_dir / "tab_relative_ablation.csv")
    r2 = table.loc[table["metric"].eq("R2")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colors = {"calendar": "0.6", "biophysics": "#009E73", "combined": "#0072B2"}
    labels = {"relative_levels": "Between cities\n(levels)",
              "relative_within": "Within city\n(city mean removed)"}
    for ax, validation, tag in zip(axes, ["spatial", "temporal"], ["(a) Spatial CV", "(b) Temporal CV"]):
        sub = r2.loc[r2["validation"].eq(validation)]
        for j, analysis in enumerate(labels):
            for m, model in enumerate(colors):
                value = sub.loc[sub["analysis"].eq(analysis) & sub["model"].eq(model), "estimate"]
                ax.bar(j + (m - 1) * 0.25, value.iloc[0], 0.25, color=colors[model],
                       label=model.capitalize() if j == 0 else None)
        ax.set_xticks([0, 1], list(labels.values()))
        ax.set_title(tag, loc="left")
        ax.axhline(0, color="0.5", lw=0.8)
    axes[0].set_ylabel("Out-of-sample R²")
    handles, names = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, names, loc="upper right")
    fig.tight_layout()
    return save(fig, "fig03_relative_ablation", dirpath=fig_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    apply_style()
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
