"""Estado do entorno agrícola e as duas assinaturas do contraste relativo.

ln(P_urbano/P_entorno) se decompõe, a albedo quase constante, em um termo de
amplitude (−ln ΔT) e um termo de fase (ln|H|). Este módulo relaciona os dois
termos e o contraste ao estado espectral do entorno agrícola: palhada mais solo
exposto ("exposto"), lavoura em desenvolvimento e fração florestal.

Unidade de inferência: a cidade (45 cidades pareadas). Cada cidade-estação é a
média das suas cidades-mês. As correlações de Spearman têm IC95% por bootstrap
percentil de cidades (10.000 reamostragens, semente 42).

Produtos, em ``tabelas_physical_v1``:

* ``tab_surroundings_state.csv``: estado mediano do entorno e termos médios do
  contraste por estação;
* ``tab_surroundings_mechanism.csv``: correlações entre cidades, por estação,
  e a correlação, dentro da cidade, entre a mudança SON−DJF do contraste e a
  mudança da exposição.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from contrast_prediction import load_contrast_domain
from paired_contrasts import (
    SEASON_ORDER,
    build_city_month_contrasts,
    load_analysis_domain,
    sha256_file,
)
from relative_contrasts import _with_extra_columns, lnP_terms, relative_from_contrasts


CELL = ["city_id", "year", "month", "season"]
STATE_COLUMNS = [
    "agri_pland_solo_nu",
    "agri_pland_palhada",
    "agri_pland_desenvolvimento",
    "agri_pland_maturacao",
    "exposed",
    "frac_floresta",
    "optram",
]
PREDICTORS = ["exposed", "agri_pland_desenvolvimento", "frac_floresta", "optram"]
RESPONSES = ["delta", "amplitude_term", "phase_term"]


def contrast_terms(domain: pd.DataFrame) -> pd.DataFrame:
    """Termos de amplitude e de fase da razão urbano/entorno por cidade-mês."""
    terms = lnP_terms(domain)
    terms = terms.loc[terms["strata"].isin(["urban", "periurban"])]
    cell = (
        terms.groupby([*CELL, "strata"])[["minus_ln_delta_t", "ln_H"]]
        .median()
        .unstack("strata")
        .dropna()
    )
    return pd.DataFrame({
        "amplitude_term": cell[("minus_ln_delta_t", "urban")]
        - cell[("minus_ln_delta_t", "periurban")],
        "phase_term": cell[("ln_H", "urban")] - cell[("ln_H", "periurban")],
    }).reset_index()


def city_season_frame(relative, terms, predictors) -> pd.DataFrame:
    frame = (
        relative[[*CELL, "delta"]]
        .merge(terms, on=CELL, how="inner", validate="one_to_one")
        .merge(predictors, on=["city_id", "year", "month"], how="inner", validate="one_to_one")
    )
    frame["exposed"] = frame["agri_pland_solo_nu"] + frame["agri_pland_palhada"]
    return frame


def bootstrap_spearman(x, y, *, n_resamples=10_000, seed=42):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(n_resamples, len(x)))
    boot = np.array([stats.spearmanr(x[d], y[d]).statistic for d in draws])
    boot = boot[np.isfinite(boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(rho), float(low), float(high), int(len(x))


def build_tables(frame: pd.DataFrame, *, n_resamples: int, seed: int):
    order = {s: i for i, s in enumerate(SEASON_ORDER)}
    by_city = frame.groupby(["season", "city_id"])[[*RESPONSES, *STATE_COLUMNS]].mean()
    state = (
        frame.groupby("season")[STATE_COLUMNS].median()
        .join(by_city.groupby("season")[RESPONSES].mean())
        .reset_index()
        .sort_values("season", key=lambda s: s.map(order))
    )
    rows = []
    for season in SEASON_ORDER:
        group = by_city.loc[season]
        for response in RESPONSES:
            for predictor in PREDICTORS:
                rho, low, high, n = bootstrap_spearman(
                    group[predictor], group[response], n_resamples=n_resamples, seed=seed
                )
                rows.append({"scope": "between_cities", "season": season,
                             "response": response, "predictor": predictor,
                             "rho": rho, "ci_low": low, "ci_high": high, "n_cities": n})
    wide = by_city[["delta", "exposed"]].unstack("season")
    change = pd.DataFrame({
        "delta": wide[("delta", "SON")] - wide[("delta", "DJF")],
        "exposed": wide[("exposed", "SON")] - wide[("exposed", "DJF")],
    }).dropna()
    rho, low, high, n = bootstrap_spearman(
        change["exposed"], change["delta"], n_resamples=n_resamples, seed=seed
    )
    rows.append({"scope": "within_city_SON_minus_DJF", "season": "SON-DJF",
                 "response": "delta", "predictor": "exposed",
                 "rho": rho, "ci_low": low, "ci_high": high, "n_cities": n})
    return state, pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True,
                        help="tabelas_physical_v1 canônica (pares congelados)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")

    predictors, _ = load_contrast_domain(args.dataset, args.domain_manifest, args.table_dir)
    domain = _with_extra_columns(load_analysis_domain(args.dataset, args.domain_manifest),
                                 args.dataset)
    relative = relative_from_contrasts(build_city_month_contrasts(domain))
    frame = city_season_frame(relative, contrast_terms(domain), predictors.drop(columns=["delta"]))
    state, mechanism = build_tables(frame, n_resamples=args.n_resamples, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"state": args.out_dir / "tab_surroundings_state.csv",
             "mechanism": args.out_dir / "tab_surroundings_mechanism.csv"}
    for key, table in (("state", state), ("mechanism", mechanism)):
        table.to_csv(paths[key], index=False, lineterminator="\n")
        if table.empty:
            print(f"[WARN] {paths[key].name}: zero linhas")
    meta = {
        "command": "python " + subprocess.list2cmdline(sys.argv),
        "dataset_sha256": sha256_file(args.dataset),
        "domain_manifest_sha256": sha256_file(args.domain_manifest),
        "code_sha256": sha256_file(Path(__file__)),
        "outputs_sha256": {k: sha256_file(p) for k, p in paths.items()},
        "inference_unit": "city (45 paired cities); city-season = mean of city-months",
        "ci": "percentile bootstrap over cities",
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    paths["mechanism"].with_name(paths["mechanism"].name + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(state.round(3).to_string(index=False))
    print(mechanism.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
