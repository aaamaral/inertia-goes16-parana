"""Sensibilidade da inferência pareada a uma transmitância mensal observada.

O baseline usa tau0 = 0,75 constante. O cenário principal usa a transmitância
de céu claro do ERA5 por pixel GOES e mês, ``sum(SSRDC)/sum(TISR)``, extraída
por ``extract_era5_clearsky_tau.py``. Como verificação independente, tau
varia por cidade-ano-mês e é
estimado pela envoltória de céu claro do índice de claridade diário do
ERA5-Land: ``Kt = SSRD / Ra``, com ``Ra`` a insolação diária no topo da
atmosfera (FAO-56, Eq. 21). Em cada cidade-ano-mês, tau é um quantil alto de
``Kt`` (p95 no cenário principal; p90 e máximo como alternativas), pois a LST
analisada é de céu claro e os dias nublados não pertencem ao mesmo regime.

Como P é linear em tau (``thermal_inertia.py``), cada pixel-mês é reescalado
por ``tau_cidade_mes / tau0``. Os contrastes pareados e o bootstrap BCa são
então refeitos com o mesmo código, sementes e reamostragens do baseline.
A ERA5-Land é amostrada na célula do centroide urbano, de modo que tau é
comum a todos os pixels da cidade no mês: o cenário testa a componente
sazonal e regional da transmitância, não sua variação intramunicipal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from paired_contrasts import (
    build_city_month_contrasts,
    infer_primary_seasonal,
    load_analysis_domain,
    sha256_file,
)


TAU0 = 0.75
GSC_MJ_M2_MIN = 0.0820
QUANTILES = {"p95": 0.95, "p90": 0.90, "max": 1.0}
CLEARSKY_VARIANT = "era5_clearsky"
CLEARSKY_COLUMN = "tau_era5_clearsky"
CITY_KEYS = ["city_id", "year", "month"]
PIXEL_KEYS = ["goes_pixel_id", "year", "month"]
PRIMARY_VARIANT = CLEARSKY_VARIANT
ESTIMATOR = "primary_equal_city_mean"
OUTPUT_NAME = "tab_transmittance_monthly_era5.csv"
TAU_OUTPUT_NAME = "tab_transmittance_monthly_era5_tau.csv"
SEASON_BY_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}
ERA5_COLUMNS = [
    "city_id", "sample_lat", "date", "year", "month", "solar_radiation_mj_m2",
]
OUTPUT_COLUMNS = [
    "variant", "contrast", "season", "tau_median", "tau_q25", "tau_q75",
    "estimate", "ci_low", "ci_high", "baseline_estimate", "n_cities",
    "n_pairs", "gate_status", "gate_reasons",
]


def toa_daily_insolation(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Insolação diária no topo da atmosfera, MJ m-2 dia-1 (FAO-56, Eq. 21)."""
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    doy = np.asarray(doy, dtype=float)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    dec = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0))
    return (
        24.0 * 60.0 / np.pi * GSC_MJ_M2_MIN * dr
        * (ws * np.sin(phi) * np.sin(dec)
           + np.cos(phi) * np.cos(dec) * np.sin(ws))
    )


def monthly_clear_sky_tau(era5_daily: pd.DataFrame) -> pd.DataFrame:
    """Tau de céu claro por cidade-ano-mês para cada variante de quantil."""
    missing = [c for c in ERA5_COLUMNS if c not in era5_daily.columns]
    if missing:
        raise ValueError(f"ERA5 sem colunas obrigatórias: {missing}")
    era = era5_daily[ERA5_COLUMNS].dropna().copy()
    doy = pd.to_datetime(era["date"]).dt.dayofyear.to_numpy()
    ra = toa_daily_insolation(era["sample_lat"].to_numpy(), doy)
    if not (ra > 0).all():
        raise ValueError("insolação no topo não positiva")
    era["kt"] = era["solar_radiation_mj_m2"].to_numpy() / ra
    grouped = era.groupby(["city_id", "year", "month"])["kt"]
    tau = pd.DataFrame(
        {name: grouped.quantile(q) for name, q in QUANTILES.items()}
    )
    tau["n_days"] = grouped.size()
    tau = tau.reset_index()
    values = tau[list(QUANTILES)].to_numpy()
    if not (np.isfinite(values).all() and (values > 0).all()
            and (values < 1).all()):
        raise ValueError("tau fora de (0, 1)")
    return tau


def attach_tau(
    domain: pd.DataFrame,
    tau: pd.DataFrame,
    column: str,
    keys: list[str] = CITY_KEYS,
) -> pd.Series:
    """Tau alinhado às linhas do domínio; falha se faltar algum valor."""
    if tau.duplicated(keys).any():
        raise ValueError("tabela de tau com chaves duplicadas")
    merged = domain[keys].merge(
        tau[[*keys, column]], on=keys, how="left", validate="many_to_one"
    )
    if merged[column].isna().any():
        n = int(merged[column].isna().sum())
        raise ValueError(f"{n} pixels-mês sem tau ERA5")
    values = merged[column].to_numpy(dtype=float)
    if not ((values > 0) & (values < 1)).all():
        raise ValueError("tau fora de (0, 1)")
    return pd.Series(values, index=domain.index, name="tau")


def rescale_domain(
    domain: pd.DataFrame,
    tau: pd.DataFrame,
    column: str,
    keys: list[str] = CITY_KEYS,
    tau0: float = TAU0,
) -> pd.DataFrame:
    """Reescala P pela razão tau/tau0; falha se faltar tau em algum mês."""
    scaled = domain.copy()
    scaled["P"] = scaled["P"] * attach_tau(domain, tau, column, keys) / tau0
    return scaled


def _tau_by_season(domain, tau, column, keys):
    cells = domain[keys].copy()
    cells["tau"] = attach_tau(domain, tau, column, keys)
    cells = cells.drop_duplicates(keys)
    cells["season"] = cells["month"].map(SEASON_BY_MONTH)
    return cells.groupby("season")["tau"].quantile([0.25, 0.5, 0.75])


def build_monthly_transmittance_sensitivity(
    domain: pd.DataFrame,
    tau: pd.DataFrame,
    clearsky: pd.DataFrame | None = None,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    baseline_s, baseline_d = infer_primary_seasonal(
        build_city_month_contrasts(domain), n_resamples=n_resamples, seed=seed
    )
    baseline = {
        **baseline_s.loc[baseline_s["estimator"].eq(ESTIMATOR)]
        .set_index("season")["estimate"].to_dict(),
        "SON-DJF": float(
            baseline_d.loc[baseline_d["estimator"].eq(ESTIMATOR), "estimate"]
            .iloc[0]
        ),
    }
    sources = []
    if clearsky is not None:
        sources.append((CLEARSKY_VARIANT, clearsky, CLEARSKY_COLUMN, PIXEL_KEYS))
    sources.extend((name, tau, name, CITY_KEYS) for name in QUANTILES)
    rows = []
    for variant, table, column, keys in sources:
        scaled = rescale_domain(domain, table, column, keys)
        seasonal, difference = infer_primary_seasonal(
            build_city_month_contrasts(scaled),
            n_resamples=n_resamples,
            seed=seed,
        )
        stats = _tau_by_season(domain, table, column, keys)
        seasonal = seasonal.loc[seasonal["estimator"].eq(ESTIMATOR)]
        difference = difference.loc[difference["estimator"].eq(ESTIMATOR)]
        for row in seasonal.to_dict("records"):
            season = row["season"]
            rows.append({
                "variant": variant,
                "contrast": "urban-minus-surroundings",
                "season": season,
                "tau_median": stats[(season, 0.5)],
                "tau_q25": stats[(season, 0.25)],
                "tau_q75": stats[(season, 0.75)],
                "baseline_estimate": baseline[season],
                **{k: row[k] for k in OUTPUT_COLUMNS if k in row},
            })
        for row in difference.to_dict("records"):
            rows.append({
                "variant": variant,
                "contrast": "SON-DJF",
                "season": "SON-DJF",
                "tau_median": np.nan,
                "tau_q25": np.nan,
                "tau_q75": np.nan,
                "baseline_estimate": baseline["SON-DJF"],
                **{k: row[k] for k in OUTPUT_COLUMNS if k in row
                   and k != "season"},
            })
    return pd.DataFrame(rows)[OUTPUT_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--era5", type=Path, required=True)
    parser.add_argument("--clearsky", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)

    domain = load_analysis_domain(args.dataset, args.domain_manifest)
    years = sorted(domain["year"].unique())
    era = pd.read_parquet(
        args.era5,
        columns=ERA5_COLUMNS,
        filters=[("year", ">=", int(years[0])), ("year", "<=", int(years[-1]))],
    )
    tau = monthly_clear_sky_tau(era)
    clearsky = pd.read_parquet(args.clearsky)
    result = build_monthly_transmittance_sensitivity(
        domain, tau, clearsky, n_resamples=args.n_resamples, seed=args.seed
    )
    args.table_dir.mkdir(parents=True, exist_ok=True)
    out = args.table_dir / OUTPUT_NAME
    tau_out = args.table_dir / TAU_OUTPUT_NAME
    result.to_csv(out, index=False, lineterminator="\n")
    tau.to_csv(tau_out, index=False, lineterminator="\n")
    meta = {
        "dataset_sha256": sha256_file(args.dataset),
        "domain_manifest_sha256": sha256_file(args.domain_manifest),
        "era5_sha256": sha256_file(args.era5),
        "clearsky_sha256": sha256_file(args.clearsky),
        "code_sha256": sha256_file(Path(__file__)),
        "output_sha256": sha256_file(out),
        "tau_output_sha256": sha256_file(tau_out),
        "tau0": TAU0,
        "variants": QUANTILES,
        "primary_variant": PRIMARY_VARIANT,
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "unit": "J m-2 K-1 s-1/2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_name(f"{out.name}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
