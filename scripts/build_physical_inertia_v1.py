"""Constrói o produto versionado de inércia física Liu/Xue.

O arquivo de saída é novo; os parquets históricos não são sobrescritos.
"""

from __future__ import annotations

import os

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import (
    ANOS,
    MIN_N_OBS,
    MIN_STORE_HOURS,
    monthly_solar_geometry,
    utc_to_local,
)
from physical_inertia_schema import PHYSICAL_REQUIRED_COLS
from physical_inertia_schema import make_physical_record
from thermal_inertia import (
    fit_got01,
    liuxue_from_got01_fit,
    thermal_inertia,
)


def fit_physical_group(
    group,
    *,
    albedo: float,
    lat: float,
    lon: float,
    doy: int,
    sunrise_clock: float,
    day_length: float,
    s1: float,
) -> dict:
    """Ajusta um pixel-mês e devolve o registro físico rastreável."""
    fit = fit_got01(
        group["hour_local"].to_numpy(dtype=float),
        group["lst_mean"].to_numpy(dtype=float),
        omega=day_length,
        sunrise=sunrise_clock,
    )
    if not fit["converged"]:
        nan_physical = {
            name: float("nan")
            for name in (
                "t_min_clock",
                "t_max_clock",
                "t_min_solar",
                "t_max_solar",
                "temperature_min_fit",
                "temperature_max_fit",
                "delta_t_fit",
                "P_physical",
            )
        }
        return {
            **fit,
            **make_physical_record(nan_physical, float("nan")),
            "S1": float(s1) if np.isfinite(s1) else float("nan"),
        }
    physical = liuxue_from_got01_fit(
        albedo=albedo,
        lat_deg=lat,
        lon_deg=lon,
        doy=doy,
        sunrise_clock=sunrise_clock,
        T0=fit["T0"],
        Ta=fit["Ta"],
        tm=fit["tm"],
        ts=fit["ts"],
        dT=fit["dT"],
        omega=day_length,
    )
    p_legacy = thermal_inertia(albedo, fit["Ta"], s1)
    return {
        **fit,
        **make_physical_record(physical, p_legacy),
        "S1": float(s1) if np.isfinite(s1) else float("nan"),
    }


KEYS = ["city_id", "goes_pixel_id", "year", "month"]
BASE_OUTPUT_COLS = [
    *KEYS,
    "season",
    "strata",
    "pct_urbano",
    "pct_periurbano",
    "n_valid_hours",
    "lat",
    "lon",
    "doy",
    "sunrise_solar",
    "sunset_solar",
    "sunrise_clock",
    "sunset_clock",
    "day_length",
    "S1",
    "albedo_abi",
    "albedo_abi_n_obs",
    "albedo_abi_n_hours",
    "T0",
    "Ta",
    "tm",
    "ts",
    "dT",
    "k",
    "dtc_r2",
    "dtc_rmse",
    "converged",
]
OUTPUT_COLS = BASE_OUTPUT_COLS + PHYSICAL_REQUIRED_COLS


def _parquet_has_cols(path: Path, columns: list[str]) -> bool:
    """Skip verifica somente presença das colunas obrigatórias."""
    import pyarrow.parquet as pq

    try:
        return set(columns).issubset(
            pq.ParquetFile(path).schema_arrow.names
        )
    except Exception:
        return False


def build_physical_product(
    output_path: Path,
    lst_hourly_path: Path,
    abi_metadata_path: Path,
) -> pd.DataFrame:
    """Reajusta o GOT01 e grava um produto novo com P físico e legado."""
    if output_path.exists() and _parquet_has_cols(output_path, OUTPUT_COLS):
        print(
            f"[SKIP] {output_path.name} já existe com as colunas "
            "obrigatórias — não reprocessado."
        )
        return pd.read_parquet(output_path)

    metadata_cols = [
        *KEYS,
        "season",
        "strata",
        "pct_urbano",
        "pct_periurbano",
        "lat",
        "lon",
        "albedo_abi",
        "albedo_abi_n_obs",
        "albedo_abi_n_hours",
    ]
    metadata = pd.read_parquet(abi_metadata_path, columns=metadata_cols)
    metadata = metadata[
        metadata["albedo_abi"].between(0.0, 1.0, inclusive="neither")
        & np.isfinite(metadata["lat"])
        & np.isfinite(metadata["lon"])
    ].copy()
    lookup = metadata.set_index(KEYS, verify_integrity=True)
    hourly_cols = [*KEYS, "hour_utc", "lst_mean", "lst_n_obs"]
    records = []

    for year in ANOS:
        hourly = pd.read_parquet(
            lst_hourly_path,
            columns=hourly_cols,
            filters=[("year", "==", year)],
        )
        # LST já está em Celsius. Fill values e valores não físicos são
        # removidos antes do ajuste; DQF isoladamente não é aceito como QC.
        hourly = hourly[
            hourly["lst_mean"].between(0.0, 70.0)
            & np.isfinite(hourly["lst_mean"])
            & (hourly["lst_n_obs"] >= MIN_N_OBS)
        ].copy()
        hourly["hour_local"] = (
            hourly["hour_utc"].astype(int).map(utc_to_local)
        )
        n_year = 0
        for key, group in hourly.groupby(KEYS, sort=False):
            if key not in lookup.index:
                continue
            group = (
                group.sort_values("hour_local")
                .drop_duplicates("hour_local")
            )
            if len(group) < MIN_STORE_HOURS:
                continue
            meta = lookup.loc[key]
            geo = monthly_solar_geometry(
                meta["lat"], meta["lon"], int(year), int(key[3])
            )
            fitted = fit_physical_group(
                group,
                albedo=float(meta["albedo_abi"]),
                lat=float(meta["lat"]),
                lon=float(meta["lon"]),
                doy=geo["doy"],
                sunrise_clock=geo["sunrise_clock"],
                day_length=geo["day_length"],
                s1=geo["S1"],
            )
            record = dict(zip(KEYS, key))
            record.update(meta.to_dict())
            record.update(
                n_valid_hours=int(len(group)),
                doy=geo["doy"],
                sunrise_solar=geo["sunrise_solar"],
                sunset_solar=geo["sunset_solar"],
                sunrise_clock=geo["sunrise_clock"],
                sunset_clock=geo["sunset_clock"],
                day_length=geo["day_length"],
                dtc_r2=fitted.pop("r2"),
                dtc_rmse=fitted.pop("rmse"),
                **fitted,
            )
            records.append(record)
            n_year += 1
        print(f"[INFO] {year}: {n_year} pixel-meses processados", flush=True)

    output = pd.DataFrame(records)
    if output.empty:
        print(f"[WARN] {output_path.name}: zero pixels válidos")
        output = pd.DataFrame(columns=OUTPUT_COLS)
    else:
        for column in OUTPUT_COLS:
            if column not in output:
                output[column] = np.nan
        output = output[OUTPUT_COLS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_path, index=False)
    print(f"[OK] {output_path.name}: {len(output)} linhas")
    return output


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    bank = Path(os.environ.get("INERTIA_BANCO_DIR", "banco"))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=base / "dados" / "dtc_pixel_mes_physical_v1.parquet",
    )
    parser.add_argument(
        "--lst-hourly",
        type=Path,
        default=bank / "tematico" / "goes_lst_hourly.parquet",
    )
    parser.add_argument(
        "--abi-metadata",
        type=Path,
        default=base / "dados" / "dtc_pixel_mes_abi.parquet",
    )
    args = parser.parse_args()
    build_physical_product(args.output, args.lst_hourly, args.abi_metadata)
