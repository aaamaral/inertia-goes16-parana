"""Extrai a transmitância de céu claro mensal do ERA5 por pixel GOES.

Fonte: ``ECMWF/ERA5/HOURLY`` no Google Earth Engine (0,25°). Para cada mês,
somamos as acumulações horárias de ``surface_solar_radiation_downward_clear_sky``
(SSRDC) e ``toa_incident_solar_radiation`` (TISR) e tomamos a razão
``tau = sum(SSRDC) / sum(TISR)``: a fração da insolação no topo que chegaria
à superfície sem nuvens, com vapor d'água e aerossóis do modelo. A razão das
somas mensais é a transmitância média ponderada pela insolação, coerente com
a forma ``S0 * tau * cos(z)`` usada na inversão.

A amostragem usa o centroide de cada pixel GOES (``pixel_lonlat.parquet``),
sem interpolação: cada pixel recebe o valor da célula ERA5 que o contém.
"""

from __future__ import annotations

import os

import argparse
from pathlib import Path

import pandas as pd


COLLECTION = "ECMWF/ERA5/HOURLY"
SSRDC = "surface_solar_radiation_downward_clear_sky"
TISR = "toa_incident_solar_radiation"
BATCH = 2500


def _months(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS"))


def monthly_tau_image(ee, month: pd.Timestamp):
    begin = month.strftime("%Y-%m-%d")
    finish = (month + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    hourly = ee.ImageCollection(COLLECTION).filterDate(begin, finish)
    total = hourly.select([SSRDC, TISR]).sum()
    image = total.select(SSRDC).divide(total.select(TISR)).rename("tau")
    return image, hourly.size()


def extract(points: pd.DataFrame, months: list[pd.Timestamp], project: str):
    import ee

    ee.Initialize(project=project)
    rows = []
    for month in months:
        image, n_hours = monthly_tau_image(ee, month)
        n_hours = int(n_hours.getInfo())
        for start in range(0, len(points), BATCH):
            chunk = points.iloc[start:start + BATCH]
            features = ee.FeatureCollection([
                ee.Feature(
                    ee.Geometry.Point([float(r.lon_calc), float(r.lat_calc)]),
                    {"goes_pixel_id": r.goes_pixel_id},
                )
                for r in chunk.itertuples(index=False)
            ])
            sampled = image.reduceRegions(
                collection=features,
                reducer=ee.Reducer.first(),
                scale=27830,
            ).getInfo()["features"]
            for feature in sampled:
                props = feature["properties"]
                rows.append({
                    "goes_pixel_id": props["goes_pixel_id"],
                    "year": month.year,
                    "month": month.month,
                    "tau_era5_clearsky": props.get("first"),
                    "n_hours": n_hours,
                })
        print(f"[OK] {month:%Y-%m}: horas={n_hours}", flush=True)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", default="2021-10-01")
    parser.add_argument("--end", default="2024-12-01")
    parser.add_argument(
        "--project", required=True,
        help="Google Cloud project registered for Earth Engine",
    )
    args = parser.parse_args(argv)

    points = pd.read_parquet(args.pixels)
    result = extract(points, _months(args.start, args.end), args.project)
    if result["tau_era5_clearsky"].isna().any():
        raise ValueError("pixels sem valor ERA5")
    if not result["tau_era5_clearsky"].between(0, 1).all():
        raise ValueError("tau fora de [0, 1]")
    if result.duplicated(["goes_pixel_id", "year", "month"]).any():
        raise ValueError("chaves duplicadas")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.out, index=False)
    print(f"[DONE] {args.out}: {len(result)} linhas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
