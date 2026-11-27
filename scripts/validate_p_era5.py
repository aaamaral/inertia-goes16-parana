"""Evidência convergente indireta entre P físico e umidade ERA5-Land.

O universo físico aprovado é agregado primeiro à unidade cidade-mês (mediana de
P entre pixels). A umidade diária ERA5-Land é agregada à mesma unidade por
média. O componente espacial usa médias entre meses por cidade; os componentes
global, temporal, sazonal e dose-resposta usam cidade-mês. Essa comparação não
é validação direta de P e nunca recebe o rótulo ``validated``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    from .paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        load_analysis_domain,
        sha256_file,
    )
except ImportError:
    from paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        load_analysis_domain,
        sha256_file,
    )


BASE = Path(__file__).resolve().parent.parent
BANCO = Path(
    os.environ.get(
        "INERTIA_BANCO_DIR",
        "banco",
    )
)
TAB = Path(os.environ.get("INERTIA_TAB_DIR", BASE / "tabelas"))
DEFAULT_DATASET = Path(
    os.environ.get(
        "INERTIA_DATASET",
        BASE / "dados" / "dataset_modelagem_physical_v1.parquet",
    )
)
DEFAULT_ERA5 = Path(
    os.environ.get(
        "INERTIA_ERA5_DATASET",
        BANCO / "tematico" / "era5_land_daily.parquet",
    )
)
SEASONS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}
ERA5_REQUIRED_COLUMNS = [
    "component",
    "season",
    "dose_bin",
    "estimate",
    "n",
    "n_cities",
    "statistic",
    "aggregation_unit",
    "evidence_type",
    "status",
    "unit",
]
OUTPUT_NAME = "tab_era5_validation.csv"
EVIDENCE_TYPE = "indirect_convergent"
UNIT_AGGREGATION = {
    "physical": "median P across approved pixels per city-month",
    "era5": "mean daily soil_water_layer1 per city-month",
    "spatial": "mean across matched months per city",
    "global_temporal_season_dose": "city-month",
}


def _rho(a: pd.Series, b: pd.Series) -> float:
    x = pd.to_numeric(a, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    y = pd.to_numeric(b, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2 or np.ptp(x[finite]) == 0 or np.ptp(y[finite]) == 0:
        return np.nan
    return float(stats.spearmanr(x[finite], y[finite]).statistic)


def _correlation_record(
    component: str,
    frame: pd.DataFrame,
    *,
    season: str = "ALL",
    aggregation_unit: str = "city-month",
) -> dict:
    estimate = _rho(frame["P"], frame["sm"])
    return {
        "component": component,
        "season": season,
        "dose_bin": "not_applicable",
        "estimate": estimate,
        "n": len(frame),
        "n_cities": int(frame["city_id"].nunique()),
        "statistic": "spearman_rho",
        "aggregation_unit": aggregation_unit,
        "evidence_type": EVIDENCE_TYPE,
        "status": (
            "convergent"
            if np.isfinite(estimate) and estimate > 0.0
            else "not_convergent"
            if np.isfinite(estimate)
            else "insufficient_data"
        ),
        "unit": "dimensionless",
    }


def build_era5_validation(
    physical_domain: pd.DataFrame,
    era5_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Constrói correlações e dose-resposta no universo cidade-mês pareado."""
    physical_required = ["city_id", "year", "month", "P"]
    era_required = ["city_id", "date", "soil_water_layer1"]
    missing_physical = [
        column
        for column in physical_required
        if column not in physical_domain.columns
    ]
    missing_era = [
        column for column in era_required if column not in era5_daily.columns
    ]
    if missing_physical:
        raise ValueError(
            f"domínio físico sem colunas obrigatórias: {missing_physical}"
        )
    if missing_era:
        raise ValueError(f"ERA5 sem colunas obrigatórias: {missing_era}")
    if physical_domain.empty or era5_daily.empty:
        return pd.DataFrame(columns=ERA5_REQUIRED_COLUMNS)

    physical = physical_domain.copy()
    physical["P"] = pd.to_numeric(physical["P"], errors="coerce")
    physical = physical.loc[
        physical["city_id"].notna()
        & np.isfinite(physical["P"])
        & pd.to_numeric(physical["year"], errors="coerce").notna()
        & pd.to_numeric(physical["month"], errors="coerce").between(1, 12)
    ]
    pm = (
        physical.groupby(["city_id", "year", "month"], as_index=False)
        .agg(P=("P", "median"))
    )

    era = era5_daily.copy()
    era["date"] = pd.to_datetime(era["date"], errors="coerce")
    era["soil_water_layer1"] = pd.to_numeric(
        era["soil_water_layer1"], errors="coerce"
    )
    era = era.loc[
        era["city_id"].notna()
        & era["date"].notna()
        & np.isfinite(era["soil_water_layer1"])
    ].copy()
    era["year"] = era["date"].dt.year
    era["month"] = era["date"].dt.month
    sm = (
        era.groupby(["city_id", "year", "month"], as_index=False)
        .agg(sm=("soil_water_layer1", "mean"))
    )
    matched = pm.merge(
        sm,
        on=["city_id", "year", "month"],
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["P", "sm"])
    if matched.empty:
        return pd.DataFrame(columns=ERA5_REQUIRED_COLUMNS)

    rows = [_correlation_record("global", matched)]
    spatial = (
        matched.groupby("city_id", as_index=False)
        .agg(P=("P", "mean"), sm=("sm", "mean"))
    )
    rows.append(
        _correlation_record(
            "spatial_between_cities",
            spatial,
            aggregation_unit="city",
        )
    )
    temporal = matched.copy()
    temporal["P"] -= temporal.groupby("city_id")["P"].transform("mean")
    temporal["sm"] -= temporal.groupby("city_id")["sm"].transform("mean")
    rows.append(_correlation_record("temporal_within_city", temporal))
    for season, months in SEASONS.items():
        rows.append(
            _correlation_record(
                "season",
                matched.loc[matched["month"].isin(months)],
                season=season,
            )
        )

    ranked = matched["sm"].rank(method="first")
    n_bins = min(4, len(matched))
    bin_codes = pd.qcut(ranked, n_bins, labels=False)
    dose = matched.assign(_dose=bin_codes)
    for code, group in dose.groupby("_dose", observed=True):
        rows.append(
            {
                "component": "dose_response",
                "season": "ALL",
                "dose_bin": f"Q{int(code) + 1}",
                "estimate": float(group["P"].median()),
                "n": len(group),
                "n_cities": int(group["city_id"].nunique()),
                "statistic": "median_P",
                "aggregation_unit": "city-month",
                "evidence_type": EVIDENCE_TYPE,
                "status": "descriptive",
                "unit": "P",
            }
        )
    return pd.DataFrame(rows, columns=ERA5_REQUIRED_COLUMNS)


def _warn_if_empty(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        print(f"[WARN] {path.name}: zero pixels válidos")


def write_era5_validation(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    era5_path: Path = DEFAULT_ERA5,
    command: str,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Grava somente em tabelas_physical_v1, com hash e overwrite explícito."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
    era5_path = Path(era5_path)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    domain = load_analysis_domain(
        dataset_path,
        domain_manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    era = pd.read_parquet(
        era5_path,
        columns=["city_id", "date", "soil_water_layer1"],
    )
    output = build_era5_validation(domain, era)
    out_path = table_dir / OUTPUT_NAME
    payload = _csv_bytes(output, out_path, ERA5_REQUIRED_COLUMNS)
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "era5_sha256": sha256_file(era5_path),
        "code_sha256": sha256_file(Path(__file__)),
        "command": command,
        "evidence_type": EVIDENCE_TYPE,
        "unit_aggregation": UNIT_AGGREGATION,
    }
    state, stored = _existing_state(out_path, payload, provenance)
    if state == "divergent" and not overwrite_physical_v1:
        raise FileExistsError(
            f"{OUTPUT_NAME} divergente já existe; use "
            "--overwrite-physical-v1 para substituir"
        )
    if state == "identical":
        return output, stored
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    metadata = {
        **provenance,
        "timestamp_utc": timestamp,
        "output_sha256": _sha256_bytes(payload),
    }
    _transactional_replace(
        {
            out_path: payload,
            _sidecar_path(out_path): _json_bytes(metadata),
        }
    )
    _warn_if_empty(output, out_path)
    return output, metadata


def read_era5_validation(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
    era5_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Lê a tabela após verificar schema, chaves, sidecar e hashes."""
    path = Path(table_dir) / OUTPUT_NAME
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("output_sha256") != sha256_file(path):
        raise ValueError("hash da tabela ERA5 divergente")
    checks = (
        ("dataset_sha256", dataset_path, "dataset"),
        ("domain_manifest_sha256", domain_manifest_path, "manifesto de domínio"),
        ("era5_sha256", era5_path, "dataset ERA5"),
    )
    for key, supplied_path, label in checks:
        if (
            supplied_path is not None
            and metadata.get(key) != sha256_file(Path(supplied_path))
        ):
            raise ValueError(f"hash do {label} divergente")
    output = pd.read_csv(path)
    if list(output.columns) != ERA5_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela ERA5 divergente")
    keys = ["component", "season", "dose_bin"]
    if output[keys].isna().any().any():
        raise ValueError("tabela ERA5 contém chaves nulas")
    if output.duplicated(keys).any():
        raise ValueError("tabela ERA5 contém chaves duplicadas")
    if not output["evidence_type"].eq(EVIDENCE_TYPE).all():
        raise ValueError("evidence_type ERA5 divergente")
    return output, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--domain-manifest",
        type=Path,
        default=TAB / "inversion_domain_manifest.csv",
    )
    parser.add_argument("--table-dir", type=Path, default=TAB)
    parser.add_argument("--era5-dataset", type=Path, default=DEFAULT_ERA5)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help="substitui output divergente somente em tabelas_physical_v1",
    )
    args = parser.parse_args(argv)
    command = "python " + subprocess.list2cmdline(sys.argv)
    print(f"[INFO] dataset source: {args.dataset}")
    output, metadata = write_era5_validation(
        args.dataset,
        args.domain_manifest,
        args.table_dir,
        era5_path=args.era5_dataset,
        command=command,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in output.itertuples(index=False):
        print(
            f"[RESULT] component={row.component}; season={row.season}; "
            f"dose_bin={row.dose_bin}; estimate={row.estimate:.6g}; "
            f"n={row.n}; n_cities={row.n_cities}; "
            f"aggregation_unit={row.aggregation_unit}; status={row.status}; "
            f"evidence_type={row.evidence_type}"
        )
    print(
        f"[OK] {OUTPUT_NAME}: {len(output)} linhas; "
        f"evidence_type={metadata['evidence_type']}; "
        f"dataset_sha256={metadata['dataset_sha256']}; "
        f"domain_manifest_sha256={metadata['domain_manifest_sha256']}; "
        f"era5_sha256={metadata['era5_sha256']}; "
        f"code_sha256={metadata['code_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
