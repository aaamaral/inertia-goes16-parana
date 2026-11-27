"""Representatividade das cidades com contraste urbano-entorno pareado."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

try:
    from . import paired_contrasts
except ImportError:
    import paired_contrasts


DESCRIPTIVE_COLUMNS = [
    "pct_urbano",
    "pct_periurbano",
    "frac_urbano",
    "frac_floresta",
    "frac_agropecuaria",
    "frac_agua",
    "frac_natural",
    "frac_outros",
    "pct_argilosa",
    "pct_arenosa_media",
    "optram",
]
CITY_COUNT_COLUMNS = [
    "n_pixel_month_rows",
    "n_unique_pixels",
    "n_observed_months",
    "n_paired_city_months",
]
CITY_MAX_COLUMNS = [
    "max_pct_urbano",
    "max_frac_urbano",
]
CITY_SUMMARY_COLUMNS = [
    *CITY_COUNT_COLUMNS,
    *CITY_MAX_COLUMNS,
    *[f"median_{column}" for column in DESCRIPTIVE_COLUMNS],
]
VARIABLE_LABELS = {
    "n_pixel_month_rows": "Linhas pixel-mês no domínio físico",
    "n_unique_pixels": "Pixels GOES únicos",
    "n_observed_months": "Meses observados",
    "n_paired_city_months": "Meses-cidade pareados urbano-entorno",
    "max_pct_urbano": "Máximo percentual urbano no pixel",
    "max_frac_urbano": "Máxima fração urbana",
    "median_pct_urbano": "Percentual urbano no pixel",
    "median_pct_periurbano": "Percentual periurbano no pixel",
    "median_frac_urbano": "Fração urbana",
    "median_frac_floresta": "Fração florestal",
    "median_frac_agropecuaria": "Fração agropecuária",
    "median_frac_agua": "Fração de água",
    "median_frac_natural": "Fração natural",
    "median_frac_outros": "Fração de outros usos",
    "median_pct_argilosa": "Solo argiloso",
    "median_pct_arenosa_media": "Solo arenoso médio",
    "median_optram": "OPTRAM",
}
VARIABLE_UNITS = {
    "n_pixel_month_rows": "count",
    "n_unique_pixels": "count",
    "n_observed_months": "count",
    "n_paired_city_months": "count",
    "max_pct_urbano": "%",
    "max_frac_urbano": "fraction",
    "median_pct_urbano": "%",
    "median_pct_periurbano": "%",
    "median_frac_urbano": "fraction",
    "median_frac_floresta": "fraction",
    "median_frac_agropecuaria": "fraction",
    "median_frac_agua": "fraction",
    "median_frac_natural": "fraction",
    "median_frac_outros": "fraction",
    "median_pct_argilosa": "%",
    "median_pct_arenosa_media": "%",
    "median_optram": "unitless",
}
OUTPUT_COLUMNS = [
    "variable",
    "label",
    "unit",
    "paired_median",
    "paired_q1",
    "paired_q3",
    "other_median",
    "other_q1",
    "other_q3",
    "paired_minus_other_median",
    "n_cities_paired",
    "n_cities_other",
    "n_cities_total",
    "paired_city_fraction",
]


def load_representativeness_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    *,
    expected_manifest_sha256: str = (
        paired_contrasts.FROZEN_DOMAIN_MANIFEST_SHA256
    ),
) -> pd.DataFrame:
    """Carrega o domínio físico congelado com atributos descritivos."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    actual_hash = paired_contrasts.sha256_file(domain_manifest_path)
    if actual_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            "hash do manifesto de domínio divergente: "
            f"esperado={expected_manifest_sha256}; observado={actual_hash}"
        )

    manifest = pd.read_csv(domain_manifest_path)
    paired_contrasts._require_columns(
        manifest,
        paired_contrasts.MANIFEST_REQUIRED_COLUMNS,
        "manifesto de domínio",
    )
    paired_contrasts._reject_duplicate_keys(
        manifest, "manifesto de domínio"
    )
    if not pd.api.types.is_bool_dtype(manifest["domain_valid"]):
        raise ValueError("domain_valid deve ser booleano")

    columns = [
        *paired_contrasts.DATASET_REQUIRED_COLUMNS,
        *DESCRIPTIVE_COLUMNS,
    ]
    dataset = pd.read_parquet(dataset_path, columns=columns)
    paired_contrasts._reject_duplicate_keys(dataset, "dataset analítico")
    valid_keys = manifest.loc[
        manifest["domain_valid"], paired_contrasts.KEY_COLUMNS
    ]
    domain = dataset.merge(
        valid_keys,
        on=paired_contrasts.KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    quality = (
        pd.to_numeric(domain["n_valid_hours"], errors="coerce").ge(18)
        & pd.to_numeric(domain["dtc_r2"], errors="coerce").ge(0.95)
    )
    domain = domain.loc[quality].reset_index(drop=True)
    for column in DESCRIPTIVE_COLUMNS:
        numeric = pd.to_numeric(domain[column], errors="coerce")
        invalid = numeric.notna() & ~np.isfinite(numeric)
        if invalid.any():
            raise ValueError(f"{column} contém valores não finitos")
        domain[column] = numeric
    return domain


def build_city_representativeness_frame(domain: pd.DataFrame) -> pd.DataFrame:
    """Agrega atributos por cidade e marca cidades com pares válidos."""
    paired_contrasts._require_columns(
        domain,
        [
            *paired_contrasts.DATASET_REQUIRED_COLUMNS,
            *DESCRIPTIVE_COLUMNS,
        ],
        "domínio de representatividade",
    )
    contrasts = paired_contrasts.build_city_month_contrasts(domain)
    paired_counts = contrasts.groupby("city_id").size()
    city_groups = domain.groupby("city_id", sort=True)
    city_frame = city_groups.agg(
        n_pixel_month_rows=("goes_pixel_id", "size"),
        n_unique_pixels=("goes_pixel_id", "nunique"),
        n_observed_months=("month", "nunique"),
        **{
            f"median_{column}": (column, "median")
            for column in DESCRIPTIVE_COLUMNS
        },
        max_pct_urbano=("pct_urbano", "max"),
        max_frac_urbano=("frac_urbano", "max"),
    ).reset_index()
    city_frame["n_paired_city_months"] = (
        city_frame["city_id"].map(paired_counts).fillna(0).astype(int)
    )
    city_frame["is_paired_sample"] = city_frame[
        "n_paired_city_months"
    ].gt(0)
    city_frame["sample_group"] = np.where(
        city_frame["is_paired_sample"], "paired", "other"
    )
    ordered = [
        "city_id",
        "sample_group",
        "is_paired_sample",
        *CITY_COUNT_COLUMNS,
        *CITY_MAX_COLUMNS,
        *[f"median_{column}" for column in DESCRIPTIVE_COLUMNS],
    ]
    return city_frame[ordered]


def _quartiles(values: pd.Series) -> tuple[float, float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return (float("nan"), float("nan"), float("nan"))
    return tuple(float(v) for v in numeric.quantile([0.25, 0.5, 0.75]))


def build_representativeness_summary(
    city_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Resume cidades pareadas e demais cidades no nível municipal."""
    paired_contrasts._require_columns(
        city_frame,
        [
            "city_id",
            "sample_group",
            "is_paired_sample",
            *CITY_SUMMARY_COLUMNS,
        ],
        "quadro municipal de representatividade",
    )
    paired = city_frame.loc[city_frame["is_paired_sample"]]
    other = city_frame.loc[~city_frame["is_paired_sample"]]
    n_paired = int(len(paired))
    n_other = int(len(other))
    n_total = int(len(city_frame))
    records = []
    for variable in CITY_SUMMARY_COLUMNS:
        p_q1, p_med, p_q3 = _quartiles(paired[variable])
        o_q1, o_med, o_q3 = _quartiles(other[variable])
        records.append(
            {
                "variable": variable,
                "label": VARIABLE_LABELS[variable],
                "unit": VARIABLE_UNITS[variable],
                "paired_median": p_med,
                "paired_q1": p_q1,
                "paired_q3": p_q3,
                "other_median": o_med,
                "other_q1": o_q1,
                "other_q3": o_q3,
                "paired_minus_other_median": p_med - o_med,
                "n_cities_paired": n_paired,
                "n_cities_other": n_other,
                "n_cities_total": n_total,
                "paired_city_fraction": (
                    float(n_paired) / float(n_total) if n_total else np.nan
                ),
            }
        )
    return pd.DataFrame(records, columns=OUTPUT_COLUMNS)


def write_representativeness(
    summary: pd.DataFrame,
    output_path: Path,
    *,
    dataset_path: Path,
    domain_manifest_path: Path,
    command: str,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Grava a tabela suplementar com proveniência atômica."""
    output_path = Path(output_path)
    if summary.empty:
        print(f"[WARN] {output_path.name}: zero pixels válidos")
        raise ValueError("saída de representatividade vazia")
    content = paired_contrasts._csv_bytes(
        summary, output_path, OUTPUT_COLUMNS
    )
    provenance = {
        "command": command,
        "dataset_sha256": paired_contrasts.sha256_file(dataset_path),
        "domain_manifest_sha256": paired_contrasts.sha256_file(
            domain_manifest_path
        ),
        "script_sha256": paired_contrasts.sha256_file(Path(__file__)),
        "city_level_aggregation": True,
        "uses_external_enrichment": False,
        "response_variables_used": [],
    }
    state, stored = paired_contrasts._existing_state(
        output_path, content, provenance
    )
    if state == "identical":
        return summary, stored
    if state == "divergent" and not overwrite_physical_v1:
        raise FileExistsError(
            f"{output_path.name} existente diverge e não foi alterado"
        )
    metadata = {
        **provenance,
        "output_sha256": hashlib.sha256(content).hexdigest(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        ),
    }
    paired_contrasts._transactional_replace(
        {
            output_path: content,
            paired_contrasts._sidecar_path(output_path): (
                paired_contrasts._json_bytes(metadata)
            ),
        }
    )
    return summary, metadata


def read_representativeness(output_path: Path) -> pd.DataFrame:
    """Lê a tabela somente se schema e hash do sidecar forem válidos."""
    output_path = Path(output_path)
    metadata = json.loads(
        paired_contrasts._sidecar_path(output_path).read_text(
            encoding="utf-8"
        )
    )
    if metadata.get("output_sha256") != paired_contrasts.sha256_file(
        output_path
    ):
        raise ValueError("hash da tabela de representatividade divergente")
    result = pd.read_csv(output_path)
    if list(result.columns) != OUTPUT_COLUMNS:
        raise ValueError("schema da tabela de representatividade divergente")
    return result
