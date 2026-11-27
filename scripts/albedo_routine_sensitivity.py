"""Sensibilidade à fração de recuperações de rotina do albedo ABI."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from . import paired_contrasts
except ImportError:
    import paired_contrasts


ROUTINE_COLUMN = "albedo_abi_frac_routine"
SCENARIO_THRESHOLDS = (None, 0.50, 0.75, 0.90, 1.00)
SCENARIO_NAMES = {
    None: "baseline",
    0.50: "routine_ge_050",
    0.75: "routine_ge_075",
    0.90: "routine_ge_090",
    1.00: "routine_eq_100",
}
OUTPUT_COLUMNS = [
    "scenario",
    "min_routine_fraction",
    "result_type",
    "season",
    "contrast",
    "estimate",
    "ci_low",
    "ci_high",
    "n_cities",
    "n_pairs",
    "pixel_month_rows",
    "baseline_pixel_month_rows",
    "pixel_month_retained_fraction",
    "paired_city_month_rows",
    "baseline_paired_city_month_rows",
    "paired_retained_fraction",
    "missing_routine_fraction_rows",
    "direction",
    "conclusive",
    "agrees_with_baseline_class",
    "gate_status",
    "gate_reasons",
    "agrees_with_baseline_gate",
]


def load_routine_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    *,
    expected_dataset_sha256: str,
    expected_manifest_sha256: str = (
        paired_contrasts.FROZEN_DOMAIN_MANIFEST_SHA256
    ),
) -> pd.DataFrame:
    """Carrega o domínio congelado com a coluna adicional de sensibilidade."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    dataset_hash = paired_contrasts.sha256_file(dataset_path)
    if dataset_hash.lower() != expected_dataset_sha256.lower():
        raise ValueError(
            "hash do dataset divergente: "
            f"esperado={expected_dataset_sha256}; observado={dataset_hash}"
        )
    manifest_hash = paired_contrasts.sha256_file(domain_manifest_path)
    if manifest_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            "hash do manifesto de domínio divergente: "
            f"esperado={expected_manifest_sha256}; observado={manifest_hash}"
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

    columns = [*paired_contrasts.DATASET_REQUIRED_COLUMNS, ROUTINE_COLUMN]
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
    routine = pd.to_numeric(domain[ROUTINE_COLUMN], errors="coerce")
    invalid = routine.notna() & (~routine.between(0.0, 1.0))
    if invalid.any():
        raise ValueError(f"{ROUTINE_COLUMN} deve estar em [0,1]")
    domain[ROUTINE_COLUMN] = routine
    return domain


def filter_routine_scenario(
    domain: pd.DataFrame, threshold: float | None
) -> pd.DataFrame:
    """Aplica um limiar sem imputar frações ausentes."""
    paired_contrasts._require_columns(
        domain, [ROUTINE_COLUMN], "dataset de sensibilidade"
    )
    if threshold is None:
        return domain.copy().reset_index(drop=True)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("limiar deve estar em [0,1]")
    routine = pd.to_numeric(domain[ROUTINE_COLUMN], errors="coerce")
    return domain.loc[routine.ge(threshold)].copy().reset_index(drop=True)


def classify_interval(
    status: str, ci_low: float, ci_high: float
) -> tuple[str, bool]:
    """Classifica somente intervalos BCa canonicamente válidos."""
    if status != "ok" or not np.isfinite([ci_low, ci_high]).all():
        return "inconclusive", False
    if ci_high < 0:
        return "negative", True
    if ci_low > 0:
        return "positive", True
    return "inconclusive", False


def _frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(
        index=False, lineterminator="\r\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_fraction(value: float, denominator: float) -> float:
    if not denominator:
        return float("nan")
    return float(value) / float(denominator)


def build_sensitivity_table(
    domain: pd.DataFrame,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Executa cenários e retorna resultados primários rastreáveis."""
    paired_contrasts._require_columns(
        domain,
        [*paired_contrasts.DATASET_REQUIRED_COLUMNS, ROUTINE_COLUMN],
        "domínio de sensibilidade",
    )
    baseline_pixel = (
        domain.groupby("season", sort=False).size().to_dict()
    )
    baseline_contrasts = paired_contrasts.build_city_month_contrasts(domain)
    baseline_pairs = (
        baseline_contrasts.groupby("season", sort=False).size().to_dict()
    )
    records: list[dict] = []
    scenario_hashes: dict[str, str] = {}

    for threshold in SCENARIO_THRESHOLDS:
        scenario = SCENARIO_NAMES[threshold]
        selected = filter_routine_scenario(domain, threshold)
        contrasts = paired_contrasts.build_city_month_contrasts(selected)
        scenario_hashes[scenario] = _frame_sha256(contrasts)
        seasonal, difference = paired_contrasts.infer_primary_seasonal(
            contrasts,
            n_resamples=n_resamples,
            seed=seed,
        )
        seasonal = seasonal.loc[
            seasonal["estimator"].eq("primary_equal_city_mean")
        ].copy()
        difference = difference.loc[
            difference["estimator"].eq("primary_equal_city_mean")
        ].copy()
        selected_pixel = (
            selected.groupby("season", sort=False).size().to_dict()
        )
        selected_pairs = (
            contrasts.groupby("season", sort=False).size().to_dict()
        )
        missing = (
            domain[domain[ROUTINE_COLUMN].isna()]
            .groupby("season", sort=False)
            .size()
            .to_dict()
        )

        for row in seasonal.itertuples(index=False):
            direction, conclusive = classify_interval(
                row.status, row.ci_low, row.ci_high
            )
            pixel_rows = int(selected_pixel.get(row.season, 0))
            pixel_baseline = int(baseline_pixel.get(row.season, 0))
            pair_rows = int(selected_pairs.get(row.season, 0))
            pair_baseline = int(baseline_pairs.get(row.season, 0))
            records.append(
                {
                    "scenario": scenario,
                    "min_routine_fraction": threshold,
                    "result_type": "seasonal",
                    "season": row.season,
                    "contrast": "",
                    "estimate": row.estimate,
                    "ci_low": row.ci_low,
                    "ci_high": row.ci_high,
                    "n_cities": row.n_cities,
                    "n_pairs": row.n_pairs,
                    "pixel_month_rows": pixel_rows,
                    "baseline_pixel_month_rows": pixel_baseline,
                    "pixel_month_retained_fraction": _safe_fraction(
                        pixel_rows, pixel_baseline
                    ),
                    "paired_city_month_rows": pair_rows,
                    "baseline_paired_city_month_rows": pair_baseline,
                    "paired_retained_fraction": _safe_fraction(
                        pair_rows, pair_baseline
                    ),
                    "missing_routine_fraction_rows": int(
                        missing.get(row.season, 0)
                    ),
                    "direction": direction,
                    "conclusive": conclusive,
                    "agrees_with_baseline_class": False,
                    "gate_status": row.gate_status,
                    "gate_reasons": row.gate_reasons,
                    "agrees_with_baseline_gate": False,
                }
            )
        for row in difference.itertuples(index=False):
            direction, conclusive = classify_interval(
                row.status, row.ci_low, row.ci_high
            )
            records.append(
                {
                    "scenario": scenario,
                    "min_routine_fraction": threshold,
                    "result_type": "son_minus_djf",
                    "season": "",
                    "contrast": row.contrast,
                    "estimate": row.estimate,
                    "ci_low": row.ci_low,
                    "ci_high": row.ci_high,
                    "n_cities": row.n_cities,
                    "n_pairs": row.n_pairs,
                    "pixel_month_rows": np.nan,
                    "baseline_pixel_month_rows": np.nan,
                    "pixel_month_retained_fraction": np.nan,
                    "paired_city_month_rows": row.n_pairs,
                    "baseline_paired_city_month_rows": np.nan,
                    "paired_retained_fraction": np.nan,
                    "missing_routine_fraction_rows": int(
                        domain[ROUTINE_COLUMN].isna().sum()
                    ),
                    "direction": direction,
                    "conclusive": conclusive,
                    "agrees_with_baseline_class": False,
                    "gate_status": row.gate_status,
                    "gate_reasons": row.gate_reasons,
                    "agrees_with_baseline_gate": False,
                }
            )

    result = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    baseline = result.loc[result["scenario"].eq("baseline")].copy()
    baseline["result_key"] = (
        baseline["result_type"].astype(str)
        + "|"
        + baseline["season"].astype(str)
        + "|"
        + baseline["contrast"].astype(str)
    )
    class_lookup = baseline.set_index("result_key")[
        ["direction", "conclusive"]
    ].to_dict("index")
    gate = str(baseline.iloc[0]["gate_status"])
    keys = (
        result["result_type"].astype(str)
        + "|"
        + result["season"].astype(str)
        + "|"
        + result["contrast"].astype(str)
    )
    result["agrees_with_baseline_class"] = [
        (
            key in class_lookup
            and direction == class_lookup[key]["direction"]
            and bool(conclusive) == bool(class_lookup[key]["conclusive"])
        )
        for key, direction, conclusive in zip(
            keys, result["direction"], result["conclusive"]
        )
    ]
    result["agrees_with_baseline_gate"] = result["gate_status"].astype(
        str
    ).eq(gate)
    return result[OUTPUT_COLUMNS], scenario_hashes


def write_sensitivity(
    result: pd.DataFrame,
    output_path: Path,
    *,
    dataset_path: Path,
    domain_manifest_path: Path,
    baseline_paired_contrasts_path: Path,
    scenario_contrasts_sha256: dict[str, str],
    command: str,
    seed: int,
    n_resamples: int,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Grava CSV e proveniência atomicamente."""
    output_path = Path(output_path)
    if result.empty:
        print(f"[WARN] {output_path.name}: zero pixels válidos")
        raise ValueError("saída de sensibilidade vazia")
    content = paired_contrasts._csv_bytes(
        result, output_path, OUTPUT_COLUMNS
    )
    provenance = {
        "command": command,
        "dataset_sha256": paired_contrasts.sha256_file(dataset_path),
        "domain_manifest_sha256": paired_contrasts.sha256_file(
            domain_manifest_path
        ),
        "baseline_paired_contrasts_sha256": (
            paired_contrasts.sha256_file(baseline_paired_contrasts_path)
        ),
        "script_sha256": paired_contrasts.sha256_file(Path(__file__)),
        "seed": int(seed),
        "n_resamples": int(n_resamples),
        "albedo_recalculated": False,
        "scenario_contrasts_sha256": scenario_contrasts_sha256,
    }
    state, stored = paired_contrasts._existing_state(
        output_path, content, provenance
    )
    if state == "identical":
        return result, stored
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
    sidecar = output_path.with_name(f"{output_path.name}.meta.json")
    paired_contrasts._transactional_replace(
        {
            output_path: content,
            sidecar: paired_contrasts._json_bytes(metadata),
        }
    )
    return result, metadata


def read_sensitivity(output_path: Path) -> pd.DataFrame:
    """Lê a saída somente após validar schema e hash do sidecar."""
    output_path = Path(output_path)
    sidecar = output_path.with_name(f"{output_path.name}.meta.json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("output_sha256") != paired_contrasts.sha256_file(
        output_path
    ):
        raise ValueError("hash da tabela de sensibilidade divergente")
    result = pd.read_csv(output_path)
    if list(result.columns) != OUTPUT_COLUMNS:
        raise ValueError("schema da tabela de sensibilidade divergente")
    return result
