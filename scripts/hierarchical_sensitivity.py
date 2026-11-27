"""Sensibilidade hierárquica sazonal no domínio físico congelado."""

from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    IterationLimitWarning,
)

try:
    from .paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        _csv_bytes,
        _derived_season,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        load_analysis_domain,
        read_primary_inference,
        sha256_file,
    )
except ImportError:
    from paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        _csv_bytes,
        _derived_season,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        load_analysis_domain,
        read_primary_inference,
        sha256_file,
    )


SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
HIERARCHICAL_CELL_KEYS = [
    "city_id",
    "year",
    "month",
    "season",
    "strata",
]
PURITY_CELL_KEYS = ["city_id", "year", "month", "season"]
HIERARCHICAL_REQUIRED_COLUMNS = [
    "analysis",
    "season",
    "term",
    "estimate",
    "se",
    "ci_low",
    "ci_high",
    "p",
    "n_cells",
    "n_cities",
    "status",
    "model",
]
CONTINUOUS_REQUIRED_COLUMNS = [
    *HIERARCHICAL_REQUIRED_COLUMNS,
    "unit",
    "effect_per_10pp",
]
OUTPUT_NAMES = {
    "hierarchical": "tabS_hierarchical_interaction.csv",
    "continuous": "tabS_continuous_urban_purity.csv",
}


def _reject_na(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if frame[column].isna().any()]
    if missing:
        raise ValueError(f"{label} contém NA nas colunas: {missing}")


def _validate_season(frame: pd.DataFrame) -> pd.DataFrame:
    expected = _derived_season(frame["month"])
    if not frame["season"].astype(str).eq(expected).all():
        raise ValueError("season diverge da estação derivada de month")
    result = frame.copy()
    result["season"] = expected
    return result


def validate_one_row_per_cell(
    frame: pd.DataFrame,
    keys: list[str],
) -> None:
    """Rejeita chaves nulas ou mais de uma linha por unidade amostral."""
    _require_columns(frame, keys, "células agregadas")
    _reject_na(frame, keys, "células agregadas")
    if frame.duplicated(keys).any():
        raise ValueError("mais de uma linha por célula após agregação")


def aggregate_hierarchical_cells(domain: pd.DataFrame) -> pd.DataFrame:
    """Agrega P à mediana por cidade–ano–mês–estação–estrato."""
    required = [*HIERARCHICAL_CELL_KEYS, "P"]
    _require_columns(domain, required, "dataset hierárquico")
    _reject_na(domain, HIERARCHICAL_CELL_KEYS, "dataset hierárquico")
    prepared = _validate_season(domain[required])
    prepared = prepared.loc[
        prepared["strata"].isin(["urban", "periurban"])
    ].copy()
    numeric = pd.to_numeric(prepared["P"], errors="coerce")
    prepared["P"] = numeric.where(np.isfinite(numeric))
    cells = (
        prepared.groupby(
            HIERARCHICAL_CELL_KEYS,
            as_index=False,
            sort=True,
            observed=True,
        )
        .agg(P_cell=("P", "median"))
        .dropna(subset=["P_cell"])
        .reset_index(drop=True)
    )
    validate_one_row_per_cell(cells, HIERARCHICAL_CELL_KEYS)
    return cells[[*HIERARCHICAL_CELL_KEYS, "P_cell"]]


def aggregate_urban_purity_cells(domain: pd.DataFrame) -> pd.DataFrame:
    """Agrega medianas de P e pureza nas células urbanas."""
    required = [*PURITY_CELL_KEYS, "strata", "P", "pct_urbano"]
    _require_columns(domain, required, "dataset de pureza urbana")
    _reject_na(
        domain,
        [*PURITY_CELL_KEYS, "strata"],
        "dataset de pureza urbana",
    )
    prepared = _validate_season(domain[required])
    prepared = prepared.loc[prepared["strata"].eq("urban")].copy()
    for column in ("P", "pct_urbano"):
        numeric = pd.to_numeric(prepared[column], errors="coerce")
        prepared[column] = numeric.where(np.isfinite(numeric))
    prepared = prepared.loc[prepared["pct_urbano"].between(0.0, 100.0)]
    cells = (
        prepared.groupby(
            PURITY_CELL_KEYS,
            as_index=False,
            sort=True,
            observed=True,
        )
        .agg(P_cell=("P", "median"), pct_urbano=("pct_urbano", "median"))
        .dropna(subset=["P_cell", "pct_urbano"])
        .reset_index(drop=True)
    )
    validate_one_row_per_cell(cells, PURITY_CELL_KEYS)
    return cells[[*PURITY_CELL_KEYS, "P_cell", "pct_urbano"]]


def load_hierarchical_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    *,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
) -> pd.DataFrame:
    """Reutiliza o reader congelado e acrescenta somente a pureza contínua."""
    domain = load_analysis_domain(
        dataset_path,
        domain_manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    purity = pd.read_parquet(
        dataset_path,
        columns=[*KEY_COLUMNS, "pct_urbano"],
    )
    _reject_duplicate_keys(purity, "dataset de pureza urbana")
    return domain.merge(
        purity,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )


def _season_sequence(values: pd.Series) -> list[str]:
    present = set(values.astype(str))
    ordered = [season for season in SEASON_ORDER if season in present]
    ordered.extend(sorted(present.difference(SEASON_ORDER)))
    return ordered


def _seasonal_design(
    frame: pd.DataFrame,
    exposure: pd.Series,
    exposure_name: str,
) -> tuple[pd.DataFrame, list[str]]:
    seasons = _season_sequence(frame["season"])
    reference = "DJF" if "DJF" in seasons else seasons[0]
    exog = pd.DataFrame(
        {"Intercept": 1.0, exposure_name: exposure.astype(float)},
        index=frame.index,
    )
    for season in seasons:
        if season == reference:
            continue
        dummy = frame["season"].eq(season).astype(float)
        exog[f"season_{season}"] = dummy
        exog[f"{exposure_name}_x_{season}"] = exposure * dummy
    return exog, seasons


def _fit_mixedlm(
    endog: pd.Series,
    exog: pd.DataFrame,
    groups: pd.Series,
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = MixedLM(
            endog.astype(float),
            exog.astype(float),
            groups=groups,
        ).fit(
            reml=False,
            method="lbfgs",
            maxiter=1000,
            disp=False,
        )
    if not bool(fitted.converged):
        raise RuntimeError("nonconverged")
    random_variance = float(np.asarray(fitted.cov_re)[0, 0])
    singular_warning = any(
        "singular" in str(item.message).casefold() for item in caught
    )
    if (
        not np.isfinite(random_variance)
        or random_variance <= 1e-10
        or singular_warning
    ):
        raise RuntimeError("singular_random_intercept")
    params = fitted.fe_params.reindex(exog.columns)
    covariance = fitted.cov_params().loc[exog.columns, exog.columns]
    if (
        not np.isfinite(params.to_numpy(dtype=float)).all()
        or not np.isfinite(covariance.to_numpy(dtype=float)).all()
    ):
        raise RuntimeError("nonfinite_fixed_effects")
    return params, covariance


def _fit_gee(
    endog: pd.Series,
    exog: pd.DataFrame,
    groups: pd.Series,
):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = GEE(
            endog.astype(float),
            exog.astype(float),
            groups=groups,
            family=Gaussian(),
            cov_struct=Exchangeable(),
        ).fit()
    if not bool(getattr(fitted, "converged", False)):
        raise RuntimeError("gee_nonconverged")
    convergence_warnings = [
        item
        for item in caught
        if issubclass(
            item.category,
            (ConvergenceWarning, IterationLimitWarning),
        )
    ]
    if convergence_warnings:
        raise RuntimeError(
            "gee_convergence_warning:"
            + _reason(convergence_warnings[0].message)
        )
    params = fitted.params.reindex(exog.columns)
    covariance = fitted.cov_params().loc[exog.columns, exog.columns]
    if (
        not np.isfinite(params.to_numpy(dtype=float)).all()
        or not np.isfinite(covariance.to_numpy(dtype=float)).all()
    ):
        raise RuntimeError("nonfinite_gee_effects")
    return params, covariance


def _reason(error: BaseException) -> str:
    message = str(error).strip().replace("|", "/").replace("\n", " ")
    return message or error.__class__.__name__


def _fit_with_prespecified_fallback(
    endog: pd.Series,
    exog: pd.DataFrame,
    groups: pd.Series,
) -> tuple[pd.Series | None, pd.DataFrame | None, str, str]:
    try:
        params, covariance = _fit_mixedlm(endog, exog, groups)
        return (
            params,
            covariance,
            "ok",
            "MixedLM_random_intercept_city",
        )
    except Exception as mixed_error:
        mixed_reason = _reason(mixed_error)
    try:
        params, covariance = _fit_gee(endog, exog, groups)
        return (
            params,
            covariance,
            f"fallback_gee_after_mixedlm_failed:{mixed_reason}",
            "GEE_exchangeable_city_fallback",
        )
    except Exception as gee_error:
        status = (
            f"mixedlm_failed:{mixed_reason}|gee_failed:{_reason(gee_error)}"
        )
        return None, None, status, "none"


def _contrast_record(
    params: pd.Series | None,
    covariance: pd.DataFrame | None,
    exog_columns: list[str],
    exposure_name: str,
    season: str,
    *,
    reference: str,
) -> dict[str, float]:
    if params is None or covariance is None:
        return {
            key: float("nan")
            for key in ("estimate", "se", "ci_low", "ci_high", "p")
        }
    contrast = np.zeros(len(exog_columns), dtype=float)
    contrast[exog_columns.index(exposure_name)] = 1.0
    interaction = f"{exposure_name}_x_{season}"
    if season != reference:
        contrast[exog_columns.index(interaction)] = 1.0
    estimate = float(contrast @ params.to_numpy(dtype=float))
    variance = float(
        contrast @ covariance.to_numpy(dtype=float) @ contrast
    )
    se = float(np.sqrt(max(variance, 0.0)))
    if not np.isfinite(se) or se <= 0.0:
        return {
            "estimate": estimate,
            "se": se,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p": float("nan"),
        }
    z = estimate / se
    return {
        "estimate": estimate,
        "se": se,
        "ci_low": estimate - norm.ppf(0.975) * se,
        "ci_high": estimate + norm.ppf(0.975) * se,
        "p": float(2.0 * norm.sf(abs(z))),
    }


def _fit_seasonal_effects(
    cells: pd.DataFrame,
    *,
    exposure: pd.Series,
    exposure_name: str,
    analysis: str,
    term: str,
) -> pd.DataFrame:
    seasons = _season_sequence(cells["season"]) if not cells.empty else []
    if not seasons:
        return pd.DataFrame(columns=HIERARCHICAL_REQUIRED_COLUMNS)
    exog, seasons = _seasonal_design(cells, exposure, exposure_name)
    reference = "DJF" if "DJF" in seasons else seasons[0]
    if cells["city_id"].nunique() < 2 or np.linalg.matrix_rank(
        exog.to_numpy(dtype=float)
    ) < exog.shape[1]:
        params = covariance = None
        status = "insufficient_or_rank_deficient"
        model = "none"
    else:
        params, covariance, status, model = _fit_with_prespecified_fallback(
            cells["P_cell"],
            exog,
            cells["city_id"],
        )
    records = []
    for season in seasons:
        records.append(
            {
                "analysis": analysis,
                "season": season,
                "term": term,
                **_contrast_record(
                    params,
                    covariance,
                    list(exog.columns),
                    exposure_name,
                    season,
                    reference=reference,
                ),
                "n_cells": int(len(cells)),
                "n_cities": int(cells["city_id"].nunique()),
                "status": status,
                "model": model,
            }
        )
    return pd.DataFrame(records, columns=HIERARCHICAL_REQUIRED_COLUMNS)


def fit_hierarchical_interaction(cells: pd.DataFrame) -> pd.DataFrame:
    """Estima contrastes urbano–periurbano por estação."""
    required = [*HIERARCHICAL_CELL_KEYS, "P_cell"]
    _require_columns(cells, required, "células hierárquicas")
    _reject_na(cells, required, "células hierárquicas")
    validate_one_row_per_cell(cells, HIERARCHICAL_CELL_KEYS)
    prepared = cells.copy()
    prepared["P_cell"] = pd.to_numeric(
        prepared["P_cell"], errors="coerce"
    )
    if not np.isfinite(prepared["P_cell"].to_numpy(dtype=float)).all():
        raise ValueError("P_cell deve ser finito")
    if not prepared["strata"].isin(["urban", "periurban"]).all():
        raise ValueError("strata deve conter apenas urban/periurban")
    urban = prepared["strata"].eq("urban").astype(float)
    return _fit_seasonal_effects(
        prepared,
        exposure=urban,
        exposure_name="urban",
        analysis="hierarchical_strata_season",
        term="urban - periurban",
    )


def fit_urban_purity(cells: pd.DataFrame) -> pd.DataFrame:
    """Estima a inclinação de P por 10 pontos percentuais de pureza."""
    required = [*PURITY_CELL_KEYS, "P_cell", "pct_urbano"]
    _require_columns(cells, required, "células de pureza urbana")
    _reject_na(cells, required, "células de pureza urbana")
    validate_one_row_per_cell(cells, PURITY_CELL_KEYS)
    prepared = cells.copy()
    for column in ("P_cell", "pct_urbano"):
        prepared[column] = pd.to_numeric(
            prepared[column], errors="coerce"
        )
    if not np.isfinite(
        prepared[["P_cell", "pct_urbano"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("P_cell e pct_urbano devem ser finitos")
    if not prepared["pct_urbano"].between(0.0, 100.0).all():
        raise ValueError("pct_urbano deve estar entre 0 e 100")
    result = _fit_seasonal_effects(
        prepared,
        exposure=prepared["pct_urbano"] / 10.0,
        exposure_name="pct_urbano_10pp",
        analysis="continuous_urban_purity",
        term="pct_urbano × season",
    )
    result["unit"] = "P per 10 percentage points"
    result["effect_per_10pp"] = result["estimate"]
    return result[CONTINUOUS_REQUIRED_COLUMNS]


def _interval_direction(row: pd.Series | dict) -> str:
    status = str(row.get("status", ""))
    successful = status == "ok" or status.startswith(
        "fallback_gee_after_mixedlm_failed:"
    )
    values = np.asarray(
        [row.get("ci_low", np.nan), row.get("ci_high", np.nan)],
        dtype=float,
    )
    if not successful or not np.isfinite(values).all():
        return "unavailable"
    if values[1] < 0.0:
        return "negative"
    if values[0] > 0.0:
        return "positive"
    return "inconclusive"


def assess_conclusion_consistency(
    primary: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> dict:
    """Compara direções exatamente e mantém o gate primário soberano."""
    selected = primary.loc[
        primary["estimator"].eq("primary_equal_city_mean")
    ].copy()
    gate_values = selected["gate_status"].dropna().astype(str).unique()
    primary_gate = gate_values[0] if len(gate_values) == 1 else "FAIL"
    season_records = {}
    for season in sorted(
        set(selected["season"].astype(str))
        | set(sensitivity["season"].astype(str)),
        key=lambda value: (
            SEASON_ORDER.index(value)
            if value in SEASON_ORDER
            else len(SEASON_ORDER),
            value,
        ),
    ):
        primary_row = selected.loc[selected["season"].eq(season)]
        sensitivity_row = sensitivity.loc[
            sensitivity["season"].eq(season)
        ]
        primary_direction = (
            _interval_direction(primary_row.iloc[0])
            if len(primary_row) == 1
            else "unavailable"
        )
        sensitivity_direction = (
            _interval_direction(sensitivity_row.iloc[0])
            if len(sensitivity_row) == 1
            else "unavailable"
        )
        season_records[season] = {
            "primary_direction": primary_direction,
            "sensitivity_direction": sensitivity_direction,
            "conclusion_consistent": (
                primary_direction == sensitivity_direction
                and primary_direction != "unavailable"
            ),
        }
    djf = season_records.get("DJF", {}).get(
        "sensitivity_direction", "unavailable"
    )
    son = season_records.get("SON", {}).get(
        "sensitivity_direction", "unavailable"
    )
    sensitivity_reversal = djf == "negative" and son == "positive"
    comparable = [
        result
        for result in season_records.values()
        if result["primary_direction"] != "unavailable"
        and result["sensitivity_direction"] != "unavailable"
    ]
    all_comparable_consistent = bool(comparable) and all(
        result["conclusion_consistent"] for result in comparable
    )
    gate_consistent = (
        sensitivity_reversal
        if primary_gate == "PASS"
        else not sensitivity_reversal
    )
    consistent = all_comparable_consistent and gate_consistent
    return {
        "rule": (
            "global consistency requires every comparable season to match "
            "exactly in direction/conclusive state and requires hierarchical "
            "reversal support only when the authoritative primary gate PASSes"
        ),
        "seasons": season_records,
        "global": {
            "primary_gate_status": primary_gate,
            "sensitivity_reversal_support": sensitivity_reversal,
            "conclusion_consistent": consistent,
            "allowed_conclusion": (
                "seasonal_reversal_supported"
                if primary_gate == "PASS" and sensitivity_reversal
                else "primary_FAIL_no_seasonal_inversion"
                if primary_gate == "FAIL"
                else "sensitivity_does_not_support_seasonal_reversal"
            ),
        },
    }


def _warn_if_empty(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        print(f"[WARN] {path.name}: zero pixels válidos")


def _paths(table_dir: Path) -> dict[str, Path]:
    return {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }


def write_hierarchical_sensitivity(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    command: str,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calcula e grava os dois modelos em uma transação atômica."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    primary, _, primary_meta = read_primary_inference(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=domain_manifest_path,
    )
    domain = load_hierarchical_domain(
        dataset_path,
        domain_manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    hierarchical = fit_hierarchical_interaction(
        aggregate_hierarchical_cells(domain)
    )
    continuous = fit_urban_purity(aggregate_urban_purity_cells(domain))
    consistency = assess_conclusion_consistency(primary, hierarchical)
    paths = _paths(table_dir)
    payloads = {
        "hierarchical": _csv_bytes(
            hierarchical,
            paths["hierarchical"],
            HIERARCHICAL_REQUIRED_COLUMNS,
        ),
        "continuous": _csv_bytes(
            continuous,
            paths["continuous"],
            CONTINUOUS_REQUIRED_COLUMNS,
        ),
    }
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "primary_bootstrap_sha256": sha256_file(
            table_dir / "tab_primary_bootstrap.csv"
        ),
        "paired_contrasts_sha256": primary_meta[
            "paired_contrasts_sha256"
        ],
        "command": command,
        "conclusion_consistency": consistency,
    }
    states = {
        name: _existing_state(path, payloads[name], provenance)
        for name, path in paths.items()
    }
    divergent = [
        paths[name].name
        for name, (state, _) in states.items()
        if state == "divergent"
    ]
    if divergent and not overwrite_physical_v1:
        raise FileExistsError(
            "outputs divergentes já existem; use "
            "--overwrite-physical-v1 para substituir: "
            + ", ".join(divergent)
        )
    if all(state == "identical" for state, _ in states.values()):
        stored = states["hierarchical"][1]
        return hierarchical, continuous, stored

    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    contents: dict[Path, bytes] = {}
    for name, path in paths.items():
        metadata = {
            **provenance,
            "timestamp_utc": timestamp,
            "output_sha256": _sha256_bytes(payloads[name]),
        }
        contents[path] = payloads[name]
        contents[_sidecar_path(path)] = _json_bytes(metadata)
    _transactional_replace(contents)
    for name, frame in (
        ("hierarchical", hierarchical),
        ("continuous", continuous),
    ):
        _warn_if_empty(frame, paths[name])
    return hierarchical, continuous, {
        **provenance,
        "timestamp_utc": timestamp,
        "output_sha256": _sha256_bytes(payloads["hierarchical"]),
    }


def _read_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def read_hierarchical_sensitivity(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
    paired_contrasts_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê outputs após verificar schemas, sidecars e hashes."""
    table_dir = Path(table_dir)
    paths = _paths(table_dir)
    metadata = {name: _read_sidecar(path) for name, path in paths.items()}
    common_keys = (
        "dataset_sha256",
        "domain_manifest_sha256",
        "primary_bootstrap_sha256",
        "paired_contrasts_sha256",
        "command",
        "conclusion_consistency",
        "timestamp_utc",
    )
    for key in common_keys:
        if len(
            {
                json.dumps(meta.get(key), sort_keys=True)
                for meta in metadata.values()
            }
        ) != 1:
            raise ValueError(f"{key} divergente entre sidecars")
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")
    primary_path = table_dir / "tab_primary_bootstrap.csv"
    if (
        metadata["hierarchical"]["primary_bootstrap_sha256"]
        != sha256_file(primary_path)
    ):
        raise ValueError("hash do bootstrap primário divergente")
    paired_path = (
        Path(paired_contrasts_path)
        if paired_contrasts_path is not None
        else table_dir / "tab_primary_paired_contrasts.csv"
    )
    if metadata["hierarchical"][
        "paired_contrasts_sha256"
    ] != sha256_file(paired_path):
        raise ValueError("hash dos contrastes pareados divergente")
    if dataset_path is not None and metadata["hierarchical"][
        "dataset_sha256"
    ] != sha256_file(Path(dataset_path)):
        raise ValueError("hash do dataset divergente")
    if domain_manifest_path is not None and metadata["hierarchical"][
        "domain_manifest_sha256"
    ] != sha256_file(Path(domain_manifest_path)):
        raise ValueError("hash do manifesto de domínio divergente")

    hierarchical = pd.read_csv(paths["hierarchical"])
    continuous = pd.read_csv(paths["continuous"])
    if list(hierarchical.columns) != HIERARCHICAL_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela hierárquica divergente")
    if list(continuous.columns) != CONTINUOUS_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de pureza divergente")
    for frame, label in (
        (hierarchical, "hierárquica"),
        (continuous, "pureza"),
    ):
        keys = ["analysis", "season", "term"]
        if frame[keys].isna().any().any():
            raise ValueError(f"tabela {label} contém chaves nulas")
        if frame.duplicated(keys).any():
            raise ValueError(f"tabela {label} contém chaves duplicadas")
    return hierarchical, continuous, metadata["hierarchical"]
