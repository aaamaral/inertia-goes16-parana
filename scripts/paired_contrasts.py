"""Contrastes urbanos pareados no domínio físico congelado."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, trim_mean


FROZEN_DOMAIN_MANIFEST_SHA256 = (
    "5be40531168945e1c527cc97becc2de1e27b4e3b1c402f779cb21d867457d0ce"
)
KEY_COLUMNS = ["city_id", "goes_pixel_id", "year", "month"]
CELL_COLUMNS = ["city_id", "year", "month", "season"]
DATASET_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "season",
    "strata",
    "P",
    "n_valid_hours",
    "dtc_r2",
]
MANIFEST_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "domain_status",
    "domain_valid",
]
CONTRAST_REQUIRED_COLUMNS = [
    "city_id",
    "year",
    "month",
    "season",
    "P_urban",
    "P_surroundings",
    "delta",
    "n_urban",
    "n_surroundings",
]
LEDGER_REQUIRED_COLUMNS = [
    "season",
    "reason",
    "n_city_month",
    "n_cities",
    "n_months",
]
BOOTSTRAP_REQUIRED_COLUMNS = [
    "season",
    "estimate",
    "ci_low",
    "ci_high",
    "n_cities",
    "n_pairs",
    "n_resamples",
    "seed",
    "estimator",
    "status",
    "allowed_wording",
    "gate_status",
    "gate_reasons",
]
DIFFERENCE_REQUIRED_COLUMNS = [
    "contrast",
    "estimate",
    "ci_low",
    "ci_high",
    "n_cities",
    "n_pairs",
    "n_resamples",
    "seed",
    "estimator",
    "status",
    "allowed_wording",
    "gate_status",
    "gate_reasons",
]
REQUIRED_COLUMNS = {
    "contrasts": CONTRAST_REQUIRED_COLUMNS,
    "missingness": LEDGER_REQUIRED_COLUMNS,
    "bootstrap": BOOTSTRAP_REQUIRED_COLUMNS,
    "djf_son_difference": DIFFERENCE_REQUIRED_COLUMNS,
}
LEDGER_REASONS = (
    "paired",
    "urban_missing",
    "surroundings_missing",
    "response_missing",
)
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
OUTPUT_NAMES = {
    "contrasts": "tab_primary_paired_contrasts.csv",
    "missingness": "tab_primary_missingness.csv",
}
INFERENCE_OUTPUT_NAMES = {
    "bootstrap": "tab_primary_bootstrap.csv",
    "djf_son_difference": "tab_primary_djf_son_difference.csv",
}
ESTIMATORS = (
    "primary_equal_city_mean",
    "trimmed_mean",
    "median",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_columns(
    frame: pd.DataFrame, required: list[str], label: str
) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} sem colunas obrigatórias: {missing}")


def _reject_duplicate_keys(frame: pd.DataFrame, label: str) -> None:
    null_keys = [
        column for column in KEY_COLUMNS if frame[column].isna().any()
    ]
    if null_keys:
        raise ValueError(
            f"{label} contém NA nas chaves obrigatórias: {null_keys}"
        )
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{label} contém chaves duplicadas")


def _derived_season(month: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(month, errors="coerce")
    if numeric.isna().any() or (~numeric.between(1, 12)).any():
        raise ValueError("month deve conter inteiros entre 1 e 12")
    month_integer = numeric.astype(int)
    if not np.array_equal(numeric.to_numpy(), month_integer.to_numpy()):
        raise ValueError("month deve conter inteiros entre 1 e 12")
    return month_integer.map(
        {
            1: "DJF",
            2: "DJF",
            3: "MAM",
            4: "MAM",
            5: "MAM",
            6: "JJA",
            7: "JJA",
            8: "JJA",
            9: "SON",
            10: "SON",
            11: "SON",
            12: "DJF",
        }
    )


def _prepare_cells(
    frame: pd.DataFrame,
    *,
    response: str,
    urban_label: str,
    surroundings_label: str,
) -> pd.DataFrame:
    required = [*KEY_COLUMNS, "season", "strata", response]
    _require_columns(frame, required, "dataset analítico")
    _reject_duplicate_keys(frame, "dataset analítico")

    prepared = frame[required].copy()
    expected_season = _derived_season(prepared["month"])
    if not prepared["season"].astype(str).eq(expected_season).all():
        raise ValueError("season diverge da estação derivada de month")
    prepared["season"] = expected_season
    prepared = prepared.loc[
        prepared["strata"].isin([urban_label, surroundings_label])
    ].copy()
    numeric = pd.to_numeric(prepared[response], errors="coerce")
    prepared["_response"] = numeric.where(np.isfinite(numeric))
    return prepared


def _classify_city_month_cells(
    frame: pd.DataFrame,
    *,
    response: str,
    urban_label: str,
    surroundings_label: str,
) -> pd.DataFrame:
    prepared = _prepare_cells(
        frame,
        response=response,
        urban_label=urban_label,
        surroundings_label=surroundings_label,
    )
    if prepared.empty:
        return pd.DataFrame(
            columns=[
                *CELL_COLUMNS,
                "P_urban",
                "P_surroundings",
                "n_urban",
                "n_surroundings",
                "reason",
            ]
        )

    cells = prepared[CELL_COLUMNS].drop_duplicates()

    def summarize(label: str, prefix: str) -> pd.DataFrame:
        selected = prepared.loc[prepared["strata"].eq(label)]
        return (
            selected.groupby(CELL_COLUMNS, as_index=False, sort=False)
            .agg(
                **{
                    f"P_{prefix}": ("_response", "median"),
                    f"n_{prefix}": ("_response", "count"),
                }
            )
            .assign(**{f"has_{prefix}": True})
        )

    cells = cells.merge(
        summarize(urban_label, "urban"),
        on=CELL_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    cells = cells.merge(
        summarize(surroundings_label, "surroundings"),
        on=CELL_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    for prefix in ("urban", "surroundings"):
        cells[f"has_{prefix}"] = (
            cells[f"has_{prefix}"].eq(True).astype(bool)
        )
        cells[f"n_{prefix}"] = cells[f"n_{prefix}"].fillna(0).astype(int)

    cells["reason"] = np.select(
        [
            ~cells["has_urban"],
            ~cells["has_surroundings"],
            cells["n_urban"].eq(0) | cells["n_surroundings"].eq(0),
        ],
        [
            "urban_missing",
            "surroundings_missing",
            "response_missing",
        ],
        default="paired",
    )
    return cells


def build_city_month_contrasts(
    df: pd.DataFrame,
    response: str = "P",
    urban_label: str = "urban",
    surroundings_label: str = "periurban",
) -> pd.DataFrame:
    """Resume pixels por estrato e mantém um contraste por cidade-mês."""
    cells = _classify_city_month_cells(
        df,
        response=response,
        urban_label=urban_label,
        surroundings_label=surroundings_label,
    )
    paired = cells.loc[cells["reason"].eq("paired")].copy()
    paired["delta"] = paired["P_urban"] - paired["P_surroundings"]
    result = paired[CONTRAST_REQUIRED_COLUMNS].sort_values(
        ["city_id", "year", "month"], kind="stable"
    )
    if result.duplicated(["city_id", "year", "month"]).any():
        raise ValueError("contrastes contêm chaves cidade-ano-mês duplicadas")
    return result.reset_index(drop=True)


def build_missingness_ledger(
    df: pd.DataFrame,
    response: str = "P",
    urban_label: str = "urban",
    surroundings_label: str = "periurban",
) -> pd.DataFrame:
    """Conta cobertura do universo urbano/periurbano por estação e razão."""
    cells = _classify_city_month_cells(
        df,
        response=response,
        urban_label=urban_label,
        surroundings_label=surroundings_label,
    )
    if cells.empty:
        return pd.DataFrame(columns=LEDGER_REQUIRED_COLUMNS)

    present = set(cells["season"])
    seasons = [season for season in SEASON_ORDER if season in present]
    seasons.extend(sorted(present.difference(SEASON_ORDER)))
    records = []
    for season in seasons:
        season_cells = cells.loc[cells["season"].eq(season)]
        for reason in LEDGER_REASONS:
            selected = season_cells.loc[season_cells["reason"].eq(reason)]
            records.append(
                {
                    "season": season,
                    "reason": reason,
                    "n_city_month": int(len(selected)),
                    "n_cities": int(selected["city_id"].nunique()),
                    "n_months": int(
                        len(selected[["year", "month"]].drop_duplicates())
                    ),
                }
            )
    return pd.DataFrame(records, columns=LEDGER_REQUIRED_COLUMNS)


def _reject_inference_na(
    frame: pd.DataFrame, columns: list[str], label: str
) -> None:
    null_columns = [column for column in columns if frame[column].isna().any()]
    if null_columns:
        raise ValueError(
            f"{label} contém NA nas colunas obrigatórias: {null_columns}"
        )


def city_season_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Calcula a mediana dos deltas cidade-ano-mês por cidade-estação."""
    required = ["city_id", "year", "month", "season", "delta"]
    _require_columns(contrasts, required, "contrastes pareados")
    _reject_inference_na(contrasts, required, "contrastes pareados")
    numeric_delta = pd.to_numeric(contrasts["delta"], errors="coerce")
    if not np.isfinite(numeric_delta.to_numpy(dtype=float)).all():
        raise ValueError("contrastes pareados contêm delta não finito")
    if contrasts.duplicated(["city_id", "year", "month"]).any():
        raise ValueError("contrastes contêm chaves cidade-ano-mês duplicadas")
    prepared = contrasts.assign(delta=numeric_delta)
    result = (
        prepared.groupby(["city_id", "season"], as_index=False, sort=True)
        .agg(delta=("delta", "median"), n_pairs=("delta", "size"))
    )
    return result[["city_id", "season", "delta", "n_pairs"]]


def _city_season_trimmed_summary(
    contrasts: pd.DataFrame, proportion_to_cut: float = 0.10
) -> pd.DataFrame:
    """Trunca 10% dentro de cada cidade-estação antes de pesar cidades."""
    required = ["city_id", "year", "month", "season", "delta"]
    _require_columns(contrasts, required, "contrastes pareados")
    _reject_inference_na(contrasts, required, "contrastes pareados")
    numeric_delta = pd.to_numeric(contrasts["delta"], errors="coerce")
    if not np.isfinite(numeric_delta.to_numpy(dtype=float)).all():
        raise ValueError("contrastes pareados contêm delta não finito")
    prepared = contrasts.assign(delta=numeric_delta)
    records = []
    for (city_id, season), group in prepared.groupby(
        ["city_id", "season"], sort=True, dropna=False
    ):
        values = group["delta"].to_numpy(dtype=float)
        records.append(
            {
                "city_id": city_id,
                "season": season,
                "delta": float(trim_mean(values, proportion_to_cut)),
                "n_pairs": int(len(values)),
            }
        )
    return pd.DataFrame(
        records, columns=["city_id", "season", "delta", "n_pairs"]
    )


def equal_city_mean(summary: pd.DataFrame) -> float:
    """Estima a média com uma contribuição por cidade."""
    _require_columns(summary, ["city_id", "delta"], "resumo cidade-estação")
    _reject_inference_na(
        summary, ["city_id", "delta"], "resumo cidade-estação"
    )
    if summary["city_id"].duplicated().any():
        raise ValueError("resumo deve conter uma linha por cidade")
    values = pd.to_numeric(summary["delta"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("resumo cidade-estação contém delta não finito")
    return float(np.mean(values)) if len(values) else float("nan")


def _direction_wording(ci_low: float, ci_high: float) -> str:
    if not np.isfinite([ci_low, ci_high]).all():
        return "intervalo BCa indefinido"
    if ci_high < 0:
        return "diferença negativa (urbano < entorno)"
    if ci_low > 0:
        return "diferença positiva (urbano > entorno)"
    return "sem evidência de diferença"


def _difference_wording(ci_low: float, ci_high: float) -> str:
    if not np.isfinite([ci_low, ci_high]).all():
        return "intervalo BCa indefinido"
    if ci_high < 0:
        return "SON-DJF negativa"
    if ci_low > 0:
        return "SON-DJF positiva"
    return "sem evidência de diferença"


def bca_city_bootstrap(
    summary: pd.DataFrame,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    estimator: str = "primary_equal_city_mean",
) -> dict:
    """Calcula IC95% BCa reamostrando cidades, não pares mensais."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimador desconhecido: {estimator}")
    if n_resamples < 1:
        raise ValueError("n_resamples deve ser positivo")
    required = ["city_id", "delta", "n_pairs"]
    _require_columns(summary, required, "resumo cidade-estação")
    _reject_inference_na(summary, required, "resumo cidade-estação")
    if summary["city_id"].duplicated().any():
        raise ValueError("resumo deve conter uma linha por cidade")
    values = pd.to_numeric(summary["delta"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("resumo cidade-estação contém delta não finito")
    pairs = pd.to_numeric(summary["n_pairs"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(pairs).all() or (pairs < 0).any():
        raise ValueError("n_pairs deve conter contagens finitas não negativas")

    statistic = np.median if estimator == "median" else np.mean
    n_cities = int(len(values))
    n_pairs = int(pairs.sum())
    estimate = float(statistic(values)) if n_cities else float("nan")
    if n_cities < 2:
        ci_low = ci_high = float("nan")
        status = "insufficient_data"
    elif np.unique(values).size == 1:
        ci_low = ci_high = estimate
        status = "degenerate_constant"
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = bootstrap(
                (values,),
                statistic,
                confidence_level=0.95,
                n_resamples=n_resamples,
                method="BCa",
                vectorized=False,
                rng=np.random.default_rng(seed),
            )
        ci_low = float(result.confidence_interval.low)
        ci_high = float(result.confidence_interval.high)
        status = (
            "ok"
            if np.isfinite([ci_low, ci_high]).all()
            else "bca_undefined"
        )
    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_cities": n_cities,
        "n_pairs": n_pairs,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "estimator": estimator,
        "status": status,
        "allowed_wording": _direction_wording(ci_low, ci_high),
    }


def seasonal_reversal_gate(
    djf: dict | pd.Series,
    son: dict | pd.Series,
    difference: dict | pd.Series,
) -> dict[str, str]:
    """Aplica, sem decisão manual, os três sinais pré-especificados."""
    checks = (
        (
            "DJF",
            djf,
            np.isfinite([djf["ci_low"], djf["ci_high"]]).all()
            and djf["ci_high"] < 0,
            "DJF_CI_NOT_ENTIRELY_BELOW_ZERO",
        ),
        (
            "SON",
            son,
            np.isfinite([son["ci_low"], son["ci_high"]]).all()
            and son["ci_low"] > 0,
            "SON_CI_NOT_ENTIRELY_ABOVE_ZERO",
        ),
        (
            "SON_MINUS_DJF",
            difference,
            np.isfinite(
                [difference["ci_low"], difference["ci_high"]]
            ).all()
            and difference["ci_low"] > 0,
            "SON_MINUS_DJF_CI_NOT_ENTIRELY_ABOVE_ZERO",
        ),
    )
    failures = []
    for label, result, passed, interval_reason in checks:
        status = result.get("status")
        if status is None or pd.isna(status):
            failures.append(f"{label}_STATUS_NOT_OK:missing")
        elif status != "ok":
            failures.append(f"{label}_STATUS_NOT_OK:{status}")
        elif not passed:
            failures.append(interval_reason)
    if failures:
        return {"gate_status": "FAIL", "gate_reasons": "|".join(failures)}
    return {
        "gate_status": "PASS",
        "gate_reasons": "all_prespecified_intervals_directional",
    }


def _paired_season_difference(summary: pd.DataFrame) -> pd.DataFrame:
    djf = summary.loc[
        summary["season"].eq("DJF"), ["city_id", "delta", "n_pairs"]
    ]
    son = summary.loc[
        summary["season"].eq("SON"), ["city_id", "delta", "n_pairs"]
    ]
    common = djf.merge(
        son,
        on="city_id",
        how="inner",
        suffixes=("_djf", "_son"),
        validate="one_to_one",
    )
    if common.empty:
        return pd.DataFrame(
            columns=["city_id", "season", "delta", "n_pairs"]
        )
    return pd.DataFrame(
        {
            "city_id": common["city_id"],
            "season": "SON-DJF",
            "delta": common["delta_son"] - common["delta_djf"],
            "n_pairs": common["n_pairs_son"] + common["n_pairs_djf"],
        }
    )


def infer_primary_seasonal(
    contrasts: pd.DataFrame,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produz estimando primário, sensibilidades e diferença SON-DJF."""
    if contrasts.empty:
        return (
            pd.DataFrame(columns=BOOTSTRAP_REQUIRED_COLUMNS),
            pd.DataFrame(columns=DIFFERENCE_REQUIRED_COLUMNS),
        )
    median_summary = city_season_summary(contrasts)
    trimmed_summary = _city_season_trimmed_summary(contrasts)
    summaries = {
        "primary_equal_city_mean": median_summary,
        "trimmed_mean": trimmed_summary,
        "median": median_summary,
    }
    present = set(median_summary["season"])
    seasons = [season for season in SEASON_ORDER if season in present]
    seasons.extend(sorted(present.difference(SEASON_ORDER)))
    seasonal_records = []
    difference_records = []
    for estimator in ESTIMATORS:
        summary = summaries[estimator]
        for season in seasons:
            selected = summary.loc[summary["season"].eq(season)].reset_index(
                drop=True
            )
            seasonal_records.append(
                {
                    "season": season,
                    **bca_city_bootstrap(
                        selected,
                        n_resamples=n_resamples,
                        seed=seed,
                        estimator=estimator,
                    ),
                }
            )
        difference_result = bca_city_bootstrap(
            _paired_season_difference(summary),
            n_resamples=n_resamples,
            seed=seed,
            estimator=estimator,
        )
        difference_result["allowed_wording"] = _difference_wording(
            difference_result["ci_low"], difference_result["ci_high"]
        )
        difference_records.append(
            {"contrast": "SON-DJF", **difference_result}
        )

    seasonal = pd.DataFrame(seasonal_records)
    difference = pd.DataFrame(difference_records)
    primary = seasonal.loc[
        seasonal["estimator"].eq("primary_equal_city_mean")
    ]
    djf_rows = primary.loc[primary["season"].eq("DJF")]
    son_rows = primary.loc[primary["season"].eq("SON")]
    diff_row = difference.loc[
        difference["estimator"].eq("primary_equal_city_mean")
    ].iloc[0]
    missing = {"ci_low": float("nan"), "ci_high": float("nan")}
    gate = seasonal_reversal_gate(
        djf_rows.iloc[0] if not djf_rows.empty else missing,
        son_rows.iloc[0] if not son_rows.empty else missing,
        diff_row,
    )
    for key, value in gate.items():
        seasonal[key] = value
        difference[key] = value
    return (
        seasonal[BOOTSTRAP_REQUIRED_COLUMNS],
        difference[DIFFERENCE_REQUIRED_COLUMNS],
    )


def load_analysis_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    *,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
) -> pd.DataFrame:
    """Lê somente linhas aprovadas pelo manifesto congelado."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    actual_hash = sha256_file(domain_manifest_path)
    if actual_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            "hash do manifesto de domínio divergente: "
            f"esperado={expected_manifest_sha256}; observado={actual_hash}"
        )

    manifest = pd.read_csv(domain_manifest_path)
    _require_columns(
        manifest, MANIFEST_REQUIRED_COLUMNS, "manifesto de domínio"
    )
    _reject_duplicate_keys(manifest, "manifesto de domínio")
    if not pd.api.types.is_bool_dtype(manifest["domain_valid"]):
        raise ValueError("domain_valid deve ser booleano")

    dataset = pd.read_parquet(dataset_path, columns=DATASET_REQUIRED_COLUMNS)
    _reject_duplicate_keys(dataset, "dataset analítico")
    valid_keys = manifest.loc[manifest["domain_valid"], KEY_COLUMNS]
    domain = dataset.merge(
        valid_keys,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    quality = (
        pd.to_numeric(domain["n_valid_hours"], errors="coerce").ge(18)
        & pd.to_numeric(domain["dtc_r2"], errors="coerce").ge(0.95)
    )
    return domain.loc[quality].reset_index(drop=True)


def _sidecar_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.meta.json")


def _csv_bytes(
    frame: pd.DataFrame, path: Path, required: list[str]
) -> bytes:
    if list(frame.columns) != required:
        raise ValueError(f"schema de {path.name} divergente")
    return frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8")


def _json_bytes(metadata: dict) -> bytes:
    text = (
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )
    return text.replace("\n", "\r\n").encode("utf-8")


def _stage_bytes(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".stage",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        return temporary_path
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _backup_path(path: Path) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".backup",
    )
    os.close(descriptor)
    backup = Path(temporary_name)
    backup.unlink()
    return backup


def _transactional_replace(contents: dict[Path, bytes]) -> None:
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    preserved_backups: set[Path] = set()
    try:
        for target, content in contents.items():
            staged[target] = _stage_bytes(target, content)
        for target in contents:
            if target.exists():
                backup = _backup_path(target)
                os.replace(target, backup)
                backups[target] = backup
        for target in contents:
            os.replace(staged[target], target)
            installed.append(target)
    except BaseException:
        rollback_error = None
        recovery_failures = []
        for target in reversed(installed):
            try:
                if target.exists():
                    target.unlink()
            except OSError as caught:
                rollback_error = rollback_error or caught
        for target, backup in reversed(list(backups.items())):
            try:
                if backup.exists():
                    os.replace(backup, target)
            except OSError as caught:
                preserved_backups.add(backup)
                recovery_failures.append((target, backup, caught))
                rollback_error = rollback_error or caught
        if recovery_failures:
            paths = "; ".join(
                f"destino={target} backup={backup}"
                for target, backup, _ in recovery_failures
            )
            raise RuntimeError(
                "falha de recuperação; backups preservados para "
                f"restauração manual: {paths}"
            ) from recovery_failures[0][2]
        if rollback_error is not None:
            raise RuntimeError(
                "falha ao restaurar outputs após erro de escrita"
            ) from rollback_error
        raise
    finally:
        for temporary in [*staged.values(), *backups.values()]:
            if (
                temporary not in preserved_backups
                and temporary.exists()
            ):
                temporary.unlink()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _existing_state(
    path: Path,
    expected_content: bytes,
    provenance: dict,
) -> tuple[str, dict | None]:
    sidecar = _sidecar_path(path)
    if not path.exists() and not sidecar.exists():
        return "missing", None
    if not path.exists() or not sidecar.exists():
        return "divergent", None
    if path.read_bytes() != expected_content:
        return "divergent", None
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "divergent", None
    if any(metadata.get(key) != value for key, value in provenance.items()):
        return "divergent", metadata
    if metadata.get("output_sha256") != _sha256_bytes(expected_content):
        return "divergent", metadata
    timestamp = metadata.get("timestamp_utc")
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        return "divergent", metadata
    return "identical", metadata


def write_paired_analysis(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    command: str,
    seed: int,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Grava outputs atômicos sem sobrescrever divergências implicitamente."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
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
    contrasts = build_city_month_contrasts(domain)
    missingness = build_missingness_ledger(domain)
    paths = {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }
    payloads = {
        "contrasts": _csv_bytes(
            contrasts, paths["contrasts"], CONTRAST_REQUIRED_COLUMNS
        ),
        "missingness": _csv_bytes(
            missingness, paths["missingness"], LEDGER_REQUIRED_COLUMNS
        ),
    }
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "command": command,
        "seed": seed,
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
            "outputs existentes divergem e não foram alterados: "
            f"{divergent}. Use --overwrite-physical-v1 para substituir "
            "explicitamente dentro de tabelas_physical_v1"
        )

    existing_metadata = next(
        (
            metadata
            for state, metadata in states.values()
            if state == "identical" and metadata is not None
        ),
        None,
    )
    rewrite_all = bool(divergent and overwrite_physical_v1)
    timestamp = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if rewrite_all or existing_metadata is None
        else existing_metadata["timestamp_utc"]
    )
    common = {
        **provenance,
        "timestamp_utc": timestamp,
    }
    transaction: dict[Path, bytes] = {}
    written_names = []
    for name, path in paths.items():
        state, _ = states[name]
        if state == "identical" and not rewrite_all:
            continue
        metadata = {
            **provenance,
            "timestamp_utc": timestamp,
            "output_sha256": _sha256_bytes(payloads[name]),
        }
        transaction[path] = payloads[name]
        transaction[_sidecar_path(path)] = _json_bytes(metadata)
        written_names.append(name)
    if transaction:
        _transactional_replace(transaction)
    for name in written_names:
        frame = contrasts if name == "contrasts" else missingness
        if frame.empty:
            print(f"[WARN] {paths[name].name}: zero pixels válidos")
    if not transaction:
        stored = states["contrasts"][1]
        if stored is not None:
            common = {
                key: stored[key]
                for key in (
                    "dataset_sha256",
                    "domain_manifest_sha256",
                    "command",
                    "seed",
                    "timestamp_utc",
                )
            }
    return contrasts, missingness, common


def _read_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def read_paired_analysis(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê as duas tabelas somente após validar schemas e hashes."""
    table_dir = Path(table_dir)
    paths = {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }
    metadata = {name: _read_sidecar(path) for name, path in paths.items()}
    common_keys = (
        "dataset_sha256",
        "domain_manifest_sha256",
        "command",
        "seed",
        "timestamp_utc",
    )
    for key in common_keys:
        values = {meta.get(key) for meta in metadata.values()}
        if len(values) != 1:
            raise ValueError(f"{key} divergente entre sidecars")
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")
    if dataset_path is not None:
        expected = metadata["contrasts"]["dataset_sha256"]
        if sha256_file(Path(dataset_path)) != expected:
            raise ValueError("hash do dataset divergente")
    if domain_manifest_path is not None:
        expected = metadata["contrasts"]["domain_manifest_sha256"]
        if sha256_file(Path(domain_manifest_path)) != expected:
            raise ValueError("hash do manifesto de domínio divergente")

    contrasts = pd.read_csv(paths["contrasts"])
    missingness = pd.read_csv(paths["missingness"])
    if list(contrasts.columns) != CONTRAST_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de contrastes divergente")
    if list(missingness.columns) != LEDGER_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de missingness divergente")
    if contrasts.duplicated(["city_id", "year", "month"]).any():
        raise ValueError("contrastes contêm chaves cidade-ano-mês duplicadas")
    return contrasts, missingness, metadata["contrasts"]


def write_primary_inference(
    table_dir: Path,
    *,
    dataset_path: Path,
    domain_manifest_path: Path,
    command: str,
    seed: int = 42,
    n_resamples: int = 10_000,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê pares verificados e grava somente os dois outputs da Task 2."""
    table_dir = Path(table_dir)
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    contrasts, _, _ = read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=domain_manifest_path,
    )
    seasonal, difference = infer_primary_seasonal(
        contrasts,
        n_resamples=n_resamples,
        seed=seed,
    )
    paths = {
        name: table_dir / output_name
        for name, output_name in INFERENCE_OUTPUT_NAMES.items()
    }
    payloads = {
        "bootstrap": _csv_bytes(
            seasonal, paths["bootstrap"], BOOTSTRAP_REQUIRED_COLUMNS
        ),
        "djf_son_difference": _csv_bytes(
            difference,
            paths["djf_son_difference"],
            DIFFERENCE_REQUIRED_COLUMNS,
        ),
    }
    pair_path = table_dir / OUTPUT_NAMES["contrasts"]
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "paired_contrasts_sha256": sha256_file(pair_path),
        "command": command,
        "seed": int(seed),
        "n_resamples": int(n_resamples),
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
            "outputs existentes divergem e não foram alterados: "
            f"{divergent}. Use --overwrite-physical-v1 para substituir "
            "explicitamente dentro de tabelas_physical_v1"
        )

    existing_metadata = next(
        (
            metadata
            for state, metadata in states.values()
            if state == "identical" and metadata is not None
        ),
        None,
    )
    rewrite_all = bool(divergent and overwrite_physical_v1)
    timestamp = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if rewrite_all or existing_metadata is None
        else existing_metadata["timestamp_utc"]
    )
    transaction: dict[Path, bytes] = {}
    written_names = []
    for name, path in paths.items():
        state, _ = states[name]
        if state == "identical" and not rewrite_all:
            continue
        metadata = {
            **provenance,
            "timestamp_utc": timestamp,
            "output_sha256": _sha256_bytes(payloads[name]),
        }
        transaction[path] = payloads[name]
        transaction[_sidecar_path(path)] = _json_bytes(metadata)
        written_names.append(name)
    if transaction:
        _transactional_replace(transaction)
    for name in written_names:
        frame = seasonal if name == "bootstrap" else difference
        if frame.empty:
            print(f"[WARN] {paths[name].name}: zero pixels válidos")

    if not transaction:
        stored = states["bootstrap"][1]
        if stored is not None:
            return seasonal, difference, stored
    return seasonal, difference, {
        **provenance,
        "timestamp_utc": timestamp,
        "output_sha256": _sha256_bytes(payloads["bootstrap"]),
    }


def read_primary_inference(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê a inferência somente após validar schemas, sidecars e hashes."""
    table_dir = Path(table_dir)
    paths = {
        name: table_dir / output_name
        for name, output_name in INFERENCE_OUTPUT_NAMES.items()
    }
    metadata = {name: _read_sidecar(path) for name, path in paths.items()}
    common_keys = (
        "dataset_sha256",
        "domain_manifest_sha256",
        "paired_contrasts_sha256",
        "command",
        "seed",
        "n_resamples",
        "timestamp_utc",
    )
    for key in common_keys:
        values = {meta.get(key) for meta in metadata.values()}
        if len(values) != 1:
            raise ValueError(f"{key} divergente entre sidecars")
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")
    pair_path = table_dir / OUTPUT_NAMES["contrasts"]
    if sha256_file(pair_path) != metadata["bootstrap"][
        "paired_contrasts_sha256"
    ]:
        raise ValueError("hash da tabela de contrastes pareados divergente")
    if dataset_path is not None:
        if sha256_file(Path(dataset_path)) != metadata["bootstrap"][
            "dataset_sha256"
        ]:
            raise ValueError("hash do dataset divergente")
    if domain_manifest_path is not None:
        if sha256_file(Path(domain_manifest_path)) != metadata["bootstrap"][
            "domain_manifest_sha256"
        ]:
            raise ValueError("hash do manifesto de domínio divergente")

    seasonal = pd.read_csv(paths["bootstrap"])
    difference = pd.read_csv(paths["djf_son_difference"])
    if list(seasonal.columns) != BOOTSTRAP_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de bootstrap divergente")
    if list(difference.columns) != DIFFERENCE_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de diferença DJF-SON divergente")
    if seasonal.duplicated(["season", "estimator"]).any():
        raise ValueError("bootstrap contém estação-estimador duplicado")
    if difference.duplicated(["contrast", "estimator"]).any():
        raise ValueError("diferença contém contraste-estimador duplicado")
    return seasonal, difference, metadata["bootstrap"]
