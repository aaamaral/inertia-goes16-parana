"""Ablação calendário versus biofísica para contrastes cidade-mês."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from xgboost import DMatrix, XGBRegressor

try:
    from . import paired_contrasts as paired_module
    from .paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        MANIFEST_REQUIRED_COLUMNS,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        read_paired_analysis,
        sha256_file,
    )
except ImportError:  # pragma: no cover - execução direta em scripts/
    import paired_contrasts as paired_module
    from paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        MANIFEST_REQUIRED_COLUMNS,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        read_paired_analysis,
        sha256_file,
    )


MODEL_KEYS = ["city_id", "year", "month"]
CALENDAR_COLUMNS = ["month_sin", "month_cos", "year"]
COMPOSITION_COLUMNS = [
    "frac_agropecuaria",
    "frac_floresta",
    "frac_agua",
    "frac_outros",
]
CROP_STAGE_COLUMNS = [
    "agri_pland_emergencia",
    "agri_pland_desenvolvimento",
    "agri_pland_maturacao",
    "agri_pland_solo_nu",
    "agri_pland_palhada",
]
MOISTURE_COLUMNS = ["optram"]
BIOPHYSICS_COLUMNS = [
    *COMPOSITION_COLUMNS,
    *CROP_STAGE_COLUMNS,
    *MOISTURE_COLUMNS,
]
FEATURE_FAMILIES = {
    "calendar": CALENDAR_COLUMNS,
    "composition": COMPOSITION_COLUMNS,
    "crop_stage": CROP_STAGE_COLUMNS,
    "moisture": MOISTURE_COLUMNS,
}
MODEL_FEATURES = {
    "calendar": CALENDAR_COLUMNS,
    "biophysics": BIOPHYSICS_COLUMNS,
    "combined": [*CALENDAR_COLUMNS, *BIOPHYSICS_COLUMNS],
}
PARAM_GRID = {
    "model__n_estimators": [300, 600],
    "model__max_depth": [3, 6],
    "model__learning_rate": [0.03, 0.05],
}
ABLATION_REQUIRED_COLUMNS = [
    "validation",
    "model",
    "metric",
    "estimate",
    "ci_low",
    "ci_high",
    "n_pairs",
    "n_cities",
    "gate_status",
]
SHAP_REQUIRED_COLUMNS = [
    "family",
    "mean_abs_shap",
    "rank",
    "gate_status",
]
OUTPUT_NAMES = {
    "ablation": "tab_contrast_ablation.csv",
    "shap": "tab_contrast_grouped_shap.csv",
}
METRIC_DEFINITIONS = {
    "R2": "R2 OOF do modelo",
    "MAE": "MAE OOF do modelo",
    "delta_r2": "R2_combined - R2_calendar",
    "mae_gain": "MAE_calendar - MAE_combined",
    "mae_reduction": (
        "(MAE_calendar - MAE_combined) / MAE_calendar; "
        "0.2147 = 21.47%"
    ),
}


def _reject_na(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} sem colunas obrigatórias: {missing}")
    bad = [column for column in columns if frame[column].isna().any()]
    if bad:
        raise ValueError(f"{label} contém NA nas chaves: {bad}")


def derive_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    """Deriva a codificação circular congelada, sem parâmetros ajustáveis."""
    if "month" not in frame.columns:
        raise ValueError("dados sem coluna obrigatória: month")
    month = pd.to_numeric(frame["month"], errors="coerce")
    valid = month.notna() & month.between(1, 12) & month.mod(1).eq(0)
    if not valid.all():
        raise ValueError("month deve conter inteiros no intervalo [1, 12]")
    result = frame.copy()
    angle = 2.0 * np.pi * month.to_numpy(dtype=float) / 12.0
    result["month_sin"] = np.sin(angle)
    result["month_cos"] = np.cos(angle)
    return result


def _numeric_array(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.to_numpy(dtype=float, na_value=np.nan)


def aggregate_surroundings_predictors(
    domain: pd.DataFrame,
    pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Agrega medianas somente de pixels periurbanos da mesma célula."""
    _require_columns(
        domain,
        [*MODEL_KEYS, "strata", *BIOPHYSICS_COLUMNS],
        "dataset do domínio",
    )
    _require_columns(pairs, [*MODEL_KEYS, "delta"], "contrastes pareados")
    _reject_na(domain, MODEL_KEYS, "dataset do domínio")
    _reject_na(pairs, MODEL_KEYS, "contrastes pareados")
    if pairs.duplicated(MODEL_KEYS).any():
        raise ValueError("contrastes contêm chaves cidade-ano-mês duplicadas")

    surroundings = domain.loc[
        domain["strata"].eq("periurban"),
        [*MODEL_KEYS, *BIOPHYSICS_COLUMNS],
    ].copy()
    for column in BIOPHYSICS_COLUMNS:
        numeric = _numeric_array(surroundings[column])
        surroundings[column] = np.where(
            np.isfinite(numeric), numeric, np.nan
        )
    aggregated = (
        surroundings.groupby(MODEL_KEYS, as_index=False, sort=True)[
            BIOPHYSICS_COLUMNS
        ]
        .median()
    )
    result = pairs[[*MODEL_KEYS, "delta"]].merge(
        aggregated,
        on=MODEL_KEYS,
        how="left",
        validate="one_to_one",
    )
    result = derive_calendar(result)
    return result.sort_values(MODEL_KEYS).reset_index(drop=True)


def load_contrast_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
) -> tuple[pd.DataFrame, dict]:
    """Lê pares verificados e agrega covariáveis no domínio físico congelado."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
    actual_manifest_hash = sha256_file(domain_manifest_path)
    if actual_manifest_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            "hash do manifesto de domínio divergente: "
            f"esperado={expected_manifest_sha256}; "
            f"observado={actual_manifest_hash}"
        )
    pairs, _, pairs_meta = read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=domain_manifest_path,
    )
    manifest = pd.read_csv(domain_manifest_path)
    _require_columns(
        manifest, MANIFEST_REQUIRED_COLUMNS, "manifesto de domínio"
    )
    _reject_duplicate_keys(manifest, "manifesto de domínio")
    if not pd.api.types.is_bool_dtype(manifest["domain_valid"]):
        raise ValueError("domain_valid deve ser booleano")

    columns = [
        *KEY_COLUMNS,
        "strata",
        "n_valid_hours",
        "dtc_r2",
        *BIOPHYSICS_COLUMNS,
    ]
    dataset = pd.read_parquet(dataset_path, columns=columns)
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
    model_frame = aggregate_surroundings_predictors(
        domain.loc[quality].reset_index(drop=True),
        pairs,
    )
    return model_frame, pairs_meta


def build_model_pipeline(
    *,
    n_estimators: int = 300,
    max_depth: int = 3,
    learning_rate: float = 0.03,
    seed: int = 42,
) -> Pipeline:
    """Cria o pipeline; a imputação é ajustada apenas no treino do fold."""
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def outer_cv_splits(
    frame: pd.DataFrame,
    validation: str,
    *,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Retorna folds espaciais por cidade ou temporais leave-one-year-out."""
    _reject_na(frame, ["city_id", "year"], "dados de modelagem")
    if validation == "spatial":
        if frame["city_id"].nunique() < 5:
            raise ValueError("validação espacial requer ao menos cinco cidades")
        splitter = GroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        return [
            (train, test, f"fold={fold}")
            for fold, (train, test) in enumerate(
                splitter.split(frame, groups=frame["city_id"]),
                start=1,
            )
        ]
    if validation == "temporal":
        if frame["year"].nunique() < 2:
            raise ValueError("validação temporal requer ao menos dois anos")
        splitter = LeaveOneGroupOut()
        return [
            (
                train,
                test,
                f"year={frame.iloc[test]['year'].iloc[0]}",
            )
            for train, test in splitter.split(
                frame,
                groups=frame["year"],
            )
        ]
    raise ValueError("validation deve ser spatial ou temporal")


def _numeric_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    values = {
        column: _numeric_array(frame[column])
        for column in columns
    }
    result = pd.DataFrame(values, index=frame.index)
    return result.replace([np.inf, -np.inf], np.nan)


def nested_oof_predictions(
    frame: pd.DataFrame,
    *,
    validation: str,
    model: str,
    seed: int = 42,
    param_grid: dict | None = None,
) -> pd.DataFrame:
    """Ajusta tuning GroupKFold(3) integralmente dentro de cada fold externo."""
    if model not in MODEL_FEATURES:
        raise ValueError(f"modelo desconhecido: {model}")
    _require_columns(
        frame,
        [*MODEL_KEYS, "delta", *MODEL_FEATURES[model]],
        "dados de modelagem",
    )
    _reject_na(frame, MODEL_KEYS, "dados de modelagem")
    working = derive_calendar(frame)
    response = _numeric_array(working["delta"])
    finite_response = np.isfinite(response)
    working = working.loc[finite_response].copy().reset_index(drop=True)
    working["delta"] = response[finite_response]
    working["row_id"] = np.arange(len(working), dtype=int)
    if working["city_id"].nunique() < 5 and validation == "spatial":
        raise ValueError("validação espacial requer ao menos cinco cidades")

    records: list[pd.DataFrame] = []
    features = MODEL_FEATURES[model]
    for train_index, test_index, fold_label in outer_cv_splits(
        working,
        validation,
        seed=seed,
    ):
        train = working.iloc[train_index]
        test = working.iloc[test_index]
        if train["city_id"].nunique() < 3:
            raise ValueError("CV interna requer ao menos três cidades no treino")
        search = GridSearchCV(
            build_model_pipeline(seed=seed),
            param_grid=PARAM_GRID if param_grid is None else param_grid,
            cv=GroupKFold(n_splits=3),
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
        )
        search.fit(
            _numeric_features(train, features),
            train["delta"].to_numpy(dtype=float),
            groups=train["city_id"].to_numpy(),
        )
        prediction = search.predict(_numeric_features(test, features))
        fold = test[[*MODEL_KEYS, "row_id"]].copy()
        fold["y_true"] = test["delta"].to_numpy(dtype=float)
        fold["y_pred"] = prediction
        fold["fold"] = fold_label
        fold["validation"] = validation
        fold["model"] = model
        fold["best_params"] = json.dumps(
            search.best_params_,
            sort_keys=True,
            separators=(",", ":"),
        )
        records.append(fold)
    result = pd.concat(records, ignore_index=True)
    if result["row_id"].duplicated().any() or len(result) != len(working):
        raise RuntimeError("predições OOF não cobrem cada par exatamente uma vez")
    return result.sort_values("row_id").reset_index(drop=True)


def _cluster_statistics(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    required = [
        "city_id",
        "y_true",
        "y_pred_reference",
        "y_pred_candidate",
    ]
    _require_columns(frame, required, "predições OOF pareadas")
    _reject_na(frame, ["city_id"], "predições OOF pareadas")
    numeric = pd.DataFrame(
        {
            column: _numeric_array(frame[column])
            for column in (
                "y_true",
                "y_pred_reference",
                "y_pred_candidate",
            )
        },
        index=frame.index,
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("predições OOF pareadas devem ser finitas")
    work = frame[["city_id"]].join(numeric)
    work["y2"] = work["y_true"] ** 2
    work["sse_reference"] = (
        work["y_true"] - work["y_pred_reference"]
    ) ** 2
    work["sse_candidate"] = (
        work["y_true"] - work["y_pred_candidate"]
    ) ** 2
    work["ae_reference"] = (
        work["y_true"] - work["y_pred_reference"]
    ).abs()
    work["ae_candidate"] = (
        work["y_true"] - work["y_pred_candidate"]
    ).abs()
    grouped = work.groupby("city_id", sort=True).agg(
        n=("y_true", "size"),
        sum_y=("y_true", "sum"),
        sum_y2=("y2", "sum"),
        sse_reference=("sse_reference", "sum"),
        sse_candidate=("sse_candidate", "sum"),
        ae_reference=("ae_reference", "sum"),
        ae_candidate=("ae_candidate", "sum"),
    )
    return grouped.index.to_numpy(), grouped.to_numpy(dtype=float)


def _metric_from_sums(sums: np.ndarray, metric: str) -> np.ndarray:
    values = np.atleast_2d(sums)
    n = values[:, 0]
    if metric == "mae":
        result = (values[:, 5] - values[:, 6]) / n
    elif metric == "mae_reduction":
        reference_absolute_error = values[:, 5]
        result = np.divide(
            reference_absolute_error - values[:, 6],
            reference_absolute_error,
            out=np.full_like(reference_absolute_error, np.nan),
            where=reference_absolute_error > 0,
        )
    elif metric == "r2":
        sst = values[:, 2] - values[:, 1] ** 2 / n
        result = (values[:, 3] - values[:, 4]) / sst
        result = np.where(sst > 0, result, np.nan)
    else:
        raise ValueError("metric deve ser r2, mae ou mae_reduction")
    return result


def _bca_interval(
    bootstrap_values: np.ndarray,
    estimate: float,
    jackknife_values: np.ndarray,
) -> tuple[float, float]:
    bootstrap_values = bootstrap_values[np.isfinite(bootstrap_values)]
    jackknife_values = jackknife_values[np.isfinite(jackknife_values)]
    if (
        len(bootstrap_values) < 2
        or len(jackknife_values) < 3
        or not np.isfinite(estimate)
    ):
        return np.nan, np.nan
    less = np.count_nonzero(bootstrap_values < estimate)
    equal = np.count_nonzero(bootstrap_values == estimate)
    proportion = (less + 0.5 * equal) / len(bootstrap_values)
    epsilon = 1.0 / (2.0 * len(bootstrap_values))
    z0 = norm.ppf(np.clip(proportion, epsilon, 1.0 - epsilon))
    centered = np.mean(jackknife_values) - jackknife_values
    denominator = 6.0 * np.sum(centered**2) ** 1.5
    acceleration = (
        float(np.sum(centered**3) / denominator)
        if denominator > 0
        else 0.0
    )
    adjusted = []
    for alpha in (0.025, 0.975):
        z_alpha = norm.ppf(alpha)
        divisor = 1.0 - acceleration * (z0 + z_alpha)
        probability = norm.cdf(
            z0 + (z0 + z_alpha) / divisor
        )
        adjusted.append(float(np.clip(probability, 0.0, 1.0)))
    low, high = np.quantile(bootstrap_values, adjusted)
    return float(low), float(high)


def paired_cluster_bca(
    oof: pd.DataFrame,
    *,
    metric: str,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """BCa pareado reamostrando cidades e preservando todas as suas linhas."""
    if n_resamples < 1:
        raise ValueError("n_resamples deve ser positivo")
    cities, statistics = _cluster_statistics(oof)
    n_cities = len(cities)
    if n_cities < 3:
        raise ValueError("bootstrap BCa requer ao menos três cidades")
    metric = metric.casefold()
    total = statistics.sum(axis=0)
    estimate = float(_metric_from_sums(total, metric)[0])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(
        0,
        n_cities,
        size=(n_resamples, n_cities),
    )
    bootstrap_sums = statistics[sampled].sum(axis=1)
    bootstrap_values = _metric_from_sums(bootstrap_sums, metric)
    jackknife_sums = total - statistics
    jackknife_values = _metric_from_sums(jackknife_sums, metric)
    ci_low, ci_high = _bca_interval(
        bootstrap_values,
        estimate,
        jackknife_values,
    )
    return {
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_pairs": int(total[0]),
        "n_cities": n_cities,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def bio_gate(comparisons: pd.DataFrame) -> dict[str, str]:
    """Aplica os quatro critérios em ambas as validações."""
    required = [
        "validation",
        "delta_r2",
        "r2_ci_low",
        "r2_ci_high",
        "mae_reduction",
        "mae_reduction_ci_low",
        "mae_reduction_ci_high",
        "mae_diff_ci_low",
        "mae_diff_ci_high",
    ]
    _require_columns(comparisons, required, "comparações do gate")
    reasons: list[str] = []
    for validation in ("spatial", "temporal"):
        rows = comparisons.loc[
            comparisons["validation"].eq(validation)
        ]
        if len(rows) != 1:
            reasons.append(f"{validation}:missing_or_duplicate_validation")
            continue
        row = rows.iloc[0]
        if not np.isfinite(row["delta_r2"]) or row["delta_r2"] < 0.02:
            reasons.append(f"{validation}:delta_r2_below_0.02")
        if (
            not np.isfinite(row["mae_reduction"])
            or row["mae_reduction"] < 0.02
        ):
            reasons.append(f"{validation}:mae_reduction_below_0.02")
        if not (
            np.isfinite(row["r2_ci_low"])
            and np.isfinite(row["r2_ci_high"])
            and row["r2_ci_low"] > 0
        ):
            reasons.append(f"{validation}:r2_ci_not_positive")
        if not (
            np.isfinite(row["mae_reduction_ci_low"])
            and np.isfinite(row["mae_reduction_ci_high"])
            and row["mae_reduction_ci_low"] > 0
        ):
            reasons.append(
                f"{validation}:mae_reduction_ci_not_positive"
            )
    if reasons:
        return {
            "gate_status": "covaries_only",
            "gate_reasons": "|".join(reasons),
        }
    return {"gate_status": "PASS", "gate_reasons": "all_pass"}


def _paired_oof(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
) -> pd.DataFrame:
    columns = [*MODEL_KEYS, "row_id", "y_true", "y_pred"]
    paired = reference[columns].merge(
        candidate[columns],
        on=[*MODEL_KEYS, "row_id", "y_true"],
        how="inner",
        validate="one_to_one",
        suffixes=("_reference", "_candidate"),
    )
    if len(paired) != len(reference) or len(paired) != len(candidate):
        raise RuntimeError("predições OOF dos modelos não estão pareadas")
    return paired.rename(
        columns={
            "y_pred_reference": "y_pred_reference",
            "y_pred_candidate": "y_pred_candidate",
        }
    )


def evaluate_ablation(
    frame: pd.DataFrame,
    *,
    seed: int = 42,
    n_resamples: int = 10_000,
    param_grid: dict | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Executa os três modelos nos dois esquemas e aplica o gate material."""
    response = _numeric_array(frame["delta"])
    finite_response = np.isfinite(response)
    working = frame.loc[finite_response].copy().reset_index(drop=True)
    working["delta"] = response[finite_response]
    oof: dict[tuple[str, str], pd.DataFrame] = {}
    comparisons = []
    for validation in ("spatial", "temporal"):
        for model in ("calendar", "biophysics", "combined"):
            oof[(validation, model)] = nested_oof_predictions(
                working,
                validation=validation,
                model=model,
                seed=seed,
                param_grid=param_grid,
            )
        paired = _paired_oof(
            oof[(validation, "calendar")],
            oof[(validation, "combined")],
        )
        r2_delta = paired_cluster_bca(
            paired,
            metric="r2",
            n_resamples=n_resamples,
            seed=seed,
        )
        mae_delta = paired_cluster_bca(
            paired,
            metric="mae",
            n_resamples=n_resamples,
            seed=seed,
        )
        mae_reduction = paired_cluster_bca(
            paired,
            metric="mae_reduction",
            n_resamples=n_resamples,
            seed=seed,
        )
        comparisons.append(
            {
                "validation": validation,
                "delta_r2": r2_delta["estimate"],
                "r2_ci_low": r2_delta["ci_low"],
                "r2_ci_high": r2_delta["ci_high"],
                "mae_reduction": mae_reduction["estimate"],
                "mae_reduction_ci_low": mae_reduction["ci_low"],
                "mae_reduction_ci_high": mae_reduction["ci_high"],
                "mae_diff": mae_delta["estimate"],
                "mae_diff_ci_low": mae_delta["ci_low"],
                "mae_diff_ci_high": mae_delta["ci_high"],
            }
        )
    comparison_frame = pd.DataFrame(comparisons)
    gate = bio_gate(comparison_frame)

    rows = []
    comparison_by_validation = comparison_frame.set_index("validation")
    for validation in ("spatial", "temporal"):
        comparison = comparison_by_validation.loc[validation]
        for model in ("calendar", "biophysics", "combined"):
            prediction = oof[(validation, model)]
            estimates = {
                "R2": r2_score(prediction["y_true"], prediction["y_pred"]),
                "MAE": mean_absolute_error(
                    prediction["y_true"],
                    prediction["y_pred"],
                ),
            }
            for metric, estimate in estimates.items():
                rows.append(
                    {
                        "validation": validation,
                        "model": model,
                        "metric": metric,
                        "estimate": float(estimate),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n_pairs": len(prediction),
                        "n_cities": prediction["city_id"].nunique(),
                        "gate_status": gate["gate_status"],
                    }
                )
        combined = oof[(validation, "combined")]
        for metric, estimate, ci_low, ci_high in (
            (
                "delta_r2",
                comparison["delta_r2"],
                comparison["r2_ci_low"],
                comparison["r2_ci_high"],
            ),
            (
                "mae_gain",
                comparison["mae_diff"],
                comparison["mae_diff_ci_low"],
                comparison["mae_diff_ci_high"],
            ),
            (
                "mae_reduction",
                comparison["mae_reduction"],
                comparison["mae_reduction_ci_low"],
                comparison["mae_reduction_ci_high"],
            ),
        ):
            rows.append(
                {
                    "validation": validation,
                    "model": "combined_minus_calendar",
                    "metric": metric,
                    "estimate": float(estimate),
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "n_pairs": len(combined),
                    "n_cities": combined["city_id"].nunique(),
                    "gate_status": gate["gate_status"],
                }
            )
    details = {
        "comparisons": comparisons,
        "oof": oof,
    }
    return (
        pd.DataFrame(rows, columns=ABLATION_REQUIRED_COLUMNS),
        gate,
        details,
    )


def missingness_report(frame: pd.DataFrame) -> dict:
    """Documenta exclusão de resposta e imputação intra-fold por modelo."""
    encoded = derive_calendar(frame)
    response = _numeric_array(encoded["delta"])
    response_missing = int((~np.isfinite(response)).sum())
    report = {}
    for model, features in MODEL_FEATURES.items():
        variables = {}
        for feature in features:
            numeric = _numeric_array(encoded[feature])
            variables[feature] = {
                "n_missing": int((~np.isfinite(numeric)).sum()),
                "policy": (
                    "deterministic_from_month"
                    if feature in ("month_sin", "month_cos")
                    else "train_fold_median"
                ),
            }
        report[model] = {
            "n_input": len(encoded),
            "n_used": len(encoded) - response_missing,
            "n_excluded_response": response_missing,
            "n_excluded_predictor": 0,
            "predictor_policy": "train_fold_median_no_global_fit",
            "variables": variables,
        }
    return report


def grouped_shap_table(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Soma |SHAP| dentro de família e calcula a média entre pares."""
    values = np.asarray(shap_values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError("dimensão de SHAP incompatível com os preditores")
    if set(feature_names) != set(MODEL_FEATURES["combined"]):
        raise ValueError("SHAP deve usar exatamente os preditores combinados")
    records = []
    for family, members in FEATURE_FAMILIES.items():
        indices = [feature_names.index(member) for member in members]
        score = np.abs(values[:, indices]).sum(axis=1).mean()
        records.append(
            {
                "family": family,
                "mean_abs_shap": float(score),
                "rank": np.nan,
                "gate_status": "PASS",
            }
        )
    result = pd.DataFrame(records, columns=SHAP_REQUIRED_COLUMNS)
    result = result.sort_values(
        "mean_abs_shap",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1, dtype=int)
    return result[SHAP_REQUIRED_COLUMNS]


def shap_after_gate(
    gate_status: str,
    compute: Callable[[], pd.DataFrame],
) -> pd.DataFrame:
    """Impede qualquer ajuste/SHAP quando o gate material falha."""
    if gate_status != "PASS":
        return pd.DataFrame(
            [
                {
                    "family": "not_computed",
                    "mean_abs_shap": np.nan,
                    "rank": np.nan,
                    "gate_status": "covaries_only",
                }
            ],
            columns=SHAP_REQUIRED_COLUMNS,
        )
    result = compute()
    if list(result.columns) != SHAP_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela SHAP divergente")
    return result


def _fit_grouped_shap(
    frame: pd.DataFrame,
    *,
    seed: int,
    param_grid: dict | None,
) -> pd.DataFrame:
    response = _numeric_array(frame["delta"])
    finite_response = np.isfinite(response)
    working = derive_calendar(
        frame.loc[finite_response].copy().reset_index(drop=True)
    )
    working["delta"] = response[finite_response]
    features = MODEL_FEATURES["combined"]
    search = GridSearchCV(
        build_model_pipeline(seed=seed),
        param_grid=PARAM_GRID if param_grid is None else param_grid,
        cv=GroupKFold(n_splits=3),
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        refit=True,
    )
    X = _numeric_features(working, features)
    y = _numeric_array(working["delta"])
    search.fit(X, y, groups=working["city_id"].to_numpy())
    pipeline = search.best_estimator_
    transformed = pipeline.named_steps["imputer"].transform(X)
    booster = pipeline.named_steps["model"].get_booster()
    contributions = booster.predict(
        DMatrix(transformed, feature_names=features),
        pred_contribs=True,
    )
    return grouped_shap_table(contributions[:, :-1], features)


def _warn_if_empty(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        print(f"[WARN] {path.name}: zero pixels válidos")


def _paths(table_dir: Path) -> dict[str, Path]:
    return {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }


def write_contrast_prediction(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    command: str,
    seed: int = 42,
    n_resamples: int = 10_000,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
    overwrite_physical_v1: bool = False,
    param_grid: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calcula e grava ablação/SHAP numa única transação atômica."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    frame, pairs_meta = load_contrast_domain(
        dataset_path,
        domain_manifest_path,
        table_dir,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    missingness = missingness_report(frame)
    ablation, gate, _ = evaluate_ablation(
        frame,
        seed=seed,
        n_resamples=n_resamples,
        param_grid=param_grid,
    )
    shap = shap_after_gate(
        gate["gate_status"],
        lambda: _fit_grouped_shap(
            frame,
            seed=seed,
            param_grid=param_grid,
        ),
    )
    paths = _paths(table_dir)
    payloads = {
        "ablation": _csv_bytes(
            ablation,
            paths["ablation"],
            ABLATION_REQUIRED_COLUMNS,
        ),
        "shap": _csv_bytes(
            shap,
            paths["shap"],
            SHAP_REQUIRED_COLUMNS,
        ),
    }
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "paired_contrasts_sha256": sha256_file(
            table_dir / "tab_primary_paired_contrasts.csv"
        ),
        "code_sha256": sha256_file(Path(__file__)),
        "command": command,
        "seed": int(seed),
        "n_resamples": int(n_resamples),
        "gate_status": gate["gate_status"],
        "gate_reasons": gate["gate_reasons"],
        "metric_definitions": METRIC_DEFINITIONS,
        "missingness": missingness,
        "paired_analysis_seed": pairs_meta["seed"],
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
        stored = states["ablation"][1]
        return ablation, shap, stored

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
    for name, frame_output in (("ablation", ablation), ("shap", shap)):
        _warn_if_empty(frame_output, paths[name])
    return ablation, shap, {
        **provenance,
        "timestamp_utc": timestamp,
        "output_sha256": _sha256_bytes(payloads["ablation"]),
    }


def _read_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def read_contrast_prediction(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
    paired_contrasts_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê outputs somente após validar schemas, sidecars e hashes."""
    table_dir = Path(table_dir)
    paths = _paths(table_dir)
    metadata = {name: _read_sidecar(path) for name, path in paths.items()}
    common_keys = (
        "dataset_sha256",
        "domain_manifest_sha256",
        "paired_contrasts_sha256",
        "code_sha256",
        "command",
        "seed",
        "n_resamples",
        "gate_status",
        "gate_reasons",
        "metric_definitions",
        "missingness",
        "paired_analysis_seed",
        "timestamp_utc",
    )
    for key in common_keys:
        values = {
            json.dumps(meta.get(key), sort_keys=True)
            for meta in metadata.values()
        }
        if len(values) != 1:
            raise ValueError(f"{key} divergente entre sidecars")
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")

    primary_path = (
        Path(paired_contrasts_path)
        if paired_contrasts_path is not None
        else table_dir / "tab_primary_paired_contrasts.csv"
    )
    if (
        metadata["ablation"]["paired_contrasts_sha256"]
        != sha256_file(primary_path)
    ):
        raise ValueError("hash dos contrastes pareados divergente")
    if dataset_path is not None and metadata["ablation"][
        "dataset_sha256"
    ] != sha256_file(Path(dataset_path)):
        raise ValueError("hash do dataset divergente")
    if domain_manifest_path is not None and metadata["ablation"][
        "domain_manifest_sha256"
    ] != sha256_file(Path(domain_manifest_path)):
        raise ValueError("hash do manifesto de domínio divergente")

    ablation = pd.read_csv(paths["ablation"])
    shap = pd.read_csv(paths["shap"])
    if list(ablation.columns) != ABLATION_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de ablação divergente")
    if list(shap.columns) != SHAP_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela SHAP divergente")
    ablation_keys = ["validation", "model", "metric"]
    if ablation[ablation_keys].isna().any().any():
        raise ValueError("tabela de ablação contém chaves nulas")
    if ablation.duplicated(ablation_keys).any():
        raise ValueError("tabela de ablação contém chaves duplicadas")
    if shap[["family", "gate_status"]].isna().any().any():
        raise ValueError("tabela SHAP contém chaves nulas")
    if shap["family"].duplicated().any():
        raise ValueError("tabela SHAP contém famílias duplicadas")
    return ablation, shap, metadata["ablation"]
