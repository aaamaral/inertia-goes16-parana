from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import contrast_prediction as contrast_module
from scripts.contrast_prediction import (
    ABLATION_REQUIRED_COLUMNS,
    BIOPHYSICS_COLUMNS,
    CALENDAR_COLUMNS,
    FEATURE_FAMILIES,
    SHAP_REQUIRED_COLUMNS,
    aggregate_surroundings_predictors,
    bio_gate,
    build_model_pipeline,
    derive_calendar,
    evaluate_ablation,
    grouped_shap_table,
    missingness_report,
    nested_oof_predictions,
    outer_cv_splits,
    paired_cluster_bca,
    read_contrast_prediction,
    shap_after_gate,
    write_contrast_prediction,
)
from scripts.paired_contrasts import (
    sha256_file,
    write_paired_analysis,
)


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"
KEYS = ["city_id", "year", "month"]


def _pair(city=1, year=2022, month=1, delta=10.0):
    return {
        "city_id": city,
        "year": year,
        "month": month,
        "season": "DJF",
        "P_urban": 20.0,
        "P_surroundings": 10.0,
        "delta": delta,
        "n_urban": 1,
        "n_surroundings": 2,
    }


def _predictors(value=1.0):
    return {column: value for column in BIOPHYSICS_COLUMNS}


def _pixel(
    *,
    city=1,
    pixel="p1",
    year=2022,
    month=1,
    strata="periurban",
    value=1.0,
    **overrides,
):
    season = (
        "DJF"
        if month in (12, 1, 2)
        else "MAM"
        if month in (3, 4, 5)
        else "JJA"
        if month in (6, 7, 8)
        else "SON"
    )
    row = {
        "city_id": city,
        "goes_pixel_id": pixel,
        "year": year,
        "month": month,
        "season": season,
        "strata": strata,
        "P": 10.0,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
        **_predictors(value),
    }
    row.update(overrides)
    return row


def _model_frame(n_cities=10, years=(2021, 2022, 2023)):
    rows = []
    for city in range(1, n_cities + 1):
        for year in years:
            month = (city + year) % 12 + 1
            row = {
                "city_id": city,
                "year": year,
                "month": month,
                "delta": city * 0.5 + month * 0.2,
                **_predictors(float(city)),
            }
            rows.append(row)
    return derive_calendar(pd.DataFrame(rows))


def test_predictor_groups_and_calendar_encoding_are_exact():
    assert ABLATION_REQUIRED_COLUMNS == [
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
    assert CALENDAR_COLUMNS == ["month_sin", "month_cos", "year"]
    assert BIOPHYSICS_COLUMNS == [
        "frac_agropecuaria",
        "frac_floresta",
        "frac_agua",
        "frac_outros",
        "agri_pland_emergencia",
        "agri_pland_desenvolvimento",
        "agri_pland_maturacao",
        "agri_pland_solo_nu",
        "agri_pland_palhada",
        "optram",
    ]
    assert FEATURE_FAMILIES == {
        "calendar": CALENDAR_COLUMNS,
        "composition": BIOPHYSICS_COLUMNS[:4],
        "crop_stage": BIOPHYSICS_COLUMNS[4:9],
        "moisture": ["optram"],
    }

    encoded = derive_calendar(pd.DataFrame({"month": [1, 3, 6, 12]}))
    angle = 2 * np.pi * np.array([1, 3, 6, 12]) / 12
    np.testing.assert_allclose(encoded["month_sin"], np.sin(angle))
    np.testing.assert_allclose(encoded["month_cos"], np.cos(angle))


def test_surroundings_aggregation_uses_only_same_city_year_month_periurban():
    raw = pd.DataFrame(
        [
            _pixel(pixel="p1", value=1.0),
            _pixel(pixel="p2", value=3.0),
            _pixel(pixel="urban", strata="urban", value=999.0),
            _pixel(city=2, pixel="other-city", value=777.0),
            _pixel(year=2023, pixel="other-year", value=555.0),
            _pixel(month=2, pixel="other-month", value=333.0),
        ]
    )
    pairs = pd.DataFrame([_pair()])

    result = aggregate_surroundings_predictors(raw, pairs)

    assert result.loc[0, KEYS + ["delta"]].to_dict() == {
        "city_id": 1,
        "year": 2022,
        "month": 1,
        "delta": 10.0,
    }
    assert result.loc[0, BIOPHYSICS_COLUMNS].to_dict() == {
        column: 2.0 for column in BIOPHYSICS_COLUMNS
    }
    assert len(result) == 1


def test_pipeline_fits_median_imputation_inside_training_fold_only():
    pipeline = build_model_pipeline(n_estimators=1, max_depth=1)
    train = pd.DataFrame({"optram": [1.0, np.nan, 3.0]})
    test = pd.DataFrame({"optram": [1000.0, np.nan]})
    target = np.array([1.0, 2.0, 3.0])

    pipeline.fit(train, target)

    assert pipeline.named_steps["imputer"].statistics_[0] == 2.0
    transformed = pipeline.named_steps["imputer"].transform(test)
    assert transformed[1, 0] == 2.0
    params = pipeline.named_steps["model"].get_params()
    assert params["objective"] == "reg:squarederror"
    assert params["subsample"] == 0.8
    assert params["colsample_bytree"] == 0.8
    assert params["random_state"] == 42
    assert params["n_jobs"] == 1


def test_outer_splits_are_deterministic_and_obey_spatial_temporal_groups():
    frame = _model_frame()
    spatial_a = outer_cv_splits(frame, "spatial", seed=42)
    spatial_b = outer_cv_splits(frame, "spatial", seed=42)
    assert len(spatial_a) == 5
    for (train_a, test_a, label_a), (train_b, test_b, label_b) in zip(
        spatial_a, spatial_b
    ):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
        assert label_a == label_b
        assert set(frame.iloc[train_a]["city_id"]).isdisjoint(
            frame.iloc[test_a]["city_id"]
        )

    temporal = outer_cv_splits(frame, "temporal", seed=42)
    assert len(temporal) == frame["year"].nunique()
    for train, test, label in temporal:
        assert frame.iloc[test]["year"].nunique() == 1
        assert label == f"year={frame.iloc[test]['year'].iloc[0]}"
        assert set(frame.iloc[train]["year"]).isdisjoint(
            frame.iloc[test]["year"]
        )


def test_nested_oof_tuning_passes_training_city_groups_to_inner_cv(
    monkeypatch,
):
    calls = []

    class FakeSearch:
        def __init__(self, estimator, param_grid, cv, **kwargs):
            assert cv.n_splits == 3
            self.best_params_ = {
                "model__n_estimators": 300,
                "model__max_depth": 3,
                "model__learning_rate": 0.03,
            }

        def fit(self, X, y, groups):
            calls.append(
                {
                    "index": set(X.index),
                    "groups": set(groups),
                    "mean": float(np.mean(y)),
                }
            )
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    monkeypatch.setattr(contrast_module, "GridSearchCV", FakeSearch)
    frame = _model_frame()

    oof = nested_oof_predictions(
        frame,
        validation="spatial",
        model="calendar",
        seed=42,
    )

    assert len(calls) == 5
    assert len(oof) == len(frame)
    assert not oof["y_pred"].isna().any()
    assert oof["row_id"].is_unique
    for call in calls:
        assert call["groups"] == set(frame.loc[list(call["index"]), "city_id"])


def _gate_frame():
    return pd.DataFrame(
        [
            {
                "validation": validation,
                "delta_r2": 0.03,
                "r2_ci_low": 0.01,
                "r2_ci_high": 0.05,
                "mae_reduction": 0.03,
                "mae_reduction_ci_low": 0.01,
                "mae_reduction_ci_high": 0.05,
                "mae_diff_ci_low": 0.1,
                "mae_diff_ci_high": 0.5,
            }
            for validation in ("spatial", "temporal")
        ]
    )


@pytest.mark.parametrize(
    ("column", "validation", "value", "expected_reason"),
    [
        ("delta_r2", "spatial", 0.019, "spatial:delta_r2_below_0.02"),
        ("mae_reduction", "temporal", 0.019, "temporal:mae_reduction_below_0.02"),
        ("r2_ci_low", "spatial", 0.0, "spatial:r2_ci_not_positive"),
        (
            "mae_reduction_ci_low",
            "temporal",
            -0.1,
            "temporal:mae_reduction_ci_not_positive",
        ),
    ],
)
def test_bio_gate_passes_only_when_every_condition_holds_in_both_validations(
    column, validation, value, expected_reason
):
    passing = bio_gate(_gate_frame())
    assert passing == {"gate_status": "PASS", "gate_reasons": "all_pass"}

    failing = _gate_frame()
    failing.loc[failing["validation"].eq(validation), column] = value
    result = bio_gate(failing)
    assert result["gate_status"] == "covaries_only"
    assert expected_reason in result["gate_reasons"]


def test_cluster_bca_is_deterministic_and_keeps_all_city_year_rows():
    rows = []
    for city in range(1, 9):
        for year in (2021, 2022, 2023):
            truth = city + (year - 2021)
            rows.append(
                {
                    "city_id": city,
                    "year": year,
                    "y_true": truth,
                    "y_pred_reference": truth + city * 0.2,
                    "y_pred_candidate": truth + city * 0.02,
                }
            )
    oof = pd.DataFrame(rows)

    r2_a = paired_cluster_bca(
        oof, metric="r2", n_resamples=999, seed=42
    )
    r2_b = paired_cluster_bca(
        oof, metric="r2", n_resamples=999, seed=42
    )
    mae = paired_cluster_bca(
        oof, metric="mae", n_resamples=999, seed=42
    )
    mae_reduction = paired_cluster_bca(
        oof, metric="mae_reduction", n_resamples=999, seed=42
    )

    assert r2_a == r2_b
    assert r2_a["estimate"] > 0
    assert mae["estimate"] > 0
    assert mae_reduction["estimate"] == pytest.approx(0.9)
    assert mae_reduction["ci_low"] > 0
    assert mae_reduction["ci_high"] > 0
    assert r2_a["n_pairs"] == len(oof)
    assert r2_a["n_cities"] == oof["city_id"].nunique()
    assert r2_a["n_resamples"] == 999


def test_mae_reduction_bca_handles_zero_reference_mae_without_warning():
    oof = pd.DataFrame(
        {
            "city_id": [1, 2, 3],
            "y_true": [1.0, 2.0, 3.0],
            "y_pred_reference": [1.0, 2.0, 3.0],
            "y_pred_candidate": [1.0, 2.0, 3.0],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        result = paired_cluster_bca(
            oof,
            metric="mae_reduction",
            n_resamples=99,
            seed=42,
        )

    assert caught == []
    assert np.isnan(result["estimate"])
    assert np.isnan(result["ci_low"])
    assert np.isnan(result["ci_high"])


def test_ablation_keeps_raw_metrics_and_encodes_deltas_as_rows(monkeypatch):
    frame = _model_frame(n_cities=6, years=(2022,))

    def fake_oof(frame, *, validation, model, **kwargs):
        truth = frame["delta"].to_numpy(dtype=float)
        offset = {
            "calendar": 1.0,
            "biophysics": 0.8,
            "combined": 0.1,
        }[model]
        return pd.DataFrame(
            {
                "city_id": frame["city_id"],
                "year": frame["year"],
                "month": frame["month"],
                "row_id": np.arange(len(frame)),
                "y_true": truth,
                "y_pred": truth + offset,
                "fold": validation,
                "validation": validation,
                "model": model,
                "best_params": "{}",
            }
        )

    monkeypatch.setattr(
        contrast_module, "nested_oof_predictions", fake_oof
    )

    result, _, _ = evaluate_ablation(frame, n_resamples=199, seed=42)

    assert list(result.columns) == ABLATION_REQUIRED_COLUMNS
    assert len(result) == 18
    raw = result.loc[
        result["model"].isin(("calendar", "biophysics", "combined"))
    ]
    assert set(raw["metric"]) == {"R2", "MAE"}
    assert len(raw) == 12
    assert raw[["ci_low", "ci_high"]].isna().all(axis=None)
    deltas = result.loc[
        result["model"].eq("combined_minus_calendar")
    ]
    assert len(deltas) == 6
    assert set(deltas["metric"]) == {
        "delta_r2",
        "mae_gain",
        "mae_reduction",
    }
    assert deltas[["estimate", "ci_low", "ci_high"]].notna().all(axis=None)
    reduction = deltas.loc[deltas["metric"].eq("mae_reduction")]
    assert set(reduction["estimate"].round(10)) == {0.9}


def test_missingness_report_keeps_predictor_na_for_fold_imputation():
    frame = _model_frame(n_cities=5)
    frame["optram"] = frame["optram"].astype("Float64")
    frame.loc[[0, 2], "optram"] = pd.NA
    frame["delta"] = frame["delta"].astype("Float64")
    frame.loc[1, "delta"] = pd.NA

    report = missingness_report(frame)

    assert report["calendar"]["n_input"] == len(frame)
    assert report["calendar"]["n_used"] == len(frame) - 1
    assert report["calendar"]["n_excluded_response"] == 1
    assert report["biophysics"]["variables"]["optram"] == {
        "n_missing": 2,
        "policy": "train_fold_median",
    }
    assert report["biophysics"]["n_used"] == len(frame) - 1


def test_nullable_keys_are_rejected_before_aggregation():
    raw = pd.DataFrame([_pixel()])
    raw["city_id"] = raw["city_id"].astype("Int64")
    raw.loc[0, "city_id"] = pd.NA

    with pytest.raises(ValueError, match="NA.*city_id"):
        aggregate_surroundings_predictors(raw, pd.DataFrame([_pair()]))


def test_grouped_shap_sums_absolute_values_by_prespecified_family():
    features = CALENDAR_COLUMNS + BIOPHYSICS_COLUMNS
    shap_values = np.zeros((2, len(features)))
    shap_values[:, features.index("month_sin")] = [1.0, -3.0]
    shap_values[:, features.index("frac_agua")] = [2.0, -4.0]
    shap_values[:, features.index("optram")] = [5.0, -1.0]

    result = grouped_shap_table(shap_values, features)

    assert list(result.columns) == SHAP_REQUIRED_COLUMNS
    by_family = result.set_index("family")
    assert by_family.loc["calendar", "mean_abs_shap"] == 2.0
    assert by_family.loc["composition", "mean_abs_shap"] == 3.0
    assert by_family.loc["crop_stage", "mean_abs_shap"] == 0.0
    assert by_family.loc["moisture", "mean_abs_shap"] == 3.0
    assert set(result["gate_status"]) == {"PASS"}


def test_shap_is_not_computed_before_gate_passes():
    called = False

    def forbidden():
        nonlocal called
        called = True
        raise AssertionError("SHAP não deve ser calculado")

    failed = shap_after_gate("covaries_only", forbidden)

    assert called is False
    assert list(failed.columns) == SHAP_REQUIRED_COLUMNS
    assert failed.loc[0, "family"] == "not_computed"
    assert pd.isna(failed.loc[0, "mean_abs_shap"])
    assert pd.isna(failed.loc[0, "rank"])
    assert failed.loc[0, "gate_status"] == "covaries_only"


def _write_inputs(tmp_path: Path):
    rows = []
    for city in range(1, 7):
        for year in (2021, 2022, 2023):
            month = (city + year) % 12 + 1
            for strata in ("urban", "periurban"):
                rows.append(
                    _pixel(
                        city=city,
                        pixel=f"{city}-{year}-{strata}",
                        year=year,
                        month=month,
                        strata=strata,
                        value=float(city),
                        P=20.0 + city + (2.0 if strata == "urban" else 0.0),
                    )
                )
    frame = pd.DataFrame(rows)
    dataset_path = tmp_path / "dataset.parquet"
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    frame.to_parquet(dataset_path, index=False)
    manifest = frame[
        ["city_id", "goes_pixel_id", "year", "month"]
    ].copy()
    manifest["domain_status"] = "valid"
    manifest["domain_valid"] = True
    manifest.to_csv(manifest_path, index=False)
    table_dir = tmp_path / "tabelas_physical_v1"
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="task1",
        seed=42,
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    return dataset_path, manifest_path, table_dir


def _fake_ablation(gate_status="covaries_only", estimate=0.0):
    rows = []
    for validation in ("spatial", "temporal"):
        for model in ("calendar", "biophysics", "combined"):
            for metric in ("R2", "MAE"):
                rows.append(
                    {
                        "validation": validation,
                        "model": model,
                        "metric": metric,
                        "estimate": estimate,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n_pairs": 18,
                        "n_cities": 6,
                        "gate_status": gate_status,
                    }
                )
        for metric in ("delta_r2", "mae_gain", "mae_reduction"):
            rows.append(
                {
                    "validation": validation,
                    "model": "combined_minus_calendar",
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "n_pairs": 18,
                    "n_cities": 6,
                    "gate_status": gate_status,
                }
            )
    return pd.DataFrame(rows, columns=ABLATION_REQUIRED_COLUMNS)


def test_writer_reader_schemas_sidecars_idempotency_and_atomic_transaction(
    tmp_path, monkeypatch
):
    dataset_path, manifest_path, table_dir = _write_inputs(tmp_path)
    ablation = _fake_ablation()
    shap = shap_after_gate("covaries_only", lambda: None)

    monkeypatch.setattr(
        contrast_module,
        "evaluate_ablation",
        lambda *args, **kwargs: (
            ablation.copy(),
            {"gate_status": "covaries_only", "gate_reasons": "synthetic"},
            {},
        ),
    )
    monkeypatch.setattr(
        contrast_module,
        "shap_after_gate",
        lambda *args, **kwargs: shap.copy(),
    )
    kwargs = {
        "dataset_path": dataset_path,
        "domain_manifest_path": manifest_path,
        "table_dir": table_dir,
        "command": "task4",
        "seed": 42,
        "n_resamples": 99,
        "expected_manifest_sha256": sha256_file(manifest_path),
    }
    written_ablation, written_shap, metadata = write_contrast_prediction(
        **kwargs
    )
    read_ablation, read_shap, read_meta = read_contrast_prediction(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )

    pd.testing.assert_frame_equal(written_ablation, read_ablation)
    pd.testing.assert_frame_equal(written_shap, read_shap)
    assert metadata == read_meta
    assert metadata["dataset_sha256"] == sha256_file(dataset_path)
    assert metadata["domain_manifest_sha256"] == sha256_file(manifest_path)
    assert metadata["paired_contrasts_sha256"] == sha256_file(
        table_dir / "tab_primary_paired_contrasts.csv"
    )
    assert metadata["code_sha256"] == sha256_file(
        SCRIPTS / "contrast_prediction.py"
    )
    assert metadata["seed"] == 42
    assert "missingness" in metadata
    assert metadata["metric_definitions"]["mae_reduction"] == (
        "(MAE_calendar - MAE_combined) / MAE_calendar; "
        "0.2147 = 21.47%"
    )

    names = (
        "tab_contrast_ablation.csv",
        "tab_contrast_ablation.csv.meta.json",
        "tab_contrast_grouped_shap.csv",
        "tab_contrast_grouped_shap.csv.meta.json",
    )
    before = {name: (table_dir / name).read_bytes() for name in names}
    write_contrast_prediction(**kwargs)
    assert {name: (table_dir / name).read_bytes() for name in names} == before

    changed = _fake_ablation(estimate=1.0)
    monkeypatch.setattr(
        contrast_module,
        "evaluate_ablation",
        lambda *args, **kwargs: (
            changed.copy(),
            {"gate_status": "covaries_only", "gate_reasons": "changed"},
            {},
        ),
    )
    real_replace = contrast_module.paired_module.os.replace
    target = table_dir / "tab_contrast_ablation.csv.meta.json"
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination) == target and not failed:
            failed = True
            raise OSError("falha task4 injetada")
        return real_replace(source, destination)

    monkeypatch.setattr(
        contrast_module.paired_module.os, "replace", fail_once
    )
    with pytest.raises(OSError, match="falha task4"):
        write_contrast_prediction(
            **kwargs,
            overwrite_physical_v1=True,
        )
    assert {name: (table_dir / name).read_bytes() for name in names} == before


def test_reader_rejects_tampered_pairs_and_cli_exposes_frozen_options(
    tmp_path, monkeypatch
):
    dataset_path, manifest_path, table_dir = _write_inputs(tmp_path)
    ablation = _fake_ablation()
    shap = shap_after_gate("covaries_only", lambda: None)
    monkeypatch.setattr(
        contrast_module,
        "evaluate_ablation",
        lambda *args, **kwargs: (
            ablation,
            {"gate_status": "covaries_only", "gate_reasons": "synthetic"},
            {},
        ),
    )
    monkeypatch.setattr(
        contrast_module, "shap_after_gate", lambda *args, **kwargs: shap
    )
    write_contrast_prediction(
        dataset_path,
        manifest_path,
        table_dir,
        command="task4",
        seed=42,
        n_resamples=99,
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    pairs_path = table_dir / "tab_primary_paired_contrasts.csv"
    pairs_path.write_bytes(pairs_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="hash dos contrastes pareados"):
        read_contrast_prediction(
            table_dir,
            dataset_path=dataset_path,
            domain_manifest_path=manifest_path,
        )

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_contrast_prediction.py"),
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    for option in (
        "--dataset",
        "--domain-manifest",
        "--table-dir",
        "--seed",
        "--overwrite-physical-v1",
    ):
        assert option in completed.stdout


def test_empty_output_logs_exact_warning(capsys):
    contrast_module._warn_if_empty(
        pd.DataFrame(), Path("tab_contrast_ablation.csv")
    )
    contrast_module._warn_if_empty(
        pd.DataFrame({"x": [1]}), Path("tab_contrast_grouped_shap.csv")
    )

    assert capsys.readouterr().out.splitlines() == [
        "[WARN] tab_contrast_ablation.csv: zero pixels válidos"
    ]
