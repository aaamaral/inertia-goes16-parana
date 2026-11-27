from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from scripts import hierarchical_sensitivity as hierarchical_module
from scripts.hierarchical_sensitivity import (
    CONTINUOUS_REQUIRED_COLUMNS,
    HIERARCHICAL_REQUIRED_COLUMNS,
    aggregate_hierarchical_cells,
    aggregate_urban_purity_cells,
    assess_conclusion_consistency,
    fit_hierarchical_interaction,
    fit_urban_purity,
    read_hierarchical_sensitivity,
    validate_one_row_per_cell,
    write_hierarchical_sensitivity,
)
from scripts.paired_contrasts import (
    sha256_file,
    write_paired_analysis,
    write_primary_inference,
)


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"


def _row(**overrides):
    row = {
        "city_id": 1,
        "goes_pixel_id": "R1_C1",
        "year": 2022,
        "month": 1,
        "season": "DJF",
        "strata": "urban",
        "P": 10.0,
        "pct_urbano": 80.0,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
    }
    row.update(overrides)
    return row


def _synthetic_cells() -> pd.DataFrame:
    rows = []
    effects = {"DJF": -5.0, "MAM": -1.0, "JJA": 2.0, "SON": 6.0}
    months = {"DJF": 1, "MAM": 3, "JJA": 6, "SON": 9}
    for city in range(1, 25):
        city_intercept = (city - 12.5) * 0.7
        for year in (2021, 2022, 2023):
            for season, effect in effects.items():
                base = 100.0 + city_intercept + 0.2 * (year - 2021)
                error = ((city + year + months[season]) % 5 - 2) * 0.05
                for strata in ("periurban", "urban"):
                    rows.append(
                        {
                            "city_id": city,
                            "year": year,
                            "month": months[season],
                            "season": season,
                            "strata": strata,
                            "P_cell": base
                            + error
                            + (effect if strata == "urban" else 0.0),
                        }
                    )
    return pd.DataFrame(rows)


def test_cell_aggregation_uses_median_and_rejects_duplicate_cell_keys():
    raw = pd.DataFrame(
        [
            _row(goes_pixel_id="u1", P=10.0),
            _row(goes_pixel_id="u2", P=30.0),
            _row(goes_pixel_id="p1", strata="periurban", P=4.0),
            _row(goes_pixel_id="p2", strata="periurban", P=8.0),
        ]
    )

    cells = aggregate_hierarchical_cells(raw)

    assert cells.to_dict("records") == [
        {
            "city_id": 1,
            "year": 2022,
            "month": 1,
            "season": "DJF",
            "strata": "periurban",
            "P_cell": 6.0,
        },
        {
            "city_id": 1,
            "year": 2022,
            "month": 1,
            "season": "DJF",
            "strata": "urban",
            "P_cell": 20.0,
        },
    ]
    duplicate = pd.concat([cells, cells.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="mais de uma linha por célula"):
        validate_one_row_per_cell(
            duplicate,
            ["city_id", "year", "month", "season", "strata"],
        )


def test_known_seasonal_interaction_recovers_signs_and_finite_intervals():
    result = fit_hierarchical_interaction(_synthetic_cells())

    assert list(result.columns) == HIERARCHICAL_REQUIRED_COLUMNS
    by_season = result.set_index("season")
    assert by_season.loc["DJF", "estimate"] < 0
    assert by_season.loc["SON", "estimate"] > 0
    assert np.isfinite(
        result[["estimate", "se", "ci_low", "ci_high", "p"]].to_numpy()
    ).all()
    assert set(result["term"]) == {"urban - periurban"}
    assert set(result["n_cells"]) == {len(_synthetic_cells())}
    assert set(result["n_cities"]) == {24}
    assert set(result["status"]) == {"ok"}
    assert set(result["model"]) == {"MixedLM_random_intercept_city"}


def test_nonconverged_mixedlm_uses_labeled_prespecified_gee_fallback(
    monkeypatch,
):
    def fail_mixed(*args, **kwargs):
        raise RuntimeError("nonconverged synthetic")

    monkeypatch.setattr(
        hierarchical_module, "_fit_mixedlm", fail_mixed
    )

    result = fit_hierarchical_interaction(_synthetic_cells())

    assert set(result["model"]) == {"GEE_exchangeable_city_fallback"}
    assert result["status"].str.startswith(
        "fallback_gee_after_mixedlm_failed:"
    ).all()
    assert np.isfinite(result["estimate"]).all()


def test_gee_rejects_nonconverged_result(monkeypatch):
    class FakeGEE:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self):
            return SimpleNamespace(converged=False)

    monkeypatch.setattr(hierarchical_module, "GEE", FakeGEE)
    cells = _synthetic_cells()
    exog, _ = hierarchical_module._seasonal_design(
        cells,
        cells["strata"].eq("urban").astype(float),
        "urban",
    )

    with pytest.raises(RuntimeError, match="gee_nonconverged"):
        hierarchical_module._fit_gee(
            cells["P_cell"],
            exog,
            cells["city_id"],
        )


def test_gee_rejects_convergence_warning(monkeypatch):
    class FakeGEE:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self):
            warnings.warn("iteration did not converge", ConvergenceWarning)
            return SimpleNamespace(converged=True)

    monkeypatch.setattr(hierarchical_module, "GEE", FakeGEE)
    cells = _synthetic_cells()
    exog, _ = hierarchical_module._seasonal_design(
        cells,
        cells["strata"].eq("urban").astype(float),
        "urban",
    )

    with pytest.raises(RuntimeError, match="gee_convergence_warning"):
        hierarchical_module._fit_gee(
            cells["P_cell"],
            exog,
            cells["city_id"],
        )


def test_failed_gee_fallback_has_explicit_status_and_no_inference(
    monkeypatch,
):
    def fail_mixed(*args, **kwargs):
        raise RuntimeError("mixed did not converge")

    class FailingGEE:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self):
            raise RuntimeError("gee fitting exception")

    monkeypatch.setattr(hierarchical_module, "_fit_mixedlm", fail_mixed)
    monkeypatch.setattr(hierarchical_module, "GEE", FailingGEE)

    result = fit_hierarchical_interaction(_synthetic_cells())

    assert set(result["model"]) == {"none"}
    assert set(result["status"]) == {
        "mixedlm_failed:mixed did not converge|"
        "gee_failed:gee fitting exception"
    }
    assert result[["estimate", "se", "ci_low", "ci_high", "p"]].isna().all(
        axis=None
    )


def test_continuous_urban_purity_uses_cell_medians_and_effect_per_10pp():
    raw = pd.DataFrame(
        [
            _row(goes_pixel_id="u1", P=10.0, pct_urbano=70.0),
            _row(goes_pixel_id="u2", P=30.0, pct_urbano=90.0),
            _row(
                goes_pixel_id="p",
                strata="periurban",
                P=999.0,
                pct_urbano=0.0,
            ),
        ]
    )
    cells = aggregate_urban_purity_cells(raw)

    assert cells.to_dict("records") == [
        {
            "city_id": 1,
            "year": 2022,
            "month": 1,
            "season": "DJF",
            "P_cell": 20.0,
            "pct_urbano": 80.0,
        }
    ]

    synthetic = []
    slopes = {"DJF": 2.0, "MAM": 1.0, "JJA": -1.0, "SON": -3.0}
    months = {"DJF": 1, "MAM": 3, "JJA": 6, "SON": 9}
    for city in range(1, 21):
        for year in (2021, 2022, 2023):
            for season, slope in slopes.items():
                pct = 55.0 + 10.0 * ((city + year) % 4)
                synthetic.append(
                    {
                        "city_id": city,
                        "year": year,
                        "month": months[season],
                        "season": season,
                        "P_cell": 50.0 + city * 0.3 + slope * pct / 10.0,
                        "pct_urbano": pct,
                    }
                )
    result = fit_urban_purity(pd.DataFrame(synthetic))
    by_season = result.set_index("season")

    assert list(result.columns) == CONTINUOUS_REQUIRED_COLUMNS
    assert by_season.loc["DJF", "effect_per_10pp"] == pytest.approx(
        by_season.loc["DJF", "estimate"]
    )
    assert by_season.loc["DJF", "estimate"] > 0
    assert by_season.loc["SON", "estimate"] < 0
    assert set(result["unit"]) == {"P per 10 percentage points"}
    assert not result["term"].str.contains("70|80|90|100", regex=True).any()


def test_conclusion_consistency_is_strict_and_primary_fail_cannot_be_inverted():
    primary = pd.DataFrame(
        [
            {
                "season": "DJF",
                "estimator": "primary_equal_city_mean",
                "ci_low": -5.0,
                "ci_high": -1.0,
                "status": "ok",
                "gate_status": "FAIL",
            },
            {
                "season": "SON",
                "estimator": "primary_equal_city_mean",
                "ci_low": -1.0,
                "ci_high": 5.0,
                "status": "ok",
                "gate_status": "FAIL",
            },
        ]
    )
    sensitivity = pd.DataFrame(
        [
            {
                "season": "DJF",
                "ci_low": -6.0,
                "ci_high": -2.0,
                "status": "ok",
            },
            {
                "season": "SON",
                "ci_low": 1.0,
                "ci_high": 4.0,
                "status": "ok",
            },
        ]
    )

    result = assess_conclusion_consistency(primary, sensitivity)

    assert result["seasons"]["DJF"]["conclusion_consistent"] is True
    assert result["seasons"]["SON"]["conclusion_consistent"] is False
    assert result["global"] == {
        "primary_gate_status": "FAIL",
        "sensitivity_reversal_support": True,
        "conclusion_consistent": False,
        "allowed_conclusion": "primary_FAIL_no_seasonal_inversion",
    }


@pytest.mark.parametrize(
    (
        "primary_gate",
        "primary_intervals",
        "sensitivity_intervals",
        "expected",
    ),
    [
        (
            "FAIL",
            {"DJF": (-5.0, -1.0), "SON": (-1.0, 5.0)},
            {"DJF": (1.0, 5.0), "SON": (-5.0, -1.0)},
            False,
        ),
        (
            "FAIL",
            {"DJF": (-5.0, -1.0), "SON": (-1.0, 5.0)},
            {"DJF": (-6.0, -2.0), "SON": (-2.0, 4.0)},
            True,
        ),
        (
            "PASS",
            {"DJF": (-5.0, -1.0), "SON": (1.0, 5.0)},
            {"DJF": (-6.0, -2.0), "SON": (2.0, 6.0)},
            True,
        ),
        (
            "PASS",
            {"DJF": (-5.0, -1.0), "SON": (1.0, 5.0)},
            {"DJF": (-6.0, -2.0), "SON": (-2.0, 4.0)},
            False,
        ),
    ],
)
def test_global_consistency_requires_all_comparable_seasons_and_gate_agreement(
    primary_gate,
    primary_intervals,
    sensitivity_intervals,
    expected,
):
    primary = pd.DataFrame(
        [
            {
                "season": season,
                "estimator": "primary_equal_city_mean",
                "ci_low": interval[0],
                "ci_high": interval[1],
                "status": "ok",
                "gate_status": primary_gate,
            }
            for season, interval in primary_intervals.items()
        ]
    )
    sensitivity = pd.DataFrame(
        [
            {
                "season": season,
                "ci_low": interval[0],
                "ci_high": interval[1],
                "status": "ok",
            }
            for season, interval in sensitivity_intervals.items()
        ]
    )

    result = assess_conclusion_consistency(primary, sensitivity)

    assert result["global"]["conclusion_consistent"] is expected


def test_global_consistency_is_false_without_comparable_contrasts():
    primary = pd.DataFrame(
        [
            {
                "season": "DJF",
                "estimator": "primary_equal_city_mean",
                "ci_low": np.nan,
                "ci_high": np.nan,
                "status": "insufficient_data",
                "gate_status": "FAIL",
            }
        ]
    )
    sensitivity = pd.DataFrame(
        [
            {
                "season": "DJF",
                "ci_low": np.nan,
                "ci_high": np.nan,
                "status": "mixedlm_failed",
            }
        ]
    )

    result = assess_conclusion_consistency(primary, sensitivity)

    assert result["global"]["conclusion_consistent"] is False


def _write_analysis_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    rows = []
    effects = {"DJF": -4.0, "MAM": 0.0, "JJA": -1.0, "SON": 3.0}
    months = {"DJF": 1, "MAM": 3, "JJA": 6, "SON": 9}
    for city in range(1, 7):
        for season, effect in effects.items():
            for strata in ("urban", "periurban"):
                rows.append(
                    _row(
                        city_id=city,
                        goes_pixel_id=f"{city}-{season}-{strata}",
                        month=months[season],
                        season=season,
                        strata=strata,
                        P=100.0 + city + (
                            effect if strata == "urban" else 0.0
                        ) + ((city * months[season]) % 5) * 0.1,
                        pct_urbano=70.0 + city if strata == "urban" else 0.0,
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
    expected_hash = sha256_file(manifest_path)
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="task1",
        seed=42,
        expected_manifest_sha256=expected_hash,
    )
    write_primary_inference(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        command="task2",
        seed=42,
        n_resamples=99,
    )
    return dataset_path, manifest_path, table_dir


def test_writer_reader_schema_sidecars_idempotency_and_atomic_transaction(
    tmp_path, monkeypatch
):
    dataset_path, manifest_path, table_dir = _write_analysis_inputs(tmp_path)
    kwargs = {
        "dataset_path": dataset_path,
        "domain_manifest_path": manifest_path,
        "table_dir": table_dir,
        "command": "task3",
        "expected_manifest_sha256": sha256_file(manifest_path),
    }
    hierarchical, continuous, metadata = write_hierarchical_sensitivity(
        **kwargs
    )
    read_h, read_c, read_meta = read_hierarchical_sensitivity(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )

    pd.testing.assert_frame_equal(hierarchical, read_h)
    pd.testing.assert_frame_equal(continuous, read_c)
    assert metadata == read_meta
    names = (
        "tabS_hierarchical_interaction.csv",
        "tabS_hierarchical_interaction.csv.meta.json",
        "tabS_continuous_urban_purity.csv",
        "tabS_continuous_urban_purity.csv.meta.json",
    )
    before = {name: (table_dir / name).read_bytes() for name in names}
    write_hierarchical_sensitivity(**kwargs)
    assert {name: (table_dir / name).read_bytes() for name in names} == before
    for output_name in names[::2]:
        meta = json.loads(
            (table_dir / f"{output_name}.meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert meta["output_sha256"] == sha256_file(
            table_dir / output_name
        )
        assert "conclusion_consistency" in meta

    real_replace = hierarchical_module.os.replace
    target = table_dir / "tabS_hierarchical_interaction.csv.meta.json"
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination) == target and not failed:
            failed = True
            raise OSError("falha task3 injetada")
        return real_replace(source, destination)

    monkeypatch.setattr(hierarchical_module.os, "replace", fail_once)
    with pytest.raises(OSError, match="falha task3"):
        write_hierarchical_sensitivity(
            **{**kwargs, "command": "task3 changed"},
            overwrite_physical_v1=True,
        )
    assert {name: (table_dir / name).read_bytes() for name in names} == before


def test_reader_rejects_tampered_real_paired_contrasts(tmp_path):
    dataset_path, manifest_path, table_dir = _write_analysis_inputs(tmp_path)
    write_hierarchical_sensitivity(
        dataset_path,
        manifest_path,
        table_dir,
        command="task3",
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    paired_path = table_dir / "tab_primary_paired_contrasts.csv"
    paired_path.write_bytes(paired_path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="hash dos contrastes pareados"):
        read_hierarchical_sensitivity(
            table_dir,
            dataset_path=dataset_path,
            domain_manifest_path=manifest_path,
            paired_contrasts_path=paired_path,
        )


def test_nullable_keys_are_rejected_and_cli_has_required_arguments():
    frame = _synthetic_cells()
    frame["city_id"] = frame["city_id"].astype("Int64")
    frame.loc[0, "city_id"] = pd.NA
    with pytest.raises(ValueError, match="NA.*city_id"):
        fit_hierarchical_interaction(frame)

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_hierarchical_sensitivity.py"),
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--dataset" in completed.stdout
    assert "--domain-manifest" in completed.stdout
    assert "--table-dir" in completed.stdout
    assert "--overwrite-physical-v1" in completed.stdout


def test_empty_output_logs_exact_warning(capsys):
    hierarchical_module._warn_if_empty(
        pd.DataFrame(),
        Path("tabS_hierarchical_interaction.csv"),
    )
    hierarchical_module._warn_if_empty(
        pd.DataFrame({"x": [1]}),
        Path("tabS_continuous_urban_purity.csv"),
    )

    assert capsys.readouterr().out.splitlines() == [
        "[WARN] tabS_hierarchical_interaction.csv: zero pixels válidos"
    ]
