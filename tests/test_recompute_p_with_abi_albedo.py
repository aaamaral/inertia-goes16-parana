import pandas as pd
import pytest
import numpy as np
from pathlib import Path
import subprocess
import sys
import json

from scripts import recompute_p_with_abi_albedo as module


def _hourly(**overrides):
    data = {
        "city_id": [1],
        "goes_pixel_id": ["R1_C1"],
        "year": [2024],
        "month": [1],
        "hour_utc": [10],
        "albedo_mean": [0.20],
        "albedo_n_obs": [2],
        "frac_routine": [0.75],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_aggregate_abi_monthly_weights_each_hour_by_n_obs():
    assert hasattr(module, "aggregate_abi_monthly")
    hourly = pd.DataFrame(
        {
            "city_id": [1, 1],
            "goes_pixel_id": ["R1_C1", "R1_C1"],
            "year": [2024, 2024],
            "month": [1, 1],
            "hour_utc": [10, 11],
            "albedo_mean": [0.10, 0.30],
            "albedo_n_obs": [1, 3],
            "frac_routine": [1.0, 0.5],
        }
    )

    got, qc = module.aggregate_abi_monthly(hourly)

    assert got.loc[0, "albedo_abi"] == pytest.approx(0.25)
    assert got.loc[0, "albedo_abi_n_obs"] == 4
    assert got.loc[0, "albedo_abi_n_hours"] == 2
    assert got.loc[0, "albedo_abi_frac_routine"] == pytest.approx(0.625)
    assert qc.loc[qc["reason"].eq("valid"), "n_rows"].sum() == 2


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"albedo_mean": [0.0]}, "invalid_albedo"),
        ({"albedo_n_obs": [0]}, "invalid_n_obs"),
        ({"albedo_n_obs": [1.5]}, "invalid_n_obs"),
        ({"frac_routine": [1.1]}, "invalid_frac_routine"),
    ],
)
def test_aggregate_abi_monthly_counts_invalid_rows(overrides, reason):
    got, qc = module.aggregate_abi_monthly(_hourly(**overrides))

    assert got.empty
    assert (
        qc.loc[qc["reason"].eq(reason), "n_rows"].sum() == 1
    )
    assert (
        qc.loc[
            qc["reason"].eq("monthly_groups_without_valid_rows"), "n_rows"
        ].sum()
        == 1
    )


def test_aggregate_abi_monthly_rejects_duplicate_hourly_keys():
    hourly = pd.concat([_hourly(), _hourly()], ignore_index=True)
    with pytest.raises(ValueError, match="duplic"):
        module.aggregate_abi_monthly(hourly)


def test_aggregate_abi_monthly_rejects_null_key():
    hourly = _hourly(city_id=[None])
    with pytest.raises(ValueError, match="nula"):
        module.aggregate_abi_monthly(hourly)


def test_aggregate_abi_monthly_rejects_missing_column():
    with pytest.raises(KeyError, match="frac_routine"):
        module.aggregate_abi_monthly(_hourly().drop(columns="frac_routine"))


def test_compute_p_abi_uses_existing_ta_and_s1():
    assert hasattr(module, "compute_p_abi")
    monthly = pd.DataFrame(
        {"albedo_abi": [0.20], "Ta": [10.0], "S1": [500.0]}
    )
    expected = (1.0 - 0.20) * 500.0 / (
        10.0 * np.sqrt(2.0 * np.pi / 86400.0)
    )

    got = module.compute_p_abi(monthly)

    assert got.iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("albedo", "ta", "s1"),
    [
        (np.nan, 10.0, 500.0),
        (0.0, 10.0, 500.0),
        (1.0, 10.0, 500.0),
        (0.2, 0.0, 500.0),
        (0.2, -1.0, 500.0),
        (0.2, 10.0, 0.0),
        (0.2, 10.0, np.inf),
    ],
)
def test_compute_p_abi_returns_nan_for_invalid_operands(albedo, ta, s1):
    monthly = pd.DataFrame(
        {"albedo_abi": [albedo], "Ta": [ta], "S1": [s1]}
    )
    assert np.isnan(module.compute_p_abi(monthly).iloc[0])


def test_coerce_join_keys_lossless_uses_left_dtypes():
    assert hasattr(module, "_coerce_join_keys_lossless")
    left = pd.DataFrame(
        {
            "city_id": pd.Series([1], dtype="int64"),
            "goes_pixel_id": pd.Series(["R1_C1"], dtype="object"),
            "year": pd.Series([2024], dtype="int16"),
            "month": pd.Series([1], dtype="int8"),
        }
    )
    right = left.astype(
        {"city_id": "int16", "year": "int64", "month": "int64"}
    )

    got = module._coerce_join_keys_lossless(
        right, left, module.MONTHLY_KEYS
    )

    for key in module.MONTHLY_KEYS:
        assert got[key].dtype == left[key].dtype
    assert left["city_id"].dtype == np.dtype("int64")


@pytest.mark.parametrize("bad_city", ["abc", 40000])
def test_coerce_join_keys_lossless_rejects_incompatible_values(bad_city):
    left = pd.DataFrame(
        {
            "city_id": pd.Series([1], dtype="int16"),
            "goes_pixel_id": ["R1_C1"],
            "year": pd.Series([2024], dtype="int16"),
            "month": pd.Series([1], dtype="int8"),
        }
    )
    right = pd.DataFrame(
        {
            "city_id": [bad_city],
            "goes_pixel_id": ["R1_C1"],
            "year": [2024],
            "month": [1],
        }
    )
    with pytest.raises(TypeError, match="lossless"):
        module._coerce_join_keys_lossless(
            right, left, module.MONTHLY_KEYS
        )


def _inertia():
    omega = np.sqrt(2.0 * np.pi / 86400.0)
    albedo = pd.Series([0.15, 0.20], dtype="float64")
    ta = pd.Series([10.0, 12.0], dtype="float64")
    s1 = pd.Series([500.0, 520.0], dtype="float64")
    return pd.DataFrame(
        {
            "city_id": pd.Series([1, 1], dtype="int64"),
            "goes_pixel_id": ["R1_C1", "R1_C2"],
            "year": pd.Series([2024, 2024], dtype="int16"),
            "month": pd.Series([1, 1], dtype="int8"),
            "T0": pd.Series([20.0, 21.0], dtype="float64"),
            "Ta": ta,
            "S1": s1,
            "phase_lag": pd.Series([0.8, 0.9], dtype="float64"),
            "k": pd.Series([2.0, 2.2], dtype="float64"),
            "converged": pd.Series([True, False], dtype="bool"),
            "quality": pd.Series(["a", "b"], dtype="object"),
            "arbitrary": pd.Series([7, 8], dtype="int32"),
            "pct_urbano": pd.Series([80.0, 20.0], dtype="float32"),
            "pct_periurbano": pd.Series([10.0, 80.0], dtype="float32"),
            "albedo_used": albedo,
            "P": (1.0 - albedo) * s1 / (ta * omega),
            "albedo_src": pd.Series(
                ["landsat_city_monthly", "landsat_city_monthly"],
                dtype="object",
            ),
        }
    )


def test_build_product_preserves_left_rows_columns_values_and_dtypes():
    assert hasattr(module, "build_abi_inertia_product")
    inertia = _inertia()
    abi = pd.DataFrame(
        {
            "city_id": pd.Series([1], dtype="int16"),
            "goes_pixel_id": ["R1_C1"],
            "year": pd.Series([2024], dtype="int64"),
            "month": pd.Series([1], dtype="int64"),
            "albedo_abi": [0.25],
            "albedo_abi_n_obs": [100],
            "albedo_abi_n_hours": [11],
            "albedo_abi_frac_routine": [0.8],
        }
    )

    got = module.build_abi_inertia_product(inertia, abi)

    assert len(got) == len(inertia)
    assert got[module.MONTHLY_KEYS].equals(inertia[module.MONTHLY_KEYS])
    renames = {
        "albedo_used": "albedo_landsat",
        "P": "P_landsat",
        "albedo_src": "albedo_landsat_src",
    }
    for source_col in inertia.columns:
        target_col = renames.get(source_col, source_col)
        assert got[target_col].equals(inertia[source_col])
        assert got[target_col].dtype == inertia[source_col].dtype
    expected_prefix = [renames.get(c, c) for c in inertia.columns]
    assert got.columns[: len(expected_prefix)].tolist() == expected_prefix
    assert pd.isna(got.loc[1, "albedo_abi"])
    assert pd.isna(got.loc[1, "P_abi"])
    assert got.loc[0, "albedo_abi_src"] == "goes16_abi_lsaf_pixel_monthly"
    assert pd.isna(got.loc[1, "albedo_abi_src"])


def test_validate_formulae_checks_landsat_abi_and_ratio():
    assert hasattr(module, "validate_formulae")
    inertia = _inertia()
    abi = pd.DataFrame(
        {
            **{
                key: inertia[key].copy()
                for key in module.MONTHLY_KEYS
            },
            "albedo_abi": [0.25, 0.30],
            "albedo_abi_n_obs": [100, 90],
            "albedo_abi_n_hours": [11, 10],
            "albedo_abi_frac_routine": [0.8, 0.7],
        }
    )
    product = module.build_abi_inertia_product(inertia, abi)

    checks = module.validate_formulae(product)

    assert checks == {
        "landsat_formula_ok": True,
        "abi_formula_ok": True,
        "ratio_identity_ok": True,
        "landsat_n_compared": 2,
        "abi_n_compared": 2,
        "paired_n_compared": 2,
    }


def _complete_product():
    inertia = _inertia()
    hourly = pd.concat(
        [
            _hourly(),
            _hourly(
                goes_pixel_id=["R1_C2"],
                albedo_mean=[0.30],
                albedo_n_obs=[3],
            ),
        ],
        ignore_index=True,
    )
    abi, _ = module.aggregate_abi_monthly(hourly)
    return module.build_abi_inertia_product(inertia, abi)


def test_run_skips_complete_schema_without_reading_content(tmp_path, monkeypatch):
    assert hasattr(module, "run")
    inertia_path = tmp_path / "inertia.parquet"
    abi_path = tmp_path / "abi.parquet"
    out_path = tmp_path / "out.parquet"
    _inertia().to_parquet(inertia_path, index=False)
    _complete_product().to_parquet(out_path, index=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("conteúdo não deveria ser lido no skip")

    monkeypatch.setattr(module.pd, "read_parquet", forbidden)
    assert module.run(abi_path, inertia_path, out_path) == "SKIP"


def test_run_stops_on_existing_incomplete_output(tmp_path):
    inertia_path = tmp_path / "inertia.parquet"
    abi_path = tmp_path / "abi.parquet"
    out_path = tmp_path / "out.parquet"
    _inertia().to_parquet(inertia_path, index=False)
    pd.DataFrame({"city_id": [1]}).to_parquet(out_path, index=False)

    with pytest.raises(RuntimeError, match="patch"):
        module.run(abi_path, inertia_path, out_path)
    assert list(pd.read_parquet(out_path).columns) == ["city_id"]


def test_write_atomic_preserves_existing_destination_on_validation_failure(
    tmp_path, monkeypatch
):
    assert hasattr(module, "_write_atomic")
    out_path = tmp_path / "out.parquet"
    original = b"original bytes"
    out_path.write_bytes(original)

    def fail_validation(*args, **kwargs):
        raise ValueError("falha simulada")

    monkeypatch.setattr(module, "_validate_written_product", fail_validation)
    with pytest.raises(ValueError, match="simulada"):
        module._write_atomic(_complete_product(), out_path, _inertia())

    assert out_path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp.parquet"))


def test_run_warns_and_does_not_write_empty_product(
    tmp_path, capsys
):
    inertia_path = tmp_path / "inertia.parquet"
    abi_path = tmp_path / "abi.parquet"
    out_path = tmp_path / "out.parquet"
    _inertia().iloc[0:0].to_parquet(inertia_path, index=False)
    _hourly().to_parquet(abi_path, index=False)

    assert module.run(abi_path, inertia_path, out_path) == "EMPTY"
    assert capsys.readouterr().out.strip() == (
        f"[WARN] {out_path.name}: zero pixels válidos"
    )
    assert not out_path.exists()


def test_cli_writes_product_with_explicit_paths(tmp_path):
    inertia_path = tmp_path / "inertia.parquet"
    abi_path = tmp_path / "abi.parquet"
    out_path = tmp_path / "out.parquet"
    _inertia().to_parquet(inertia_path, index=False)
    pd.concat(
        [_hourly(), _hourly(goes_pixel_id=["R1_C2"])],
        ignore_index=True,
    ).to_parquet(abi_path, index=False)
    script = (
        Path(__file__).parents[1]
        / "scripts"
        / "recompute_p_with_abi_albedo.py"
    )

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--abi-hourly",
            str(abi_path),
            "--inertia-monthly",
            str(inertia_path),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert out_path.exists()
    assert "[DONE]" in result.stdout


def test_build_qc_report_has_reproducible_sections_and_strata():
    assert hasattr(module, "build_qc_report")
    inertia = _inertia()
    hourly = pd.concat(
        [
            _hourly(),
            _hourly(
                goes_pixel_id=["R1_C2"],
                albedo_mean=[0.30],
                albedo_n_obs=[3],
            ),
        ],
        ignore_index=True,
    )
    abi, aggregation_qc = module.aggregate_abi_monthly(hourly)
    product = module.build_abi_inertia_product(inertia, abi)

    report = module.build_qc_report(
        hourly, inertia, abi, product, aggregation_qc
    )

    assert {
        "summary",
        "invalid_hourly",
        "coverage_month",
        "coverage_city",
        "coverage_strata",
        "hour_distribution",
        "paired_summary",
        "formula_checks",
        "aggregation_losses",
        "abi_coverage_distribution",
        "physical_ranges",
    } == set(report)
    assert set(report["paired_summary"]["strata"]) == {
        "all",
        "urban",
        "periurban",
    }
    assert report["formula_checks"]["abi_formula_ok"] is True
    assert report["physical_ranges"]["p_abi_negative"] == 0


def test_write_qc_report_persists_nonempty_csv_and_json(tmp_path):
    assert hasattr(module, "write_qc_report")
    report = {
        "summary": {"rows": 2},
        "table": pd.DataFrame({"value": [1]}),
    }

    module.write_qc_report(report, tmp_path, "qc")

    assert json.loads((tmp_path / "qc_summary.json").read_text()) == {
        "rows": 2
    }
    table = pd.read_csv(tmp_path / "qc_table.csv")
    assert table["value"].tolist() == [1]
    assert all(path.stat().st_size > 0 for path in tmp_path.iterdir())


def test_cli_preflight_writes_qc_without_product(tmp_path):
    inertia_path = tmp_path / "inertia.parquet"
    abi_path = tmp_path / "abi.parquet"
    out_path = tmp_path / "out.parquet"
    qc_dir = tmp_path / "qc"
    _inertia().to_parquet(inertia_path, index=False)
    pd.concat(
        [_hourly(), _hourly(goes_pixel_id=["R1_C2"])],
        ignore_index=True,
    ).to_parquet(abi_path, index=False)
    script = (
        Path(__file__).parents[1]
        / "scripts"
        / "recompute_p_with_abi_albedo.py"
    )

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--abi-hourly",
            str(abi_path),
            "--inertia-monthly",
            str(inertia_path),
            "--out",
            str(out_path),
            "--preflight",
            "--qc-dir",
            str(qc_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "[PREFLIGHT]" in result.stdout
    assert qc_dir.exists()
    assert list(qc_dir.glob("*.json"))
    assert list(qc_dir.glob("*.csv"))
    assert not out_path.exists()
