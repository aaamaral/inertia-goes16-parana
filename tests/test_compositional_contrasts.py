from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"
sys.path.insert(0, str(SCRIPTS))

import compositional_contrasts as cc  # noqa: E402
import paired_contrasts as pc  # noqa: E402
import validate_p_era5 as era5  # noqa: E402


def _row(**overrides):
    row = {
        "city_id": 1,
        "goes_pixel_id": "p1",
        "year": 2022,
        "month": 1,
        "season": "DJF",
        "strata": "urban",
        "P": 100.0,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
        "frac_urbano": 20.0,
        "frac_floresta": 20.0,
        "frac_agropecuaria": 20.0,
        "frac_agua": 20.0,
        "frac_outros": 20.0,
    }
    row.update(overrides)
    return row


def _write_inputs(tmp_path: Path, rows: list[dict]):
    dataset_path = tmp_path / "physical_v1.parquet"
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    frame = (
        pd.DataFrame(rows)
        if rows
        else pd.DataFrame(columns=list(_row()))
    )
    frame.to_parquet(dataset_path, index=False)
    manifest = frame[pc.KEY_COLUMNS].copy()
    manifest["domain_status"] = "valid"
    manifest["domain_valid"] = True
    manifest.to_csv(manifest_path, index=False, lineterminator="\r\n")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return dataset_path, manifest_path, digest


def _analysis_rows() -> list[dict]:
    rows = []
    pixel = 0
    fractions = [
        (50, 20, 15, 5, 10),
        (20, 50, 15, 5, 10),
        (20, 15, 50, 5, 10),
        (20, 15, 10, 5, 50),
        (20, 15, 10, 50, 5),
    ]
    for city in (1, 2, 3):
        for month, season in ((1, "DJF"), (4, "MAM"), (7, "JJA"), (10, "SON")):
            for urban, forest, agri, water, other in fractions:
                pixel += 1
                composition = np.array(
                    [urban, forest, agri, water, other], dtype=float
                )
                closed = composition / composition.sum()
                p = (
                    500.0
                    + 35.0 * np.log(closed[0] / closed[1])
                    + city
                )
                rows.append(
                    _row(
                        city_id=city,
                        goes_pixel_id=f"p{pixel}",
                        month=month,
                        season=season,
                        P=p,
                        frac_urbano=urban,
                        frac_floresta=forest,
                        frac_agropecuaria=agri,
                        frac_agua=water,
                        frac_outros=other,
                    )
                )
    return rows


def test_normalize_composition_closes_rows_replaces_zeros_and_preserves_na():
    raw = pd.DataFrame(
        {
            "frac_urbano": [20.0, 0.0, pd.NA],
            "frac_floresta": [20.0, 50.0, 20.0],
            "frac_agropecuaria": [20.0, 50.0, 20.0],
            "frac_agua": [20.0, 0.0, 20.0],
            "frac_outros": [10.0, 0.0, 20.0],
        }
    )

    got = cc.normalize_composition(raw)

    np.testing.assert_allclose(got.iloc[:2].sum(axis=1), 1.0)
    assert (got.iloc[:2] > 0.0).all().all()
    assert got.iloc[2].isna().all()
    assert cc.ZERO_REPLACEMENT_METHOD == "multiplicative_0.1pp"


def test_substitution_is_target_minus_source_prediction_not_raw_coefficient():
    result = cc.estimate_substitution_contrasts(pd.DataFrame(_analysis_rows()))
    urban_for_forest = result.loc[
        result["season"].eq("DJF")
        & result["source"].eq("floresta")
        & result["target"].eq("urbano")
    ].squeeze()
    forest_for_urban = result.loc[
        result["season"].eq("DJF")
        & result["source"].eq("urbano")
        & result["target"].eq("floresta")
    ].squeeze()

    assert urban_for_forest["estimate"] > 0
    assert forest_for_urban["estimate"] < 0
    assert urban_for_forest["substitution_pp"] == 10.0
    assert urban_for_forest["unit"] == "P per 10 percentage-point substitution"
    assert "coefficient" not in result.columns


def test_substitution_counts_city_clusters_and_eligible_pairs():
    result = cc.estimate_substitution_contrasts(pd.DataFrame(_analysis_rows()))
    row = result.loc[
        result["season"].eq("DJF")
        & result["source"].eq("urbano")
        & result["target"].eq("floresta")
    ].squeeze()

    assert row["n_cities"] == 3
    assert row["n_pairs"] == 15
    assert row["status"] == "ok"
    assert np.isfinite([row["ci_low"], row["ci_high"]]).all()


def test_water_control_flags_any_downward_step_as_nonmonotonic():
    frame = pd.DataFrame(
        [
            _row(goes_pixel_id="a", frac_agua=0.5, P=10.0),
            _row(goes_pixel_id="b", frac_agua=2.0, P=30.0),
            _row(goes_pixel_id="c", frac_agua=10.0, P=20.0),
            _row(goes_pixel_id="d", frac_agua=20.0, P=40.0),
            _row(goes_pixel_id="e", frac_agua=40.0, P=50.0),
            _row(goes_pixel_id="f", frac_agua=60.0, P=60.0),
        ]
    )

    got = cc.build_water_control(frame)

    assert got["water_bin"].tolist() == ["<1", "1-5", "5-15", "15-30", "30-50", ">50"]
    assert not got["monotonic_increasing"].any()
    assert got["evidence_type"].eq("indirect_convergent").all()
    assert got["bin_version"].eq(cc.WATER_BIN_VERSION).all()


def test_water_bin_above_50_is_strict():
    frame = pd.DataFrame(
        [
            _row(goes_pixel_id="at-50", frac_agua=50.0),
            _row(goes_pixel_id="above-50", frac_agua=50.0001),
        ]
    )

    got = cc.build_water_control(frame).set_index("water_bin")

    assert got.loc["30-50", "n"] == 1
    assert got.loc[">50", "n"] == 1


def test_domain_loader_requires_hash_keys_and_explicit_quality_filters(tmp_path):
    rows = [
        _row(city_id=1, goes_pixel_id="a"),
        _row(city_id=2, goes_pixel_id="b", n_valid_hours=17),
        _row(city_id=3, goes_pixel_id="c", dtc_r2=0.949),
        _row(city_id=4, goes_pixel_id="d", n_valid_hours=pd.NA),
    ]
    dataset, manifest, digest = _write_inputs(tmp_path, rows)

    got = cc.load_compositional_domain(
        dataset, manifest, expected_manifest_sha256=digest
    )

    assert got["city_id"].tolist() == [1]
    with pytest.raises(ValueError, match="hash do manifesto"):
        cc.load_compositional_domain(
            dataset, manifest, expected_manifest_sha256="0" * 64
        )


def test_writer_reader_sidecars_idempotence_and_safe_overwrite(tmp_path, capsys):
    dataset, manifest, digest = _write_inputs(tmp_path, _analysis_rows())
    table_dir = tmp_path / "tabelas_physical_v1"
    first = cc.write_compositional_analysis(
        dataset,
        manifest,
        table_dir,
        command="pytest",
        expected_manifest_sha256=digest,
    )
    output = table_dir / "tabS_compositional_substitution.csv"
    water = table_dir / "tab_water_control.csv"
    timestamp = json.loads(
        output.with_name(f"{output.name}.meta.json").read_text(encoding="utf-8")
    )["timestamp_utc"]

    second = cc.write_compositional_analysis(
        dataset,
        manifest,
        table_dir,
        command="pytest",
        expected_manifest_sha256=digest,
    )
    read_contrasts, read_water, metadata = cc.read_compositional_analysis(
        table_dir, dataset_path=dataset, domain_manifest_path=manifest
    )

    assert list(read_contrasts.columns) == cc.CONTRAST_REQUIRED_COLUMNS
    assert list(read_water.columns) == cc.WATER_REQUIRED_COLUMNS
    assert first[0].equals(second[0])
    assert metadata["timestamp_utc"] == timestamp
    assert metadata["dataset_sha256"] == pc.sha256_file(dataset)
    assert metadata["domain_manifest_sha256"] == digest
    assert output.exists() and water.exists()
    assert capsys.readouterr().out == ""

    output.write_text("divergent\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite-physical-v1"):
        cc.write_compositional_analysis(
            dataset,
            manifest,
            table_dir,
            command="pytest",
            expected_manifest_sha256=digest,
        )

    with pytest.raises(ValueError, match="tabelas_physical_v1"):
        cc.write_compositional_analysis(
            dataset,
            manifest,
            tmp_path / "wrong",
            command="pytest",
            expected_manifest_sha256=digest,
        )


def test_writer_rolls_back_all_outputs_when_transaction_fails(tmp_path, monkeypatch):
    dataset, manifest, digest = _write_inputs(tmp_path, _analysis_rows())
    table_dir = tmp_path / "tabelas_physical_v1"
    table_dir.mkdir()
    output = table_dir / "tabS_compositional_substitution.csv"
    water = table_dir / "tab_water_control.csv"
    output.write_bytes(b"old contrasts")
    water.write_bytes(b"old water")
    original_replace = pc.os.replace
    calls = 0

    def fail_during_install(source, target):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise OSError("simulated failure")
        return original_replace(source, target)

    monkeypatch.setattr(pc.os, "replace", fail_during_install)
    with pytest.raises(OSError, match="simulated failure"):
        cc.write_compositional_analysis(
            dataset,
            manifest,
            table_dir,
            command="pytest",
            expected_manifest_sha256=digest,
            overwrite_physical_v1=True,
        )

    assert output.read_bytes() == b"old contrasts"
    assert water.read_bytes() == b"old water"


def test_exact_warn_for_empty_saved_outputs(tmp_path, capsys):
    dataset, manifest, digest = _write_inputs(tmp_path, [])
    table_dir = tmp_path / "tabelas_physical_v1"

    cc.write_compositional_analysis(
        dataset,
        manifest,
        table_dir,
        command="pytest",
        expected_manifest_sha256=digest,
    )

    assert capsys.readouterr().out.splitlines() == [
        "[WARN] tabS_compositional_substitution.csv: zero pixels válidos",
        "[WARN] tab_water_control.csv: zero pixels válidos",
    ]


def _era_rows():
    rows = []
    for city in (1, 2, 3):
        for month in (1, 4, 7, 10):
            rows.append(
                _row(
                    city_id=city,
                    goes_pixel_id=f"{city}-{month}",
                    month=month,
                    season={1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}[month],
                    P=100.0 + city * 10 + month,
                )
            )
    return rows


def _era5_daily():
    records = []
    for city in (1, 2, 3):
        for month in (1, 4, 7, 10):
            records.append(
                {
                    "city_id": city,
                    "date": pd.Timestamp(2022, month, 15),
                    "soil_water_layer1": 0.1 + city * 0.01 + month * 0.001,
                }
            )
    return pd.DataFrame(records)


def test_era5_rows_are_indirect_convergent_and_never_validated():
    got = era5.build_era5_validation(pd.DataFrame(_era_rows()), _era5_daily())

    assert {
        "global",
        "spatial_between_cities",
        "temporal_within_city",
        "season",
        "dose_response",
    } <= set(got["component"])
    assert got["evidence_type"].eq("indirect_convergent").all()
    assert not got.astype(str).apply(
        lambda column: column.str.contains("validated", case=False).any()
    ).any()
    assert set(got["aggregation_unit"]) == {"city-month", "city"}


def test_era5_writer_validates_manifest_hash_schema_and_sidecar(tmp_path):
    dataset, manifest, digest = _write_inputs(tmp_path, _era_rows())
    era_path = tmp_path / "era5.parquet"
    _era5_daily().to_parquet(era_path, index=False)
    table_dir = tmp_path / "tabelas_physical_v1"

    written, metadata = era5.write_era5_validation(
        dataset,
        manifest,
        table_dir,
        era5_path=era_path,
        command="pytest",
        expected_manifest_sha256=digest,
    )
    read, read_metadata = era5.read_era5_validation(
        table_dir,
        dataset_path=dataset,
        domain_manifest_path=manifest,
        era5_path=era_path,
    )

    assert list(written.columns) == era5.ERA5_REQUIRED_COLUMNS
    assert list(read.columns) == era5.ERA5_REQUIRED_COLUMNS
    assert metadata["evidence_type"] == "indirect_convergent"
    assert read_metadata["domain_manifest_sha256"] == digest


def test_runners_expose_required_cli_and_safe_overwrite_flag():
    for script in (
        SCRIPTS / "run_compositional_contrasts.py",
        SCRIPTS / "validate_p_era5.py",
    ):
        completed = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0
        for option in (
            "--dataset",
            "--domain-manifest",
            "--table-dir",
            "--overwrite-physical-v1",
        ):
            assert option in completed.stdout
