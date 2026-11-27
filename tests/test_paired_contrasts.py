from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import paired_contrasts as paired_module


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"

from scripts.paired_contrasts import (  # noqa: E402
    BOOTSTRAP_REQUIRED_COLUMNS,
    CONTRAST_REQUIRED_COLUMNS,
    DIFFERENCE_REQUIRED_COLUMNS,
    FROZEN_DOMAIN_MANIFEST_SHA256,
    KEY_COLUMNS,
    LEDGER_REASONS,
    LEDGER_REQUIRED_COLUMNS,
    REQUIRED_COLUMNS,
    bca_city_bootstrap,
    build_city_month_contrasts,
    build_missingness_ledger,
    city_season_summary,
    equal_city_mean,
    infer_primary_seasonal,
    load_analysis_domain,
    read_primary_inference,
    read_paired_analysis,
    seasonal_reversal_gate,
    sha256_file,
    write_primary_inference,
    write_paired_analysis,
)


def _row(**overrides):
    row = {
        "city_id": 1,
        "goes_pixel_id": "R1_C1",
        "year": 2022,
        "month": 1,
        "season": "DJF",
        "strata": "urban",
        "P": 10.0,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
    }
    row.update(overrides)
    return row


def _manifest_for(frame: pd.DataFrame, *, domain_valid=True) -> pd.DataFrame:
    manifest = frame[
        ["city_id", "goes_pixel_id", "year", "month"]
    ].drop_duplicates()
    manifest["domain_status"] = "valid" if domain_valid else "nonfinite_P"
    manifest["domain_valid"] = domain_valid
    return manifest


def _write_inputs(
    tmp_path: Path,
    rows: list[dict],
    *,
    manifest: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    frame = pd.DataFrame(rows)
    dataset_path = tmp_path / "dataset.parquet"
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    frame.to_parquet(dataset_path, index=False)
    if manifest is None:
        manifest = _manifest_for(frame)
    manifest.to_csv(manifest_path, index=False)
    return dataset_path, manifest_path


def _output_snapshot(table_dir: Path) -> dict[str, bytes]:
    names = (
        "tab_primary_paired_contrasts.csv",
        "tab_primary_paired_contrasts.csv.meta.json",
        "tab_primary_missingness.csv",
        "tab_primary_missingness.csv.meta.json",
    )
    return {name: (table_dir / name).read_bytes() for name in names}


def test_build_city_month_contrasts_uses_stratum_medians_and_exact_schema():
    frame = pd.DataFrame(
        [
            _row(goes_pixel_id="u1", P=10.0),
            _row(goes_pixel_id="u2", P=30.0),
            _row(goes_pixel_id="p1", strata="periurban", P=4.0),
            _row(goes_pixel_id="p2", strata="periurban", P=8.0),
            _row(goes_pixel_id="m1", strata="mixed", P=999.0),
        ]
    )

    result = build_city_month_contrasts(frame)

    assert list(result.columns) == CONTRAST_REQUIRED_COLUMNS
    assert result.to_dict("records") == [
        {
            "city_id": 1,
            "year": 2022,
            "month": 1,
            "season": "DJF",
            "P_urban": 20.0,
            "P_surroundings": 6.0,
            "delta": 14.0,
            "n_urban": 2,
            "n_surroundings": 2,
        }
    ]
    assert not result.duplicated(["city_id", "year", "month"]).any()


def test_missing_strata_and_nonfinite_responses_have_exclusive_ledger_reasons():
    frame = pd.DataFrame(
        [
            _row(city_id=1, goes_pixel_id="1u", strata="urban", P=10.0),
            _row(city_id=1, goes_pixel_id="1p", strata="periurban", P=5.0),
            _row(city_id=2, goes_pixel_id="2p", strata="periurban", P=5.0),
            _row(city_id=3, goes_pixel_id="3u", strata="urban", P=10.0),
            _row(city_id=4, goes_pixel_id="4u", strata="urban", P=np.nan),
            _row(
                city_id=4,
                goes_pixel_id="4p",
                strata="periurban",
                P=5.0,
            ),
            _row(city_id=5, goes_pixel_id="5m", strata="mixed", P=99.0),
        ]
    )

    contrasts = build_city_month_contrasts(frame)
    ledger = build_missingness_ledger(frame)

    assert contrasts["city_id"].tolist() == [1]
    assert list(ledger.columns) == LEDGER_REQUIRED_COLUMNS
    assert ledger["reason"].tolist() == list(LEDGER_REASONS)
    assert ledger["n_city_month"].tolist() == [1, 1, 1, 1]
    assert ledger["n_cities"].tolist() == [1, 1, 1, 1]
    assert ledger["n_months"].tolist() == [1, 1, 1, 1]
    assert ledger["n_city_month"].sum() == 4
    assert 5 not in contrasts["city_id"].tolist()


def test_nonfinite_values_are_missing_and_finite_counts_drive_pairing():
    frame = pd.DataFrame(
        [
            _row(goes_pixel_id="u1", P=10.0),
            _row(goes_pixel_id="u2", P=np.inf),
            _row(goes_pixel_id="p1", strata="periurban", P=2.0),
            _row(goes_pixel_id="p2", strata="periurban", P=np.nan),
        ]
    )

    result = build_city_month_contrasts(frame)

    assert result.loc[0, "P_urban"] == 10.0
    assert result.loc[0, "P_surroundings"] == 2.0
    assert result.loc[0, "n_urban"] == 1
    assert result.loc[0, "n_surroundings"] == 1


def test_duplicate_pixel_month_keys_are_rejected():
    frame = pd.DataFrame([_row(), _row(P=20.0)])

    with pytest.raises(ValueError, match="chaves duplicadas"):
        build_city_month_contrasts(frame)


def test_city_with_100_pixels_has_same_weight_as_city_with_one_pixel():
    rows = []
    for index in range(100):
        rows.extend(
            [
                _row(
                    city_id=1,
                    goes_pixel_id=f"u{index}",
                    strata="urban",
                    P=100.0,
                ),
                _row(
                    city_id=1,
                    goes_pixel_id=f"p{index}",
                    strata="periurban",
                    P=0.0,
                ),
            ]
        )
    rows.extend(
        [
            _row(city_id=2, goes_pixel_id="2u", strata="urban", P=0.0),
            _row(
                city_id=2,
                goes_pixel_id="2p",
                strata="periurban",
                P=0.0,
            ),
        ]
    )

    contrasts = build_city_month_contrasts(pd.DataFrame(rows))
    city_season = contrasts.groupby(
        ["city_id", "season"], as_index=False
    )["delta"].median()

    assert city_season["delta"].tolist() == [100.0, 0.0]
    assert city_season["delta"].mean() == 50.0


def test_domain_join_uses_only_valid_manifest_rows_and_confirms_hash(tmp_path):
    rows = [
        _row(city_id=1, goes_pixel_id="valid"),
        _row(city_id=2, goes_pixel_id="invalid"),
        _row(city_id=3, goes_pixel_id="outside"),
        _row(
            city_id=4,
            goes_pixel_id="below_threshold",
            n_valid_hours=17,
        ),
        _row(
            city_id=5,
            goes_pixel_id="below_r2",
            dtc_r2=0.949,
        ),
    ]
    frame = pd.DataFrame(rows)
    manifest = _manifest_for(frame.iloc[[0, 1, 3, 4]])
    manifest.loc[manifest["city_id"].eq(2), "domain_status"] = "nonfinite_P"
    manifest.loc[manifest["city_id"].eq(2), "domain_valid"] = False
    dataset_path, manifest_path = _write_inputs(
        tmp_path, rows, manifest=manifest
    )
    expected_hash = sha256_file(manifest_path)

    result = load_analysis_domain(
        dataset_path,
        manifest_path,
        expected_manifest_sha256=expected_hash,
    )

    assert result["city_id"].tolist() == [1]
    with pytest.raises(ValueError, match="hash do manifesto"):
        load_analysis_domain(
            dataset_path,
            manifest_path,
            expected_manifest_sha256="0" * 64,
        )


@pytest.mark.parametrize("duplicate_source", ["dataset", "manifest"])
def test_domain_join_rejects_duplicate_four_key_records(
    tmp_path, duplicate_source
):
    rows = [_row()]
    frame = pd.DataFrame(rows)
    manifest = _manifest_for(frame)
    if duplicate_source == "dataset":
        rows.append(_row(P=20.0))
    else:
        manifest = pd.concat([manifest, manifest], ignore_index=True)
    dataset_path, manifest_path = _write_inputs(
        tmp_path, rows, manifest=manifest
    )

    with pytest.raises(ValueError, match="chaves duplicadas"):
        load_analysis_domain(
            dataset_path,
            manifest_path,
            expected_manifest_sha256=sha256_file(manifest_path),
        )


@pytest.mark.parametrize("source", ["dataset", "manifest"])
@pytest.mark.parametrize("key", KEY_COLUMNS)
def test_domain_join_rejects_nullable_na_in_every_key(
    tmp_path, source, key
):
    frame = pd.DataFrame([_row()])
    manifest = _manifest_for(frame)
    target = frame if source == "dataset" else manifest
    dtype = "string" if key == "goes_pixel_id" else "Int64"
    target[key] = target[key].astype(dtype)
    target.loc[0, key] = pd.NA
    dataset_path = tmp_path / "dataset.parquet"
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    frame.to_parquet(dataset_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match=rf"NA.*{key}"):
        load_analysis_domain(
            dataset_path,
            manifest_path,
            expected_manifest_sha256=sha256_file(manifest_path),
        )


def test_writer_reader_validate_exact_schemas_and_sidecars(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"

    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="python scripts/run_paired_analysis.py --seed 42",
        seed=42,
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    contrasts, ledger, metadata = read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )

    assert list(contrasts.columns) == REQUIRED_COLUMNS["contrasts"]
    assert list(ledger.columns) == REQUIRED_COLUMNS["missingness"]
    assert metadata["seed"] == 42
    for name in (
        "tab_primary_paired_contrasts.csv",
        "tab_primary_missingness.csv",
    ):
        output = table_dir / name
        sidecar = output.with_name(f"{output.name}.meta.json")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        assert meta["dataset_sha256"] == sha256_file(dataset_path)
        assert meta["domain_manifest_sha256"] == sha256_file(manifest_path)
        assert meta["output_sha256"] == sha256_file(output)
        assert meta["command"].startswith(
            "python scripts/run_paired_analysis.py"
        )
        assert meta["seed"] == 42
        assert meta["timestamp_utc"].endswith("Z")

    sidecar = table_dir / "tab_primary_missingness.csv.meta.json"
    sidecar.unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        read_paired_analysis(table_dir)


def test_identical_writer_run_is_validated_noop(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    kwargs = {
        "command": "python scripts/run_paired_analysis.py --seed 42",
        "seed": 42,
        "expected_manifest_sha256": sha256_file(manifest_path),
    }
    write_paired_analysis(
        dataset_path, manifest_path, table_dir, **kwargs
    )
    before = _output_snapshot(table_dir)

    write_paired_analysis(
        dataset_path, manifest_path, table_dir, **kwargs
    )

    assert _output_snapshot(table_dir) == before


def test_divergent_existing_outputs_are_refused_without_overwrite(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    expected_hash = sha256_file(manifest_path)
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=42,
        expected_manifest_sha256=expected_hash,
    )
    before = _output_snapshot(table_dir)
    changed = pd.DataFrame(rows)
    changed.loc[changed["strata"].eq("urban"), "P"] = 20.0
    changed.to_parquet(dataset_path, index=False)

    with pytest.raises(FileExistsError, match="--overwrite-physical-v1"):
        write_paired_analysis(
            dataset_path,
            manifest_path,
            table_dir,
            command="test",
            seed=42,
            expected_manifest_sha256=expected_hash,
        )

    assert _output_snapshot(table_dir) == before


def test_explicit_overwrite_replaces_only_physical_v1_outputs(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    expected_hash = sha256_file(manifest_path)
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=42,
        expected_manifest_sha256=expected_hash,
    )
    changed = pd.DataFrame(rows)
    changed.loc[changed["strata"].eq("urban"), "P"] = 20.0
    changed.to_parquet(dataset_path, index=False)

    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=42,
        expected_manifest_sha256=expected_hash,
        overwrite_physical_v1=True,
    )
    contrasts, _, metadata = read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )

    assert contrasts.loc[0, "delta"] == 18.0
    assert metadata["dataset_sha256"] == sha256_file(dataset_path)


def test_partial_divergence_overwrite_refreshes_coherent_output_set(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    expected_hash = sha256_file(manifest_path)
    kwargs = {
        "command": "test",
        "seed": 42,
        "expected_manifest_sha256": expected_hash,
    }
    write_paired_analysis(
        dataset_path, manifest_path, table_dir, **kwargs
    )
    contrast_sidecar = (
        table_dir / "tab_primary_paired_contrasts.csv.meta.json"
    )
    previous_contrast_sidecar = contrast_sidecar.read_bytes()
    missingness_path = table_dir / "tab_primary_missingness.csv"
    missingness_path.write_bytes(missingness_path.read_bytes() + b"\n")

    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        overwrite_physical_v1=True,
        **kwargs,
    )
    read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )
    contrast_meta = json.loads(
        contrast_sidecar.read_text(encoding="utf-8")
    )
    missingness_meta = json.loads(
        (
            table_dir / "tab_primary_missingness.csv.meta.json"
        ).read_text(encoding="utf-8")
    )

    assert contrast_sidecar.read_bytes() != previous_contrast_sidecar
    for key in (
        "dataset_sha256",
        "domain_manifest_sha256",
        "command",
        "seed",
        "timestamp_utc",
    ):
        assert contrast_meta[key] == missingness_meta[key]


def test_intermediate_replace_failure_rolls_back_complete_output_set(
    tmp_path, monkeypatch
):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    expected_hash = sha256_file(manifest_path)
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=42,
        expected_manifest_sha256=expected_hash,
    )
    before = _output_snapshot(table_dir)
    original_dataset = dataset_path.read_bytes()
    changed = pd.DataFrame(rows)
    changed.loc[changed["strata"].eq("urban"), "P"] = 20.0
    changed.to_parquet(dataset_path, index=False)
    real_replace = paired_module.os.replace
    failure_target = (
        table_dir / "tab_primary_paired_contrasts.csv.meta.json"
    )
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination) == failure_target and not failed:
            failed = True
            raise OSError("falha intermediária injetada")
        return real_replace(source, destination)

    monkeypatch.setattr(paired_module.os, "replace", fail_once)
    with pytest.raises(OSError, match="falha intermediária"):
        write_paired_analysis(
            dataset_path,
            manifest_path,
            table_dir,
            command="test",
            seed=42,
            expected_manifest_sha256=expected_hash,
            overwrite_physical_v1=True,
        )
    dataset_path.write_bytes(original_dataset)

    assert _output_snapshot(table_dir) == before
    assert not [
        path for path in table_dir.iterdir() if path.name.startswith(".")
    ]
    read_paired_analysis(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )


def test_failed_backup_restore_preserves_recovery_file_and_lists_paths(
    tmp_path, monkeypatch
):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    expected_hash = sha256_file(manifest_path)
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=42,
        expected_manifest_sha256=expected_hash,
    )
    changed = pd.DataFrame(rows)
    changed.loc[changed["strata"].eq("urban"), "P"] = 20.0
    changed.to_parquet(dataset_path, index=False)
    real_replace = paired_module.os.replace
    contrast_path = table_dir / "tab_primary_paired_contrasts.csv"
    install_failure_target = contrast_path.with_name(
        f"{contrast_path.name}.meta.json"
    )
    install_failed = False

    def fail_install_then_restore(source, destination):
        nonlocal install_failed
        source = Path(source)
        destination = Path(destination)
        if destination == install_failure_target and not install_failed:
            install_failed = True
            raise OSError("falha de instalação injetada")
        if (
            install_failed
            and source.suffix == ".backup"
            and destination == contrast_path
        ):
            raise OSError("falha de restauração injetada")
        return real_replace(source, destination)

    monkeypatch.setattr(
        paired_module.os, "replace", fail_install_then_restore
    )
    with pytest.raises(RuntimeError, match="recuperação") as caught:
        write_paired_analysis(
            dataset_path,
            manifest_path,
            table_dir,
            command="test",
            seed=42,
            expected_manifest_sha256=expected_hash,
            overwrite_physical_v1=True,
        )

    backups = list(table_dir.glob(".*.backup"))
    assert len(backups) == 1
    assert str(contrast_path) in str(caught.value)
    assert str(backups[0]) in str(caught.value)
    assert not list(table_dir.glob(".*.stage"))


def test_writer_never_touches_table_directory_outside_physical_v1(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    forbidden_dir = tmp_path / "tabelas"

    with pytest.raises(ValueError, match="tabelas_physical_v1"):
        write_paired_analysis(
            dataset_path,
            manifest_path,
            forbidden_dir,
            command="test",
            seed=42,
            expected_manifest_sha256=sha256_file(manifest_path),
            overwrite_physical_v1=True,
        )

    assert not forbidden_dir.exists()


def test_reader_rejects_output_or_input_hash_divergence(tmp_path):
    rows = [
        _row(goes_pixel_id="u", strata="urban", P=10.0),
        _row(goes_pixel_id="p", strata="periurban", P=2.0),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=7,
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    output = table_dir / "tab_primary_paired_contrasts.csv"
    output.write_text(
        output.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="hash"):
        read_paired_analysis(
            table_dir,
            dataset_path=dataset_path,
            domain_manifest_path=manifest_path,
        )


def test_empty_writers_log_exact_warning(tmp_path, capsys):
    rows = [_row(strata="mixed")]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"

    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="test",
        seed=1,
        expected_manifest_sha256=sha256_file(manifest_path),
    )

    assert capsys.readouterr().out.splitlines() == [
        "[WARN] tab_primary_paired_contrasts.csv: zero pixels válidos",
        "[WARN] tab_primary_missingness.csv: zero pixels válidos",
    ]


def test_cli_exposes_required_arguments():
    completed = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_paired_analysis.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--dataset" in completed.stdout
    assert "--domain-manifest" in completed.stdout
    assert "--table-dir" in completed.stdout
    assert "--seed" in completed.stdout
    assert "--n-resamples" in completed.stdout
    assert "--overwrite-physical-v1" in completed.stdout
    assert (
        FROZEN_DOMAIN_MANIFEST_SHA256
        == "5be40531168945e1c527cc97becc2de1e27b4e3b1c402f779cb21d867457d0ce"
    )


def _contrast(
    city_id,
    season,
    delta,
    *,
    year=2022,
    month=None,
):
    if month is None:
        month = {"DJF": 1, "MAM": 3, "JJA": 6, "SON": 9}[season]
    return {
        "city_id": city_id,
        "year": year,
        "month": month,
        "season": season,
        "P_urban": 10.0 + delta,
        "P_surroundings": 10.0,
        "delta": delta,
        "n_urban": 1,
        "n_surroundings": 1,
    }


def test_city_season_summary_and_primary_estimand_weight_cities_equally():
    contrasts = pd.DataFrame(
        [
            *[
                _contrast(1, "DJF", value, year=2020 + index // 3,
                          month=(1, 2, 12)[index % 3])
                for index, value in enumerate([1.0] * 99 + [1000.0])
            ],
            _contrast(2, "DJF", 9.0),
        ]
    )

    summary = city_season_summary(contrasts)

    assert list(summary.columns) == [
        "city_id", "season", "delta", "n_pairs"
    ]
    assert summary["delta"].tolist() == [1.0, 9.0]
    assert summary["n_pairs"].tolist() == [100, 1]
    assert equal_city_mean(summary) == 5.0


def test_bca_city_bootstrap_is_deterministic_and_reports_complete_result():
    summary = pd.DataFrame(
        {
            "city_id": pd.Series([1, 2, 3, 4, 5], dtype="Int64"),
            "season": pd.Series(["DJF"] * 5, dtype="string"),
            "delta": pd.Series([-5.0, -4.0, -3.0, -2.0, -1.0],
                               dtype="Float64"),
            "n_pairs": pd.Series([2, 2, 2, 2, 2], dtype="Int64"),
        }
    )

    first = bca_city_bootstrap(
        summary, n_resamples=499, seed=42,
        estimator="primary_equal_city_mean",
    )
    second = bca_city_bootstrap(
        summary, n_resamples=499, seed=42,
        estimator="primary_equal_city_mean",
    )

    assert first == second
    assert set(first) == {
        "estimate", "ci_low", "ci_high", "n_cities", "n_pairs",
        "n_resamples", "seed", "estimator", "status",
        "allowed_wording",
    }
    assert first["estimate"] == -3.0
    assert first["n_cities"] == 5
    assert first["n_pairs"] == 10
    assert first["status"] == "ok"


def test_sensitivity_estimators_respect_city_structure():
    rows = []
    for city, center in [(1, 0.0), (2, 10.0), (3, 20.0)]:
        values = [center + value for value in range(9)] + [center + 1000.0]
        for index, value in enumerate(values):
            rows.append(
                _contrast(
                    city,
                    "MAM",
                    value,
                    year=2020 + index // 3,
                    month=(3, 4, 5)[index % 3],
                )
            )

    seasonal, _ = infer_primary_seasonal(
        pd.DataFrame(rows), n_resamples=199, seed=42
    )
    by_estimator = seasonal.set_index("estimator")

    assert set(by_estimator.index) == {
        "primary_equal_city_mean", "trimmed_mean", "median"
    }
    # trim 10% within each city-season, then average city summaries equally
    assert by_estimator.loc["trimmed_mean", "estimate"] == pytest.approx(14.5)
    # median sensitivity is the median of city-season medians
    assert by_estimator.loc["median", "estimate"] == pytest.approx(14.5)


def test_son_minus_djf_uses_only_cities_present_in_both_seasons():
    contrasts = pd.DataFrame(
        [
            _contrast(1, "DJF", -3.0),
            _contrast(1, "SON", 3.0),
            _contrast(2, "DJF", -1.0),
            _contrast(2, "SON", 5.0),
            _contrast(3, "DJF", -1000.0),
            _contrast(4, "SON", 1000.0),
        ]
    )

    _, difference = infer_primary_seasonal(
        contrasts, n_resamples=199, seed=42
    )
    primary = difference.loc[
        difference["estimator"].eq("primary_equal_city_mean")
    ].iloc[0]

    assert primary["estimate"] == 6.0
    assert primary["n_cities"] == 2
    assert primary["n_pairs"] == 4
    assert primary["allowed_wording"] == "SON-DJF positiva"


def test_seasonal_reversal_gate_records_pass_and_failure_reasons():
    passed = seasonal_reversal_gate(
        {"ci_low": -5.0, "ci_high": -1.0, "status": "ok"},
        {"ci_low": 1.0, "ci_high": 5.0, "status": "ok"},
        {"ci_low": 2.0, "ci_high": 8.0, "status": "ok"},
    )
    failed = seasonal_reversal_gate(
        {"ci_low": -5.0, "ci_high": 0.0, "status": "ok"},
        {"ci_low": -1.0, "ci_high": 5.0, "status": "ok"},
        {"ci_low": -2.0, "ci_high": 8.0, "status": "ok"},
    )

    assert passed == {
        "gate_status": "PASS",
        "gate_reasons": "all_prespecified_intervals_directional",
    }
    assert failed["gate_status"] == "FAIL"
    assert failed["gate_reasons"].split("|") == [
        "DJF_CI_NOT_ENTIRELY_BELOW_ZERO",
        "SON_CI_NOT_ENTIRELY_ABOVE_ZERO",
        "SON_MINUS_DJF_CI_NOT_ENTIRELY_ABOVE_ZERO",
    ]


def test_seasonal_reversal_gate_rejects_directional_constant_results():
    contrasts = pd.DataFrame(
        [
            value
            for city in range(1, 4)
            for value in (
                _contrast(city, "DJF", -2.0),
                _contrast(city, "SON", 2.0),
            )
        ]
    )

    seasonal, difference = infer_primary_seasonal(
        contrasts, n_resamples=99, seed=42
    )
    primary = seasonal.loc[
        seasonal["estimator"].eq("primary_equal_city_mean")
    ]
    primary_difference = difference.loc[
        difference["estimator"].eq("primary_equal_city_mean")
    ].iloc[0]

    assert set(primary["status"]) == {"degenerate_constant"}
    assert primary_difference["status"] == "degenerate_constant"
    assert set(seasonal["gate_status"]) == {"FAIL"}
    assert set(difference["gate_status"]) == {"FAIL"}
    assert seasonal.iloc[0]["gate_reasons"] == (
        "DJF_STATUS_NOT_OK:degenerate_constant|"
        "SON_STATUS_NOT_OK:degenerate_constant|"
        "SON_MINUS_DJF_STATUS_NOT_OK:degenerate_constant"
    )


def test_sensitivity_rows_never_change_the_primary_gate():
    rows = []
    for city, (djf, son) in enumerate(
        zip(range(-10, -1), [2, 4, 6, 8, 10, 12, 14, 16, -100]),
        1,
    ):
        rows.extend(
            [_contrast(city, "DJF", djf), _contrast(city, "SON", son)]
        )

    seasonal, difference = infer_primary_seasonal(
        pd.DataFrame(rows), n_resamples=999, seed=42
    )
    median_son = seasonal.loc[
        seasonal["season"].eq("SON")
        & seasonal["estimator"].eq("median")
    ].iloc[0]
    median_difference = difference.loc[
        difference["estimator"].eq("median")
    ].iloc[0]

    assert median_son["ci_low"] > 0
    assert median_difference["ci_low"] > 0
    assert set(seasonal["gate_status"]) == {"FAIL"}
    assert set(difference["gate_status"]) == {"FAIL"}
    assert seasonal.iloc[0]["gate_reasons"] == (
        "SON_CI_NOT_ENTIRELY_ABOVE_ZERO|"
        "SON_MINUS_DJF_CI_NOT_ENTIRELY_ABOVE_ZERO"
    )


def test_mam_crossing_zero_uses_exact_non_equivalence_wording():
    contrasts = pd.DataFrame(
        [
            _contrast(city, "MAM", delta)
            for city, delta in enumerate([-2.0, -1.0, 0.0, 1.0, 2.0], 1)
        ]
    )

    seasonal, _ = infer_primary_seasonal(
        contrasts, n_resamples=499, seed=42
    )
    mam = seasonal.loc[
        seasonal["estimator"].eq("primary_equal_city_mean")
    ].iloc[0]

    assert mam["ci_low"] <= 0 <= mam["ci_high"]
    assert mam["allowed_wording"] == "sem evidência de diferença"
    assert "equivalente" not in mam["allowed_wording"]
    assert mam["allowed_wording"] != "sem diferença"


def test_degenerate_and_nan_bootstrap_inputs_are_explicit():
    constant = pd.DataFrame(
        {
            "city_id": [1, 2, 3],
            "season": ["SON"] * 3,
            "delta": [2.0, 2.0, 2.0],
            "n_pairs": [1, 1, 1],
        }
    )
    degenerate = bca_city_bootstrap(
        constant, n_resamples=99, seed=42,
        estimator="primary_equal_city_mean",
    )

    assert degenerate["status"] == "degenerate_constant"
    assert degenerate["ci_low"] == degenerate["ci_high"] == 2.0

    invalid = constant.copy()
    invalid["delta"] = pd.Series([2.0, pd.NA, 3.0], dtype="Float64")
    with pytest.raises(ValueError, match="NA.*delta"):
        bca_city_bootstrap(
            invalid, n_resamples=99, seed=42,
            estimator="primary_equal_city_mean",
        )

    one_city = constant.iloc[[0]]
    insufficient = bca_city_bootstrap(
        one_city, n_resamples=99, seed=42,
        estimator="primary_equal_city_mean",
    )
    assert insufficient["status"] == "insufficient_data"
    assert np.isnan(insufficient["ci_low"])
    assert np.isnan(insufficient["ci_high"])


@pytest.mark.parametrize("column", ["city_id", "year", "month", "season", "delta"])
def test_city_season_summary_rejects_nullable_na_keys_and_values(column):
    frame = pd.DataFrame([_contrast(1, "DJF", -1.0)])
    dtype = "string" if column == "season" else (
        "Float64" if column == "delta" else "Int64"
    )
    frame[column] = frame[column].astype(dtype)
    frame.loc[0, column] = pd.NA

    with pytest.raises(ValueError, match=rf"NA.*{column}"):
        city_season_summary(frame)


def _write_existing_pairs(tmp_path: Path) -> tuple[Path, Path, Path]:
    rows = []
    for city, djf, son in [
        (1, -4.0, 2.0), (2, -3.0, 3.0), (3, -2.0, 4.0),
        (4, -1.0, 5.0),
    ]:
        rows.extend(
            [
                _row(city_id=city, goes_pixel_id=f"{city}du", P=10 + djf),
                _row(city_id=city, goes_pixel_id=f"{city}dp",
                     strata="periurban", P=10.0),
                _row(city_id=city, goes_pixel_id=f"{city}su", month=9,
                     season="SON", P=10 + son),
                _row(city_id=city, goes_pixel_id=f"{city}sp", month=9,
                     season="SON", strata="periurban", P=10.0),
            ]
        )
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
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


def test_inference_writer_reader_sidecars_and_task1_immutability(tmp_path):
    dataset_path, manifest_path, table_dir = _write_existing_pairs(tmp_path)
    task1_before = _output_snapshot(table_dir)

    seasonal, difference, metadata = write_primary_inference(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        command="python scripts/run_paired_analysis.py --seed 42",
        seed=42,
        n_resamples=199,
    )
    read_seasonal, read_difference, read_meta = read_primary_inference(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
    )

    assert _output_snapshot(table_dir) == task1_before
    assert list(seasonal.columns) == BOOTSTRAP_REQUIRED_COLUMNS
    assert list(difference.columns) == DIFFERENCE_REQUIRED_COLUMNS
    pd.testing.assert_frame_equal(seasonal, read_seasonal)
    pd.testing.assert_frame_equal(difference, read_difference)
    assert metadata == read_meta
    assert REQUIRED_COLUMNS["bootstrap"] == BOOTSTRAP_REQUIRED_COLUMNS
    assert REQUIRED_COLUMNS["djf_son_difference"] == DIFFERENCE_REQUIRED_COLUMNS
    for name in (
        "tab_primary_bootstrap.csv",
        "tab_primary_djf_son_difference.csv",
    ):
        path = table_dir / name
        meta = json.loads(
            (table_dir / f"{name}.meta.json").read_text(encoding="utf-8")
        )
        assert meta["output_sha256"] == sha256_file(path)
        assert meta["paired_contrasts_sha256"] == sha256_file(
            table_dir / "tab_primary_paired_contrasts.csv"
        )
        assert meta["n_resamples"] == 199


def test_inference_writer_is_idempotent_and_requires_explicit_overwrite(tmp_path):
    dataset_path, manifest_path, table_dir = _write_existing_pairs(tmp_path)
    kwargs = {
        "dataset_path": dataset_path,
        "domain_manifest_path": manifest_path,
        "command": "task2",
        "seed": 42,
        "n_resamples": 99,
    }
    write_primary_inference(table_dir, **kwargs)
    names = (
        "tab_primary_bootstrap.csv",
        "tab_primary_bootstrap.csv.meta.json",
        "tab_primary_djf_son_difference.csv",
        "tab_primary_djf_son_difference.csv.meta.json",
    )
    before = {name: (table_dir / name).read_bytes() for name in names}

    write_primary_inference(table_dir, **kwargs)
    assert {name: (table_dir / name).read_bytes() for name in names} == before

    with pytest.raises(FileExistsError, match="--overwrite-physical-v1"):
        write_primary_inference(
            table_dir, **{**kwargs, "n_resamples": 199}
        )
    write_primary_inference(
        table_dir,
        **{**kwargs, "n_resamples": 199},
        overwrite_physical_v1=True,
    )
    _, _, metadata = read_primary_inference(table_dir)
    assert metadata["n_resamples"] == 199


def test_inference_reader_rejects_missing_sidecar_and_hash_divergence(tmp_path):
    dataset_path, manifest_path, table_dir = _write_existing_pairs(tmp_path)
    kwargs = {
        "dataset_path": dataset_path,
        "domain_manifest_path": manifest_path,
        "command": "task2",
        "seed": 42,
        "n_resamples": 99,
    }
    write_primary_inference(table_dir, **kwargs)
    sidecar = table_dir / "tab_primary_bootstrap.csv.meta.json"
    sidecar.unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        read_primary_inference(table_dir)

    write_primary_inference(
        table_dir, **kwargs, overwrite_physical_v1=True
    )
    output = table_dir / "tab_primary_djf_son_difference.csv"
    output.write_bytes(output.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        read_primary_inference(table_dir)


def test_inference_writer_validates_pair_sidecars_before_computing(tmp_path):
    dataset_path, manifest_path, table_dir = _write_existing_pairs(tmp_path)
    (
        table_dir / "tab_primary_paired_contrasts.csv.meta.json"
    ).unlink()

    with pytest.raises(FileNotFoundError, match="sidecar"):
        write_primary_inference(
            table_dir,
            dataset_path=dataset_path,
            domain_manifest_path=manifest_path,
            command="task2",
            seed=42,
            n_resamples=99,
        )
    assert not (table_dir / "tab_primary_bootstrap.csv").exists()


def test_inference_writer_never_writes_outside_physical_v1(tmp_path):
    with pytest.raises(ValueError, match="tabelas_physical_v1"):
        write_primary_inference(
            tmp_path / "tabelas",
            dataset_path=tmp_path / "dataset.parquet",
            domain_manifest_path=tmp_path / "manifest.csv",
            command="task2",
            seed=42,
            n_resamples=99,
        )
    assert not (tmp_path / "tabelas").exists()


def test_inference_outputs_are_one_atomic_transaction(tmp_path, monkeypatch):
    dataset_path, manifest_path, table_dir = _write_existing_pairs(tmp_path)
    kwargs = {
        "dataset_path": dataset_path,
        "domain_manifest_path": manifest_path,
        "command": "task2",
        "seed": 42,
        "n_resamples": 99,
    }
    write_primary_inference(table_dir, **kwargs)
    names = (
        "tab_primary_bootstrap.csv",
        "tab_primary_bootstrap.csv.meta.json",
        "tab_primary_djf_son_difference.csv",
        "tab_primary_djf_son_difference.csv.meta.json",
    )
    before = {name: (table_dir / name).read_bytes() for name in names}
    real_replace = paired_module.os.replace
    failure_target = table_dir / "tab_primary_bootstrap.csv.meta.json"
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination) == failure_target and not failed:
            failed = True
            raise OSError("falha de inferência injetada")
        return real_replace(source, destination)

    monkeypatch.setattr(paired_module.os, "replace", fail_once)
    with pytest.raises(OSError, match="falha de inferência"):
        write_primary_inference(
            table_dir,
            **{**kwargs, "n_resamples": 199},
            overwrite_physical_v1=True,
        )

    assert {name: (table_dir / name).read_bytes() for name in names} == before


def test_inference_empty_outputs_log_exact_warning(tmp_path, capsys):
    rows = [_row(strata="mixed")]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    table_dir = tmp_path / "tabelas_physical_v1"
    write_paired_analysis(
        dataset_path,
        manifest_path,
        table_dir,
        command="task1",
        seed=42,
        expected_manifest_sha256=sha256_file(manifest_path),
    )
    capsys.readouterr()

    write_primary_inference(
        table_dir,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        command="task2",
        seed=42,
        n_resamples=99,
    )

    assert capsys.readouterr().out.splitlines() == [
        "[WARN] tab_primary_bootstrap.csv: zero pixels válidos",
        "[WARN] tab_primary_djf_son_difference.csv: zero pixels válidos",
    ]
