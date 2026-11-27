from __future__ import annotations

import socket
import urllib.request
import json
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import paired_contrasts
from scripts import albedo_routine_sensitivity as module


def _row(**overrides):
    row = {
        "city_id": 1,
        "goes_pixel_id": "R1_C1",
        "year": 2024,
        "month": 1,
        "season": "DJF",
        "strata": "urban",
        "P": 10.0,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
        "albedo_abi_frac_routine": 0.9,
    }
    row.update(overrides)
    return row


def _write_inputs(tmp_path, rows):
    dataset = pd.DataFrame(rows)
    manifest = dataset[paired_contrasts.KEY_COLUMNS].copy()
    manifest["domain_status"] = "valid"
    manifest["domain_valid"] = True
    dataset_path = tmp_path / "dataset.parquet"
    manifest_path = tmp_path / "manifest.csv"
    dataset.to_parquet(dataset_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    return dataset_path, manifest_path


def test_load_routine_domain_matches_primary_qc_and_preserves_missing(tmp_path):
    rows = [
        _row(goes_pixel_id="ok", albedo_abi_frac_routine=np.nan),
        _row(goes_pixel_id="few_hours", n_valid_hours=17),
        _row(goes_pixel_id="low_r2", dtc_r2=0.94),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)
    original_required = list(paired_contrasts.DATASET_REQUIRED_COLUMNS)

    result = module.load_routine_domain(
        dataset_path,
        manifest_path,
        expected_dataset_sha256=paired_contrasts.sha256_file(dataset_path),
        expected_manifest_sha256=paired_contrasts.sha256_file(manifest_path),
    )

    assert result["goes_pixel_id"].tolist() == ["ok"]
    assert pd.isna(result.loc[0, "albedo_abi_frac_routine"])
    assert paired_contrasts.DATASET_REQUIRED_COLUMNS == original_required


def test_load_routine_domain_rejects_hashes_and_invalid_fraction(tmp_path):
    dataset_path, manifest_path = _write_inputs(
        tmp_path, [_row(albedo_abi_frac_routine=1.01)]
    )
    dataset_hash = paired_contrasts.sha256_file(dataset_path)
    manifest_hash = paired_contrasts.sha256_file(manifest_path)

    with pytest.raises(ValueError, match="hash do dataset"):
        module.load_routine_domain(
            dataset_path,
            manifest_path,
            expected_dataset_sha256="0" * 64,
            expected_manifest_sha256=manifest_hash,
        )
    with pytest.raises(ValueError, match="hash do manifesto"):
        module.load_routine_domain(
            dataset_path,
            manifest_path,
            expected_dataset_sha256=dataset_hash,
            expected_manifest_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        module.load_routine_domain(
            dataset_path,
            manifest_path,
            expected_dataset_sha256=dataset_hash,
            expected_manifest_sha256=manifest_hash,
        )


def test_load_routine_domain_does_not_use_network(tmp_path, monkeypatch):
    dataset_path, manifest_path = _write_inputs(tmp_path, [_row()])

    def blocked(*args, **kwargs):
        raise AssertionError("network access forbidden")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)

    result = module.load_routine_domain(
        dataset_path,
        manifest_path,
        expected_dataset_sha256=paired_contrasts.sha256_file(dataset_path),
        expected_manifest_sha256=paired_contrasts.sha256_file(manifest_path),
    )
    assert len(result) == 1


def test_filter_routine_scenario_handles_baseline_thresholds_and_missing():
    domain = pd.DataFrame(
        [
            _row(goes_pixel_id="na", albedo_abi_frac_routine=np.nan),
            _row(goes_pixel_id="r50", albedo_abi_frac_routine=0.50),
            _row(goes_pixel_id="r75", albedo_abi_frac_routine=0.75),
            _row(goes_pixel_id="r90", albedo_abi_frac_routine=0.90),
            _row(goes_pixel_id="r100", albedo_abi_frac_routine=1.00),
        ]
    )

    assert len(module.filter_routine_scenario(domain, None)) == 5
    assert len(module.filter_routine_scenario(domain, 0.50)) == 4
    assert len(module.filter_routine_scenario(domain, 0.75)) == 3
    assert len(module.filter_routine_scenario(domain, 0.90)) == 2
    assert len(module.filter_routine_scenario(domain, 1.00)) == 1


def test_filter_rebuilds_pairing_after_threshold_and_uses_no_network(monkeypatch):
    domain = pd.DataFrame(
        [
            _row(goes_pixel_id="u1", strata="urban", albedo_abi_frac_routine=0.9),
            _row(
                goes_pixel_id="s1",
                strata="periurban",
                albedo_abi_frac_routine=0.7,
            ),
        ]
    )

    def blocked(*args, **kwargs):
        raise AssertionError("network access forbidden")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)

    baseline = paired_contrasts.build_city_month_contrasts(
        module.filter_routine_scenario(domain, None)
    )
    filtered = paired_contrasts.build_city_month_contrasts(
        module.filter_routine_scenario(domain, 0.75)
    )
    assert len(baseline) == 1
    assert filtered.empty


def _seasonal_domain():
    months = [(1, "DJF"), (4, "MAM"), (7, "JJA"), (10, "SON")]
    records = []
    for city_id in (1, 2, 3):
        for month, season in months:
            surroundings = 20.0
            urban = {
                "DJF": 10.0,
                "MAM": 20.0,
                "JJA": 15.0,
                "SON": 30.0,
            }[season]
            records.extend(
                [
                    _row(
                        city_id=city_id,
                        goes_pixel_id=f"u{city_id}_{month}",
                        month=month,
                        season=season,
                        strata="urban",
                        P=urban
                        + ((3 if season == "SON" else 2) * city_id),
                        albedo_abi_frac_routine=1.0,
                    ),
                    _row(
                        city_id=city_id,
                        goes_pixel_id=f"s{city_id}_{month}",
                        month=month,
                        season=season,
                        strata="periurban",
                        P=surroundings + city_id,
                        albedo_abi_frac_routine=1.0,
                    ),
                ]
            )
    return pd.DataFrame(records)


def test_build_sensitivity_table_has_all_scenarios_gate_and_counts():
    domain = _seasonal_domain()

    result, scenario_hashes = module.build_sensitivity_table(
        domain, n_resamples=99, seed=42
    )

    assert list(result.columns) == module.OUTPUT_COLUMNS
    assert len(result) == 25
    assert set(result["scenario"]) == {
        "baseline",
        "routine_ge_050",
        "routine_ge_075",
        "routine_ge_090",
        "routine_eq_100",
    }
    assert result.groupby("scenario").size().eq(5).all()
    assert result.groupby("scenario")["gate_status"].nunique().eq(1).all()
    assert result.groupby("scenario")["agrees_with_baseline_gate"].all().all()
    assert result["agrees_with_baseline_class"].all()
    assert set(scenario_hashes) == set(result["scenario"])
    assert all(len(value) == 64 for value in scenario_hashes.values())
    baseline = result[result["scenario"].eq("baseline")]
    seasonal = baseline[baseline["result_type"].eq("seasonal")]
    difference = baseline[baseline["result_type"].eq("son_minus_djf")]
    assert seasonal["season"].tolist() == ["DJF", "MAM", "JJA", "SON"]
    assert difference["contrast"].tolist() == ["SON-DJF"]
    assert seasonal.set_index("season").loc["DJF", "direction"] == "negative"
    assert seasonal.set_index("season").loc["SON", "direction"] == "positive"
    assert difference.iloc[0]["direction"] == "positive"
    assert baseline["pixel_month_rows"].dropna().eq(6).all()
    assert seasonal["paired_city_month_rows"].eq(3).all()
    assert difference.iloc[0]["paired_city_month_rows"] == 6


@pytest.mark.parametrize(
    ("status", "low", "high", "direction", "conclusive"),
    [
        ("ok", -3.0, -1.0, "negative", True),
        ("ok", 1.0, 3.0, "positive", True),
        ("ok", -1.0, 1.0, "inconclusive", False),
        ("insufficient_data", 1.0, 3.0, "inconclusive", False),
        ("degenerate_constant", -3.0, -1.0, "inconclusive", False),
    ],
)
def test_classify_interval_uses_canonical_lowercase_status(
    status, low, high, direction, conclusive
):
    assert module.classify_interval(status, low, high) == (
        direction,
        conclusive,
    )


def test_scenario_filter_can_remove_pair_and_retention_is_monotonic():
    domain = _seasonal_domain()
    domain.loc[
        domain["goes_pixel_id"].str.startswith("s1_"),
        "albedo_abi_frac_routine",
    ] = 0.6

    result, _ = module.build_sensitivity_table(
        domain, n_resamples=99, seed=42
    )
    seasonal = result[result["result_type"].eq("seasonal")]
    pixel_counts = (
        seasonal.groupby("scenario", sort=False)["pixel_month_rows"].sum()
    )
    pair_counts = (
        seasonal.groupby("scenario", sort=False)["paired_city_month_rows"].sum()
    )
    assert pixel_counts.tolist() == sorted(pixel_counts.tolist(), reverse=True)
    assert pair_counts.tolist() == sorted(pair_counts.tolist(), reverse=True)
    assert pair_counts.iloc[0] > pair_counts.iloc[-1]


def test_write_and_read_sensitivity_validates_hashes_and_sidecar(tmp_path):
    result, scenario_hashes = module.build_sensitivity_table(
        _seasonal_domain(), n_resamples=99, seed=42
    )
    dataset_path, manifest_path = _write_inputs(
        tmp_path, _seasonal_domain().to_dict("records")
    )
    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame({"x": [1]}).to_csv(baseline_path, index=False)
    output = tmp_path / "sensitivity.csv"

    written, metadata = module.write_sensitivity(
        result,
        output,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        baseline_paired_contrasts_path=baseline_path,
        scenario_contrasts_sha256=scenario_hashes,
        command="python test",
        seed=42,
        n_resamples=99,
    )

    loaded = module.read_sensitivity(output)
    assert len(written) == len(loaded)
    assert list(written.columns) == list(loaded.columns)
    assert loaded["scenario"].tolist() == written["scenario"].tolist()
    sidecar = output.with_name(f"{output.name}.meta.json")
    stored = json.loads(sidecar.read_text(encoding="utf-8"))
    for key in [
        "command",
        "dataset_sha256",
        "domain_manifest_sha256",
        "baseline_paired_contrasts_sha256",
        "script_sha256",
        "output_sha256",
        "seed",
        "n_resamples",
        "timestamp_utc",
        "albedo_recalculated",
        "scenario_contrasts_sha256",
    ]:
        assert key in stored
    assert stored["albedo_recalculated"] is False
    assert metadata == stored

    output.write_text("divergent", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        module.read_sensitivity(output)


def test_write_refuses_divergent_overwrite_and_empty_output(tmp_path, capsys):
    result, scenario_hashes = module.build_sensitivity_table(
        _seasonal_domain(), n_resamples=49, seed=42
    )
    dataset_path, manifest_path = _write_inputs(
        tmp_path, _seasonal_domain().to_dict("records")
    )
    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame({"x": [1]}).to_csv(baseline_path, index=False)
    output = tmp_path / "sensitivity.csv"
    kwargs = dict(
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        baseline_paired_contrasts_path=baseline_path,
        scenario_contrasts_sha256=scenario_hashes,
        command="python test",
        seed=42,
        n_resamples=49,
    )
    module.write_sensitivity(result, output, **kwargs)
    changed = result.copy()
    changed.loc[0, "estimate"] += 1
    with pytest.raises(FileExistsError, match="diverge"):
        module.write_sensitivity(changed, output, **kwargs)
    module.write_sensitivity(
        changed, output, overwrite_physical_v1=True, **kwargs
    )
    assert module.read_sensitivity(output).loc[0, "estimate"] == changed.loc[
        0, "estimate"
    ]

    empty_path = tmp_path / "empty.csv"
    with pytest.raises(ValueError, match="vazia"):
        module.write_sensitivity(
            pd.DataFrame(columns=module.OUTPUT_COLUMNS),
            empty_path,
            **kwargs,
        )
    assert (
        f"[WARN] {empty_path.name}: zero pixels válidos"
        in capsys.readouterr().out
    )
    assert not empty_path.exists()


def test_cli_runs_end_to_end_without_network(tmp_path, monkeypatch):
    dataset_path, manifest_path = _write_inputs(
        tmp_path, _seasonal_domain().to_dict("records")
    )
    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame({"x": [1]}).to_csv(baseline_path, index=False)
    baseline_meta = {
        "dataset_sha256": paired_contrasts.sha256_file(dataset_path),
        "domain_manifest_sha256": paired_contrasts.sha256_file(manifest_path),
    }
    baseline_path.with_name(f"{baseline_path.name}.meta.json").write_text(
        json.dumps(baseline_meta), encoding="utf-8"
    )
    output = tmp_path / "sensitivity.csv"

    def blocked(*args, **kwargs):
        raise AssertionError("network access forbidden")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    try:
        import requests

        monkeypatch.setattr(requests.Session, "request", blocked)
    except ImportError:
        pass

    cli = importlib.import_module("scripts.run_albedo_routine_sensitivity")
    result = cli.main(
        [
            "--dataset",
            str(dataset_path),
            "--domain-manifest",
            str(manifest_path),
            "--baseline-paired-contrasts",
            str(baseline_path),
            "--output",
            str(output),
            "--seed",
            "42",
            "--n-resamples",
            "49",
        ]
    )
    assert result == 0
    assert len(module.read_sensitivity(output)) == 25


def test_cli_script_executes_directly(tmp_path):
    dataset_path, manifest_path = _write_inputs(
        tmp_path, _seasonal_domain().to_dict("records")
    )
    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame({"x": [1]}).to_csv(baseline_path, index=False)
    baseline_path.with_name(f"{baseline_path.name}.meta.json").write_text(
        json.dumps(
            {
                "dataset_sha256": paired_contrasts.sha256_file(dataset_path),
                "domain_manifest_sha256": paired_contrasts.sha256_file(
                    manifest_path
                ),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "sensitivity.csv"
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_albedo_routine_sensitivity.py"
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(dataset_path),
            "--domain-manifest",
            str(manifest_path),
            "--baseline-paired-contrasts",
            str(baseline_path),
            "--output",
            str(output),
            "--seed",
            "42",
            "--n-resamples",
            "49",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "[OK]" in completed.stdout
