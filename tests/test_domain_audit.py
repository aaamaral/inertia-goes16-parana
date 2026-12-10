from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"

from scripts.domain_audit import (  # noqa: E402
    MANIFEST_REQUIRED_COLUMNS,
    STATUS_ORDER,
    SUMMARY_REQUIRED_COLUMNS,
    audit_domain,
    classify_domain,
    lst_kelvin_to_celsius_qc,
    read_domain_audit,
    write_domain_audit,
)


def _row(**overrides):
    row = {
        "city_id": 1,
        "goes_pixel_id": "R1_C1",
        "year": 2022,
        "month": 1,
        "season": "DJF",
        "strata": "urban",
        "n_valid_hours_previous": 18,
        "dtc_r2_previous": 0.95,
        "converged_previous": True,
        "n_valid_hours": 18,
        "dtc_r2": 0.95,
        "converged": True,
        "albedo_abi": 0.2,
        "t_min_solar": 6.0,
        "t_max_solar": 13.0,
        "delta_t_fit": 20.0,
        "transmittance": 0.75,
        "solar_constant": 1367.0,
        "omega0": 7.272e-5,
        "P_physical": 50.0,
        "P": 50.0,
    }
    row.update(overrides)
    return row


def test_lst_qc_rejects_fills_and_limits_before_and_after_conversion():
    kelvin = np.array(
        [-999.0, 0.0, 65535.0, 199.9, 200.0, 273.15, 343.15, 360.0, 360.1]
    )
    result = lst_kelvin_to_celsius_qc(kelvin, dqf=np.zeros(kelvin.size))

    assert np.isnan(result[[0, 1, 2, 3, 4, 7, 8]]).all()
    np.testing.assert_allclose(result[[5, 6]], [0.0, 70.0])


def test_dqf_zero_does_not_approve_a_fill_value():
    result = lst_kelvin_to_celsius_qc(
        np.array([-999.0, 300.0]),
        dqf=np.array([0, 1]),
    )

    assert np.isnan(result).all()


def test_denominator_is_selected_before_domain_conditions():
    rows = [
        _row(city_id=1, converged_previous=False, converged=False),
        _row(city_id=2, albedo_abi=np.nan),
        _row(
            city_id=3,
            n_valid_hours_previous=17,
            n_valid_hours=17,
            converged=False,
        ),
        _row(city_id=4, dtc_r2_previous=0.949, albedo_abi=np.nan),
    ]

    manifest, summary, _ = audit_domain(pd.DataFrame(rows))

    assert manifest["city_id"].tolist() == [1, 2]
    assert manifest["domain_status"].tolist() == [
        "nonconverged",
        "missing_albedo",
    ]
    total = summary.loc[summary["status"].eq("total")].squeeze()
    assert total["n"] == total["denominator"] == 2


def test_denominator_uses_pre_albedo_diagnostics_when_active_fit_is_missing():
    missing_physical = {
        column: np.nan
        for column in (
            "n_valid_hours",
            "dtc_r2",
            "converged",
            "t_min_solar",
            "t_max_solar",
            "delta_t_fit",
            "transmittance",
            "solar_constant",
            "omega0",
            "P_physical",
            "P",
        )
    }
    rows = [
        _row(city_id=1),
        _row(city_id=2, albedo_abi=np.nan, **missing_physical),
        _row(
            city_id=3,
            albedo_abi=np.nan,
            n_valid_hours_previous=17,
            dtc_r2_previous=0.99,
            **missing_physical,
        ),
    ]

    manifest, _, _ = audit_domain(pd.DataFrame(rows))

    assert manifest["city_id"].tolist() == [1, 2]
    assert manifest["domain_status"].tolist() == ["valid", "missing_albedo"]


def test_active_diagnostics_override_previous_and_previous_is_albedo_fallback():
    missing_physical = {
        column: np.nan
        for column in (
            "n_valid_hours",
            "dtc_r2",
            "converged",
            "t_min_solar",
            "t_max_solar",
            "delta_t_fit",
            "transmittance",
            "solar_constant",
            "omega0",
            "P_physical",
            "P",
        )
    }
    rows = [
        _row(
            city_id=1,
            n_valid_hours_previous=17,
            dtc_r2_previous=0.90,
            n_valid_hours=18,
            dtc_r2=0.95,
        ),
        _row(
            city_id=2,
            n_valid_hours_previous=18,
            dtc_r2_previous=0.95,
            n_valid_hours=17,
            dtc_r2=0.99,
        ),
        _row(city_id=3, albedo_abi=np.nan, **missing_physical),
        _row(
            city_id=4,
            converged_previous=True,
            converged=False,
        ),
    ]

    manifest, _, _ = audit_domain(pd.DataFrame(rows))

    assert manifest["city_id"].tolist() == [1, 3, 4]
    assert manifest["domain_status"].tolist() == [
        "valid",
        "missing_albedo",
        "nonconverged",
    ]


def test_classification_is_mutually_exclusive_and_p_below_100_is_valid():
    omega = 7.272e-5
    singular_hour = 12.0 + (np.pi / 4.0) / (omega * 3600.0)  # tan θ = 1, θ contado do meio-dia
    rows = [
        _row(city_id=1),
        _row(
            city_id=2,
            converged_previous=False,
            converged=False,
            albedo_abi=np.nan,
        ),
        _row(city_id=3, albedo_abi=np.nan),
        _row(city_id=4, t_min_solar=np.nan),
        _row(city_id=5, t_max_solar=singular_hour),
        _row(city_id=6, delta_t_fit=0.0),
        _row(city_id=7, P_physical=np.nan, P=np.nan),
    ]

    result = classify_domain(pd.DataFrame(rows))

    assert result.tolist() == list(STATUS_ORDER)
    assert result.iloc[0] == "valid"


def test_pd_na_is_classified_and_missing_albedo_uses_previous_fallback():
    missing_physical = {
        column: pd.NA
        for column in (
            "n_valid_hours",
            "dtc_r2",
            "converged",
            "t_min_solar",
            "t_max_solar",
            "delta_t_fit",
            "transmittance",
            "solar_constant",
            "omega0",
            "P_physical",
            "P",
        )
    }
    rows = [
        _row(city_id=1, P=pd.NA, P_physical=pd.NA),
        _row(city_id=2, t_min_solar=pd.NA),
        _row(city_id=3, converged=pd.NA),
        _row(city_id=4, albedo_abi=pd.NA, **missing_physical),
    ]
    frame = pd.DataFrame(rows)
    for column in (
        "albedo_abi",
        "P",
        "t_min_solar",
        "n_valid_hours",
        "dtc_r2",
        "n_valid_hours_previous",
        "dtc_r2_previous",
    ):
        frame[column] = frame[column].astype("Float64")
    frame["converged"] = frame["converged"].astype("boolean")
    frame["converged_previous"] = frame["converged_previous"].astype(
        "boolean"
    )

    manifest, _, _ = audit_domain(frame)

    assert manifest["city_id"].tolist() == [1, 2, 3, 4]
    assert manifest["domain_status"].tolist() == [
        "nonfinite_P",
        "nonfinite_operand",
        "nonconverged",
        "missing_albedo",
    ]
    assert not manifest["domain_valid"].any()


def test_summary_schema_counts_and_gate():
    rows = [
        _row(
            city_id=i,
            goes_pixel_id=f"R{i}_C{i}",
            converged_previous=(i != 20),
            converged=(i != 20),
        )
        for i in range(1, 21)
    ]
    manifest, summary, gate = audit_domain(pd.DataFrame(rows))

    assert list(manifest.columns) == MANIFEST_REQUIRED_COLUMNS
    assert list(summary.columns) == SUMMARY_REQUIRED_COLUMNS
    assert not manifest.duplicated(
        ["city_id", "goes_pixel_id", "year", "month"]
    ).any()
    detail = summary.loc[summary["status"].ne("total")]
    assert detail["n"].sum() == 20
    assert gate == {"domain_gate": "PASS", "failure_pct": 5.0}
    assert manifest["domain_valid"].equals(
        manifest["domain_status"].eq("valid")
    )


def test_failure_above_five_percent_restricts_domain():
    rows = [
        _row(
            city_id=i,
            goes_pixel_id=f"R{i}_C{i}",
            converged_previous=(i < 19),
            converged=(i < 19),
        )
        for i in range(1, 21)
    ]

    _, _, gate = audit_domain(pd.DataFrame(rows))

    assert gate == {"domain_gate": "RESTRICTED", "failure_pct": 10.0}


def test_duplicate_manifest_keys_are_rejected():
    frame = pd.DataFrame([_row(), _row()])

    with pytest.raises(ValueError, match="chaves duplicadas"):
        audit_domain(frame)


def test_writer_and_reader_validate_sidecars_and_hashes(tmp_path):
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame([_row()]).to_parquet(dataset_path, index=False)
    out_path = tmp_path / "tab_inversion_domain.csv"

    write_domain_audit(
        dataset_path,
        out_path,
        command="python scripts/run_domain_audit.py --dataset dataset.parquet "
        "--out tab_inversion_domain.csv",
        seed=None,
    )
    summary, manifest, metadata = read_domain_audit(out_path, dataset_path)

    assert list(summary.columns) == SUMMARY_REQUIRED_COLUMNS
    assert list(manifest.columns) == MANIFEST_REQUIRED_COLUMNS
    assert metadata["domain_gate"] == "PASS"
    assert metadata["seed"] is None
    for output in (out_path, tmp_path / "inversion_domain_manifest.csv"):
        meta_path = output.with_name(f"{output.name}.meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert len(meta["dataset_sha256"]) == 64
        assert len(meta["domain_manifest_sha256"]) == 64
        assert len(meta["output_sha256"]) == 64
        assert meta["command"].startswith("python scripts/run_domain_audit.py")
        assert meta["timestamp_utc"].endswith("Z")

    out_path.with_name(f"{out_path.name}.meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        read_domain_audit(out_path, dataset_path)


def test_reader_rejects_hash_divergence(tmp_path):
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame([_row()]).to_parquet(dataset_path, index=False)
    out_path = tmp_path / "tab_inversion_domain.csv"
    write_domain_audit(dataset_path, out_path, command="test", seed=None)

    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="hash"):
        read_domain_audit(out_path, dataset_path)


def test_reader_without_dataset_rejects_dataset_hash_mismatch_between_sidecars(
    tmp_path,
):
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame([_row()]).to_parquet(dataset_path, index=False)
    out_path = tmp_path / "tab_inversion_domain.csv"
    write_domain_audit(dataset_path, out_path, command="test", seed=None)
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    manifest_meta_path = manifest_path.with_name(
        f"{manifest_path.name}.meta.json"
    )
    manifest_meta = json.loads(
        manifest_meta_path.read_text(encoding="utf-8")
    )
    manifest_meta["dataset_sha256"] = "0" * 64
    manifest_meta_path.write_text(
        json.dumps(manifest_meta, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dataset_sha256"):
        read_domain_audit(out_path)


def test_empty_manifest_is_logged_with_exact_warning(tmp_path, capsys):
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame(
        [_row(n_valid_hours_previous=17, n_valid_hours=17)]
    ).to_parquet(dataset_path, index=False)
    out_path = tmp_path / "tab_inversion_domain.csv"

    write_domain_audit(dataset_path, out_path, command="test", seed=None)

    assert (
        "[WARN] inversion_domain_manifest.csv: zero pixels válidos"
        in capsys.readouterr().out
    )


def test_cli_writes_summary_and_manifest(tmp_path):
    dataset_path = tmp_path / "dataset.parquet"
    pd.DataFrame([_row()]).to_parquet(dataset_path, index=False)
    out_path = tmp_path / "tab_inversion_domain.csv"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_domain_audit.py"),
            "--dataset",
            str(dataset_path),
            "--out",
            str(out_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert out_path.exists()
    assert (tmp_path / "inversion_domain_manifest.csv").exists()
    assert "domain_gate=PASS" in completed.stdout
