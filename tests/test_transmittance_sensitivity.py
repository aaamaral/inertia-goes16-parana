from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import transmittance_sensitivity as module  # noqa: E402


def _inputs():
    seasons = ("DJF", "MAM", "JJA", "SON")
    estimates = (100.0, 0.0, -30.0, 160.0)
    seasonal = pd.DataFrame(
        {
            "season": seasons,
            "estimate": estimates,
            "ci_low": (80.0, -5.0, -50.0, 130.0),
            "ci_high": (120.0, 5.0, -10.0, 190.0),
            "n_cities": (45, 44, 43, 42),
            "n_pairs": (120, 110, 100, 90),
            "n_resamples": 9999,
            "seed": 42,
            "estimator": "primary_equal_city_mean",
            "status": ("ok", "zero", "negative", "ok"),
            "allowed_wording": ("a", "b", "c", "d"),
            "gate_status": ("PASS", "PASS", "FAIL", "PASS"),
            "gate_reasons": ("r1", "r2", "r3", "r4"),
        }
    )
    difference = pd.DataFrame(
        {
            "contrast": ["SON-DJF"],
            "estimate": [60.0],
            "ci_low": [20.0],
            "ci_high": [100.0],
            "n_cities": [40],
            "n_pairs": [80],
            "n_resamples": [9999],
            "seed": [42],
            "estimator": ["primary_equal_city_mean"],
            "status": ["ok"],
            "allowed_wording": ["difference"],
            "gate_status": ["PASS"],
            "gate_reasons": ["r5"],
        }
    )
    return seasonal, difference


def test_build_transmittance_sensitivity_scales_all_contrasts_and_intervals():
    seasonal, difference = _inputs()
    result = module.build_transmittance_sensitivity(
        seasonal, difference, scenarios=(0.70, 0.75, 0.80)
    )

    assert tuple(result.columns) == module.OUTPUT_COLUMNS
    assert result[["contrast", "season", "tau"]].to_records(
        index=False
    ).tolist() == [
        ("urban-minus-surroundings", season, tau)
        for season in ("DJF", "MAM", "JJA", "SON")
        for tau in (0.70, 0.75, 0.80)
    ] + [("SON-DJF", "SON-DJF", tau) for tau in (0.70, 0.75, 0.80)]

    nominal = result[result["tau"].eq(0.75)]
    assert nominal["estimate"].tolist() == [100.0, 0.0, -30.0, 160.0, 60.0]
    first_high = result.query("season == 'DJF' and tau == 0.80").iloc[0]
    assert first_high["estimate"] == pytest.approx(100.0 * 0.80 / 0.75)
    assert first_high["ci_low"] == pytest.approx(80.0 * 0.80 / 0.75)
    assert first_high["ci_high"] == pytest.approx(120.0 * 0.80 / 0.75)
    assert (result["interval_type"] == "sample_BCa_95CI").all()
    assert (
        result.loc[result["season"].eq("MAM"), "estimate"] == 0.0
    ).all()
    assert (
        result.loc[result["season"].eq("JJA"), "estimate"] < 0.0
    ).all()


def test_build_preserves_inference_fields_literally_for_every_scenario():
    seasonal, difference = _inputs()
    result = module.build_transmittance_sensitivity(seasonal, difference)

    for source, season in [
        *(zip(seasonal.to_dict("records"), seasonal["season"])),
        (difference.iloc[0].to_dict(), "SON-DJF"),
    ]:
        rows = result[result["season"].eq(season)]
        for field in (
            "status",
            "allowed_wording",
            "gate_status",
            "gate_reasons",
        ):
            assert rows[field].tolist() == [source[field]] * 3


@pytest.mark.parametrize("tau0", [0.0, -0.1, np.nan, np.inf, -np.inf])
def test_build_rejects_invalid_tau0(tau0):
    seasonal, difference = _inputs()
    with pytest.raises(ValueError, match="tau0"):
        module.build_transmittance_sensitivity(
            seasonal, difference, tau0=tau0
        )


@pytest.mark.parametrize(
    "scenarios", [(0.0, 0.75), (-0.1, 0.75), (np.nan,), (np.inf,)]
)
def test_build_rejects_invalid_scenarios(scenarios):
    seasonal, difference = _inputs()
    with pytest.raises(ValueError, match="cen"):
        module.build_transmittance_sensitivity(
            seasonal, difference, scenarios=scenarios
        )


def test_build_rejects_missing_or_duplicate_primary_inputs():
    seasonal, difference = _inputs()
    with pytest.raises(ValueError, match="estações"):
        module.build_transmittance_sensitivity(
            seasonal[seasonal["season"].ne("MAM")], difference
        )
    with pytest.raises(ValueError, match="duplic"):
        module.build_transmittance_sensitivity(
            pd.concat([seasonal, seasonal.iloc[[0]]], ignore_index=True),
            difference,
        )
    bad = seasonal.copy()
    bad["estimator"] = "median"
    with pytest.raises(ValueError, match="primary_equal_city_mean"):
        module.build_transmittance_sensitivity(bad, difference)


def test_build_selects_primary_estimator_from_canonical_multimodel_tables():
    seasonal, difference = _inputs()
    seasonal_extra = seasonal.copy()
    seasonal_extra["estimator"] = "median"
    seasonal_extra["estimate"] = 9999.0
    difference_extra = difference.copy()
    difference_extra["estimator"] = "trimmed_mean"
    difference_extra["estimate"] = 9999.0

    result = module.build_transmittance_sensitivity(
        pd.concat([seasonal, seasonal_extra], ignore_index=True),
        pd.concat([difference, difference_extra], ignore_index=True),
    )

    assert len(result) == 15
    assert result["estimator"].eq("primary_equal_city_mean").all()
    assert 9999.0 not in result["estimate"].tolist()


def test_build_rejects_na_in_inferential_fields():
    seasonal, difference = _inputs()
    seasonal.loc[0, "gate_reasons"] = None
    with pytest.raises(ValueError, match="NA"):
        module.build_transmittance_sensitivity(seasonal, difference)


def _write_source_files(tmp_path):
    seasonal, difference = _inputs()
    seasonal_path = tmp_path / "tab_primary_bootstrap.csv"
    difference_path = tmp_path / "tab_primary_djf_son_difference.csv"
    seasonal.to_csv(seasonal_path, index=False)
    difference.to_csv(difference_path, index=False)
    return seasonal, difference, seasonal_path, difference_path


def test_writer_creates_exact_schema_sidecar_hashes_and_validated_read(
    monkeypatch, tmp_path
):
    seasonal, difference, seasonal_path, difference_path = _write_source_files(
        tmp_path
    )
    monkeypatch.setattr(
        module,
        "load_primary_sources",
        lambda *_: (seasonal, difference),
    )
    out_dir = tmp_path / "tabelas_physical_v1"
    out = out_dir / module.OUTPUT_NAME

    written, metadata = module.write_transmittance_sensitivity(
        seasonal_path, difference_path, out
    )

    assert tuple(pd.read_csv(out).columns) == module.OUTPUT_COLUMNS
    assert written.equals(module.read_transmittance_sensitivity(
        out, seasonal_path=seasonal_path, difference_path=difference_path
    )[0])
    stored = json.loads(
        out.with_name(f"{out.name}.meta.json").read_text(encoding="utf-8")
    )
    assert set(stored) == {
        "seasonal_source_sha256",
        "difference_source_sha256",
        "code_sha256",
        "output_sha256",
        "tau0",
        "scenarios",
        "unit",
        "estimator",
        "timestamp_utc",
    }
    assert stored == metadata
    assert stored["seasonal_source_sha256"] == module.sha256_file(
        seasonal_path
    )
    assert stored["difference_source_sha256"] == module.sha256_file(
        difference_path
    )
    assert stored["code_sha256"] == module.sha256_file(Path(module.__file__))
    assert stored["output_sha256"] == module.sha256_file(out)
    assert stored["tau0"] == 0.75
    assert stored["scenarios"] == [0.70, 0.75, 0.80]
    assert stored["unit"] == "J m-2 K-1 s-1/2"
    assert stored["estimator"] == "primary_equal_city_mean"


def test_writer_refuses_implicit_overwrite_and_reader_rejects_hash_change(
    monkeypatch, tmp_path
):
    seasonal, difference, seasonal_path, difference_path = _write_source_files(
        tmp_path
    )
    monkeypatch.setattr(
        module,
        "load_primary_sources",
        lambda *_: (seasonal, difference),
    )
    out = tmp_path / "tabelas_physical_v1" / module.OUTPUT_NAME
    module.write_transmittance_sensitivity(
        seasonal_path, difference_path, out
    )
    out.write_text("divergent\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="overwrite"):
        module.write_transmittance_sensitivity(
            seasonal_path, difference_path, out
        )
    with pytest.raises(ValueError, match="hash"):
        module.read_transmittance_sensitivity(
            out,
            seasonal_path=seasonal_path,
            difference_path=difference_path,
        )


def test_writer_warns_immediately_for_empty_output(monkeypatch, tmp_path, capsys):
    seasonal, difference, seasonal_path, difference_path = _write_source_files(
        tmp_path
    )
    monkeypatch.setattr(
        module,
        "load_primary_sources",
        lambda *_: (seasonal, difference),
    )
    monkeypatch.setattr(
        module,
        "build_transmittance_sensitivity",
        lambda *_args, **_kwargs: pd.DataFrame(columns=module.OUTPUT_COLUMNS),
    )
    out = tmp_path / "tabelas_physical_v1" / module.OUTPUT_NAME

    module.write_transmittance_sensitivity(
        seasonal_path, difference_path, out
    )

    assert (
        "[WARN] tab_transmittance_sensitivity.csv: zero pixels válidos"
        in capsys.readouterr().out
    )


def test_load_primary_sources_uses_canonical_reader(monkeypatch, tmp_path):
    seasonal, difference, seasonal_path, difference_path = _write_source_files(
        tmp_path
    )
    called = {}

    def fake_reader(table_dir):
        called["table_dir"] = table_dir
        return seasonal, difference, {}

    monkeypatch.setattr(module, "read_primary_inference", fake_reader)
    loaded = module.load_primary_sources(seasonal_path, difference_path)

    assert called["table_dir"] == tmp_path
    assert loaded[0].equals(seasonal)
    assert loaded[1].equals(difference)


def test_cli_exposes_canonical_paths_and_no_scenario_override():
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_transmittance_sensitivity.py"),
            "--help",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--seasonal" in completed.stdout
    assert "--difference" in completed.stdout
    assert "--out" in completed.stdout
    assert "--overwrite-physical-v1" in completed.stdout
    assert "--scenario" not in completed.stdout
    assert "--tau" not in completed.stdout
