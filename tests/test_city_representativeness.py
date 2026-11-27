from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import paired_contrasts
import scripts.city_representativeness as module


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
        "pct_urbano": 80.0,
        "pct_periurbano": 20.0,
        "frac_urbano": 0.8,
        "frac_floresta": 0.1,
        "frac_agropecuaria": 0.05,
        "frac_agua": 0.0,
        "frac_natural": 0.04,
        "frac_outros": 0.01,
        "pct_argilosa": 30.0,
        "pct_arenosa_media": 20.0,
        "optram": 0.45,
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


def test_load_domain_uses_frozen_qc_and_required_descriptive_columns(tmp_path):
    rows = [
        _row(city_id=1, goes_pixel_id="ok"),
        _row(city_id=2, goes_pixel_id="few_hours", n_valid_hours=17),
        _row(city_id=3, goes_pixel_id="low_r2", dtc_r2=0.94),
    ]
    dataset_path, manifest_path = _write_inputs(tmp_path, rows)

    result = module.load_representativeness_domain(
        dataset_path,
        manifest_path,
        expected_manifest_sha256=paired_contrasts.sha256_file(manifest_path),
    )

    assert result["goes_pixel_id"].tolist() == ["ok"]
    assert set(module.DESCRIPTIVE_COLUMNS).issubset(result.columns)


def test_load_domain_rejects_hash_and_nonfinite_descriptors(tmp_path):
    dataset_path, manifest_path = _write_inputs(
        tmp_path, [_row(frac_urbano=np.inf)]
    )

    with pytest.raises(ValueError, match="hash do manifesto"):
        module.load_representativeness_domain(
            dataset_path,
            manifest_path,
            expected_manifest_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match="valores n.o finitos"):
        module.load_representativeness_domain(
            dataset_path,
            manifest_path,
            expected_manifest_sha256=paired_contrasts.sha256_file(
                manifest_path
            ),
        )


def test_build_city_frame_marks_paired_cities_without_pixel_pseudoreplication():
    domain = pd.DataFrame(
        [
            _row(city_id=1, goes_pixel_id="u1", strata="urban", pct_urbano=90),
            _row(
                city_id=1,
                goes_pixel_id="s1",
                strata="periurban",
                pct_urbano=10,
            ),
            _row(city_id=1, goes_pixel_id="u2", strata="urban", pct_urbano=70),
            _row(
                city_id=1,
                goes_pixel_id="s2",
                strata="periurban",
                pct_urbano=20,
            ),
            _row(city_id=2, goes_pixel_id="only_sur", strata="periurban"),
        ]
    )

    city_frame = module.build_city_representativeness_frame(domain)

    assert len(city_frame) == 2
    assert city_frame.set_index("city_id").loc[1, "sample_group"] == "paired"
    assert city_frame.set_index("city_id").loc[2, "sample_group"] == "other"
    assert city_frame.set_index("city_id").loc[1, "n_pixel_month_rows"] == 4
    assert city_frame.set_index("city_id").loc[1, "n_paired_city_months"] == 1
    assert city_frame.set_index("city_id").loc[1, "median_pct_urbano"] == 45
    assert city_frame.set_index("city_id").loc[1, "max_pct_urbano"] == 90


def test_build_summary_reports_group_medians_iqr_difference_and_coverage():
    city_frame = pd.DataFrame(
        {
            "city_id": [1, 2, 3],
            "sample_group": ["paired", "paired", "other"],
            "is_paired_sample": [True, True, False],
            "n_pixel_month_rows": [4, 6, 3],
            "n_unique_pixels": [2, 3, 1],
            "n_observed_months": [1, 2, 1],
            "n_paired_city_months": [2, 3, 0],
            "max_pct_urbano": [90.0, 100.0, 40.0],
            "max_frac_urbano": [0.9, 1.0, 0.4],
            "median_pct_urbano": [60.0, 80.0, 20.0],
            "median_pct_periurbano": [30.0, 40.0, 50.0],
            "median_frac_urbano": [0.6, 0.8, 0.2],
            "median_frac_floresta": [0.1, 0.2, 0.6],
            "median_frac_agropecuaria": [0.2, 0.1, 0.1],
            "median_frac_agua": [0.0, 0.0, 0.1],
            "median_frac_natural": [0.05, 0.05, 0.0],
            "median_frac_outros": [0.05, 0.05, 0.0],
            "median_pct_argilosa": [30.0, 40.0, 20.0],
            "median_pct_arenosa_media": [20.0, 10.0, 30.0],
            "median_optram": [0.5, 0.4, 0.3],
        }
    )

    summary = module.build_representativeness_summary(city_frame)

    assert list(summary.columns) == module.OUTPUT_COLUMNS
    assert summary["n_cities_total"].unique().tolist() == [3]
    assert summary["n_cities_paired"].unique().tolist() == [2]
    assert summary["n_cities_other"].unique().tolist() == [1]
    row = summary.set_index("variable").loc["median_pct_urbano"]
    assert row["paired_median"] == 70.0
    assert row["other_median"] == 20.0
    assert row["paired_minus_other_median"] == 50.0


def test_write_and_read_summary_validates_sidecar_and_empty_output(tmp_path):
    city_frame = pd.DataFrame(
        {
            "city_id": [1, 2],
            "sample_group": ["paired", "other"],
            "is_paired_sample": [True, False],
            "n_pixel_month_rows": [4, 3],
            "n_unique_pixels": [2, 1],
            "n_observed_months": [1, 1],
            "n_paired_city_months": [1, 0],
            "max_pct_urbano": [3.0, 4.0],
            "max_frac_urbano": [0.3, 0.4],
            **{
                f"median_{column}": [1.0, 2.0]
                for column in module.DESCRIPTIVE_COLUMNS
            },
        }
    )
    summary = module.build_representativeness_summary(city_frame)
    dataset_path, manifest_path = _write_inputs(tmp_path, [_row()])
    output = tmp_path / "representativeness.csv"

    written, metadata = module.write_representativeness(
        summary,
        output,
        dataset_path=dataset_path,
        domain_manifest_path=manifest_path,
        command="python test",
    )

    loaded = module.read_representativeness(output)
    assert len(written) == len(loaded)
    sidecar = json.loads(
        output.with_name(f"{output.name}.meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata == sidecar
    assert sidecar["city_level_aggregation"] is True
    assert sidecar["uses_external_enrichment"] is False
    assert sidecar["output_sha256"] == paired_contrasts.sha256_file(output)

    output.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        module.read_representativeness(output)

    with pytest.raises(ValueError, match="vazia"):
        module.write_representativeness(
            pd.DataFrame(columns=module.OUTPUT_COLUMNS),
            tmp_path / "empty.csv",
            dataset_path=dataset_path,
            domain_manifest_path=manifest_path,
            command="python test",
        )
