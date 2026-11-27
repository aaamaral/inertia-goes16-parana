import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from build_physical_analysis_dataset import merge_physical_response  # noqa: E402


def test_merge_physical_response_preserves_previous_and_activates_physical():
    keys = {
        "city_id": [1],
        "goes_pixel_id": ["p1"],
        "year": [2024],
        "month": [1],
    }
    analysis = pd.DataFrame(
        {
            **keys,
            "P": [2100.0],
            "P_abi": [2100.0],
            "strata": ["urban"],
            "n_valid_hours": [20],
            "dtc_r2": [0.80],
            "dtc_rmse": [1.5],
            "converged": [False],
        }
    )
    physical = pd.DataFrame(
        {
            **keys,
            "P_legacy": [2050.0],
            "P_physical": [420.0],
            "delta_t_fit": [20.0],
            "formula_version": ["liu2015_eq1_xue1995_eq44_v1"],
            "time_reference": ["local_apparent_solar_time"],
            "n_valid_hours": [24],
            "dtc_r2": [0.99],
            "dtc_rmse": [0.5],
            "converged": [True],
        }
    )
    got = merge_physical_response(analysis, physical)
    assert got.loc[0, "P_previous_analysis"] == 2100.0
    assert got.loc[0, "P"] == 420.0
    assert got.loc[0, "P_physical"] == 420.0
    assert got.loc[0, "P_legacy"] == 2050.0
    assert got.loc[0, "n_valid_hours"] == 24
    assert got.loc[0, "dtc_r2"] == 0.99
    assert got.loc[0, "dtc_rmse"] == 0.5
    assert bool(got.loc[0, "converged"]) is True
    assert got.loc[0, "n_valid_hours_previous"] == 20
    assert got.loc[0, "dtc_r2_previous"] == 0.80
    assert got.loc[0, "dtc_rmse_previous"] == 1.5
    assert bool(got.loc[0, "converged_previous"]) is False
