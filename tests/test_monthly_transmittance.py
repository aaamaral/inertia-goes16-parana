from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import monthly_transmittance as module  # noqa: E402


def test_toa_insolation_matches_fao56_example():
    # FAO-56, exemplo 8: 20°S, 3 de setembro (doy 246) -> Ra = 32,2 MJ m-2.
    ra = module.toa_daily_insolation(np.array([-20.0]), np.array([246]))
    assert ra[0] == pytest.approx(32.2, abs=0.1)


def test_clear_sky_tau_is_high_quantile_of_daily_clearness():
    dates = pd.date_range("2022-01-01", "2022-01-31", freq="D")
    lat = -25.0
    ra = module.toa_daily_insolation(
        np.full(len(dates), lat), dates.dayofyear.to_numpy()
    )
    kt = np.linspace(0.2, 0.7, len(dates))
    era = pd.DataFrame({
        "city_id": 1, "sample_lat": lat, "date": dates,
        "year": 2022, "month": 1, "solar_radiation_mj_m2": kt * ra,
    })
    tau = module.monthly_clear_sky_tau(era)
    assert tau["max"].iloc[0] == pytest.approx(0.7)
    assert tau["p95"].iloc[0] == pytest.approx(np.quantile(kt, 0.95))
    assert tau["n_days"].iloc[0] == len(dates)


def test_rescale_is_linear_and_rejects_missing_tau():
    domain = pd.DataFrame({
        "city_id": [1, 1], "year": [2022, 2022], "month": [1, 2],
        "P": [600.0, 300.0],
    })
    tau = pd.DataFrame({
        "city_id": [1, 1], "year": [2022, 2022], "month": [1, 2],
        "p95": [0.60, 0.75], "p90": [0.5, 0.5], "max": [0.7, 0.7],
    })
    scaled = module.rescale_domain(domain, tau, "p95")
    assert scaled["P"].tolist() == pytest.approx([480.0, 300.0])
    with pytest.raises(ValueError, match="sem tau"):
        module.rescale_domain(domain, tau.iloc[:1], "p95")


def test_pixel_level_clearsky_tau_scales_each_pixel():
    domain = pd.DataFrame({
        "city_id": [1, 1], "goes_pixel_id": ["a", "b"],
        "year": [2022, 2022], "month": [1, 1], "P": [750.0, 750.0],
    })
    clearsky = pd.DataFrame({
        "goes_pixel_id": ["a", "b"], "year": [2022, 2022], "month": [1, 1],
        "tau_era5_clearsky": [0.60, 0.72],
    })
    scaled = module.rescale_domain(
        domain, clearsky, module.CLEARSKY_COLUMN, module.PIXEL_KEYS
    )
    assert scaled["P"].tolist() == pytest.approx([600.0, 720.0])
    assert domain["P"].tolist() == [750.0, 750.0]
