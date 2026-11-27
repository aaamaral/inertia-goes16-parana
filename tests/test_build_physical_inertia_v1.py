import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from build_physical_inertia_v1 import fit_physical_group  # noqa: E402
from physical_inertia_schema import PHYSICAL_REQUIRED_COLS  # noqa: E402
from thermal_inertia import got01  # noqa: E402


def test_fit_physical_group_returns_complete_versioned_record():
    sunrise_clock = 5.5
    hours = np.arange(24.0)
    anchored = np.where(hours < sunrise_clock, hours + 24.0, hours)
    truth = dict(T0=16.0, Ta=21.0, tm=13.3, ts=17.9, dT=-1.5, omega=13.0)
    group = pd.DataFrame(
        {
            "hour_local": hours,
            "lst_mean": got01(anchored, **truth),
        }
    )
    got = fit_physical_group(
        group,
        albedo=0.20,
        lat=-23.42,
        lon=-51.93,
        doy=15,
        sunrise_clock=sunrise_clock,
        day_length=13.0,
        s1=400.0,
    )
    assert got["converged"] is True
    assert set(PHYSICAL_REQUIRED_COLS) <= set(got)
    assert np.isfinite(got["P_physical"])
    assert got["delta_t_fit"] > 0


def test_fit_physical_group_keeps_schema_when_fit_fails():
    group = pd.DataFrame(
        {"hour_local": np.arange(6.0), "lst_mean": np.full(6, 25.0)}
    )
    got = fit_physical_group(
        group,
        albedo=0.20,
        lat=-23.42,
        lon=-51.93,
        doy=15,
        sunrise_clock=5.5,
        day_length=13.0,
        s1=400.0,
    )
    assert got["converged"] is False
    assert set(PHYSICAL_REQUIRED_COLS) <= set(got)
    assert np.isnan(got["P_physical"])
