import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from build_dataset import monthly_solar_geometry  # noqa: E402
from thermal_inertia import solar_hour_to_clock  # noqa: E402


def test_monthly_geometry_is_year_specific_in_leap_year():
    common = dict(lat_deg=-23.42, lon_deg=-51.93, month=3)
    non_leap = monthly_solar_geometry(year=2023, **common)
    leap = monthly_solar_geometry(year=2024, **common)
    assert non_leap["doy"] == 74
    assert leap["doy"] == 75
    assert non_leap["doy"] != leap["doy"]


def test_monthly_geometry_returns_clock_sunrise_for_clock_series():
    got = monthly_solar_geometry(
        lat_deg=-23.42, lon_deg=-51.93, year=2024, month=3
    )
    assert got["sunrise_clock"] == pytest.approx(
        solar_hour_to_clock(
            got["sunrise_solar"], -51.93, got["doy"]
        )
    )
    assert got["sunset_clock"] - got["sunrise_clock"] == pytest.approx(
        got["day_length"]
    )
