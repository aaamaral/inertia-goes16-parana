import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from physical_inertia_schema import (  # noqa: E402
    FORMULA_VERSION,
    PHYSICAL_REQUIRED_COLS,
    TIME_REFERENCE,
    make_physical_record,
)


def test_physical_schema_is_traceable_and_versioned():
    assert FORMULA_VERSION == "liu2015_eq1_xue1995_eq44_v2_noon_origin"
    assert TIME_REFERENCE == "local_apparent_solar_time"
    assert len(PHYSICAL_REQUIRED_COLS) == len(set(PHYSICAL_REQUIRED_COLS))
    assert {
        "P_legacy",
        "P_physical",
        "t_min_clock",
        "t_max_clock",
        "t_min_solar",
        "t_max_solar",
        "delta_t_fit",
        "transmittance",
        "solar_constant",
        "omega0",
        "formula_version",
        "time_reference",
        "temperature_unit",
        "temperature_difference_unit",
    } <= set(PHYSICAL_REQUIRED_COLS)


def test_make_physical_record_populates_every_required_column():
    physical = {
        "t_min_clock": 5.5,
        "t_max_clock": 13.5,
        "t_min_solar": 5.1,
        "t_max_solar": 13.1,
        "temperature_min_fit": 18.0,
        "temperature_max_fit": 38.0,
        "delta_t_fit": 20.0,
        "P_physical": 420.0,
    }
    got = make_physical_record(physical, p_legacy=2100.0)
    assert set(got) == set(PHYSICAL_REQUIRED_COLS)
    assert got["P_legacy"] == 2100.0
    assert got["P_physical"] == 420.0
    assert got["transmittance"] == 0.75
    assert got["solar_constant"] == 1367.0
    assert got["omega0"] == 7.272e-5
    assert got["formula_version"] == FORMULA_VERSION
    assert got["time_reference"] == TIME_REFERENCE
    assert got["temperature_unit"] == "degC"
    assert got["temperature_difference_unit"] == "degC"
