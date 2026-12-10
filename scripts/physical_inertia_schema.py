"""Contrato versionado do produto de inércia física Liu/Xue."""

from thermal_inertia import LIUXUE_OMEGA_D, S0, TAU

# v2 (2026-12-09): tempo contado a partir do meio-dia solar (Xue & Cracknell, 1995, Eqs. 6 e 19).
FORMULA_VERSION = "liu2015_eq1_xue1995_eq44_v2_noon_origin"
TIME_REFERENCE = "local_apparent_solar_time"

PHYSICAL_OPERAND_COLS = [
    "t_min_clock",
    "t_max_clock",
    "t_min_solar",
    "t_max_solar",
    "temperature_min_fit",
    "temperature_max_fit",
    "delta_t_fit",
    "transmittance",
    "solar_constant",
    "omega0",
]

PHYSICAL_RESULT_COLS = [
    "P_legacy",
    "P_physical",
    "formula_version",
    "time_reference",
    "temperature_unit",
    "temperature_difference_unit",
]

PHYSICAL_REQUIRED_COLS = PHYSICAL_OPERAND_COLS + PHYSICAL_RESULT_COLS


def make_physical_record(physical: dict, p_legacy: float) -> dict:
    """Completa os operandos e a proveniência de uma inversão já calculada."""
    return {
        "t_min_clock": physical["t_min_clock"],
        "t_max_clock": physical["t_max_clock"],
        "t_min_solar": physical["t_min_solar"],
        "t_max_solar": physical["t_max_solar"],
        "temperature_min_fit": physical["temperature_min_fit"],
        "temperature_max_fit": physical["temperature_max_fit"],
        "delta_t_fit": physical["delta_t_fit"],
        "transmittance": TAU,
        "solar_constant": S0,
        "omega0": LIUXUE_OMEGA_D,
        "P_legacy": p_legacy,
        "P_physical": physical["P_physical"],
        "formula_version": FORMULA_VERSION,
        "time_reference": TIME_REFERENCE,
        "temperature_unit": "degC",
        "temperature_difference_unit": "degC",
    }
