"""Validação independente dos casos congelados Liu/Xue.

Este arquivo não importa ``thermal_inertia.py``: a equação é transcrita
diretamente da fonte para evitar um teste circular da implementação.
"""
import math
from pathlib import Path

import pandas as pd
import pytest


CASES = (
    Path(__file__).resolve().parents[1]
    / "docs" / "metodos" / "casos_referencia_inercia_fisica.csv"
)


def _independent_liuxue(row):
    gamma = 2 * math.pi * (row.doy - 1) / 365.25
    dec = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.001480 * math.sin(3 * gamma)
    )
    lat = math.radians(row.lat_deg)
    phi = math.acos(math.tan(dec) * math.tan(lat))
    a1 = (
        2 / math.pi * math.sin(dec) * math.sin(lat) * math.sin(phi)
        + math.cos(dec) * math.cos(lat)
        * (math.sin(2 * phi) + 2 * phi) / (2 * math.pi)
    )
    a2 = (
        math.sin(dec) * math.sin(lat) * math.sin(2 * phi) / math.pi
        + 2 * math.cos(dec) * math.cos(lat) / (3 * math.pi)
        * (
            2 * math.sin(2 * phi) * math.cos(phi)
            - math.cos(2 * phi) * math.sin(phi)
        )
    )
    xmax = row.omega_d * row.t_max_solar * 3600
    xmin = row.omega_d * row.t_min_solar * 3600
    tangent = math.tan(xmax)
    b = tangent / (1 - tangent)
    delta1 = math.atan(b / (1 + b))
    delta2 = math.atan(b * math.sqrt(2) / (1 + b * math.sqrt(2)))
    harmonic = (
        a1 * (math.cos(xmin - delta1) - math.cos(xmax - delta1))
        / math.sqrt(1 + 1 / b + 1 / (2 * b * b))
        + a2 * (math.cos(2 * xmin - delta2) - math.cos(2 * xmax - delta2))
        / math.sqrt(2 + math.sqrt(2) / b + 1 / (2 * b * b))
    )
    return (
        (1 - row.albedo) * row.solar_constant * row.transmittance
        / (row.delta_t * math.sqrt(row.omega_d)) * harmonic
    )


def test_reference_cases_recompute_independently():
    cases = pd.read_csv(CASES)
    assert set(cases.case_type) == {"nominal", "near_limit", "phase_pair"}
    assert (cases.case_type == "phase_pair").sum() == 2
    for row in cases.itertuples(index=False):
        assert _independent_liuxue(row) == pytest.approx(
            row.expected_P, rel=max(row.manual_precision, 1e-6)
        )


def test_phase_pair_changes_only_phase_and_changes_p():
    pair = pd.read_csv(CASES).query("case_type == 'phase_pair'")
    varying = {
        column for column in pair.columns
        if pair[column].nunique(dropna=False) > 1
    }
    assert varying == {"case_id", "t_max_solar", "expected_P"}
    assert pair.expected_P.nunique() == 2
