from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import surroundings_state_mechanism as module  # noqa: E402


def test_bootstrap_spearman_returns_rho_inside_its_interval():
    x = np.arange(30, dtype=float)
    y = x + np.random.default_rng(0).normal(0, 3, 30)
    rho, low, high, n = module.bootstrap_spearman(x, y, n_resamples=500, seed=1)
    assert n == 30 and low <= rho <= high and rho > 0.8


def test_exposed_fraction_sums_bare_soil_and_straw():
    relative = pd.DataFrame({"city_id": [1], "year": [2022], "month": [10],
                             "season": ["SON"], "delta": [0.1]})
    terms = pd.DataFrame({"city_id": [1], "year": [2022], "month": [10],
                          "season": ["SON"], "amplitude_term": [-0.1], "phase_term": [0.2]})
    predictors = pd.DataFrame({"city_id": [1], "year": [2022], "month": [10],
                               "agri_pland_solo_nu": [3.0], "agri_pland_palhada": [24.0]})
    frame = module.city_season_frame(relative, terms, predictors)
    assert frame["exposed"].iloc[0] == pytest.approx(27.0)
