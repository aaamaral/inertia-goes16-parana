from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import phase_resolution as module  # noqa: E402

# Ciclo típico de verão no Paraná (horários locais, °C).
PARAMS = {"T0": 22.0, "Ta": 18.0, "tm": 13.2, "ts": 19.0, "dT": 1.5,
          "day_length": 13.4, "sunrise_clock": 5.6}


def test_noiseless_cycle_recovers_the_time_of_the_maximum_including_a_shift():
    zero = np.zeros(24)
    sim = module.simulate_pixel_errors([PARAMS], [zero], np.random.default_rng(0),
                                       n_sim=1, shifts_min=(0.0, 5.0))
    assert sim["passes_quality"].all()
    assert np.allclose(sim["error_min"], 0.0, atol=0.5)


def test_donor_residuals_mark_missing_hours_and_inflate_for_fitted_parameters():
    hours = np.arange(20)
    params = pd.DataFrame([{"city_id": 1, "goes_pixel_id": 1, "year": 2022, "month": 1,
                            **PARAMS}])
    truth = module.true_cycle(hours.astype(float), PARAMS)
    hourly = pd.DataFrame({"city_id": 1, "goes_pixel_id": 1, "year": 2022, "month": 1,
                           "hour_local": hours, "lst_mean": truth + 0.3})
    (vector,) = module.donor_residuals(hourly, params)
    assert np.isnan(vector[20:]).all()
    assert np.allclose(vector[:20], 0.3 * np.sqrt(20 / 15))


def test_aggregate_null_follows_the_article_estimator():
    structure = pd.DataFrame({"city_id": [1, 1, 2], "n_urban": [1, 2, 1],
                              "n_surroundings": [5, 5, 3]})
    rng = np.random.default_rng(0)
    zero = module.aggregate_null(structure, np.zeros(10), np.zeros(10), rng, n_rep=50)
    assert np.allclose(zero, 0.0)
    offset = module.aggregate_null(structure, np.full(10, 3.0), np.full(10, 1.0), rng, n_rep=50)
    assert np.allclose(offset, 2.0)


def test_city_persistent_errors_do_not_average_out_over_months():
    structure = pd.DataFrame({"city_id": [1] * 40, "n_urban": 1, "n_surroundings": 1})
    errors = np.random.default_rng(1).normal(0.0, 3.0, 5000)
    rng = np.random.default_rng(2)
    independent = module.aggregate_null(structure, errors, errors, rng, n_rep=2000)
    persistent = module.aggregate_null(structure, errors, errors, rng, n_rep=2000,
                                       persistent=True)
    assert persistent.std() > 4 * independent.std()
