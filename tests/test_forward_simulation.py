import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from forward_simulation import (  # noqa: E402
    BASE,
    C_VOL,
    design,
    hourly_clock_samples,
    pair_table,
    run_cases,
    simulate_columns,
)

OMEGA = 2.0 * np.pi / 86400.0


def test_solver_matches_analytic_periodic_solution():
    # Meio semi-infinito, fluxo A cos(ωt) - h T: T̂ = A / (h + P√ω e^{iπ/4}).
    amp, h = 300.0, 10.0
    p = np.array([400.0, 1000.0, 2500.0])
    k = p ** 2 / C_VOL
    series = simulate_columns(
        k,
        lambda ts, t: amp * np.cos(OMEGA * t) - h * ts,
        lambda ts, t: np.full_like(ts, -h),
        t_bottom=0.0,
        days=6,
    )
    t = (np.arange(series.shape[1]) + 1) * 60.0
    for i, pi in enumerate(p):
        z = amp / (h + pi * np.sqrt(OMEGA) * np.exp(1j * np.pi / 4.0))
        expected = np.abs(z) * np.cos(OMEGA * t + np.angle(z))
        assert np.max(np.abs(series[i] - expected)) < 0.02 * np.abs(z)


def test_higher_inertia_damps_cycle_and_is_recovered_monotonically():
    cases = pd.DataFrame([{**BASE, "P_true": v} for v in (400.0, 1000.0, 2500.0)])
    out = run_cases(cases, month=1, days=5)
    assert out["converged"].all()
    assert np.all(np.diff(out["true_delta_t"]) < 0)
    assert np.all(np.diff(out["P_ret"]) > 0)


def test_moisture_damps_cycle():
    cases = pd.DataFrame([{**BASE, "beta": v} for v in (0.0, 0.5)])
    out = run_cases(cases, month=1, days=5)
    assert out["true_delta_t"].iloc[1] < out["true_delta_t"].iloc[0]


def test_clock_sampling_of_constant_series_and_pair_table():
    s = np.full(1440, 7.0)
    assert np.allclose(hourly_clock_samples(s, 1), 7.0)
    rng = np.random.default_rng(0)
    d = design(2, rng)
    assert (d["experiment"] == "pairs").sum() == 4
    fake = d.loc[d["experiment"].eq("pairs")].copy()
    fake["month"] = 1
    fake["converged"] = True
    fake["r2"] = 0.99
    fake["P_ret"] = fake["P_true"] * 2.0
    fake["abs_H"] = 1.0
    fake["delta_t_fit"] = 10.0
    fake["t_max_solar"] = 13.0
    pairs = pair_table(fake)
    assert np.allclose(pairs["D_ret"], pairs["D_true"])


def test_constant_true_inertia_is_recovered_at_similar_level_in_summer_and_winter():
    cases = pd.DataFrame([{**BASE, "P_true": 1300.0}])
    jan = run_cases(cases, month=1, days=5)["P_ret"].iloc[0]
    jul = run_cases(cases, month=7, days=5)["P_ret"].iloc[0]
    assert 0.8 < jul / jan < 1.25
