from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import relative_contrasts as module  # noqa: E402


def _domain():
    rows = []
    for city in (1, 2):
        for month, season in ((1, "DJF"), (7, "JJA")):
            scale = 700.0 if season == "DJF" else 60.0
            for pixel, stratum, pct, factor in (
                ("u1", "urban", 95.0, 0.8),
                ("u2", "urban", 75.0, 0.9),
                ("p1", "periurban", 0.0, 1.0),
            ):
                rows.append({
                    "city_id": city, "goes_pixel_id": f"{city}{pixel}",
                    "year": 2022, "month": month, "season": season,
                    "strata": stratum, "pct_urbano": pct,
                    "P": scale * factor, "n_valid_hours": 24, "dtc_r2": 0.99,
                    "albedo": 0.2, "delta_t_fit": 20.0,
                    "temperature_max_fit": 35.0, "lst_min": 17.0,
                    "transmittance": 0.75, "solar_constant": 1367.0,
                    "omega0": 7.27e-5,
                })
    return pd.DataFrame(rows)


def test_relative_contrast_is_log_ratio_and_removes_common_scale():
    contrasts = pd.DataFrame({
        "P_urban": [560.0, 48.0], "P_surroundings": [700.0, 60.0], "delta": [0.0, 0.0],
    })
    relative = module.relative_from_contrasts(contrasts)
    # Mesma razão 0,8 em escalas 11 vezes diferentes dá o mesmo contraste.
    assert relative["delta"].tolist() == pytest.approx([np.log(0.8)] * 2)


def test_relative_contrast_rejects_non_positive_inertia():
    contrasts = pd.DataFrame({"P_urban": [0.0], "P_surroundings": [10.0], "delta": [0.0]})
    with pytest.raises(ValueError, match="positivos"):
        module.relative_from_contrasts(contrasts)


def test_purity_threshold_excludes_urban_pixels_below_it():
    out = module.variant_purity_threshold(_domain(), 80.0)
    urban = out.loc[out["strata"].eq("urban"), "pct_urbano"]
    assert (urban >= 80.0).all()
    assert out["strata"].eq("excluded").sum() == 4


def test_min_urban_pixels_keeps_only_cities_resolving_enough_pixels():
    domain = _domain()
    domain = domain.loc[~((domain["city_id"] == 2) & domain["goes_pixel_id"].eq("2u2"))]
    out = module.variant_min_urban_pixels(domain, 2)
    assert set(out["city_id"]) == {1}


def test_observed_minimum_rescales_p_by_the_amplitude_ratio():
    out = module.variant_observed_minimum(_domain())
    # ΔT ajustado 20 °C; observado 35 − 17 = 18 °C.
    assert (out["P"] / _domain()["P"]).tolist() == pytest.approx([20.0 / 18.0] * len(out))


def test_lnP_terms_add_up_to_ln_P():
    domain = _domain()
    terms = module.lnP_terms(domain)
    constant = np.log(1367.0 * 0.75) - 0.5 * np.log(7.27e-5)
    rebuilt = (terms["ln_one_minus_albedo"] + terms["minus_ln_delta_t"]
               + terms["ln_H"] + constant)
    assert rebuilt.tolist() == pytest.approx(terms["ln_P"].tolist())


def test_decomposition_of_ratio_isolates_the_term_that_differs():
    decomposition = module.build_decomposition(_domain())
    ratio = decomposition.loc[decomposition["analysis"].eq("urban_minus_surroundings")]
    # Albedo e ΔT iguais nos estratos: toda a diferença está em |H|.
    assert ratio["ln_one_minus_albedo"].abs().max() == pytest.approx(0.0)
    assert ratio["minus_ln_delta_t"].abs().max() == pytest.approx(0.0)
    assert (ratio["ln_P"] - ratio["ln_H"]).abs().max() == pytest.approx(0.0)
