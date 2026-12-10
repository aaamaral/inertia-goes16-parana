"""Testes do módulo thermal_inertia (DTC GOT01 + inércia térmica física)."""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from thermal_inertia import (  # noqa: E402
    solar_declination, sunrise_sunset_hours, clear_sky_irradiance,
    first_harmonic_amplitude, got01, got01_extrema, got01_k, fit_got01,
    liuxue_from_got01_fit, thermal_inertia, thermal_inertia_liuxue, phase_lag,
    equation_of_time, solar_noon_clock, solar_hour_to_clock, tm_solar,
)


# --- 1. declinação solar ---------------------------------------------------
def test_solar_declination_solstices_and_equinoxes():
    assert np.degrees(solar_declination(172)) == pytest.approx(23.45, abs=0.5)
    assert np.degrees(solar_declination(355)) == pytest.approx(-23.45, abs=0.5)
    assert np.degrees(solar_declination(80)) == pytest.approx(0.0, abs=1.5)
    assert np.degrees(solar_declination(264)) == pytest.approx(0.0, abs=1.5)


# --- 2. nascer/pôr do sol --------------------------------------------------
def test_sunrise_sunset_equator_is_12h():
    for doy in (15, 80, 172, 264, 355):
        sr, ss = sunrise_sunset_hours(0.0, doy)
        assert (ss - sr) == pytest.approx(12.0, abs=0.1)


def test_sunrise_sunset_southern_summer_longer():
    sr_s, ss_s = sunrise_sunset_hours(-25.0, 15)    # DJF = verão austral
    sr_w, ss_w = sunrise_sunset_hours(-25.0, 195)   # JJA = inverno austral
    assert (ss_s - sr_s) > (ss_w - sr_w)
    assert (ss_s - sr_s) > 13.0
    assert (ss_w - sr_w) < 11.0


def test_sunrise_sunset_symmetric_about_noon():
    sr, ss = sunrise_sunset_hours(-25.0, 100)
    assert (sr + ss) == pytest.approx(24.0, abs=1e-9)


# --- 3. irradiância de céu claro -------------------------------------------
def test_clear_sky_irradiance_night_zero_noon_positive():
    hours = np.arange(24.0)
    s = clear_sky_irradiance(-25.0, 15, hours)
    assert s[0] == 0.0 and s[2] == 0.0 and s[23] == 0.0
    assert s[12] > 0
    assert int(np.argmax(s)) == 12


def test_clear_sky_irradiance_summer_peak_gt_winter():
    hours = np.arange(24.0)
    summer = clear_sky_irradiance(-25.0, 15, hours).max()
    winter = clear_sky_irradiance(-25.0, 195, hours).max()
    assert summer > winter


# --- 4. primeira harmônica -------------------------------------------------
def test_first_harmonic_amplitude_pure_cosine():
    t = np.arange(24)
    A = 37.0
    v = A * np.cos(2 * np.pi * t / 24)
    assert first_harmonic_amplitude(v) == pytest.approx(A, rel=1e-6)


def test_first_harmonic_amplitude_ignores_mean_offset():
    t = np.arange(24)
    v = 500.0 + 12.0 * np.cos(2 * np.pi * t / 24)
    assert first_harmonic_amplitude(v) == pytest.approx(12.0, rel=1e-6)


# --- 5. continuidade do GOT01 ----------------------------------------------
_P = dict(T0=15.0, Ta=12.0, tm=13.5, ts=17.0, dT=-2.0, omega=13.0)


def test_got01_continuous_at_ts():
    ts = _P["ts"]
    eps = 1e-7
    left = got01(np.array([ts - eps]), **_P)[0]
    right = got01(np.array([ts + eps]), **_P)[0]
    assert left == pytest.approx(right, abs=1e-5)


def test_got01_derivative_continuous_at_ts():
    ts, h = _P["ts"], 1e-4
    d_left = (got01(np.array([ts - h]), **_P)[0]
              - got01(np.array([ts - 2 * h]), **_P)[0]) / h
    d_right = (got01(np.array([ts + 2 * h]), **_P)[0]
               - got01(np.array([ts + h]), **_P)[0]) / h
    assert d_left == pytest.approx(d_right, abs=1e-2)


def test_got01_k_finite_for_plausible_params():
    k = got01_k(_P["Ta"], _P["tm"], _P["ts"], _P["dT"], _P["omega"])
    assert np.isfinite(k) and k > 0


def test_got01_does_not_evaluate_night_exponential_on_day_branch():
    """np.where avaliava ambos os ramos e causava overflow descartável."""
    with np.errstate(over="raise", invalid="raise"):
        values = got01(
            np.array([0.0, 12.0, 19.0]),
            T0=15.0,
            Ta=10.0,
            tm=13.0,
            ts=18.0,
            dT=3.5,
            omega=13.0,
        )
    assert np.all(np.isfinite(values))


# --- 6. ajuste em dados sintéticos -----------------------------------------
def test_fit_got01_recovers_synthetic_params():
    """Round-trip no referencial do DIA SOLAR (nascer -> nascer+24)."""
    sunrise = 6.0
    solar_hours = np.arange(sunrise, sunrise + 24.0, 1.0)
    truth = dict(T0=16.0, Ta=11.0, tm=13.8, ts=17.5, dT=-1.5, omega=13.0)
    rng = np.random.default_rng(42)
    temps = got01(solar_hours, **truth) + rng.normal(0, 0.05, solar_hours.size)
    r = fit_got01(solar_hours % 24.0, temps, omega=13.0, sunrise=sunrise)
    assert r["converged"] is True
    assert r["Ta"] == pytest.approx(truth["Ta"], abs=0.5)
    assert r["tm"] == pytest.approx(truth["tm"], abs=0.5)
    assert r["r2"] > 0.99
    assert r["rmse"] < 0.5


# --- 6b. ancoragem no nascer do sol (dia solar) ----------------------------
# O GOT01 é definido no dia solar (nascer de D -> nascer de D+1). Estes testes
# geram o ciclo NESSE referencial e o embrulham em horas locais 0-23 (a cauda
# noturna pré-alvorada cai em 0..sunrise), reproduzindo o dado real.
_SR = 5.5
_TRUTH_SOLAR = dict(T0=16.0, Ta=21.0, tm=13.3, ts=17.9, dT=-1.5, omega=13.0)


def _wrapped_solar_cycle(noise=0.05, seed=7):
    solar_hours = np.arange(_SR, _SR + 24.0, 1.0)   # 5.5 .. 28.5
    rng = np.random.default_rng(seed)
    temps = got01(solar_hours, **_TRUTH_SOLAR) + rng.normal(0, noise, solar_hours.size)
    return solar_hours % 24.0, temps               # horas locais 0-23


def test_fit_got01_recovers_wrapped_solar_day():
    """Regressão: sem ancoragem o ajuste degrada (r2 ~0.84) e k colapsa."""
    local_hours, temps = _wrapped_solar_cycle()
    r = fit_got01(local_hours, temps, omega=_TRUTH_SOLAR["omega"], sunrise=_SR)
    assert r["converged"] is True
    assert r["Ta"] == pytest.approx(_TRUTH_SOLAR["Ta"], abs=0.5)
    assert r["tm"] == pytest.approx(_TRUTH_SOLAR["tm"], abs=0.5)
    assert r["r2"] > 0.99
    assert r["rmse"] < 0.5


def test_fit_got01_returns_local_hour_frame():
    """tm e ts voltam no referencial de hora local original, em [0, 24)."""
    local_hours, temps = _wrapped_solar_cycle()
    r = fit_got01(local_hours, temps, omega=_TRUTH_SOLAR["omega"], sunrise=_SR)
    assert 0.0 <= r["tm"] < 24.0
    assert 0.0 <= r["ts"] < 24.0
    assert r["ts"] == pytest.approx(_TRUTH_SOLAR["ts"], abs=0.5)


def test_fit_got01_k_is_physical():
    """k é constante de decaimento noturno em horas: deve ser > 1 h, não ~0.4 h."""
    local_hours, temps = _wrapped_solar_cycle()
    r = fit_got01(local_hours, temps, omega=_TRUTH_SOLAR["omega"], sunrise=_SR)
    assert r["k"] > 1.0
    assert r["k"] == pytest.approx(
        got01_k(**{k: _TRUTH_SOLAR[k] for k in ("Ta", "tm", "ts", "dT", "omega")}),
        rel=0.25)


def test_got01_extrema_share_the_same_solar_day():
    extrema = got01_extrema(
        **_TRUTH_SOLAR,
        sunrise=_SR,
    )
    assert extrema["t_max"] == pytest.approx(_TRUTH_SOLAR["tm"], abs=0.01)
    assert _SR <= extrema["t_min"] < _SR + 24.0
    assert extrema["delta_t"] > 0.0
    assert extrema["delta_t"] == pytest.approx(
        extrema["temperature_max"] - extrema["temperature_min"]
    )


def test_liuxue_from_got01_fit_exposes_traceable_operands():
    got = liuxue_from_got01_fit(
        albedo=0.20,
        lat_deg=-23.42,
        lon_deg=-51.93,
        doy=15,
        sunrise_clock=_SR,
        **_TRUTH_SOLAR,
    )
    assert got["delta_t_fit"] > 0.0
    assert got["t_max_solar"] == pytest.approx(
        tm_solar(_TRUTH_SOLAR["tm"], -51.93, 15), abs=0.01
    )
    assert np.isfinite(got["P_physical"])
    assert got["P_physical"] == pytest.approx(
        thermal_inertia_liuxue(
            albedo=0.20,
            delta_t=got["delta_t_fit"],
            t_max_solar=got["t_max_solar"],
            t_min_solar=got["t_min_solar"],
            lat_deg=-23.42,
            doy=15,
        )
    )


def test_fit_got01_requires_sunrise():
    """`sunrise` é OBRIGATÓRIO: esquecê-lo deve falhar alto, não devolver
    silenciosamente o ajuste não ancorado (r2 ~0,84, k ~0,4 h)."""
    local_hours, temps = _wrapped_solar_cycle()
    with pytest.raises(TypeError):
        fit_got01(local_hours, temps, omega=13.0)


# --- 7. entrada degenerada -------------------------------------------------
def test_fit_got01_degenerate_returns_not_converged():
    hours = np.arange(24.0)
    flat = fit_got01(hours, np.full(24, 25.0), omega=13.0, sunrise=6.0)
    assert flat["converged"] is False

    few = fit_got01(np.array([1.0, 2.0]), np.array([20.0, 21.0]),
                    omega=13.0, sunrise=6.0)
    assert few["converged"] is False
    assert np.isnan(few["Ta"])

    nan_in = fit_got01(hours, np.full(24, np.nan), omega=13.0, sunrise=6.0)
    assert nan_in["converged"] is False


# --- 8. inércia térmica ----------------------------------------------------
def test_thermal_inertia_known_value():
    p = thermal_inertia(albedo=0.15, Ta=10.0, S1=400.0)
    expected = 0.85 * 400.0 / (10.0 * np.sqrt(2 * np.pi / 86400.0))
    assert p == pytest.approx(expected, rel=1e-9)
    assert p == pytest.approx(3987.0, rel=0.01)


def test_thermal_inertia_guards():
    assert np.isnan(thermal_inertia(0.15, 0.0, 400.0))
    assert np.isnan(thermal_inertia(0.15, -3.0, 400.0))
    assert np.isnan(thermal_inertia(1.5, 10.0, 400.0))
    assert np.isnan(thermal_inertia(-0.1, 10.0, 400.0))
    assert np.isnan(thermal_inertia(np.nan, 10.0, 400.0))
    assert np.isnan(thermal_inertia(0.15, np.nan, 400.0))
    assert np.isnan(thermal_inertia(0.15, 10.0, np.nan))


def _xue_reference(albedo, delta_t, tau_max_h, tau_min_h, lat_deg, doy,
                   transmittance=0.75, solar_constant=1367.0, omega=7.272e-5):
    """Xue & Cracknell (1995), Eqs. 9-12, 21-22 e 44, com o tempo contado a
    partir do MEIO-DIA SOLAR (Eq. 6: cos Z = sin δ sin λ + cos δ cos λ cos ωt).

    Implementação independente: ``tau_*`` são atrasos em relação ao meio-dia.
    """
    g = 2.0 * np.pi * (doy - 1.0) / 365.25
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
           - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.001480 * np.sin(3 * g))
    lat = np.radians(lat_deg)
    psi = np.arccos(np.tan(dec) * np.tan(lat))
    a1 = (2 / np.pi) * np.sin(dec) * np.sin(lat) * np.sin(psi) + (
        np.cos(dec) * np.cos(lat) * (np.sin(2 * psi) + 2 * psi) / (2 * np.pi))
    a2 = np.sin(dec) * np.sin(lat) * np.sin(2 * psi) / np.pi + (
        2 * np.cos(dec) * np.cos(lat) / (3 * np.pi)
        * (2 * np.sin(2 * psi) * np.cos(psi) - np.cos(2 * psi) * np.sin(psi)))
    x_max, x_min = omega * tau_max_h * 3600.0, omega * tau_min_h * 3600.0
    b = np.tan(x_max) / (1 - np.tan(x_max))
    d1 = np.arctan(b / (1 + b))
    d2 = np.arctan(b * np.sqrt(2) / (1 + b * np.sqrt(2)))
    h = (a1 * (np.cos(x_min - d1) - np.cos(x_max - d1)) / np.sqrt(1 + 1 / b + 1 / (2 * b * b))
         + a2 * (np.cos(2 * x_min - d2) - np.cos(2 * x_max - d2))
         / np.sqrt(2 + np.sqrt(2) / b + 1 / (2 * b * b)))
    return (1 - albedo) * solar_constant * transmittance / (delta_t * np.sqrt(omega)) * abs(h)


@pytest.mark.parametrize("t_max, t_min, doy", [(14.0, 6.0, 15), (13.0, 6.0, 15),
                                               (12.5, 7.0, 196), (13.1, 6.7, 196)])
def test_thermal_inertia_liuxue_matches_noon_origin_reference(t_max, t_min, doy):
    """Horas solares desde a meia-noite entram como atraso desde o meio-dia."""
    p = thermal_inertia_liuxue(albedo=0.20, delta_t=15.0, t_max_solar=t_max,
                               t_min_solar=t_min, lat_deg=-23.42, doy=doy)
    ref = _xue_reference(0.20, 15.0, t_max - 12.0, t_min - 12.0, -23.42, doy)
    assert p == pytest.approx(ref, rel=1e-12)


def test_phase_relation_of_xue_eq19_holds_at_the_maximum():
    """Eq. 19: ω t_max = δ1, só verdadeira com t contado do meio-dia."""
    omega = 7.272e-5
    for tau in (0.5, 1.0, 1.5, 2.0):
        x = omega * tau * 3600.0
        b = np.tan(x) / (1 - np.tan(x))
        assert np.arctan(b / (1 + b)) == pytest.approx(x, rel=1e-12)


@pytest.mark.parametrize("doy", [135, 166, 196, 227])
def test_thermal_inertia_liuxue_has_no_winter_zero_in_observed_range(doy):
    """Com a origem correta, P cresce com o atraso da máxima em todo o inverno."""
    hours = np.arange(12.3, 14.0, 0.01)
    p = np.array([thermal_inertia_liuxue(albedo=0.20, delta_t=15.0, t_max_solar=t,
                                         t_min_solar=6.7, lat_deg=-24.95, doy=doy)
                  for t in hours])
    assert np.all(np.isfinite(p))
    assert np.all(np.diff(p) > 0)


def test_thermal_inertia_liuxue_uses_positive_dtr_convention():
    """DTR é Tmax-Tmin; o termo harmônico deve ter a mesma orientação."""
    p = thermal_inertia_liuxue(albedo=0.20, delta_t=20.0, t_max_solar=12.5,
                               t_min_solar=7.0, lat_deg=-23.42, doy=196)
    assert p > 0.0
    assert p == pytest.approx(_xue_reference(0.20, 20.0, 0.5, -5.0, -23.42, 196), rel=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"albedo": -0.1},
        {"albedo": 1.1},
        {"delta_t": 0.0},
        {"delta_t": -1.0},
        {"t_max_solar": np.nan},
        {"t_min_solar": np.nan},
        {"lat_deg": 91.0},
        {"doy": 0},
        {"doy": 367},
    ],
)
def test_thermal_inertia_liuxue_guards(kwargs):
    inputs = dict(
        albedo=0.20,
        delta_t=15.0,
        t_max_solar=14.0,
        t_min_solar=6.0,
        lat_deg=-23.42,
        doy=15,
    )
    inputs.update(kwargs)
    assert np.isnan(thermal_inertia_liuxue(**inputs))


# --- 9. atraso de fase -----------------------------------------------------
def test_phase_lag():
    # solar_noon explícito continua aceito
    assert phase_lag(13.0, solar_noon=12.5) == pytest.approx(0.5)
    # sobre o meridiano padrão (-45) sobra apenas a equação do tempo
    esperado = 14.0 - (12.0 - equation_of_time(81) / 60.0)
    assert phase_lag(14.0, lon_deg=-45.0, doy=81) == pytest.approx(esperado)


def test_phase_lag_exige_longitude():
    """tm-12 enviesa a defasagem: a omissão deve falhar alto, não silenciar."""
    with pytest.raises(TypeError):
        phase_lag(14.0)


def test_meio_dia_solar_desloca_para_oeste():
    """Mais a oeste do meridiano padrão, o meio-dia solar ocorre mais tarde."""
    leste = solar_noon_clock(-48.0, 81)
    oeste = solar_noon_clock(-54.6, 81)
    assert oeste > leste > 12.0
    # 4 min de deslocamento por grau de longitude
    assert (oeste - leste) * 60 == pytest.approx(4.0 * (54.6 - 48.0), abs=1e-6)
    # sobre o meridiano padrão sobra apenas a equação do tempo
    assert solar_noon_clock(-45.0, 81) == pytest.approx(
        12.0 - equation_of_time(81) / 60.0)


def test_vies_de_usar_tm_menos_12_e_quase_sempre_positivo():
    """Sobre o Paraná o meio-dia solar cai quase sempre DEPOIS das 12 h.

    Não é estritamente unidirecional: no extremo LESTE, em dias de equação do
    tempo alta, o desvio fica ligeiramente negativo. A faixa vai de cerca de
    -1 min a +54 min, com mediana bem positiva — daí o viés de `tm - 12`.
    """
    desvios = np.array([(solar_noon_clock(lon, doy) - 12.0) * 60.0
                        for doy in range(1, 366, 5)
                        for lon in (-48.4, -51.0, -54.7)])
    assert np.median(desvios) > 20.0          # viés típico grande
    assert (desvios > 0).mean() > 0.90        # positivo na esmagadora maioria
    assert desvios.min() > -5.0               # nunca muito negativo
    assert desvios.max() < 60.0
    # o extremo oeste é sempre mais tardio que o extremo leste no mesmo dia
    for doy in (15, 105, 196, 300):
        assert solar_noon_clock(-54.7, doy) > solar_noon_clock(-48.4, doy)


def test_tm_solar_inverte_a_correcao():
    """tm_solar - 12 deve reproduzir phase_lag para o mesmo pixel/dia."""
    for lon, doy, tm in [(-48.0, 15, 13.4), (-54.6, 196, 13.9), (-51.0, 300, 12.8)]:
        assert tm_solar(tm, lon, doy) - 12.0 == pytest.approx(
            float(phase_lag(tm, lon_deg=lon, doy=doy)), abs=1e-9)


def test_solar_hour_to_clock_uses_longitude_and_equation_of_time():
    lon, doy = -54.6, 196
    noon_clock = solar_noon_clock(lon, doy)
    assert solar_hour_to_clock(12.0, lon, doy) == pytest.approx(noon_clock)
    assert solar_hour_to_clock(5.5, lon, doy) == pytest.approx(
        noon_clock - 6.5
    )


def test_equacao_do_tempo_faixa_fisica():
    """A equação do tempo permanece na faixa de poucas dezenas de minutos."""
    vals = np.array([equation_of_time(d) for d in range(1, 366)])
    assert vals.min() > -20.0 and vals.max() < 20.0
