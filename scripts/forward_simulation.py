"""Simulação direta com condução e balanço de energia (Etapa A).

Pergunta: quando a inércia térmica, a umidade, o albedo e a troca turbulenta de
uma superfície são CONHECIDOS, o que a inversão Liu/Xue do artigo recupera?

Desenho:

1. Modelo direto: coluna de solo 1-D (1 m, 60 nós, malha adensada no topo),
   condução implícita (Euler para trás). A superfície fecha o balanço
   ``(1-α)S↓ + εL↓ - εσT⁴ - H - LE + G = 0`` com
   * S↓: a mesma irradiância de céu claro que a inversão assume (S0·τ·cos Z),
     de modo que o erro recuperado vem da física, não do forçamento;
   * L↓: Brutsaert (1975) a partir do ar;
   * H = ρc_p (T_s - T_ar)/r_a;
   * LE = β ρc_p/γ (e_s(T_s) - e_ar)/r_a, com β a disponibilidade de umidade.
   O ar segue um ciclo de referência por mês, com mínimo no nascer do sol e
   máxima às 15 h solares.
   A inércia verdadeira é P = √(kC), com C fixo e k = P²/C.
2. Regime periódico: oito dias de forçamento repetido; usa-se o último.
3. Mesmo processamento do artigo: amostragem nas horas de relógio 0–23,
   ``monthly_solar_geometry`` (dia 15), ``fit_got01`` com ancoragem no dia solar
   e ``liuxue_from_got01_fit``. Nenhum ruído é somado: a Etapa B já tratou dele.
4. Experimentos, em janeiro, abril, julho e outubro:
   * varreduras de um fator por vez (P, β, albedo, r_a);
   * pares aleatórios de superfícies, para saber o que o contraste recuperado
     D = ln(P_1/P_2) acompanha.

Produtos em ``tabelas_physical_v1``:
* ``tab_forward_simulation_cases.csv``: um caso simulado por linha;
* ``tab_forward_simulation_summary.csv``: elasticidades das varreduras,
  regressão do contraste recuperado nos pares e posição do zero do fator de fase;
* ``tab_phase_conditioning.csv``: d ln P / d(horário da máxima) nos pixels-mês
  observados do contraste, por mês e estação.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import monthly_solar_geometry
from phase_resolution import _write
from thermal_inertia import (
    LIUXUE_OMEGA_D,
    S0,
    TAU,
    clear_sky_irradiance,
    fit_got01,
    liuxue_from_got01_fit,
    solar_noon_clock,
    sunrise_sunset_hours,
)

SIGMA = 5.670374419e-8      # W m-2 K-4
RHO_CP_AIR = 1200.0         # J m-3 K-1
GAMMA = 0.066               # kPa K-1
EMISSIVITY = 0.97
C_VOL = 2.0e6               # J m-3 K-1, capacidade volumétrica do solo
DEPTH = 1.0                 # m
N_NODES = 61
DT = 60.0                   # s
SPIN_DAYS = 8
NEWTON_ITER = 2
KELVIN = 273.15
LAT, LON = -24.95, -51.52   # mediana dos pixels GOES do Paraná
YEAR = 2023
MIN_R2 = 0.95
AIR_PEAK_SOLAR = 15.0      # hora solar da máxima do ar

SEASON_MONTH = {"DJF": 1, "MAM": 4, "JJA": 7, "SON": 10}
# Ar de referência (°C média, semiamplitude K, umidade relativa): normais aproximadas
# do Paraná. O mesmo ar é usado para as duas superfícies de cada par.
AIR = {1: (23.5, 5.0, 0.75), 4: (19.5, 5.5, 0.75), 7: (15.0, 6.5, 0.72), 10: (19.5, 6.0, 0.70)}

BASE = {"P_true": 1000.0, "beta": 0.0, "albedo": 0.19, "r_a": 50.0}
SWEEPS = {
    "P_true": [250.0, 400.0, 600.0, 900.0, 1300.0, 1900.0, 2800.0],
    "beta": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    "albedo": [0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26],
    "r_a": [20.0, 35.0, 50.0, 80.0, 120.0, 200.0],
}
PAIR_RANGES = {"P_true": (300.0, 2500.0), "beta": (0.0, 0.6), "albedo": (0.14, 0.24), "r_a": (20.0, 150.0)}


# ---------------------------------------------------------------------------
# Modelo direto
# ---------------------------------------------------------------------------
def grid(depth: float = DEPTH, n_nodes: int = N_NODES) -> tuple[np.ndarray, np.ndarray]:
    """Profundidades dos nós (adensadas no topo) e espessuras entre nós."""
    z = depth * np.linspace(0.0, 1.0, n_nodes) ** 2
    return z, np.diff(z)


def saturation_vapour_pressure(t_c):
    """e_s (kPa) por Tetens."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def simulate_columns(conductivity, flux, dflux, *, t_bottom, days=SPIN_DAYS, dt=DT,
                     c_vol=C_VOL, depth=DEPTH, n_nodes=N_NODES, t_init=None):
    """Integra M colunas em paralelo e devolve T da superfície no último dia.

    ``flux(T_s, t_s)`` e ``dflux(T_s, t_s)`` dão o fluxo líquido que entra na
    superfície (W m-2) e sua derivada, para M temperaturas (°C) no instante
    ``t_s`` (s desde o início). O fundo é mantido em ``t_bottom``.
    """
    k = np.atleast_1d(np.asarray(conductivity, dtype=float))
    m = k.size
    _, dz = grid(depth, n_nodes)
    vol = np.empty(n_nodes)
    vol[0] = dz[0] / 2.0
    vol[1:-1] = (dz[:-1] + dz[1:]) / 2.0
    vol[-1] = dz[-1] / 2.0
    cap = c_vol * vol[:, None] / dt                     # (N, 1)
    g = k[None, :] / dz[:, None]                        # (N-1, M)
    t_bottom = np.broadcast_to(np.asarray(t_bottom, dtype=float), (m,))
    temp = np.empty((n_nodes, m))
    temp[:] = t_bottom if t_init is None else t_init

    lower = np.zeros((n_nodes, m))
    diag = np.zeros((n_nodes, m))
    upper = np.zeros((n_nodes, m))
    lower[1:-1] = -g[:-1]
    upper[1:-1] = -g[1:]
    diag[1:-1] = cap[1:-1] + g[:-1] + g[1:]
    upper[0] = -g[0]
    diag[-1] = 1.0

    steps_day = int(round(86400.0 / dt))
    last = np.empty((steps_day, m))
    n_steps = days * steps_day
    for step in range(n_steps):
        t_now = (step + 1) * dt
        rhs = cap * temp
        rhs[-1] = t_bottom
        ts_star = temp[0].copy()
        for _ in range(NEWTON_ITER):
            f, df = flux(ts_star, t_now), dflux(ts_star, t_now)
            diag[0] = cap[0, 0] + g[0] - df
            rhs[0] = cap[0, 0] * temp[0] + f - df * ts_star
            new = _thomas(lower, diag, upper, rhs)
            ts_star = new[0]
        temp = new
        if step >= n_steps - steps_day:
            last[step - (n_steps - steps_day)] = temp[0]
    return last.T                                        # (M, passos do dia)


def _thomas(a, b, c, d):
    """Sistema tridiagonal em lote (eixo 0 = nós, eixo 1 = colunas)."""
    n = b.shape[0]
    cp = np.empty_like(b)
    dp = np.empty_like(b)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty_like(b)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def air_temperature(hour: float, sunrise: float, t_mean: float, t_amp: float,
                    t_peak: float = AIR_PEAK_SOLAR) -> float:
    """Ar com mínimo no nascer do sol e máximo às ``t_peak`` h solares.

    Dois meios-cossenos contínuos: subida do nascer à máxima e descida da máxima
    ao nascer seguinte.
    """
    rise = t_peak - sunrise
    if sunrise <= hour < t_peak:
        return t_mean - t_amp * np.cos(np.pi * (hour - sunrise) / rise)
    since_peak = (hour - t_peak) % 24.0
    return t_mean + t_amp * np.cos(np.pi * since_peak / (24.0 - rise))


def surface_energy_balance(cases: pd.DataFrame, month: int, lat: float = LAT):
    """Funções de fluxo e derivada para as superfícies de ``cases`` num mês."""
    doy = monthly_solar_geometry(lat, LON, YEAR, month)["doy"]
    t_mean, t_amp, rh = AIR[month]
    e_air = rh * saturation_vapour_pressure(t_mean)     # kPa, constante no dia
    albedo = cases["albedo"].to_numpy(float)
    beta = cases["beta"].to_numpy(float)
    r_a = cases["r_a"].to_numpy(float)

    sunrise = sunrise_sunset_hours(lat, doy)[0]

    def air(t_s):
        hour = (t_s / 3600.0) % 24.0                     # hora solar
        t_air = air_temperature(hour, sunrise, t_mean, t_amp)
        sw = float(clear_sky_irradiance(lat, doy, np.array([hour]))[0])
        eps_air = 1.24 * (10.0 * e_air / (t_air + KELVIN)) ** (1.0 / 7.0)
        lw = eps_air * SIGMA * (t_air + KELVIN) ** 4
        return t_air, sw, lw

    def flux(ts, t_s):
        t_air, sw, lw = air(t_s)
        latent = beta * RHO_CP_AIR / GAMMA * (saturation_vapour_pressure(ts) - e_air) / r_a
        return ((1.0 - albedo) * sw + EMISSIVITY * lw - EMISSIVITY * SIGMA * (ts + KELVIN) ** 4
                - RHO_CP_AIR * (ts - t_air) / r_a - latent)

    def dflux(ts, t_s):
        es = saturation_vapour_pressure(ts)
        des = es * 17.27 * 237.3 / (ts + 237.3) ** 2
        return (-4.0 * EMISSIVITY * SIGMA * (ts + KELVIN) ** 3 - RHO_CP_AIR / r_a
                - beta * RHO_CP_AIR / GAMMA * des / r_a)

    return flux, dflux, t_mean


# ---------------------------------------------------------------------------
# Inversão com o processamento do artigo
# ---------------------------------------------------------------------------
def hourly_clock_samples(day_series: np.ndarray, month: int, lat: float = LAT,
                         lon: float = LON, scan_offset_min: float = 0.0) -> np.ndarray:
    """Amostras nas horas de relógio 0–23 de uma série solar periódica de 1 dia."""
    doy = monthly_solar_geometry(lat, lon, YEAR, month)["doy"]
    n = day_series.size
    solar_minutes = np.arange(n) * 1440.0 / n + 1440.0 / n   # fim de cada passo
    clock = np.arange(24.0) + scan_offset_min / 60.0
    solar = (clock - (float(solar_noon_clock(lon, doy)) - 12.0)) % 24.0
    xs = np.concatenate([solar_minutes - 1440.0, solar_minutes, solar_minutes + 1440.0])
    ys = np.tile(day_series, 3)
    return np.interp(solar * 60.0, xs, ys)


def invert(temps_hourly: np.ndarray, albedo: float, month: int, lat: float = LAT,
           lon: float = LON) -> dict:
    """Ajuste GOT01 e P de Liu/Xue, como em ``fit_physical_group``."""
    geom = monthly_solar_geometry(lat, lon, YEAR, month)
    fit = fit_got01(np.arange(24.0), temps_hourly, omega=geom["day_length"],
                    sunrise=geom["sunrise_clock"])
    out = {"r2": fit["r2"], "converged": bool(fit["converged"])}
    if not fit["converged"]:
        return {**out, "P_ret": np.nan, "delta_t_fit": np.nan, "t_max_solar": np.nan,
                "t_min_solar": np.nan, "abs_H": np.nan}
    phys = liuxue_from_got01_fit(albedo=albedo, lat_deg=lat, lon_deg=lon, doy=geom["doy"],
                                 sunrise_clock=geom["sunrise_clock"], T0=fit["T0"],
                                 Ta=fit["Ta"], tm=fit["tm"], ts=fit["ts"], dT=fit["dT"],
                                 omega=geom["day_length"])
    p = phys["P_physical"]
    abs_h = p * phys["delta_t_fit"] * np.sqrt(LIUXUE_OMEGA_D) / ((1.0 - albedo) * S0 * TAU)
    return {**out, "P_ret": p, "delta_t_fit": phys["delta_t_fit"],
            "t_max_solar": phys["t_max_solar"], "t_min_solar": phys["t_min_solar"],
            "abs_H": abs_h}


def run_cases(cases: pd.DataFrame, month: int, *, days: int = SPIN_DAYS,
              scan_offset_min: float = 0.0) -> pd.DataFrame:
    """Simula e inverte todos os casos de um mês."""
    flux, dflux, t_mean = surface_energy_balance(cases, month)
    k = cases["P_true"].to_numpy(float) ** 2 / C_VOL
    series = simulate_columns(k, flux, dflux, t_bottom=t_mean + 2.0, days=days)
    rows = []
    step_min = 1440.0 / series.shape[1]
    for i, case in enumerate(cases.itertuples(index=False)):
        s = series[i]
        hourly = hourly_clock_samples(s, month, scan_offset_min=scan_offset_min)
        inv = invert(hourly, case.albedo, month)
        rows.append({
            "true_t_max_solar": (int(np.argmax(s)) + 1) * step_min / 60.0,
            "true_t_min_solar": (int(np.argmin(s)) + 1) * step_min / 60.0,
            "true_delta_t": float(s.max() - s.min()),
            **inv,
        })
    out = pd.concat([cases.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["month"] = month
    return out


# ---------------------------------------------------------------------------
# Experimentos e resumos
# ---------------------------------------------------------------------------
def design(n_pairs: int, rng: np.random.Generator) -> pd.DataFrame:
    """Varreduras de um fator e pares aleatórios (mesmos para todos os meses)."""
    rows = []
    for factor, values in SWEEPS.items():
        for v in values:
            rows.append({**BASE, factor: v, "experiment": f"sweep_{factor}", "pair_id": -1,
                         "member": -1})
    lo, hi = PAIR_RANGES["P_true"]
    for pid in range(n_pairs):
        for member in (0, 1):
            rows.append({
                "P_true": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
                "beta": float(rng.uniform(*PAIR_RANGES["beta"])),
                "albedo": float(rng.uniform(*PAIR_RANGES["albedo"])),
                "r_a": float(np.exp(rng.uniform(*np.log(PAIR_RANGES["r_a"])))),
                "experiment": "pairs", "pair_id": pid, "member": member,
            })
    return pd.DataFrame(rows)


def sweep_summary(cases: pd.DataFrame) -> pd.DataFrame:
    """Inclinações de ln P recuperado e de seus termos contra cada fator."""
    rows = []
    for (exp, month), g in cases.loc[cases["experiment"].str.startswith("sweep_")].groupby(
            ["experiment", "month"]):
        factor = exp.removeprefix("sweep_")
        g = g.loc[g["converged"] & (g["r2"] >= MIN_R2) & (g["P_ret"] > 0)]
        if len(g) < 3:
            continue
        x = np.log(g[factor]) if factor in ("P_true", "r_a") else g[factor]
        fit = lambda y: float(np.polyfit(x, y, 1)[0])
        rows.append({
            "kind": "sweep", "factor": factor, "x_scale": "log" if factor in ("P_true", "r_a") else "linear",
            "month": month, "n": len(g),
            "slope_lnP": fit(np.log(g["P_ret"])),
            "slope_ln_one_minus_albedo": fit(np.log(1.0 - g["albedo"])),
            "slope_minus_ln_delta_t": fit(-np.log(g["delta_t_fit"])),
            "slope_ln_abs_H": fit(np.log(g["abs_H"])),
            "slope_t_max_min": fit(60.0 * g["t_max_solar"]),
            "lnP_ret_at_base": float(np.log(g.loc[np.isclose(g[factor], BASE[factor]), "P_ret"]).mean())
            if np.isclose(g[factor], BASE[factor]).any() else np.nan,
            "min_r2": float(g["r2"].min()),
        })
    return pd.DataFrame(rows)


def pair_table(cases: pd.DataFrame) -> pd.DataFrame:
    """Um par por linha: diferenças verdadeiras e contraste recuperado."""
    p = cases.loc[cases["experiment"].eq("pairs")]
    a = p.loc[p["member"].eq(0)].set_index(["month", "pair_id"])
    b = p.loc[p["member"].eq(1)].set_index(["month", "pair_id"])
    ok = (a["converged"] & b["converged"] & (a["r2"] >= MIN_R2) & (b["r2"] >= MIN_R2)
          & (a["P_ret"] > 0) & (b["P_ret"] > 0))
    a, b = a.loc[ok], b.loc[ok]
    return pd.DataFrame({
        "D_true": np.log(a["P_true"] / b["P_true"]),
        "D_ret": np.log(a["P_ret"] / b["P_ret"]),
        "d_beta": a["beta"] - b["beta"],
        "d_albedo": a["albedo"] - b["albedo"],
        "d_ln_r_a": np.log(a["r_a"] / b["r_a"]),
        "d_ln_abs_H": np.log(a["abs_H"] / b["abs_H"]),
        "d_minus_ln_delta_t": -np.log(a["delta_t_fit"] / b["delta_t_fit"]),
        "d_t_max_min": 60.0 * (a["t_max_solar"] - b["t_max_solar"]),
    }).reset_index()


def pair_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Regressão múltipla do contraste recuperado nas diferenças verdadeiras."""
    rows = []
    for month, g in [*pairs.groupby("month"), ("all", pairs)]:
        cols = ["D_true", "d_beta", "d_albedo", "d_ln_r_a"]
        x = np.column_stack([np.ones(len(g)), g[cols].to_numpy(float)])
        y = g["D_ret"].to_numpy(float)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ coef
        r2 = 1.0 - resid.var() / y.var()
        only_true = np.corrcoef(g["D_true"], y)[0, 1] ** 2
        rows.append({
            "kind": "pairs", "month": month, "n": len(g),
            "coef_intercept": coef[0], "coef_D_true": coef[1], "coef_d_beta": coef[2],
            "coef_d_albedo": coef[3], "coef_d_ln_r_a": coef[4], "r2_full": r2,
            "r2_D_true_only": only_true,
            "sign_agreement": float(np.mean(np.sign(g["D_ret"]) == np.sign(g["D_true"]))),
            "spearman_D": float(g[["D_true", "D_ret"]].corr("spearman").iloc[0, 1]),
            "corr_D_true_d_t_max": float(np.corrcoef(g["D_true"], g["d_t_max_min"])[0, 1]),
        })
    return pd.DataFrame(rows)


def phase_zero_table(lats=(-22.6, LAT, -26.5), months=range(1, 13)) -> pd.DataFrame:
    """Onde o fator de fase |H| de Liu/Xue se anula, por mês e latitude.

    Com o mínimo no nascer do sol (como no ajuste), varre o horário da máxima
    entre 12,2 h e 14 h solares. Perto do zero, ln P tende a -∞ e a derivada
    em relação ao horário da máxima muda de sinal. (|H| também tende a zero
    quando a máxima se aproxima do meio-dia solar, fora da faixa observada.)
    """
    from thermal_inertia import thermal_inertia_liuxue

    grid_h = np.arange(12.2, 14.0, 0.001)
    rows = []
    for lat in lats:
        for month in months:
            geom = monthly_solar_geometry(lat, LON, YEAR, month)
            h = np.array([thermal_inertia_liuxue(0.0, 1.0, t, geom["sunrise_solar"], lat, geom["doy"])
                          for t in grid_h])
            local = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] < h[2:])) + 1
            local = [i for i in local if h[i] < 0.05 * np.nanmedian(h)]
            j = int(np.argmin(np.abs(grid_h - 12.95)))
            rows.append({
                "kind": "phase_zero", "lat": lat, "month": month,
                "t_max_zero_solar": float(grid_h[local[0]]) if local else np.nan,
                "dln_abs_H_per_min_at_12h57": float(
                    (np.log(h[j + 50]) - np.log(h[j - 50])) / (100 * 0.06)),
            })
    return pd.DataFrame(rows)


def observed_phase_conditioning(dataset: Path, manifest: Path, lonlat: Path,
                                step_min: float = 3.0) -> pd.DataFrame:
    """d ln P / d(horário da máxima) em cada pixel-mês observado do contraste.

    Albedo e ΔT só multiplicam P e não entram na derivada. Usa a latitude do
    pixel, o dia 15 do mês e os horários ajustados da máxima e da mínima.
    """
    from paired_contrasts import load_analysis_domain
    from thermal_inertia import thermal_inertia_liuxue

    keys = ["city_id", "goes_pixel_id", "year", "month"]
    d = load_analysis_domain(dataset, manifest)
    d = d.loc[d["strata"].isin(["urban", "periurban"])]
    d = d.loc[d.groupby(["city_id", "year", "month"])["strata"].transform("nunique").eq(2)]
    times = pd.read_parquet(dataset, columns=[*keys, "t_max_solar", "t_min_solar"])
    d = d[[*keys, "season", "strata"]].merge(times, on=keys, how="left", validate="one_to_one")
    d = d.merge(pd.read_parquet(lonlat), on="goes_pixel_id", how="left", validate="many_to_one")
    doy = {}
    h = step_min / 60.0
    deriv = []
    for r in d.itertuples(index=False):
        key = (r.lat_calc, r.lon_calc, r.year, r.month)
        if key not in doy:
            doy[key] = monthly_solar_geometry(r.lat_calc, r.lon_calc, r.year, r.month)["doy"]
        up = thermal_inertia_liuxue(0.19, 1.0, r.t_max_solar + h, r.t_min_solar, r.lat_calc, doy[key])
        dn = thermal_inertia_liuxue(0.19, 1.0, r.t_max_solar - h, r.t_min_solar, r.lat_calc, doy[key])
        deriv.append((np.log(up) - np.log(dn)) / (2.0 * step_min))
    d["dlnP_dmin"] = deriv
    rows = []
    for level, col in (("month", "month"), ("season", "season")):
        for value, g in d.groupby(col):
            x = g["dlnP_dmin"]
            rows.append({"kind": "observed_conditioning", "level": level, "value": str(value),
                         "n": len(x), "median_dlnP_dmin": float(x.median()),
                         "frac_negative": float((x < 0).mean()),
                         "frac_abs_gt_0_1": float((x.abs() > 0.1).mean()),
                         "frac_nan": float(x.isna().mean())})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=SPIN_DAYS)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--lonlat", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")
    rng = np.random.default_rng(args.seed)
    cases = design(args.n_pairs, rng)
    parts = []
    for season, month in SEASON_MONTH.items():
        res = run_cases(cases, month, days=args.days)
        res["season"] = season
        bad = int((~res["converged"] | (res["r2"] < MIN_R2)).sum())
        print(f"{season}: {len(res)} casos, {bad} fora do critério de ajuste", flush=True)
        parts.append(res)
    all_cases = pd.concat(parts, ignore_index=True)
    pairs = pair_table(all_cases)
    summary = pd.concat([sweep_summary(all_cases), pair_summary(pairs), phase_zero_table()],
                        ignore_index=True)
    _write(all_cases, args.out_dir / "tab_forward_simulation_cases.csv", {})
    _write(summary, args.out_dir / "tab_forward_simulation_summary.csv", {})
    conditioning = observed_phase_conditioning(args.dataset, args.domain_manifest, args.lonlat)
    _write(conditioning, args.out_dir / "tab_phase_conditioning.csv",
           {"dataset": args.dataset, "domain_manifest": args.domain_manifest, "lonlat": args.lonlat})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
