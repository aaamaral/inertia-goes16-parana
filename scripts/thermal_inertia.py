"""Inércia térmica física a partir do ciclo diurno de LST (GOES-16).

Substitui a Inércia Térmica Aparente (ATI = (1-alb)/dLST) por uma estimativa
fisicamente fundamentada, obtida ajustando o modelo de ciclo diurno de
temperatura (DTC) GOT01 (Göttsche & Olesen, 2001, RSE 76:337-348) às séries
horárias de LST e combinando a amplitude térmica ajustada (Ta) com a amplitude
da primeira harmônica da irradiância de céu claro (S1):

    P = (1 - albedo) * S1 / (Ta * sqrt(omega_d)),   omega_d = 2*pi/86400 s^-1

Unidade de P: J m^-2 K^-1 s^-1/2 (TIU). A formulação segue a solução analítica
do forçamento harmônico de um semi-espaço homogêneo (Xue & Cracknell, 1995).

Convenções e aproximações documentadas
--------------------------------------
* Todas as horas são LOCAIS DE RELÓGIO (UTC-3 já aplicado a montante). Hora de
  relógio NÃO é hora solar: sobre o Paraná (-48,4 a -54,7) o meio-dia solar cai
  entre 11,98 h e 12,89 h de relógio: o desvio vai de -1 a +54 min (mediana
  +26 min), positivo em mais de 90% dos casos e crescente para oeste, ficando
  levemente negativo só no extremo leste em dias de equação do tempo alta.
  Tratar essa diferença como desprezível
  superestima a defasagem térmica em 32% nesta amostra (1,36 h contra 0,91 h).
  Use `phase_lag(tm, lon_deg, doy)` e `tm_solar`, que aplicam a correção de
  longitude e a equação do tempo. O ajuste em si (Ta, k, r2) e P NÃO são
  afetados: Ta e S1 são amplitudes, invariantes a deslocamento temporal
  (diferença < 0,11% para 26 min).
* ANCORAGEM NO DIA SOLAR: o domínio do GOT01 é o dia solar (nascer do sol de D
  ao nascer de D+1), não o dia civil 0-23 h. `fit_got01` reindexa internamente
  `t < sunrise -> t + 24` antes do ajuste (ver docstring da função); tm e ts são
  devolvidos no referencial de hora local (módulo 24) para leitura direta no
  manuscrito, enquanto k, rmse e r2 provêm do ajuste ancorado.
* `omega` do GOT01 (largura do meio-período do termo cosseno) é fixado, de
  forma determinística, como o COMPRIMENTO DO DIA (sunset - sunrise) calculado
  por `sunrise_sunset_hours` para a latitude e o dia do ano. Alternativas comuns
  na literatura (p.ex. omega = 2*(sunset - tm)) dependem de tm e tornariam o
  ajuste dependente do chute inicial; a escolha aqui é reprodutível.
* `clear_sky_irradiance` usa transmitância atmosférica global tau = 0.75
  (valor típico de céu claro; ASSUNÇÃO do modelo, não calibrada localmente) e
  constante solar S0 = 1367 W/m^2. Não há correção de excentricidade orbital
  nem de massa de ar; S1 é, portanto, um forçamento de céu claro de referência.

Somente funções puras — sem I/O.
"""
from __future__ import annotations

import numpy as np

S0 = 1367.0          # constante solar (W/m^2)
TAU = 0.75           # transmitância atmosférica global de céu claro (assunção)
OMEGA_D = 2.0 * np.pi / 86400.0   # frequência angular diurna (rad/s)
LIUXUE_OMEGA_D = 7.272e-5         # Liu et al. (2015), Eq. 1 (rad/s)
SOLAR_NOON_H = 12.0               # origem do tempo em Xue & Cracknell (1995)


# ---------------------------------------------------------------------------
# 1. Geometria solar
# ---------------------------------------------------------------------------
def solar_declination(doy: int) -> float:
    """Declinação solar (radianos) pela aproximação de Cooper (1969)."""
    return np.radians(23.45) * np.sin(2.0 * np.pi * (284.0 + doy) / 365.0)


def sunrise_sunset_hours(lat_deg: float, doy: int) -> tuple[float, float]:
    """Nascer e pôr do sol em HORA SOLAR LOCAL. Comprimento do dia = ss - sr."""
    lat = np.radians(lat_deg)
    dec = solar_declination(doy)
    arg = np.clip(-np.tan(lat) * np.tan(dec), -1.0, 1.0)  # casos polares
    h0 = np.arccos(arg)
    return 12.0 - h0 * 12.0 / np.pi, 12.0 + h0 * 12.0 / np.pi


def clear_sky_irradiance(lat_deg: float, doy: int, hours) -> np.ndarray:
    """Irradiância global de céu claro (W/m^2) nas horas solares locais dadas."""
    t = np.asarray(hours, dtype=float)
    lat = np.radians(lat_deg)
    dec = solar_declination(doy)
    h = np.pi * (t - 12.0) / 12.0                     # ângulo horário (rad)
    cos_z = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h)
    cos_z = np.clip(cos_z, 0.0, None)                 # noite -> 0
    return S0 * TAU * cos_z


def first_harmonic_amplitude(values, period: int = 24) -> float:
    """Amplitude da 1a harmônica de Fourier: 2*|sum v*exp(-2*pi*i*t/N)|/N."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0 or not np.all(np.isfinite(v)):
        return float("nan")
    t = np.arange(n)
    c = np.sum(v * np.exp(-2j * np.pi * t / period))
    return float(2.0 * np.abs(c) / n)


# ---------------------------------------------------------------------------
# 2. Modelo DTC GOT01
# ---------------------------------------------------------------------------
def got01_k(Ta: float, tm: float, ts: float, dT: float, omega: float) -> float:
    """Constante de atenuação k, fixada pela continuidade de dT/dt em ts."""
    num = Ta * np.cos(np.pi / omega * (ts - tm)) - dT
    den = Ta * (np.pi / omega) * np.sin(np.pi / omega * (ts - tm))
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < 1e-12:
        return float("nan")
    k = num / den
    return float(k) if np.isfinite(k) else float("nan")


def got01(t, T0: float, Ta: float, tm: float, ts: float, dT: float,
          omega: float) -> np.ndarray:
    """Temperatura GOT01 nas horas locais t (vetorizado).

    Dia   (t <  ts): T0 + Ta*cos(pi/omega*(t-tm))
    Noite (t >= ts): T0 + dT + (Ta*cos(pi/omega*(ts-tm)) - dT)*exp(-(t-ts)/k)
    """
    t = np.asarray(t, dtype=float)
    if not np.isfinite(omega) or omega <= 0:
        return np.full(t.shape, np.nan)
    k = got01_k(Ta, tm, ts, dT, omega)
    if not np.isfinite(k) or k <= 0:
        return np.full(t.shape, np.nan)
    day = T0 + Ta * np.cos(np.pi / omega * (t - tm))
    amp_ts = Ta * np.cos(np.pi / omega * (ts - tm))
    night_mask = t >= ts
    exponent = np.zeros_like(t, dtype=float)
    np.divide(-(t - ts), k, out=exponent, where=night_mask)
    night = T0 + dT + (amp_ts - dT) * np.exp(exponent)
    return np.where(t < ts, day, night)


def got01_extrema(
    T0: float,
    Ta: float,
    tm: float,
    ts: float,
    dT: float,
    omega: float,
    sunrise: float,
) -> dict:
    """Extremos analíticos do GOT01 entre dois nasceres do sol consecutivos."""
    names = ("t_min", "t_max", "temperature_min", "temperature_max", "delta_t")
    nan_out = {name: float("nan") for name in names}
    values = (T0, Ta, tm, ts, dT, omega, sunrise)
    if not all(np.isfinite(x) for x in values) or omega <= 0.0:
        return nan_out

    start, end = float(sunrise), float(sunrise + 24.0)

    def anchored(hour):
        value = float(hour)
        while value < start:
            value += 24.0
        while value >= end:
            value -= 24.0
        return value

    tm_a, ts_a = anchored(tm), anchored(ts)
    candidates = [start, end - 1e-9, ts_a, tm_a]
    n_lo = int(np.floor((start - tm_a) / omega)) - 1
    n_hi = int(np.ceil((end - tm_a) / omega)) + 1
    candidates.extend(
        tm_a + n * omega
        for n in range(n_lo, n_hi + 1)
        if start <= tm_a + n * omega < end
    )
    times = np.array(sorted(set(candidates)), dtype=float)
    temperatures = got01(times, T0, Ta, tm_a, ts_a, dT, omega)
    if not np.all(np.isfinite(temperatures)):
        return nan_out
    i_min, i_max = int(np.argmin(temperatures)), int(np.argmax(temperatures))
    return {
        "t_min": float(times[i_min]),
        "t_max": float(times[i_max]),
        "temperature_min": float(temperatures[i_min]),
        "temperature_max": float(temperatures[i_max]),
        "delta_t": float(temperatures[i_max] - temperatures[i_min]),
    }


def fit_got01(hours, temps, omega: float, sunrise: float,
              min_points: int = 6, min_std: float = 1e-3) -> dict:
    """Ajusta GOT01 (T0, Ta, tm, ts, dT) por mínimos quadrados não lineares.

    ANCORAGEM NO DIA SOLAR: o GOT01 é definido do nascer do sol do dia D ao
    nascer do sol de D+1. Séries de LST vêm indexadas em hora local 0-23, de
    modo que as horas 0..sunrise pertencem ao decaimento noturno da noite
    ANTERIOR, não ao cosseno diurno do próprio dia. Antes do ajuste, portanto,
    reindexa-se `t < sunrise -> t + 24`, levando o domínio a
    [sunrise, sunrise+24). Sem isso o otimizador empurra ts para ~22 h e
    colapsa k (~0,4 h, não físico), com r2 estagnado em ~0,84 em dado real;
    com a ancoragem, r2 ~0,99, ts cai logo após o pôr do sol e k ~2,4 h.

    `sunrise` é OBRIGATÓRIO e deve vir de `sunrise_sunset_hours` (hora local):
    sem ancoragem o ajuste é fisicamente errado, então não há default — a
    omissão falha alto (TypeError) em vez de devolver r2 ~0,84 em silêncio.

    `omega` é FIXO (não ajustado). `tm`/`ts` são RETORNADOS no referencial de
    hora local original (módulo 24), enquanto `k` e as métricas (rmse, r2)
    provêm do ajuste ancorado. Nunca levanta exceção: em falha/degeneração
    retorna todos os parâmetros NaN com converged=False.
    """
    nan_out = {k: float("nan") for k in
               ("T0", "Ta", "tm", "ts", "dT", "k", "rmse", "r2")}
    nan_out["converged"] = False

    h = np.asarray(hours, dtype=float)
    y = np.asarray(temps, dtype=float)
    if h.shape != y.shape:
        return dict(nan_out)
    ok = np.isfinite(h) & np.isfinite(y)
    h, y = h[ok], y[ok]
    if h.size < min_points or not np.isfinite(omega) or omega <= 0:
        return dict(nan_out)
    if not np.isfinite(sunrise):
        return dict(nan_out)
    if np.std(y) < min_std:          # ciclo plano -> modelo indeterminado
        return dict(nan_out)

    # ancoragem no dia solar: horas pré-alvorada pertencem ao dia solar anterior
    h = np.where(h < sunrise, h + 24.0, h)

    try:
        from scipy.optimize import least_squares

        ymin, ymax = float(y.min()), float(y.max())
        tm0 = float(h[int(np.argmax(y))])
        tm0 = float(np.clip(tm0, 10.5, 17.5))
        ts_lo = tm0 + 0.5
        # ts pode ultrapassar 24 h no frame ancorado; limite = fim do dia solar
        ts_hi = max(sunrise + 23.5, ts_lo + 1e-3)
        ts0 = float(np.clip(tm0 + 2.0, ts_lo + 1e-6, ts_hi))
        p0 = [ymin, max((ymax - ymin) / 2.0, 0.2), tm0, ts0, 0.0]
        lo = [ymin - 20.0, 0.1, 10.0, ts_lo, -20.0]
        hi = [ymax + 20.0, 60.0, 18.0, ts_hi, 20.0]
        p0 = [float(np.clip(p, a, b)) for p, a, b in zip(p0, lo, hi)]

        def resid(p):
            m = got01(h, p[0], p[1], p[2], p[3], p[4], omega)
            return np.where(np.isfinite(m), m - y, 1e3)

        sol = least_squares(resid, p0, bounds=(lo, hi), max_nfev=5000)
        T0, Ta, tm, ts, dT = (float(v) for v in sol.x)
        # k e as métricas vêm do ajuste ANCORADO (k depende só de ts-tm)
        k = got01_k(Ta, tm, ts, dT, omega)
        pred = got01(h, T0, Ta, tm, ts, dT, omega)
        if not np.all(np.isfinite(pred)):
            return dict(nan_out)
        res = y - pred
        rmse = float(np.sqrt(np.mean(res ** 2)))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = float(1.0 - np.sum(res ** 2) / ss_tot) if ss_tot > 0 else float("nan")
        if not sol.success or not np.isfinite(rmse):
            return dict(nan_out)
        # tm/ts retornam ao referencial de hora local original
        return {"T0": T0, "Ta": Ta, "tm": tm % 24.0, "ts": ts % 24.0, "dT": dT,
                "k": float(k), "rmse": rmse, "r2": r2, "converged": True}
    except Exception:
        return dict(nan_out)


# ---------------------------------------------------------------------------
# 3. Inércia térmica
# ---------------------------------------------------------------------------
def thermal_inertia(albedo: float, Ta: float, S1: float,
                    omega_d: float = OMEGA_D) -> float:
    """P = (1-albedo)*S1/(Ta*sqrt(omega_d)) em J m^-2 K^-1 s^-1/2."""
    if not all(np.isfinite(x) for x in (albedo, Ta, S1, omega_d)):
        return float("nan")
    if Ta <= 0 or omega_d <= 0 or albedo < 0.0 or albedo > 1.0:
        return float("nan")
    return float((1.0 - albedo) * S1 / (Ta * np.sqrt(omega_d)))


def thermal_inertia_liuxue(
    albedo: float,
    delta_t: float,
    t_max_solar: float,
    t_min_solar: float,
    lat_deg: float,
    doy: int,
    transmittance: float = TAU,
    solar_constant: float = S0,
    omega_d: float = LIUXUE_OMEGA_D,
) -> float:
    """Inércia térmica pelas Eqs. 1--9 de Liu et al. (2015).

    Os horários são horas solares locais (desde a meia-noite) dos extremos que
    definem ``delta_t``. A saída é dada em J m^-2 K^-1 s^-1/2 (TIU).

    ORIGEM DO TEMPO: na derivação de Xue & Cracknell (1995), de onde vem a
    Eq. 1 de Liu et al., o tempo é contado a partir do MEIO-DIA SOLAR (Eq. 6:
    cos Z = sin δ sin λ + cos δ cos λ cos ωt; Eq. 19: ω t_max = δ1, ângulo em
    (0, π/4)). As horas recebidas são, por isso, convertidas em atraso desde o
    meio-dia antes de entrar nos cossenos. Contadas desde a meia-noite, elas
    trocam o sinal do termo de primeira ordem (ω·12 h = π) e não o do segundo,
    o que cria um zero espúrio de |H| para máximas entre 12,3 e 13,4 h no
    inverno do Paraná e uma queda sazonal artificial de P.
    """
    values = (
        albedo, delta_t, t_max_solar, t_min_solar, lat_deg,
        transmittance, solar_constant, omega_d,
    )
    if not all(np.isfinite(x) for x in values):
        return float("nan")
    if (
        not 0.0 <= albedo <= 1.0
        or delta_t <= 0.0
        or not -90.0 <= lat_deg <= 90.0
        or not 1 <= int(doy) <= 366
        or transmittance <= 0.0
        or solar_constant <= 0.0
        or omega_d <= 0.0
    ):
        return float("nan")

    gamma = 2.0 * np.pi * (int(doy) - 1.0) / 365.25
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )
    latitude = np.radians(lat_deg)
    phi_arg = np.tan(declination) * np.tan(latitude)
    if not -1.0 <= phi_arg <= 1.0:
        return float("nan")
    phi = np.arccos(phi_arg)

    a1 = (
        2.0 / np.pi
        * np.sin(declination) * np.sin(latitude) * np.sin(phi)
        + np.cos(declination) * np.cos(latitude)
        * (np.sin(2.0 * phi) + 2.0 * phi) / (2.0 * np.pi)
    )
    a2 = (
        np.sin(declination) * np.sin(latitude) * np.sin(2.0 * phi) / np.pi
        + 2.0 * np.cos(declination) * np.cos(latitude) / (3.0 * np.pi)
        * (
            2.0 * np.sin(2.0 * phi) * np.cos(phi)
            - np.cos(2.0 * phi) * np.sin(phi)
        )
    )

    theta_max = omega_d * (t_max_solar - SOLAR_NOON_H) * 3600.0
    tan_theta = np.tan(theta_max)
    if abs(1.0 - tan_theta) < 1e-12:
        return float("nan")
    b = tan_theta / (1.0 - tan_theta)
    if abs(b) < 1e-12 or abs(1.0 + b) < 1e-12:
        return float("nan")
    delta1 = np.arctan(b / (1.0 + b))
    if abs(1.0 + b * np.sqrt(2.0)) < 1e-12:
        return float("nan")
    delta2 = np.arctan(b * np.sqrt(2.0) / (1.0 + b * np.sqrt(2.0)))

    theta_min = omega_d * (t_min_solar - SOLAR_NOON_H) * 3600.0
    den1_sq = 1.0 + 1.0 / b + 1.0 / (2.0 * b ** 2)
    den2_sq = 2.0 + np.sqrt(2.0) / b + 1.0 / (2.0 * b ** 2)
    if den1_sq <= 0.0 or den2_sq <= 0.0:
        return float("nan")
    harmonic = (
        a1 * (np.cos(theta_min - delta1) - np.cos(theta_max - delta1))
        / np.sqrt(den1_sq)
        + a2 * (np.cos(2.0 * theta_min - delta2)
                - np.cos(2.0 * theta_max - delta2))
        / np.sqrt(den2_sq)
    )
    p = (
        (1.0 - albedo) * solar_constant * transmittance
        / (delta_t * np.sqrt(omega_d)) * abs(harmonic)
    )
    return float(p) if np.isfinite(p) else float("nan")


def liuxue_from_got01_fit(
    albedo: float,
    lat_deg: float,
    lon_deg: float,
    doy: int,
    sunrise_clock: float,
    T0: float,
    Ta: float,
    tm: float,
    ts: float,
    dT: float,
    omega: float,
) -> dict:
    """Converte um ajuste GOT01 em operandos rastreáveis e P de Liu/Xue."""
    extrema = got01_extrema(
        T0=T0, Ta=Ta, tm=tm, ts=ts, dT=dT, omega=omega,
        sunrise=sunrise_clock,
    )
    t_max_solar = float(tm_solar(extrema["t_max"], lon_deg, doy))
    t_min_solar = float(tm_solar(extrema["t_min"], lon_deg, doy))
    p = thermal_inertia_liuxue(
        albedo=albedo,
        delta_t=extrema["delta_t"],
        t_max_solar=t_max_solar,
        t_min_solar=t_min_solar,
        lat_deg=lat_deg,
        doy=doy,
    )
    return {
        "t_min_clock": extrema["t_min"],
        "t_max_clock": extrema["t_max"],
        "t_min_solar": t_min_solar,
        "t_max_solar": t_max_solar,
        "temperature_min_fit": extrema["temperature_min"],
        "temperature_max_fit": extrema["temperature_max"],
        "delta_t_fit": extrema["delta_t"],
        "P_physical": p,
    }


def equation_of_time(doy: int) -> float:
    """Equação do tempo (minutos) pela aproximação de Spencer/Cooper."""
    B = np.radians(360.0 * (np.asarray(doy, dtype=float) - 81.0) / 364.0)
    return 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)


def solar_noon_clock(lon_deg, doy, lon_std: float = -45.0):
    """Hora de RELÓGIO local em que ocorre o meio-dia solar verdadeiro.

    `lon_std` é o meridiano padrão do fuso (−45° para UTC−3). O meio-dia solar
    só coincide com 12 h de relógio sobre o meridiano padrão e no dia em que a
    equação do tempo se anula.
    """
    lon = np.asarray(lon_deg, dtype=float)
    return 12.0 - (4.0 * (lon - lon_std) + equation_of_time(doy)) / 60.0


def solar_hour_to_clock(solar_hour, lon_deg, doy, lon_std: float = -45.0):
    """Converte hora solar local em hora de relógio local."""
    return (
        np.asarray(solar_hour, dtype=float)
        + solar_noon_clock(lon_deg, doy, lon_std)
        - 12.0
    )


def phase_lag(tm, lon_deg=None, doy=None, lon_std: float = -45.0,
              solar_noon: float | None = None):
    """Atraso térmico (horas) entre o pico de LST e o MEIO-DIA SOLAR VERDADEIRO.

    `tm` vem de `fit_got01` em hora de RELÓGIO local (UTC−3 já aplicado). O
    meio-dia solar, porém, depende da longitude e da época do ano: no Paraná
    (48,4° W a 54,7° W) ele cai entre 11,98 h e 12,89 h de relógio. Usar
    `tm - 12` introduz viés de -1 a +54 min (mediana +26 min), quase sempre
    positivo e crescente para oeste,
    o que sobre esta amostra superestima a defasagem mediana em 32%
    (1,36 h contra 0,91 h). Por isso `lon_deg`/`doy` são exigidos.

    P NÃO é afetado por esse referencial: Ta e S1 são amplitudes, invariantes a
    deslocamento temporal (< 0,11% para 26 min). Só tm e a defasagem mudam.
    """
    if solar_noon is None:
        if lon_deg is None or doy is None:
            raise TypeError(
                "phase_lag exige lon_deg e doy (ou solar_noon explícito): "
                "tm-12 assume meio-dia solar às 12 h e enviesa a defasagem."
            )
        solar_noon = solar_noon_clock(lon_deg, doy, lon_std)
    return np.asarray(tm, dtype=float) - solar_noon


def tm_solar(tm, lon_deg, doy, lon_std: float = -45.0):
    """Converte tm de hora de relógio local para HORA SOLAR local."""
    return np.asarray(tm, dtype=float) + (
        4.0 * (np.asarray(lon_deg, dtype=float) - lon_std)
        + equation_of_time(doy)
    ) / 60.0
