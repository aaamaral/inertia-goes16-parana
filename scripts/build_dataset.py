"""Constrói os parquets analíticos do artigo Inércia Térmica a partir do banco da tese."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from pathlib import Path

BANCO = Path(os.environ.get("INERTIA_BANCO_DIR", "banco"))
TEM = BANCO / "tematico"
ANOS = [2021, 2022, 2023, 2024]
MIN_N_OBS = 5
MIN_STORE_HOURS = 15   # linhas retidas no parquet (sensibilidade 15/18/21)
MIN_VALID_HOURS = 18   # filtro analítico padrão (aplicado nos notebooks)
MIN_DLST = 2.0
STRATA_THRESHOLD = 70.0
UTC_OFFSET = -3
# limites físicos EXCLUDENTES do albedo; fora disso -> NaN.
# -0.2 é a assinatura de fill do Landsat SR (DN*2.75e-5 - 0.2 com DN=0/nodata).
ALBEDO_MIN, ALBEDO_MAX = 0.0, 1.0

def utc_to_local(hour_utc: int) -> int:
    return (hour_utc + UTC_OFFSET) % 24

def month_to_season(month: int) -> str:
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[month]

def classify_strata(pct_urbano: float, pct_periurbano: float,
                    threshold: float = STRATA_THRESHOLD) -> str:
    if pct_urbano >= threshold:
        return "urban"
    if pct_periurbano >= threshold:
        return "periurban"
    return "mixed"

def compute_ati(albedo: float, dlst: float, min_dlst: float = MIN_DLST) -> float:
    if not np.isfinite(albedo) or not np.isfinite(dlst) or dlst < min_dlst:
        return np.nan
    if albedo <= ALBEDO_MIN or albedo >= ALBEDO_MAX:
        return np.nan   # albedo não físico (p.ex. fill -0.2 do Landsat SR)
    return (1.0 - albedo) / dlst


def mask_impossible_albedo(s: pd.Series) -> pd.Series:
    """Albedo fora do intervalo ABERTO (0, 1) -> NaN.

    O produto Landsat SR codifica nodata como DN=0, que a escala oficial
    (reflectância = DN*2.75e-5 - 0.2) converte em exatamente -0.2. Esses
    valores chegam ao banco como albedo negativo e são fisicamente impossíveis;
    0 e 1 exatos também são tratados como não físicos (limites excludentes).
    """
    return s.where((s > ALBEDO_MIN) & (s < ALBEDO_MAX))


def fill_albedo_climatology(df: pd.DataFrame, col: str,
                            group_keys=("city_id", "month")):
    """Mascara albedo não físico e preenche pela climatologia dos VÁLIDOS.

    A máscara é aplicada ANTES da média climatológica — do contrário os -0.2
    contaminariam o preenchimento das próprias cidades afetadas.
    Retorna (valores_preenchidos, fonte, n_mascarados), com fonte em
    {"obs", "clim", "na"}.
    """
    raw = df[col]
    valid = mask_impossible_albedo(raw)
    n_masked = int(raw.notna().sum() - valid.notna().sum())
    clim = valid.groupby([df[k] for k in group_keys]).transform("mean")
    filled = valid.fillna(clim)
    fonte = np.where(valid.notna(), "obs",
                     np.where(filled.notna(), "clim", "na"))
    return filled, fonte, n_masked


def compose_albedo(strata, pct_urbano, albedo_urb, albedo_solo):
    """Albedo do pixel: urbano puro em strata 'urban'; composto caso contrário.

    composto = albedo_urb*(pct_urbano/100) + albedo_solo*(1 - pct_urbano/100);
    sem albedo de solo válido, recai no albedo urbano.
    """
    composto = (albedo_urb * (pct_urbano / 100.0)
                + albedo_solo * (1.0 - pct_urbano / 100.0))
    return pd.Series(np.where(np.asarray(strata) == "urban", albedo_urb,
                              np.where(pd.notna(albedo_solo), composto, albedo_urb)),
                     index=getattr(albedo_urb, "index", None))

def diurnal_metrics(df: pd.DataFrame, min_n_obs: int = MIN_N_OBS) -> dict:
    """Métricas do ciclo diurno de um pixel×ano×mês. df: hour_utc, lst_mean, lst_n_obs."""
    d = df[(df["lst_n_obs"] >= min_n_obs) & df["lst_mean"].notna()].copy()
    d["hour_local"] = d["hour_utc"].astype(int).map(utc_to_local)
    d = (d.sort_values("hour_local")
           .drop_duplicates("hour_local")
           .reset_index(drop=True))
    out = {k: np.nan for k in ("lst_min", "lst_max", "dlst", "heat_rate",
                               "cool_rate", "peak_hour_local")}
    out["n_valid_hours"] = int(len(d))
    if len(d) < MIN_STORE_HOURS:
        return out
    t = d["lst_mean"].to_numpy()
    h = d["hour_local"].to_numpy()
    i_max = int(np.argmax(t))
    # nota: janela de resfriamento NÃO faz wrap além de 23h local — adequado
    # para picos típicos 12–16h; pico >19h dá janela truncada (ou NaN se <2 pontos).
    out["lst_min"], out["lst_max"] = float(t.min()), float(t.max())
    out["dlst"] = out["lst_max"] - out["lst_min"]
    out["peak_hour_local"] = float(h[i_max])
    # mínimo matinal: menor T nas horas locais 0..hora_do_pico
    morning = d[d["hour_local"] <= h[i_max]]
    if len(morning) >= 2:
        i_min_m = morning["lst_mean"].idxmin()
        seg = d.loc[i_min_m:d.index[i_max]]
        if len(seg) >= 2:
            dt = np.diff(seg["lst_mean"].to_numpy())
            dh = np.diff(seg["hour_local"].to_numpy())
            rates = dt / np.where(dh == 0, np.nan, dh)
            if np.isfinite(rates).any():
                out["heat_rate"] = float(np.nanmax(rates))
    # resfriamento: 4 horas locais após o pico (sem wrap — ver nota acima)
    after = d[(d["hour_local"] > h[i_max]) & (d["hour_local"] <= h[i_max] + 4)]
    if len(after) >= 2:
        seg = pd.concat([d.iloc[[i_max]], after])
        dt = np.diff(seg["lst_mean"].to_numpy())
        dh = np.diff(seg["hour_local"].to_numpy())
        rates = dt / np.where(dh == 0, np.nan, dh)
        if np.isfinite(rates).any():
            out["cool_rate"] = float(np.nanmean(rates))
    return out

# ============================================================================
# I/O — construção dos parquets analíticos (Tarefa 2)
# ============================================================================
import time
import unicodedata
from datetime import date

from thermal_inertia import (clear_sky_irradiance, first_harmonic_amplitude,
                             fit_got01, phase_lag, sunrise_sunset_hours,
                             solar_hour_to_clock, thermal_inertia, tm_solar)

ATI_SCHEMA = ["city_id", "goes_pixel_id", "year", "month", "season",
              "n_valid_hours", "lst_min", "lst_max", "dlst", "heat_rate",
              "cool_rate", "peak_hour_local", "albedo", "albedo_fonte", "ati",
              "pct_urbano", "pct_periurbano", "strata"]
MODEL_EXTRA = ["frac_urbano", "frac_floresta", "frac_agropecuaria", "frac_agua",
               "frac_natural", "frac_outros", "cohesion_urbano",
               "cohesion_floresta", "cohesion_agropecuaria",
               "pct_argilosa", "pct_arenosa_media", "optram",
               "agri_pland_solo_nu", "agri_pland_palhada",
               "agri_pland_emergencia", "agri_pland_desenvolvimento",
               "agri_pland_maturacao"]
DTC_SCHEMA = ["city_id", "goes_pixel_id", "year", "month", "season", "strata",
              "pct_urbano", "pct_periurbano", "n_valid_hours", "lat", "lon",
              "doy", "sunrise", "sunset", "omega", "S1", "albedo", "T0", "Ta",
              "tm", "tm_solar", "ts", "dT", "k", "dtc_r2", "dtc_rmse",
              "converged", "P", "phase_lag"]
# colunas do DTC anexadas ao dataset de modelagem (ATI permanece p/ comparação)
DTC_MODEL_COLS = ["P", "phase_lag", "k", "Ta", "tm", "tm_solar", "dtc_r2",
                  "converged"]
MODEL_SCHEMA = ATI_SCHEMA + MODEL_EXTRA + DTC_MODEL_COLS

# faixa fisicamente plausível de inércia térmica (J m-2 K-1 s-1/2)
P_MIN_FISICO, P_MAX_FISICO = 100.0, 20000.0

_QC_ROWS: list[tuple[str, float]] = []


def monthly_solar_geometry(
    lat_deg: float, lon_deg: float, year: int, month: int
) -> dict:
    """Geometria do dia 15, com nascer/pôr nos referenciais solar e civil."""
    doy = date(int(year), int(month), 15).timetuple().tm_yday
    sunrise_solar, sunset_solar = sunrise_sunset_hours(lat_deg, doy)
    sunrise_clock = float(
        solar_hour_to_clock(sunrise_solar, lon_deg, doy)
    )
    sunset_clock = float(
        solar_hour_to_clock(sunset_solar, lon_deg, doy)
    )
    s1 = first_harmonic_amplitude(
        clear_sky_irradiance(lat_deg, doy, np.arange(24.0))
    )
    return {
        "doy": int(doy),
        "sunrise_solar": float(sunrise_solar),
        "sunset_solar": float(sunset_solar),
        "sunrise_clock": sunrise_clock,
        "sunset_clock": sunset_clock,
        "day_length": float(sunset_solar - sunrise_solar),
        "S1": float(s1),
    }


def _parquet_has_cols(path: Path, cols: list[str]) -> bool:
    import pyarrow.parquet as pq
    try:
        return set(cols).issubset(pq.ParquetFile(path).schema_arrow.names)
    except Exception:
        return False


def _norm_txt(s) -> str:
    return (unicodedata.normalize("NFKD", str(s))
            .encode("ascii", "ignore").decode().lower().strip())


def _log_albedo_qc(tag: str, n_masked: int, fonte, n_raw: int) -> None:
    f = pd.Series(fonte)
    n_obs, n_clim, n_na = (int((f == "obs").sum()), int((f == "clim").sum()),
                           int((f == "na").sum()))
    print(f"[QC] {tag}: {n_masked} de {n_raw} valores brutos mascarados "
          f"(albedo fora de ({ALBEDO_MIN}, {ALBEDO_MAX})) | "
          f"{n_obs} obs | {n_clim} preenchidos por climatologia | {n_na} ainda NaN")
    _QC_ROWS.append((f"albedo_{tag}_mascarados", n_masked))
    _QC_ROWS.append((f"albedo_{tag}_obs", n_obs))
    _QC_ROWS.append((f"albedo_{tag}_clim", n_clim))
    _QC_ROWS.append((f"albedo_{tag}_nan", n_na))


def _load_albedo() -> pd.DataFrame:
    """Albedo urbano municipal 2021-2024; não físico mascarado, lacunas por climatologia."""
    alb = pd.read_parquet(TEM / "albedo_urban_monthly.parquet")
    alb = alb[alb["year"].isin(ANOS)][["city_id", "year", "month", "albedo_medio"]]
    full = pd.MultiIndex.from_product(
        [alb["city_id"].unique(), ANOS, range(1, 13)],
        names=["city_id", "year", "month"]).to_frame(index=False)
    alb = full.merge(alb, on=["city_id", "year", "month"], how="left")
    n_raw = int(alb["albedo_medio"].notna().sum())
    filled, fonte, n_masked = fill_albedo_climatology(alb, "albedo_medio")
    alb["albedo_urb"], alb["albedo_fonte"] = filled, fonte
    _log_albedo_qc("urbano", n_masked, fonte, n_raw)
    return alb[["city_id", "year", "month", "albedo_urb", "albedo_fonte"]]


def _load_albedo_solo_nu() -> pd.DataFrame:
    """Albedo de solo nu agrícola (soil_code=='geral'); não físico mascarado ANTES
    da climatologia — o fill -0.2 do Landsat SR contaminava a média mensal."""
    alb = pd.read_parquet(TEM / "agri_albedo_solo_nu_monthly.parquet")
    alb = alb[(alb["year"].isin(ANOS)) & (alb["soil_code"] == "geral")]
    alb = alb[["city_id", "year", "month", "albedo_medio_solo_nu"]]
    full = pd.MultiIndex.from_product(
        [alb["city_id"].unique(), ANOS, range(1, 13)],
        names=["city_id", "year", "month"]).to_frame(index=False)
    alb = full.merge(alb, on=["city_id", "year", "month"], how="left")
    n_raw = int(alb["albedo_medio_solo_nu"].notna().sum())
    filled, fonte, n_masked = fill_albedo_climatology(alb, "albedo_medio_solo_nu")
    alb["albedo_solo"] = filled
    _log_albedo_qc("solo_nu", n_masked, fonte, n_raw)
    return alb[["city_id", "year", "month", "albedo_solo"]]


def build_ati_table(out_path: Path) -> pd.DataFrame:
    if out_path.exists() and _parquet_has_cols(out_path, ATI_SCHEMA):
        print(f"[SKIP] {out_path.name} já existe com as colunas obrigatórias — não reprocessado.")
        return pd.read_parquet(out_path)
    t0 = time.time()
    # Leitura ano a ano com filtro no leitor: o parquet completo (5,6 mi linhas,
    # dtypes nullable) não cabe na RAM disponível desta máquina.
    keys = ["city_id", "goes_pixel_id", "year", "month"]
    cols = keys + ["hour_utc", "lst_mean", "lst_n_obs", "pct_urbano", "pct_periurbano"]
    recs = []
    n0 = 0
    n_fora_total = 0
    for ano in ANOS:
        lst = pd.read_parquet(TEM / "goes_lst_hourly.parquet", columns=cols,
                              filters=[("year", "==", ano)])
        n0 += len(lst)
        fisico = lst["lst_mean"].between(0.0, 70.0)
        n_fora_total += int((~fisico).sum())
        lst = lst[fisico]
        n_grupos_ano = 0
        for key, g in lst.groupby(keys, sort=False):
            rec = dict(zip(keys, key))
            rec.update(diurnal_metrics(g))
            rec["pct_urbano"] = float(g["pct_urbano"].iloc[0])
            rec["pct_periurbano"] = float(g["pct_periurbano"].iloc[0])
            recs.append(rec)
            n_grupos_ano += 1
        del lst
        print(f"  ... {ano}: {n_grupos_ano} grupos pixel×mês ({time.time() - t0:.0f}s)", flush=True)
    if n_fora_total:
        print(f"[QC] {n_fora_total} de {n0} linhas horárias fora de [0, 70] °C "
              f"(fill values/não físicas) removidas.")
    pre = pd.DataFrame(recs)
    pre["season"] = pre["month"].map(month_to_season)
    pre["strata"] = [classify_strata(u, p)
                     for u, p in zip(pre["pct_urbano"], pre["pct_periurbano"])]

    excl = pre["n_valid_hours"] < MIN_STORE_HOURS
    marg = pre["n_valid_hours"].between(MIN_STORE_HOURS, MIN_VALID_HOURS - 1)
    print(f"[QC] grupos pixel×mês: {len(pre)} | excluídos (<{MIN_STORE_HOURS}h): "
          f"{int(excl.sum())} | marginais ({MIN_STORE_HOURS}-{MIN_VALID_HOURS - 1}h): {int(marg.sum())}")
    _QC_ROWS.append(("ati_grupos_totais", len(pre)))
    _QC_ROWS.append(("ati_excluidos_lt15h", int(excl.sum())))
    _QC_ROWS.append(("ati_marginais_15_17h", int(marg.sum())))
    for s, grp in pre.groupby("strata"):
        _QC_ROWS.append((f"excl_pct_strata_{s}",
                         round(100 * (grp["n_valid_hours"] < MIN_STORE_HOURS).mean(), 2)))
    for s, grp in pre.groupby("season"):
        _QC_ROWS.append((f"excl_pct_season_{s}",
                         round(100 * (grp["n_valid_hours"] < MIN_STORE_HOURS).mean(), 2)))

    ati = pre[~excl].copy()
    ati = ati.merge(_load_albedo(), on=["city_id", "year", "month"], how="left")
    ati = ati.merge(_load_albedo_solo_nu(), on=["city_id", "year", "month"], how="left")
    ati["albedo"] = compose_albedo(ati["strata"], ati["pct_urbano"],
                                   ati["albedo_urb"], ati["albedo_solo"])
    ati["ati"] = [compute_ati(a, d) for a, d in zip(ati["albedo"], ati["dlst"])]
    n_nan_ati = int(ati["ati"].isna().sum())
    print(f"[QC] ATI NaN: {n_nan_ati} de {len(ati)} linhas retidas.")
    _QC_ROWS.append(("ati_nan", n_nan_ati))

    ati = ati[ATI_SCHEMA]
    if ati.empty:
        print(f"[WARN] {out_path.name}: zero linhas")
    ati.to_parquet(out_path, index=False)
    print(f"[OK] {out_path.name}: {len(ati)} linhas em {time.time() - t0:.0f}s.")
    return ati


def _city_lat_map() -> dict:
    """city_id -> latitude do centroide (cities_master já traz centroid_lat)."""
    cm = pd.read_parquet(BANCO / "base" / "cities_master.parquet",
                         columns=["city_id", "centroid_lat"])
    return dict(zip(cm["city_id"], cm["centroid_lat"].astype(float)))


def _city_lon_map() -> dict:
    """city_id -> longitude do centroide.

    Necessária para o MEIO-DIA SOLAR VERDADEIRO: a hora local é de relógio
    (UTC−3, meridiano padrão −45°), mas o Paraná vai de −48,4° a −54,7°, de modo
    que o meio-dia solar cai entre 11,98 h e 12,89 h de relógio. Ver `phase_lag`
    em thermal_inertia.py.
    """
    cm = pd.read_parquet(BANCO / "base" / "cities_master.parquet",
                         columns=["city_id", "centroid_lon"])
    return dict(zip(cm["city_id"], cm["centroid_lon"].astype(float)))


def build_dtc_table(out_path: Path, ati_path: Path) -> pd.DataFrame:
    """Inércia térmica física via ajuste do DTC GOT01 ao ciclo horário de LST.

    Para cada pixel×ano×mês ajusta GOT01 (ancorado no nascer do sol) e combina a
    amplitude Ta com S1 (1a harmônica da irradiância de céu claro):
    P = (1-albedo)*S1/(Ta*sqrt(omega_d)). Albedo/season/strata/pct_* são
    REUTILIZADOS de ati_pixel_mes.parquet — não recomputados.
    """
    if out_path.exists() and _parquet_has_cols(out_path, DTC_SCHEMA):
        print(f"[SKIP] {out_path.name} já existe com as colunas obrigatórias — não reprocessado.")
        return pd.read_parquet(out_path)
    t0 = time.time()
    lat_map = _city_lat_map()
    lon_map = _city_lon_map()
    keys = ["city_id", "goes_pixel_id", "year", "month"]
    cols = keys + ["hour_utc", "lst_mean", "lst_n_obs"]
    # cache por (city_id, month): geometria solar não depende do pixel
    geo_cache: dict = {}
    recs = []
    n_skip_horas = 0
    n_skip_sem_lat = 0
    n_fora_total = 0
    n0 = 0
    for ano in ANOS:
        # leitura ano a ano com filtro no leitor: o parquet completo
        # (5,6 mi linhas) não cabe na RAM desta máquina.
        lst = pd.read_parquet(TEM / "goes_lst_hourly.parquet", columns=cols,
                              filters=[("year", "==", ano)])
        n0 += len(lst)
        fisico = lst["lst_mean"].between(0.0, 70.0)   # CLAUDE.md regra 6
        n_fora_total += int((~fisico).sum())
        lst = lst[fisico]
        n_grupos_ano = 0
        for key, g in lst.groupby(keys, sort=False):
            cid, pid, yr, mth = key
            d = g[(g["lst_n_obs"] >= MIN_N_OBS) & g["lst_mean"].notna()]
            d = (d.assign(hour_local=d["hour_utc"].astype(int).map(utc_to_local))
                  .sort_values("hour_local").drop_duplicates("hour_local"))
            if len(d) < MIN_STORE_HOURS:
                n_skip_horas += 1
                continue
            lat = lat_map.get(cid)
            if lat is None or not np.isfinite(lat):
                n_skip_sem_lat += 1
                continue
            lon = lon_map.get(cid)
            if lon is None or not np.isfinite(lon):
                n_skip_sem_lat += 1
                continue
            ck = (cid, int(yr), int(mth))
            if ck not in geo_cache:
                geo_cache[ck] = monthly_solar_geometry(
                    lat, lon, int(yr), int(mth)
                )
            geo = geo_cache[ck]
            doy = geo["doy"]
            sr, ss = geo["sunrise_clock"], geo["sunset_clock"]
            omega, s1 = geo["day_length"], geo["S1"]
            fit = fit_got01(d["hour_local"].to_numpy(float),
                            d["lst_mean"].to_numpy(float),
                            omega=omega, sunrise=sr)
            rec = dict(zip(keys, key))
            rec.update(n_valid_hours=int(len(d)), lat=float(lat), doy=int(doy),
                       sunrise=float(sr), sunset=float(ss), omega=float(omega),
                       S1=float(s1), T0=fit["T0"], Ta=fit["Ta"], tm=fit["tm"],
                       ts=fit["ts"], dT=fit["dT"], k=fit["k"],
                       dtc_r2=fit["r2"], dtc_rmse=fit["rmse"],
                       converged=bool(fit["converged"]),
                       lon=float(lon),
                       tm_solar=float(tm_solar(fit["tm"], lon, doy)),
                       phase_lag=float(phase_lag(fit["tm"],
                                                 lon_deg=lon,
                                                 doy=doy)))
            recs.append(rec)
            n_grupos_ano += 1
        del lst
        print(f"  ... {ano}: {n_grupos_ano} grupos DTC ajustados ({time.time() - t0:.0f}s)",
              flush=True)
    if n_fora_total:
        print(f"[QC] {n_fora_total} de {n0} linhas horárias fora de [0, 70] °C "
              f"(fill values/não físicas) removidas.")

    dtc = pd.DataFrame(recs)
    if dtc.empty:
        print(f"[WARN] {out_path.name}: zero grupos ajustados")
        dtc = pd.DataFrame(columns=DTC_SCHEMA)
        dtc.to_parquet(out_path, index=False)
        return dtc

    # albedo/season/strata/pct_* reaproveitados do ati_pixel_mes
    meta = pd.read_parquet(ati_path, columns=keys + ["season", "strata",
                                                     "pct_urbano", "pct_periurbano",
                                                     "albedo"])
    dtc = dtc.merge(meta, on=keys, how="left", validate="m:1")
    n_sem_albedo = int(dtc["albedo"].isna().sum())
    if n_sem_albedo:
        print(f"[QC] {n_sem_albedo} grupos sem albedo em {Path(ati_path).name} "
              f"(P será NaN).")
    dtc["P"] = [thermal_inertia(a, ta, s1)
                for a, ta, s1 in zip(dtc["albedo"], dtc["Ta"], dtc["S1"])]

    # ---- QC -------------------------------------------------------------
    n = len(dtc)
    n_conv = int(dtc["converged"].sum())
    n_naoconv = n - n_conv
    ok = dtc[dtc["converged"]]
    print(f"[QC] DTC grupos ajustados: {n} | skip (<{MIN_STORE_HOURS}h): {n_skip_horas} "
          f"| skip (sem latitude): {n_skip_sem_lat} | não convergidos: {n_naoconv}")
    _QC_ROWS.append(("dtc_grupos_total", n))
    _QC_ROWS.append(("dtc_skip_lt15h", n_skip_horas))
    _QC_ROWS.append(("dtc_skip_sem_lat", n_skip_sem_lat))
    _QC_ROWS.append(("dtc_nao_convergidos", n_naoconv))
    _QC_ROWS.append(("dtc_sem_albedo", n_sem_albedo))
    if len(ok):
        pct_r2 = 100.0 * float((ok["dtc_r2"] > 0.95).mean())
        print(f"[QC] r2 > 0.95: {pct_r2:.1f}% dos convergidos")
        _QC_ROWS.append(("dtc_pct_r2_gt_095", round(pct_r2, 2)))
        for nome, col in (("r2", "dtc_r2"), ("rmse", "dtc_rmse"), ("k", "k"),
                          ("Ta", "Ta"), ("tm", "tm"), ("P", "P")):
            s = ok[col].dropna()
            if s.empty:
                continue
            q1, med, q3 = (float(s.quantile(0.25)), float(s.median()),
                           float(s.quantile(0.75)))
            print(f"      {nome}: mediana={med:.3f} IQR=[{q1:.3f}, {q3:.3f}]")
            _QC_ROWS.append((f"dtc_{nome}_mediana", round(med, 4)))
            _QC_ROWS.append((f"dtc_{nome}_q1", round(q1, 4)))
            _QC_ROWS.append((f"dtc_{nome}_q3", round(q3, 4)))
        p = ok["P"].dropna()
        n_unphys = int(((p < P_MIN_FISICO) | (p > P_MAX_FISICO)).sum())
        pct_unphys = 100.0 * n_unphys / len(p) if len(p) else 0.0
        print(f"[QC] P fora de [{P_MIN_FISICO:.0f}, {P_MAX_FISICO:.0f}] "
              f"J m-2 K-1 s-1/2: {n_unphys} ({pct_unphys:.2f}%)")
        _QC_ROWS.append(("dtc_P_nao_fisico_n", n_unphys))
        _QC_ROWS.append(("dtc_P_nao_fisico_pct", round(pct_unphys, 3)))
        if pct_unphys > 5:
            print("=" * 70)
            print(f"[ATENÇÃO] {pct_unphys:.1f}% dos P fora da faixa física — revisar.")
            print("=" * 70)

    dtc = dtc[DTC_SCHEMA]
    if dtc.empty:
        print(f"[WARN] {out_path.name}: zero linhas")
    dtc.to_parquet(out_path, index=False)
    print(f"[OK] {out_path.name}: {len(dtc)} linhas em {time.time() - t0:.0f}s.")
    return dtc


def build_modeling_table(out_path: Path, ati_path: Path, dtc_path: Path) -> pd.DataFrame:
    if out_path.exists() and _parquet_has_cols(out_path, MODEL_SCHEMA):
        print(f"[SKIP] {out_path.name} já existe com as colunas obrigatórias — não reprocessado.")
        return pd.read_parquet(out_path)
    df = pd.read_parquet(ati_path)

    # --- LULC: frações por grupo (ano-a-ano) -------------------------------
    lulc = pd.read_parquet(TEM / "goes_pixel_lulc.parquet")
    lulc = lulc[lulc["year"].isin(ANOS)]
    cat = pd.read_parquet(BANCO / "base" / "lulc_classes.parquet")
    lv1 = {"floresta": "floresta", "agropecuaria": "agropecuaria", "agua": "agua",
           "formacao natural": "natural", "area nao vegetada": "outros"}
    code2grp = {int(c): lv1.get(_norm_txt(l), "outros")
                for c, l in zip(cat["lulc_code"], cat["lulc_level1"])}
    code2grp[24] = "urbano"
    lulc["grp"] = lulc["lulc_code"].astype(int).map(code2grp).fillna("outros")
    kpy = ["city_id", "goes_pixel_id", "year"]
    fr = lulc.pivot_table(index=kpy, columns="grp", values="pct_lulc",
                          aggfunc="sum", fill_value=0.0).reset_index()
    for g in ("urbano", "floresta", "agropecuaria", "agua", "natural", "outros"):
        if g not in fr.columns:
            fr[g] = 0.0
        fr = fr.rename(columns={g: f"frac_{g}"})
    # cohesion média ponderada por pct_lulc (urbano, floresta, agropecuária)
    sub = lulc[lulc["grp"].isin(["urbano", "floresta", "agropecuaria"])].copy()
    sub = sub[sub["cohesion"].notna() & sub["pct_lulc"].notna() & (sub["pct_lulc"] > 0)]
    sub["cw"] = sub["cohesion"] * sub["pct_lulc"]
    coh = sub.groupby(kpy + ["grp"])[["cw", "pct_lulc"]].sum()
    coh = (coh["cw"] / coh["pct_lulc"]).unstack("grp")
    coh.columns = [f"cohesion_{c}" for c in coh.columns]
    coh = coh.reset_index()
    for g in ("urbano", "floresta", "agropecuaria"):
        if f"cohesion_{g}" not in coh.columns:
            coh[f"cohesion_{g}"] = np.nan
    # Join por ano mais próximo disponível: a cobertura LULC é incompleta em
    # alguns anos (2021 sobretudo); pixel×ano sem LULC usa o ano vizinho mais
    # próximo (empate → ano anterior). Pixels sem LULC em ano algum ficam NaN.
    avail = fr[["city_id", "goes_pixel_id", "year"]].rename(columns={"year": "lulc_year"})
    needed = df[kpy].drop_duplicates()
    cand = needed.merge(avail, on=["city_id", "goes_pixel_id"], how="left")
    cand["lulc_dist"] = (cand["year"] - cand["lulc_year"]).abs()
    cand = (cand.sort_values(["city_id", "goes_pixel_id", "year",
                              "lulc_dist", "lulc_year"])
                .drop_duplicates(kpy, keep="first"))
    df = df.merge(cand[kpy + ["lulc_year", "lulc_dist"]], on=kpy, how="left")
    fr_l = fr.rename(columns={"year": "lulc_year"})
    fr_l["lulc_year"] = fr_l["lulc_year"].astype("float64")
    coh_l = coh.rename(columns={"year": "lulc_year"})
    coh_l["lulc_year"] = coh_l["lulc_year"].astype("float64")
    df = (df.merge(fr_l, on=["city_id", "goes_pixel_id", "lulc_year"], how="left")
            .merge(coh_l, on=["city_id", "goes_pixel_id", "lulc_year"], how="left"))
    direto = int((df["lulc_dist"] == 0).sum())
    preench = df["lulc_dist"].notna() & (df["lulc_dist"] > 0)
    sem_lulc = int(df["lulc_dist"].isna().sum())
    print(f"[QC] LULC: {direto} linhas com ano exato | {int(preench.sum())} preenchidas "
          f"com ano vizinho | {sem_lulc} sem LULC em nenhum ano (frac_*/cohesion_* = NaN).")
    _QC_ROWS.append(("model_lulc_ano_exato", direto))
    _QC_ROWS.append(("model_lulc_preench_outro_ano", int(preench.sum())))
    for dst, n in df.loc[preench, "lulc_dist"].value_counts().sort_index().items():
        print(f"      distância {int(dst)} ano(s): {int(n)} linhas")
        _QC_ROWS.append((f"model_lulc_preench_dist_{int(dst)}", int(n)))
    _QC_ROWS.append(("model_linhas_sem_lulc", sem_lulc))
    df = df.drop(columns=["lulc_year", "lulc_dist"])

    # --- Solos (atemporal): textura via join normalizado com soil_types ----
    solos = pd.read_parquet(TEM / "goes_pixel_solos.parquet")
    st = pd.read_parquet(BANCO / "base" / "soil_types.parquet")
    st = st[st["texture_class"].notna()].copy()
    st["name_norm"] = st["soil_name"].map(_norm_txt)
    modal = st.groupby("name_norm")["texture_class"].agg(
        lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
    solos["name_norm"] = solos["soil_code"].map(_norm_txt)  # soil_code contém NOMES
    solos["tex_norm"] = solos["name_norm"].map(modal).map(
        lambda t: _norm_txt(t) if pd.notna(t) else np.nan)
    massa_total = solos["pct_solo"].sum()
    massa_sem_tex = solos.loc[solos["tex_norm"].isna(), "pct_solo"].sum()
    pct_sem_tex = 100.0 * massa_sem_tex / massa_total if massa_total else 0.0
    print(f"[QC] textura de solo não mapeada: {pct_sem_tex:.1f}% da massa total de pct_solo.")
    _QC_ROWS.append(("solo_pct_massa_sem_textura", round(pct_sem_tex, 2)))
    if pct_sem_tex > 20:
        print("=" * 70)
        print(f"[ATENÇÃO] {pct_sem_tex:.1f}% da massa de pct_solo SEM textura mapeada (> 20%).")
        print("=" * 70)
    solos["p_arg"] = solos["pct_solo"] * solos["tex_norm"].str.contains("argilosa", na=False)
    solos["p_are"] = solos["pct_solo"] * solos["tex_norm"].str.contains("arenosa|media", na=False, regex=True)
    spx = (solos.groupby(["city_id", "goes_pixel_id"], as_index=False)[["p_arg", "p_are"]]
           .sum().rename(columns={"p_arg": "pct_argilosa", "p_are": "pct_arenosa_media"}))
    df = df.merge(spx, on=["city_id", "goes_pixel_id"], how="left")
    df[["pct_argilosa", "pct_arenosa_media"]] = df[["pct_argilosa", "pct_arenosa_media"]].fillna(0.0)

    # --- OPTRAM: média ponderada por pixel_count entre agri_states ---------
    kpym = ["city_id", "goes_pixel_id", "year", "month"]
    opt = pd.read_parquet(TEM / "goes_pixel_optram_monthly.parquet")
    opt = opt[opt["year"].isin(ANOS)]
    opt = opt[opt["optram_mean"].notna() & (opt["pixel_count"] > 0)].copy()
    opt["ow"] = opt["optram_mean"] * opt["pixel_count"]
    og = opt.groupby(kpym, as_index=False)[["ow", "pixel_count"]].sum()
    og["optram"] = og["ow"] / og["pixel_count"]
    df = df.merge(og[kpym + ["optram"]], on=kpym, how="left")

    # --- Agri: pland por agri_state -----------------------------------------
    agri = pd.read_parquet(TEM / "goes_pixel_agri_monthly.parquet")
    agri = agri[agri["year"].isin(ANOS)]
    ap = agri.pivot_table(index=kpym, columns="agri_state", values="pland",
                          aggfunc="mean").reset_index()
    # Mapa EXPLÍCITO classe-de-origem -> coluna de saída. O nome da classe na
    # fonte é "desenvolvimento_vegetativo"; usar "desenvolvimento" fazia o
    # lookup falhar, criava a coluna toda NaN e o fillna(0.0) a zerava em
    # silêncio — o estágio DOMINANTE (pland mediano 55,6) entrava como zero.
    ESTADOS = {
        "solo_nu": "agri_pland_solo_nu",
        "palhada": "agri_pland_palhada",
        "emergencia": "agri_pland_emergencia",
        "desenvolvimento_vegetativo": "agri_pland_desenvolvimento",
        "maturacao": "agri_pland_maturacao",
    }
    faltantes = [src for src in ESTADOS if src not in ap.columns]
    if faltantes:
        raise KeyError(
            f"agri_state ausente(s) em goes_pixel_agri_monthly: {faltantes}. "
            f"Classes disponíveis: {sorted(c for c in ap.columns if c not in kpym)}. "
            "Corrija o mapa ESTADOS — não preencha com zero."
        )
    ap = ap.rename(columns=ESTADOS)
    agri_cols = list(ESTADOS.values())
    df = df.merge(ap[kpym + agri_cols], on=kpym, how="left")
    # Zeros aqui significam ausência REAL do estágio no pixel-mês, não falha de
    # lookup: o KeyError acima já garantiu que toda classe esperada existe.
    df[agri_cols] = df[agri_cols].fillna(0.0)
    for c in agri_cols:
        if float(df[c].abs().max()) == 0.0:
            print(f"[WARN] {c}: constante zero em todas as linhas — verifique a fonte.")

    # --- DTC: inércia térmica física (ATI mantida p/ comparação) -----------
    if not Path(dtc_path).exists():
        raise FileNotFoundError(
            f"{dtc_path} não existe — rode build_dtc_table antes de "
            f"build_modeling_table (ati -> dtc -> modelagem).")
    dtc = pd.read_parquet(dtc_path, columns=kpym + DTC_MODEL_COLS)
    df = df.merge(dtc, on=kpym, how="left", validate="m:1")
    n_sem_dtc = int(df["P"].isna().sum())
    print(f"[QC] DTC: {len(df) - n_sem_dtc} linhas com P | {n_sem_dtc} sem P (NaN).")
    _QC_ROWS.append(("model_linhas_sem_P", n_sem_dtc))

    df = df[MODEL_SCHEMA]
    if df.empty:
        print(f"[WARN] {out_path.name}: zero linhas")
    df.to_parquet(out_path, index=False)
    print(f"[OK] {out_path.name}: {len(df)} linhas.")
    return df


def patch_albedo(ati_path: Path, dtc_path: Path) -> tuple:
    """Corrige o albedo contaminado nos parquets EXISTENTES, sem re-processar.

    CLAUDE.md regra 5: patch antes de qualquer re-processamento. O ajuste do DTC
    (T0, Ta, tm, ts, dT, k, dtc_r2, dtc_rmse, converged) NÃO depende do albedo,
    portanto NÃO é refeito e goes_lst_hourly NÃO é relido. Apenas a coluna
    `albedo` (e o que dela deriva: `ati`, `P`) é recomputada com os loaders
    corrigidos. `phase_lag` depende de tm, da longitude e do dia do ano (meio-dia
    solar verdadeiro) — não do albedo.
    """
    keys = ["city_id", "goes_pixel_id", "year", "month"]
    kcym = ["city_id", "year", "month"]
    print("=" * 70)
    print("PATCH DE ALBEDO — sem re-fit do DTC, sem reler goes_lst_hourly")
    print("=" * 70)

    alb_urb = _load_albedo()
    alb_solo = _load_albedo_solo_nu()

    # ---- ati_pixel_mes ---------------------------------------------------
    ati = pd.read_parquet(ati_path)
    n_neg_antes = int((ati["albedo"] <= 0).sum())
    n_ati_nan_antes = int(ati["ati"].isna().sum())
    ati = ati.drop(columns=["albedo", "albedo_fonte", "ati"])
    ati = (ati.merge(alb_urb, on=kcym, how="left", validate="m:1")
              .merge(alb_solo, on=kcym, how="left", validate="m:1"))
    ati["albedo"] = compose_albedo(ati["strata"], ati["pct_urbano"],
                                   ati["albedo_urb"], ati["albedo_solo"])
    ati["ati"] = [compute_ati(a, d) for a, d in zip(ati["albedo"], ati["dlst"])]
    n_neg_depois = int((ati["albedo"] <= 0).sum())
    n_ati_nan_depois = int(ati["ati"].isna().sum())
    ati = ati[ATI_SCHEMA]
    if ati.empty:
        print(f"[WARN] {Path(ati_path).name}: zero linhas")
    ati.to_parquet(ati_path, index=False)
    print(f"\n[ati_pixel_mes] {len(ati)} linhas")
    print(f"  albedo <= 0 : {n_neg_antes} -> {n_neg_depois}")
    print(f"  ATI NaN     : {n_ati_nan_antes} -> {n_ati_nan_depois} "
          f"(+{n_ati_nan_depois - n_ati_nan_antes} agora corretamente NaN)")
    _QC_ROWS.append(("patch_ati_albedo_neg_antes", n_neg_antes))
    _QC_ROWS.append(("patch_ati_albedo_neg_depois", n_neg_depois))
    _QC_ROWS.append(("patch_ati_nan_antes", n_ati_nan_antes))
    _QC_ROWS.append(("patch_ati_nan_depois", n_ati_nan_depois))

    # ---- dtc_pixel_mes ---------------------------------------------------
    dtc = None
    if Path(dtc_path).exists():
        dtc = pd.read_parquet(dtc_path)
        n_neg_d_antes = int((dtc["albedo"] <= 0).sum())
        n_p_nan_antes = int(dtc["P"].isna().sum())
        med_p_antes = float(dtc["P"].median())
        dtc = dtc.drop(columns=["albedo", "P"])
        dtc = dtc.merge(ati[keys + ["albedo"]], on=keys, how="left", validate="m:1")
        dtc["P"] = [thermal_inertia(a, ta, s1)
                    for a, ta, s1 in zip(dtc["albedo"], dtc["Ta"], dtc["S1"])]
        n_neg_d_depois = int((dtc["albedo"] <= 0).sum())
        n_p_nan_depois = int(dtc["P"].isna().sum())
        med_p_depois = float(dtc["P"].median())
        dtc = dtc[DTC_SCHEMA]
        if dtc.empty:
            print(f"[WARN] {Path(dtc_path).name}: zero linhas")
        dtc.to_parquet(dtc_path, index=False)
        print(f"\n[dtc_pixel_mes] {len(dtc)} linhas (ajuste GOT01 preservado)")
        print(f"  albedo <= 0 : {n_neg_d_antes} -> {n_neg_d_depois}")
        print(f"  P NaN       : {n_p_nan_antes} -> {n_p_nan_depois}")
        print(f"  P mediana   : {med_p_antes:.1f} -> {med_p_depois:.1f}")
        _QC_ROWS.append(("patch_dtc_albedo_neg_antes", n_neg_d_antes))
        _QC_ROWS.append(("patch_dtc_albedo_neg_depois", n_neg_d_depois))
        _QC_ROWS.append(("patch_dtc_P_nan_antes", n_p_nan_antes))
        _QC_ROWS.append(("patch_dtc_P_nan_depois", n_p_nan_depois))
        _QC_ROWS.append(("patch_dtc_P_mediana_depois", round(med_p_depois, 2)))
    else:
        print(f"\n[INFO] {Path(dtc_path).name} ainda não existe — patch só do ATI.")
    return ati, dtc


def _qc_summary(ati: pd.DataFrame, model: pd.DataFrame, csv_path: Path) -> None:
    rows = list(_QC_ROWS)
    # preserva, métrica a métrica, valores de builders pulados pelo re-run guard;
    # métricas recomputadas abaixo (ati_linhas, model_linhas, ...) não entram aqui
    builder_pref = ("ati_grupos", "ati_excluidos", "ati_marginais", "ati_nan",
                    "excl_pct_", "model_lulc_", "model_linhas_sem_lulc", "solo_pct_",
                    "dtc_", "model_linhas_sem_P", "albedo_", "patch_")
    if csv_path.exists():
        novos = {m for m, _ in rows}
        old = pd.read_csv(csv_path)
        keep = old[old["metric"].str.startswith(builder_pref)
                   & ~old["metric"].isin(novos)]
        rows.extend([(m, v) for m, v in zip(keep["metric"], keep["value"])])

    px = ati.drop_duplicates(["city_id", "goes_pixel_id"])
    rows.append(("ati_linhas", len(ati)))
    rows.append(("n_pixels", len(px)))
    rows.append(("n_cidades", ati["city_id"].nunique()))
    d = ati["dlst"]
    rows.append(("dlst_min", round(float(d.min()), 3)))
    rows.append(("dlst_max", round(float(d.max()), 3)))
    rows.append(("pct_dlst_fora_0_40", round(100 * float(((d <= 0) | (d >= 40)).mean()), 3)))
    a = ati["ati"].dropna()
    rows.append(("ati_min", round(float(a.min()), 4)))
    rows.append(("ati_max", round(float(a.max()), 4)))
    rows.append(("pct_ati_fora_0_05", round(100 * float(((a <= 0) | (a > 0.5)).mean()), 3)))
    pk = ati["peak_hour_local"]
    rows.append(("pct_peak_12_16", round(100 * float(pk.between(12, 16).mean()), 2)))
    px_strata = ati.drop_duplicates(["city_id", "goes_pixel_id", "strata"])
    for s in ("urban", "periurban", "mixed"):
        rows.append((f"pixels_strata_{s}", int((px_strata["strata"] == s).sum())))
        rows.append((f"linhas_strata_{s}", int((ati["strata"] == s).sum())))
    rows.append(("model_linhas", len(model)))
    all_nan = [c for c in model.columns if model[c].isna().all()]
    rows.append(("model_colunas_100pct_nan", len(all_nan)))
    if all_nan:
        print(f"[ATENÇÃO] colunas 100% NaN no dataset_modelagem: {all_nan}")
    frac_cols = [c for c in model.columns if c.startswith("frac_")]
    fs = model[frac_cols].sum(axis=1, min_count=1).dropna()  # linhas sem LULC ficam fora
    for nome, val in (("frac_sum_min", fs.min()), ("frac_sum_p5", fs.quantile(0.05)),
                      ("frac_sum_mediana", fs.median()), ("frac_sum_p95", fs.quantile(0.95)),
                      ("frac_sum_max", fs.max())):
        rows.append((nome, round(float(val), 2)))
    rows.append(("pct_frac_sum_95_105", round(100 * float(fs.between(95, 105).mean()), 2)))

    qc = pd.DataFrame(rows, columns=["metric", "value"])
    qc.to_csv(csv_path, index=False)
    print("\n===== RESUMO QC =====")
    for m, v in rows:
        print(f"  {m}: {v}")
    print(f"[OK] QC salvo em {csv_path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Constrói os parquets analíticos (ati -> dtc -> modelagem). "
                    "Etapas já materializadas são puladas pelos re-run guards.")
    ap.add_argument("--dtc", action="store_true",
                    help="constrói apenas dtc_pixel_mes.parquet (exige ati_pixel_mes)")
    ap.add_argument("--patch-albedo", action="store_true",
                    help="corrige o albedo não físico nos parquets existentes "
                         "(sem re-fit do DTC) e reconstrói dataset_modelagem")
    args = ap.parse_args()

    art = Path(__file__).resolve().parents[1]
    dados = art / "dados"
    dados.mkdir(parents=True, exist_ok=True)
    ati_p = dados / "ati_pixel_mes.parquet"
    dtc_p = dados / "dtc_pixel_mes.parquet"

    model_p = dados / "dataset_modelagem.parquet"

    if args.patch_albedo:
        if not ati_p.exists():
            raise SystemExit(f"[ERRO] {ati_p.name} não existe — nada a corrigir.")
        ati, _ = patch_albedo(ati_p, dtc_p)
        # dataset_modelagem deriva do albedo corrigido: remover para o guard não pular.
        # É um merge local barato — não relê dados externos.
        if model_p.exists():
            print(f"\n[INFO] removendo {model_p.name} para reconstrução a partir "
                  f"das tabelas corrigidas.")
            model_p.unlink()
        model = build_modeling_table(model_p, ati_p, dtc_p)
        _qc_summary(ati, model, dados / "qc_exclusoes.csv")
    elif args.dtc:
        if not ati_p.exists():
            raise SystemExit(f"[ERRO] {ati_p.name} não existe — rode sem --dtc primeiro.")
        build_dtc_table(dtc_p, ati_p)
    else:
        ati = build_ati_table(ati_p)
        build_dtc_table(dtc_p, ati_p)
        model = build_modeling_table(model_p, ati_p, dtc_p)
        _qc_summary(ati, model, dados / "qc_exclusoes.csv")
