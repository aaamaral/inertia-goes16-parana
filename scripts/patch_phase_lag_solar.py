"""Patch: recalcula a defasagem térmica pelo MEIO-DIA SOLAR VERDADEIRO.

MOTIVO
------
`phase_lag` era definida como `tm - 12`, o que assume que o meio-dia solar cai
às 12 h de relógio. Isso só vale sobre o meridiano padrão do fuso (-45° para
UTC-3) e no dia em que a equação do tempo se anula. Sobre o Paraná (-48,4° a
-54,7°) o meio-dia solar cai entre 11,98 h e 12,89 h de relógio, de modo que a
definição antiga introduz viés de -1 a +54 min (mediana +26 min), quase sempre
positivo e crescente para oeste. Na amostra deste artigo a defasagem mediana
cai de 1,362 h para 0,908 h
(superestimação de 26 min, 32%).

O QUE ESTE SCRIPT NÃO MEXE
--------------------------
NÃO re-ajusta o DTC e NÃO baixa nada. `tm` já está gravado; a correção é
puramente aritmética sobre colunas existentes. P, Ta, k, r2 e RMSE permanecem
BIT A BIT IDÊNTICOS — Ta e S1 são amplitudes, invariantes a deslocamento
temporal (< 0,11% para 26 min), portanto P não depende desse referencial.

COLUNAS ADICIONADAS/ATUALIZADAS em dtc_pixel_mes.parquet
--------------------------------------------------------
* lon              (nova)  longitude do pixel, da grade fixa do ABI
* solar_noon_clock (nova)  hora de relógio do meio-dia solar verdadeiro
* tm_solar         (nova)  tm convertida para hora solar local
* phase_lag        (SOBRESCRITA) tm - solar_noon_clock

A longitude vem da projeção geoestacionária inversa aplicada ao `goes_pixel_id`
(R{row}_C{col} da grade fixa 2 km) e é CONFERIDA contra a latitude já gravada;
o script aborta se o erro mediano exceder o tolerado.

Uso:  python scripts/patch_phase_lag_solar.py [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thermal_inertia import solar_noon_clock, tm_solar  # noqa: E402

DADOS = Path(__file__).resolve().parent.parent / "dados"
DTC = DADOS / "dtc_pixel_mes.parquet"
MODELAGEM = DADOS / "dataset_modelagem.parquet"

# Grade fixa ABI 2 km (5424x5424): 56 urad/pixel, offset 0,151872 rad.
ABI_SCALE = 5.6e-5
ABI_OFFSET = 0.151872
SAT_LON = -75.0            # longitude do ponto subsatélite do GOES-16
H = 42164160.0             # raio da órbita a partir do centro da Terra (m)
R_EQ = 6378137.0
R_POL = 6356752.31414
LAT_TOL = 0.10             # erro mediano tolerado na conferência (graus)


def abi_rowcol_to_lonlat(row, col):
    """Projeção geoestacionária inversa da grade fixa do ABI -> (lat, lon)."""
    x = -ABI_OFFSET + (np.asarray(col, float) + 0.5) * ABI_SCALE
    y = ABI_OFFSET - (np.asarray(row, float) + 0.5) * ABI_SCALE
    sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    a = sx ** 2 + cx ** 2 * (cy ** 2 + (R_EQ / R_POL) ** 2 * sy ** 2)
    b = -2 * H * cx * cy
    c = H ** 2 - R_EQ ** 2
    rs = (-b - np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    Sx, Sy, Sz = rs * cx * cy, -rs * sx, rs * cx * sy
    lat = np.degrees(np.arctan((R_EQ / R_POL) ** 2 * Sz
                               / np.sqrt((H - Sx) ** 2 + Sy ** 2)))
    lon = np.degrees(np.radians(SAT_LON) - np.arctan(Sy / (H - Sx)))
    return lat, lon


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="calcula e reporta, mas não grava")
    args = ap.parse_args()

    if not DTC.exists():
        print(f"[ERRO] {DTC} não encontrado.")
        return 1

    d = pd.read_parquet(DTC)
    print(f"[INFO] {DTC.name}: {len(d):,} linhas")

    rc = d["goes_pixel_id"].str.extract(r"R(\d+)_C(\d+)").astype(int)
    lat_calc, lon_calc = abi_rowcol_to_lonlat(rc[0], rc[1])

    err = np.abs(lat_calc - d["lat"]).median()
    print(f"[CHECK] erro mediano da latitude reconstruída: {err:.4f}° "
          f"({err * 4:.2f} min de hora solar)")
    if err > LAT_TOL:
        print(f"[ABORT] erro acima da tolerância ({LAT_TOL}°). "
              "Parâmetros da grade podem estar errados — nada foi gravado.")
        return 1

    d["lon"] = lon_calc
    d["solar_noon_clock"] = solar_noon_clock(d["lon"], d["doy"])
    d["tm_solar"] = tm_solar(d["tm"], d["lon"], d["doy"])
    old = d["phase_lag"].copy()
    d["phase_lag"] = d["tm"] - d["solar_noon_clock"]

    delta = (old - d["phase_lag"]).median()
    print(f"[INFO] meio-dia solar: mediana {d['solar_noon_clock'].median():.3f} h "
          f"[{d['solar_noon_clock'].min():.3f}-{d['solar_noon_clock'].max():.3f}]")
    print(f"[INFO] defasagem antes : {old.median():.3f} h")
    print(f"[INFO] defasagem depois: {d['phase_lag'].median():.3f} h "
          f"(-{delta * 60:.0f} min, -{100 * delta / old.median():.1f}%)")

    n_nan = int(d["phase_lag"].isna().sum())
    if n_nan:
        print(f"[WARN] {n_nan} linhas com defasagem NaN após o patch")

    if args.dry_run:
        print("[DRY-RUN] nada foi gravado.")
        return 0

    d.to_parquet(DTC, index=False)
    print(f"[OK] {DTC.name} atualizado.")

    if MODELAGEM.exists():
        m = pd.read_parquet(MODELAGEM)
        keys = ["goes_pixel_id", "year", "month"]
        m = m.drop(columns=[c for c in ("phase_lag", "tm_solar", "lon",
                                        "solar_noon_clock") if c in m.columns])
        m = m.merge(d[keys + ["lon", "solar_noon_clock", "tm_solar", "phase_lag"]],
                    on=keys, how="left")
        if len(m) == 0:
            print("[WARN] dataset_modelagem ficou vazio após o merge — não gravado")
        else:
            m.to_parquet(MODELAGEM, index=False)
            print(f"[OK] {MODELAGEM.name} atualizado ({len(m):,} linhas).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
