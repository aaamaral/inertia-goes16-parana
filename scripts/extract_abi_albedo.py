"""Albedo de superfície do ABI (LSA) como CICLO DIURNO MÉDIO MENSAL por pixel GOES.

Espelha a estrutura do goes_lst_hourly do banco — (city_id, goes_pixel_id, year,
month, hour_utc, valor, n_obs) — de modo que o albedo fique alinhado hora a hora
com a LST que alimenta o ajuste de inércia. Para cada pixel × ano × mês × hora-UTC,
grava a média do albedo de céu claro sobre os dias do mês naquela hora. A
consolidação para um albedo mensal único fica para DEPOIS, feita a partir do banco.

Produto: GOES-16 ABI L2 Land Surface Albedo (ABI-L2-LSAF, var `LSA`, banda larga
blue-sky, grade fixa 5424² idêntica à do LST2KMF; o row/col do goes_pixel_id
amostra direto). Verificado no bucket público s3://noaa-goes16 (2021-2025).

Alinhamento: processa exatamente os (ano, mês) presentes em goes_lst_hourly.
Cadência: 1 cena por (dia, hora) — albedo de superfície não muda em 10 min, e a
média mensal por hora já vem de ~dezenas de dias.

Regras de processamento longo (CLAUDE.md):
  * CHECKPOINT por mês (parts em dados/_abi_albedo_parts); SKIP resumível.
  * WARN imediato se um mês sai sem pixel válido.
  * QC do LSA por CAMPO DE BITS do DQF (terra E retrieval presente), não DQF==0
    (ver _scene). Fill values e faixa física (0<LSA<1) filtrados antes da média.

Saída final (--consolidate): BANCO/tematico/goes_abi_albedo_hourly.parquet

Uso:
  python scripts/extract_abi_albedo.py            # extrai os meses faltantes
  python scripts/extract_abi_albedo.py --consolidate
"""
from __future__ import annotations

import os

import argparse
import calendar
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DADOS = BASE / "dados"
BANCO = Path(os.environ.get("INERTIA_BANCO_DIR", "banco"))
LST_HOURLY = BANCO / "tematico" / "goes_lst_hourly.parquet"
PARTS = DADOS / "_abi_albedo_parts"
PARTS.mkdir(exist_ok=True)
OUT_BANCO = BANCO / "tematico" / "goes_abi_albedo_hourly.parquet"

BUCKET, PREFIX = "noaa-goes16", "ABI-L2-LSAF"
DAY_HOURS_UTC = range(10, 22)   # ~07-18 local: Paraná iluminado (albedo só diurno)
N_THREADS = 16
ALB_MIN, ALB_MAX = 0.0, 1.0
_lock = threading.Lock()


def _pixel_meta() -> pd.DataFrame:
    """Metadados por pixel + row/col da grade fixa, ancorados no goes_lst_hourly."""
    lst = pd.read_parquet(LST_HOURLY,
                          columns=["city_id", "goes_pixel_id", "pct_urbano", "pct_periurbano"])
    px = lst.drop_duplicates("goes_pixel_id").reset_index(drop=True)
    rc = px["goes_pixel_id"].str.extract(r"R(\d+)_C(\d+)").astype(int)
    px["row"], px["col"] = rc[0], rc[1]
    return px


def _months() -> list[tuple[int, int]]:
    """(ano, mês) exatamente como em goes_lst_hourly, para alinhar com a LST."""
    ym = pd.read_parquet(LST_HOURLY, columns=["year", "month"]).drop_duplicates()
    return sorted((int(y), int(m)) for y, m in ym.itertuples(index=False))


def _scene(uri, fs, win, roff, coff, hour, acc_sum, acc_cnt, acc_hq, stats):
    import xarray as xr
    import warnings
    warnings.filterwarnings("ignore")
    r0, r1, c0, c1 = win
    try:
        with xr.open_dataset(fs.open(uri), engine="h5netcdf") as ds:
            sub = ds[["LSA", "DQF"]].isel(y=slice(r0, r1 + 1), x=slice(c0, c1 + 1)).load()
        a = sub["LSA"].values[roff, coff].astype("float32")
        # DQF do LSA é um CAMPO DE BITS (não ==0 como no LST):
        #   bit 1  -> 0 terra / 1 água
        #   bits 24 (3-4) -> 0 rotina, 8 backup, 16 degradação graciosa, 24 SEM retrieval
        # Válido = terra E retrieval ocorreu (campo 24 != 24). DQF==0 exigiria
        # rotina+AOD válido+dentro de todas as faixas — quase nunca em mês úmido.
        q = sub["DQF"].values[roff, coff].astype("int16")
        land = (q & 1) == 0
        retrieved = (q & 24) != 24
        routine = (q & 24) == 0            # melhor qualidade (algoritmo de rotina)
        ok = land & retrieved & np.isfinite(a) & (a > ALB_MIN) & (a < ALB_MAX)
        with _lock:
            acc_sum[ok, hour] += a[ok]
            acc_cnt[ok, hour] += 1
            acc_hq[ok & routine, hour] += 1
            stats["ok"] += 1
    except Exception as exc:
        with _lock:
            stats["fail"] += 1
            if stats["fail"] <= 3:
                print(f"    [scene fail] {uri.split('/')[-1]}: {exc}")


def run() -> int:
    import s3fs
    px = _pixel_meta()
    rows, cols = px["row"].to_numpy(), px["col"].to_numpy()
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())
    win = (r0, r1, c0, c1)
    roff, coff = rows - r0, cols - c0
    npx = len(px)
    print(f"[INFO] {npx} pixels | janela rows {r0}-{r1}, cols {c0}-{c1}")

    fs = s3fs.S3FileSystem(anon=True)
    for year, month in _months():
        part = PARTS / f"albedo_{year}_{month:02d}.parquet"
        if part.exists():
            print(f"[SKIP] {part.name}")
            continue
        d0 = pd.Timestamp(year, month, 1).dayofyear
        d1 = d0 + calendar.monthrange(year, month)[1] - 1
        acc_sum = np.zeros((npx, 24), "float64")
        acc_cnt = np.zeros((npx, 24), "int32")
        acc_hq = np.zeros((npx, 24), "int32")
        stats = {"ok": 0, "fail": 0}
        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            for doy in range(d0, d1 + 1):
                for h in DAY_HOURS_UTC:
                    try:
                        fl = sorted(fs.glob(f"{BUCKET}/{PREFIX}/{year}/{doy:03d}/{h:02d}/*.nc"))
                    except Exception:
                        fl = []
                    if fl:  # 1 cena por (dia, hora)
                        ex.submit(_scene, "s3://" + fl[0], fs, win, roff, coff,
                                  h, acc_sum, acc_cnt, acc_hq, stats)
        # emite linhas (pixel × hora) com pelo menos uma observação
        mask = acc_cnt > 0
        if not mask.any():
            print(f"[WARN] {year}-{month:02d}: ZERO pixels válidos "
                  f"({stats['ok']} ok, {stats['fail']} falhas)")
            pd.DataFrame(columns=["city_id", "goes_pixel_id", "year", "month",
                                  "hour_utc", "albedo_mean", "albedo_n_obs"]).to_parquet(part)
            continue
        pix_idx, hr_idx = np.where(mask)
        rec = pd.DataFrame({
            "city_id": px["city_id"].to_numpy()[pix_idx],
            "goes_pixel_id": px["goes_pixel_id"].to_numpy()[pix_idx],
            "year": year, "month": month, "hour_utc": hr_idx.astype("int8"),
            "albedo_mean": (acc_sum[mask] / acc_cnt[mask]).astype("float32"),
            "albedo_n_obs": acc_cnt[mask].astype("int16"),
            "frac_routine": (acc_hq[mask] / acc_cnt[mask]).astype("float32"),
            "pct_urbano": px["pct_urbano"].to_numpy()[pix_idx],
            "pct_periurbano": px["pct_periurbano"].to_numpy()[pix_idx],
        })
        rec.to_parquet(part, index=False)
        print(f"[OK] {year}-{month:02d}: {int(mask.any(axis=1).sum())}/{npx} px, "
              f"{len(rec):,} linhas (pixel×hora) | {stats['fail']} falhas | "
              f"alb mediano={np.nanmedian(rec.albedo_mean):.3f}", flush=True)
    return 0


def consolidate() -> int:
    parts = sorted(p for p in PARTS.glob("albedo_*.parquet"))
    if not parts:
        print("[ERRO] nenhum mês em _abi_albedo_parts.")
        return 1
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.dropna(subset=["albedo_mean"])
    df.to_parquet(OUT_BANCO, index=False)
    print(f"[DONE] {OUT_BANCO}")
    print(f"       {len(df):,} linhas | {df.goes_pixel_id.nunique()} pixels | "
          f"{df[['year','month']].drop_duplicates().shape[0]} meses | "
          f"horas {df.hour_utc.min()}-{df.hour_utc.max()} UTC")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--consolidate", action="store_true")
    a = ap.parse_args()
    raise SystemExit(consolidate() if a.consolidate else run())
