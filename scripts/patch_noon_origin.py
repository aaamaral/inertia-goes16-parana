"""Patch: recalcula P_physical com o tempo contado do meio-dia solar.

A versão v1 de ``thermal_inertia_liuxue`` usava a hora solar desde a
meia-noite dentro dos cossenos de Xue & Cracknell (1995), cuja origem é o
meio-dia solar (Eqs. 6 e 19). O ajuste GOT01 e todos os operandos guardados
(albedo, ΔT, t_max e t_min solares, latitude e dia do ano) não mudam; só P.

Ordem obrigatória (CLAUDE.md, item 5): corrigir os arquivos existentes sem
refazer o ajuste. Para cada arquivo:

1. pula se ``formula_version`` já é a v2;
2. confere que os operandos reproduzem o P v1 guardado pela convenção antiga
   (erro relativo máximo < 1e-9); se não reproduzirem, para sem gravar;
3. grava cópia de segurança ``*_PRE_NOONFIX.bak.parquet`` e o arquivo corrigido.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from physical_inertia_schema import FORMULA_VERSION
from thermal_inertia import SOLAR_NOON_H, thermal_inertia_liuxue

KEYS = ["city_id", "goes_pixel_id", "year", "month"]
OLD_VERSION = "liu2015_eq1_xue1995_eq44_v1"
MAX_REL_ERROR = 1e-9


def recompute(frame: pd.DataFrame, *, legacy: bool = False) -> np.ndarray:
    """P a partir dos operandos guardados; ``legacy`` reproduz a convenção v1."""
    shift = SOLAR_NOON_H if legacy else 0.0     # v1(t) = v2(t + 12 h)
    out = np.full(len(frame), np.nan)
    cols = ["albedo_abi", "delta_t_fit", "t_max_solar", "t_min_solar", "lat", "doy"]
    values = frame[cols].to_numpy(float)
    for i, (albedo, dt, tmax, tmin, lat, doy) in enumerate(values):
        if not np.all(np.isfinite([albedo, dt, tmax, tmin, lat, doy])):
            continue
        out[i] = thermal_inertia_liuxue(albedo=albedo, delta_t=dt, t_max_solar=tmax + shift,
                                        t_min_solar=tmin + shift, lat_deg=lat, doy=int(doy))
    return out


def _check_legacy(stored: pd.Series, legacy: np.ndarray, name: str) -> None:
    s = stored.to_numpy(float)
    both = np.isfinite(s) & np.isfinite(legacy)
    if (np.isfinite(s) != np.isfinite(legacy)).any():
        n = int((np.isfinite(s) != np.isfinite(legacy)).sum())
        raise ValueError(f"{name}: {n} linhas com finitude diferente entre P guardado e recalculado")
    rel = np.abs(legacy[both] - s[both]) / np.abs(s[both])
    worst = float(rel.max()) if rel.size else 0.0
    print(f"[CHECK] {name}: convenção v1 reproduz P guardado em {int(both.sum())} linhas "
          f"(erro relativo máximo {worst:.2e})")
    if worst > MAX_REL_ERROR:
        raise ValueError(f"{name}: operandos não reproduzem P v1 (erro {worst:.2e}); nada gravado")


def _backup(path: Path) -> None:
    bak = path.with_name(path.stem + "_PRE_NOONFIX.bak.parquet")
    if bak.exists():
        print(f"[INFO] backup já existe: {bak.name}")
    else:
        shutil.copy2(path, bak)
        print(f"[OK] backup: {bak.name}")


def patch_dtc(path: Path) -> pd.DataFrame:
    dtc = pd.read_parquet(path)
    if dtc["formula_version"].dropna().eq(FORMULA_VERSION).all():
        print(f"[SKIP] {path.name} já está em {FORMULA_VERSION}")
        return dtc
    _check_legacy(dtc["P_physical"], recompute(dtc, legacy=True), path.name)
    _backup(path)
    dtc["P_physical"] = recompute(dtc)
    dtc["formula_version"] = FORMULA_VERSION
    if dtc["P_physical"].notna().sum() == 0:
        print(f"[WARN] {path.name}: zero pixels válidos")
    dtc.to_parquet(path, index=False)
    print(f"[OK] {path.name}: {int(dtc['P_physical'].notna().sum())} valores de P recalculados")
    return dtc


def patch_dataset(path: Path, dtc: pd.DataFrame) -> pd.DataFrame:
    data = pd.read_parquet(path)
    if data["formula_version"].dropna().eq(FORMULA_VERSION).all():
        print(f"[SKIP] {path.name} já está em {FORMULA_VERSION}")
        return data
    new = dtc[[*KEYS, "P_physical"]].rename(columns={"P_physical": "P_new"})
    merged = data.merge(new, on=KEYS, how="left", validate="one_to_one")
    had_p = merged["P_physical"].notna()
    if merged.loc[had_p, "P_new"].isna().any():
        raise ValueError(f"{path.name}: linhas com P sem correspondente no produto físico")
    if not np.allclose(merged.loc[had_p, "P"], merged.loc[had_p, "P_physical"], rtol=0, atol=0,
                       equal_nan=True):
        raise ValueError(f"{path.name}: coluna P difere de P_physical; nada gravado")
    _backup(path)
    merged["P_physical"] = merged["P_new"]
    merged["P"] = merged["P_new"]
    merged.loc[merged["formula_version"].notna(), "formula_version"] = FORMULA_VERSION
    merged = merged.drop(columns=["P_new"])[data.columns]
    if merged["P"].notna().sum() == 0:
        print(f"[WARN] {path.name}: zero pixels válidos")
    merged.to_parquet(path, index=False)
    print(f"[OK] {path.name}: {int(merged['P'].notna().sum())} valores de P atualizados")
    return merged


def main(argv: list[str] | None = None) -> int:
    base = Path(__file__).resolve().parents[1] / "dados"
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtc", type=Path, default=base / "dtc_pixel_mes_physical_v1.parquet")
    parser.add_argument("--dataset", type=Path, default=base / "dataset_modelagem_physical_v1.parquet")
    args = parser.parse_args(argv)
    dtc = patch_dtc(args.dtc)
    patch_dataset(args.dataset, dtc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
