"""De onde vem o termo de fase do contraste urbano/entorno.

ln|H| depende dos horários solares da máxima e da mínima ajustadas, além da
latitude e da data, que são comuns aos dois estratos de uma cidade-mês. Para cada
cidade-ano-mês pareada, recalculamos ln|H| trocando apenas a máxima ou apenas a
mínima entre os estratos. A contribuição de cada horário é a média das duas
ordens de troca (decomposição simétrica), de modo que as duas parcelas somam a
diferença total. Também reportamos as diferenças de horário em minutos.

Produto: ``tabelas_physical_v1/tab_phase_timing.csv``, com médias entre cidades
por estação (cada cidade-estação é a média das suas cidades-mês).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from paired_contrasts import SEASON_ORDER, load_analysis_domain, sha256_file
from thermal_inertia import thermal_inertia_liuxue


CELL = ["season", "city_id", "year", "month"]
COLUMNS = ["t_min_solar", "t_max_solar", "lat", "doy"]


def ln_abs_h(t_max, t_min, lat, doy) -> float:
    """ln|H| isolado: albedo 0, ΔT 1, τ 1 e S0 1 deixam P = |H|/√ω."""
    p = thermal_inertia_liuxue(0.0, 1.0, t_max, t_min, lat, int(round(doy)), 1.0, 1.0)
    return float(np.log(p)) if np.isfinite(p) and p > 0 else float("nan")


def split_phase_term(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, row in cells.iterrows():
        lat, doy = row[("lat", "urban")], row[("doy", "urban")]
        u_max, u_min = row[("t_max_solar", "urban")], row[("t_min_solar", "urban")]
        s_max, s_min = row[("t_max_solar", "periurban")], row[("t_min_solar", "periurban")]

        def h(t_max, t_min):
            return ln_abs_h(t_max, t_min, lat, doy)

        total = h(u_max, u_min) - h(s_max, s_min)
        from_max = 0.5 * ((h(u_max, u_min) - h(s_max, u_min)) + (h(u_max, s_min) - h(s_max, s_min)))
        from_min = 0.5 * ((h(u_max, u_min) - h(u_max, s_min)) + (h(s_max, u_min) - h(s_max, s_min)))
        rows.append({
            **dict(zip(CELL, key)),
            "phase_term": total,
            "from_t_max": from_max,
            "from_t_min": from_min,
            "dt_max_min": 60 * (u_max - s_max),
            "dt_min_min": 60 * (u_min - s_min),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dtc", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")

    domain = load_analysis_domain(args.dataset, args.domain_manifest)
    keys = ["city_id", "goes_pixel_id", "year", "month"]
    timing = pd.read_parquet(args.dtc, columns=[*keys, *COLUMNS])
    domain = domain.merge(timing, on=keys, how="left", validate="one_to_one")
    domain = domain.loc[domain["strata"].isin(["urban", "periurban"])]
    cells = (
        domain.groupby([*CELL, "strata"])[COLUMNS].median().unstack("strata").dropna()
    )
    split = split_phase_term(cells)
    order = {s: i for i, s in enumerate(SEASON_ORDER)}
    table = (
        split.groupby(["season", "city_id"]).mean(numeric_only=True)
        .groupby("season").mean()
        .drop(columns=["year", "month"])
        .reset_index()
        .sort_values("season", key=lambda s: s.map(order))
    )
    table["n_cities"] = split.groupby("season")["city_id"].nunique().reindex(table["season"]).to_numpy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "tab_phase_timing.csv"
    table.to_csv(out, index=False, lineterminator="\n")
    if table.empty:
        print(f"[WARN] {out.name}: zero linhas")
    meta = {
        "command": "python " + subprocess.list2cmdline(sys.argv),
        "dataset_sha256": sha256_file(args.dataset),
        "dtc_sha256": sha256_file(args.dtc),
        "domain_manifest_sha256": sha256_file(args.domain_manifest),
        "code_sha256": sha256_file(Path(__file__)),
        "output_sha256": sha256_file(out),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_name(out.name + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
