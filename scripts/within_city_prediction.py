"""Ablação calendário × biofísica na escala relativa, entre e dentro das cidades.

Resposta à revisão simulada de 2026-12-08: na ablação original, a composição
da paisagem é quase estática por cidade. Ela pode funcionar como "impressão
digital" da cidade, e o ganho sobre o calendário pode refletir diferenças entre
cidades, e não modulação sazonal. Aqui a ablação é refeita em duas versões, com
o mesmo pipeline, a mesma busca de hiperparâmetros, as mesmas validações
(espacial por cidade, temporal deixando um ano de fora), o mesmo BCa por cidade
e o mesmo critério de ``contrast_prediction.py``:

* ``relative_levels``: resposta ln(P_urbano / P_entorno) da cidade-mês, com os
  preditores originais;
* ``relative_within``: transformação "within" (efeitos fixos de cidade). A
  resposta e cada preditor biofísico têm a média da própria cidade subtraída,
  de modo que só resta a variação temporal dentro da cidade. O calendário
  (mês e ano) não é transformado.

Nota sobre a transformação within: a média da cidade usa todos os meses dela,
inclusive os do ano deixado de fora na validação temporal. Isso favorece por
igual todos os modelos comparados, calendário inclusive, de modo que a
comparação combinado − calendário não é afetada na direção de um deles.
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

from contrast_prediction import (
    BIOPHYSICS_COLUMNS,
    evaluate_ablation,
    load_contrast_domain,
)
from paired_contrasts import build_city_month_contrasts, load_analysis_domain, sha256_file
from relative_contrasts import relative_from_contrasts


OUTPUT_NAME = "tab_relative_ablation.csv"
CELL_KEYS = ["city_id", "year", "month"]


def relative_model_frame(model_frame: pd.DataFrame, relative: pd.DataFrame) -> pd.DataFrame:
    """Troca a resposta absoluta pelo log da razão urbano/entorno da cidade-mês."""
    merged = model_frame.drop(columns=["delta"]).merge(
        relative[[*CELL_KEYS, "delta"]], on=CELL_KEYS, how="left", validate="one_to_one"
    )
    if merged["delta"].isna().any():
        raise ValueError("cidades-mês da ablação sem contraste relativo")
    return merged


def within_transform(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Subtrai a média da própria cidade da resposta e dos preditores dados.

    Preditor ausente continua ausente (a imputação é feita dentro do fold); a
    média da cidade ignora ausências.
    """
    out = frame.copy()
    for column in ["delta", *columns]:
        values = pd.to_numeric(out[column], errors="coerce")
        out[column] = values - values.groupby(out["city_id"]).transform("mean")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True,
                        help="tabelas_physical_v1 canônica (leitura dos pares congelados)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")

    model_frame, _ = load_contrast_domain(args.dataset, args.domain_manifest, args.table_dir)
    relative = relative_from_contrasts(
        build_city_month_contrasts(load_analysis_domain(args.dataset, args.domain_manifest))
    )
    levels = relative_model_frame(model_frame, relative)
    within = within_transform(levels, BIOPHYSICS_COLUMNS)

    tables = []
    for name, frame in (("relative_levels", levels), ("relative_within", within)):
        table, gate, _ = evaluate_ablation(frame, seed=args.seed, n_resamples=args.n_resamples)
        table.insert(0, "analysis", name)
        table["gate_reasons"] = gate["gate_reasons"]
        tables.append(table)
        print(f"[{name}] gate={gate['gate_status']} ({gate['gate_reasons']})")
        print(table.loc[table["metric"].isin(["R2", "delta_r2"]),
                        ["validation", "model", "metric", "estimate", "ci_low", "ci_high"]]
              .round(3).to_string(index=False))
    result = pd.concat(tables, ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / OUTPUT_NAME
    result.to_csv(out, index=False, lineterminator="\n")
    if result.empty:
        print(f"[WARN] {out.name}: zero linhas")
    meta = {
        "command": "python " + subprocess.list2cmdline(sys.argv),
        "dataset_sha256": sha256_file(args.dataset),
        "domain_manifest_sha256": sha256_file(args.domain_manifest),
        "code_sha256": sha256_file(Path(__file__)),
        "output_sha256": sha256_file(out),
        "response": "ln(P_urban / P_surroundings); within = city-mean removed",
        "within_columns": BIOPHYSICS_COLUMNS,
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_name(out.name + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
