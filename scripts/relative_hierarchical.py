"""Modelos hierárquicos secundários na escala relativa (ln P).

Refaz, com ln P no lugar de P, as duas análises secundárias pré-especificadas
de ``hierarchical_sensitivity.py``:

1. modelo cidade-ano-mês com interação estrato × estação (356 cidades): o
   contraste urbano − entorno em ln P, por estação;
2. pureza urbana contínua dentro do estrato urbano (45 cidades): variação de
   ln P a cada 10 pontos percentuais de fração urbana, por estação.

O ajuste, inclusive o recurso pré-especificado ao GEE com correlação permutável
por cidade quando o intercepto aleatório é singular, é o mesmo do módulo
original. A mediana por célula comuta com o logaritmo, de modo que agregar
ln P equivale a tomar o log da mediana de P.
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

from hierarchical_sensitivity import (
    aggregate_hierarchical_cells,
    aggregate_urban_purity_cells,
    fit_hierarchical_interaction,
    fit_urban_purity,
    load_hierarchical_domain,
)
from paired_contrasts import sha256_file


OUTPUT_NAME = "tab_relative_hierarchical.csv"


def to_log_scale(domain: pd.DataFrame) -> pd.DataFrame:
    values = pd.to_numeric(domain["P"], errors="coerce")
    if not (values.dropna() > 0).all():
        raise ValueError("ln P exige P positivo")
    out = domain.copy()
    out["P"] = np.log(values)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")

    domain = to_log_scale(load_hierarchical_domain(args.dataset, args.domain_manifest))
    interaction = fit_hierarchical_interaction(aggregate_hierarchical_cells(domain))
    purity = fit_urban_purity(aggregate_urban_purity_cells(domain))
    result = pd.concat([interaction, purity], ignore_index=True, sort=False)
    result.insert(0, "scale", "ln_P")
    result["relative_pct"] = 100 * (np.exp(result["estimate"]) - 1)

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
        "scale": "ln P",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_name(out.name + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    cols = [c for c in ["analysis", "season", "term", "estimate", "ci_low", "ci_high",
                        "relative_pct", "n_cells", "n_cities", "model"] if c in result]
    print(result[cols].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
