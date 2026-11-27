"""CLI que congela os contrastes pareados cidade-ano-mês e o ledger de missingness.

Primeira etapa da inferência: grava ``tab_primary_paired_contrasts.csv`` e
``tab_primary_missingness.csv`` (com sidecars). ``run_paired_analysis.py``
lê esses contrastes congelados para o bootstrap sazonal.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from paired_contrasts import write_paired_analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help="substitui outputs divergentes somente dentro de tabelas_physical_v1",
    )
    args = parser.parse_args(argv)
    contrasts, ledger, metadata = write_paired_analysis(
        args.dataset,
        args.domain_manifest,
        args.table_dir,
        command="python " + subprocess.list2cmdline(sys.argv),
        seed=args.seed,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    print(
        f"[OK] contrastes pareados: {len(contrasts)} cidade-ano-mês; "
        f"ledger: {len(ledger)} linhas"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
