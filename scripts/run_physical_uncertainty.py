"""CLI da recuperação sintética e propagação de incerteza Liu/Xue."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from physical_uncertainty import (
    DTC_REQUIRED_COLUMNS,
    _validate_input_sidecar,
    benchmark_monte_carlo,
    select_uncertainty_universe,
    sha256_file,
    write_physical_uncertainty,
)


def _load_universe(
    dtc_path: Path, manifest_path: Path, pairs_path: Path
):
    _validate_input_sidecar(manifest_path)
    pairs_meta = _validate_input_sidecar(pairs_path)
    if pairs_meta.get("domain_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(
            "hash do manifesto diverge da proveniência dos pares"
        )
    dtc = pd.read_parquet(dtc_path, columns=DTC_REQUIRED_COLUMNS)
    manifest = pd.read_csv(manifest_path)
    pairs = pd.read_csv(pairs_path)
    return select_uncertainty_universe(dtc, manifest, pairs), pairs


def _print_long_run_checklist() -> None:
    print("[STOP] projeção superior a 1 hora; execução completa não iniciada.")
    print("[CHECK] skip/manifesto correto; sem reprocessamento externo")
    print("[CHECK] WARN de vazios ativo")
    print("[CHECK] fills filtrados antes da conversão Kelvin→Celsius")
    print("[CHECK] schemas em todos os escritores")
    print(
        "[ACTION] aguarde confirmação explícita antes de usar "
        "--confirm-over-1h"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtc", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="aceito para compatibilidade; o DTC contém todos os operandos",
    )
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help=(
            "substitui outputs divergentes somente dentro de "
            "tabelas_physical_v1"
        ),
    )
    parser.add_argument(
        "--confirm-over-1h",
        action="store_true",
        help="confirma explicitamente uma execução projetada acima de 1 hora",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="estima a duracao e sai sem criar ou alterar arquivos",
    )
    args = parser.parse_args(argv)
    if args.draws != 2000 or args.seed != 42:
        parser.error(
            "outputs canônicos exigem --draws 2000 e --seed 42"
        )

    universe, _ = _load_universe(
        args.dtc, args.domain_manifest, args.pairs
    )
    benchmark = benchmark_monte_carlo(
        universe, draws=args.draws, seed=args.seed, sample_pixels=100
    )
    print(
        f"[PREFLIGHT] pixels={benchmark['sample_pixels']}; "
        f"draws={benchmark['draws']}; "
        f"elapsed_seconds={benchmark['elapsed_seconds']:.6f}; "
        f"universe_pixels={benchmark['universe_pixels']}; "
        f"projected_seconds={benchmark['projected_seconds']:.3f}"
    )
    if args.preflight_only:
        print("[PREFLIGHT-ONLY] nenhum arquivo criado, alterado ou removido.")
        return 0
    if (
        benchmark["projected_seconds"] > 3600.0
        and not args.confirm_over_1h
    ):
        _print_long_run_checklist()
        return 2

    command = "python " + subprocess.list2cmdline(sys.argv)
    uncertainty, synthetic, metadata = write_physical_uncertainty(
        args.dtc,
        args.domain_manifest,
        args.pairs,
        args.table_dir,
        command=command,
        draws=args.draws,
        seed=args.seed,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in uncertainty.itertuples(index=False):
        print(
            f"[RESULT] claim={row.claim}; season={row.season}; "
            f"median={row.median:.6g}; "
            f"p2.5={row.p2_5:.6g}; p97.5={row.p97_5:.6g}; "
            f"n_pixels={row.n_pixels}; n_pairs={row.n_pairs}; "
            f"n_cities={row.n_cities}; n_draws={row.n_draws}; "
            f"invalid_draw_fraction={row.invalid_draw_fraction:.6g}; "
            f"status={row.status}; gate={row.gate_status}"
        )
    print(
        f"[SYNTHETIC] cases={len(synthetic)}; "
        f"median_relative_error_pct="
        f"{metadata['synthetic_median_relative_error_pct']:.6g}; "
        f"p95_relative_error_pct="
        f"{metadata['synthetic_p95_relative_error_pct']:.6g}; "
        f"gate={metadata['synthetic_gate_status']}"
    )
    print(
        f"[OK] tab_physical_uncertainty.csv: {len(uncertainty)} linhas; "
        f"tab_synthetic_recovery.csv: {len(synthetic)} linhas; "
        f"invalid_pixel_draw_fraction="
        f"{metadata['invalid_pixel_draw_fraction']:.6g}; "
        f"dtc_sha256={metadata['dtc_sha256']}; "
        f"domain_manifest_sha256={metadata['domain_manifest_sha256']}; "
        f"paired_contrasts_sha256="
        f"{metadata['paired_contrasts_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
