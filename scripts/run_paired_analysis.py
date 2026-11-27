"""CLI da inferência sazonal sobre contrastes pareados já congelados."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from paired_contrasts import write_primary_inference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help=(
            "substitui outputs divergentes somente dentro de "
            "tabelas_physical_v1"
        ),
    )
    args = parser.parse_args(argv)
    command = "python " + subprocess.list2cmdline(sys.argv)
    seasonal, difference, metadata = write_primary_inference(
        args.table_dir,
        dataset_path=args.dataset,
        domain_manifest_path=args.domain_manifest,
        command=command,
        seed=args.seed,
        n_resamples=args.n_resamples,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in seasonal.itertuples(index=False):
        print(
            f"[RESULT] season={row.season}; estimator={row.estimator}; "
            f"estimate={row.estimate:.6g}; ci95=[{row.ci_low:.6g},"
            f"{row.ci_high:.6g}]; n_cities={row.n_cities}; "
            f"n_pairs={row.n_pairs}; status={row.status}; "
            f"allowed_wording={row.allowed_wording}"
        )
    for row in difference.itertuples(index=False):
        print(
            f"[RESULT] contrast={row.contrast}; estimator={row.estimator}; "
            f"estimate={row.estimate:.6g}; ci95=[{row.ci_low:.6g},"
            f"{row.ci_high:.6g}]; n_cities={row.n_cities}; "
            f"n_pairs={row.n_pairs}; status={row.status}"
        )
    if not seasonal.empty:
        print(
            f"[GATE] seasonal_reversal={seasonal.iloc[0]['gate_status']}; "
            f"reasons={seasonal.iloc[0]['gate_reasons']}"
        )
    print(
        f"[OK] tab_primary_bootstrap.csv: {len(seasonal)} linhas; "
        "tab_primary_djf_son_difference.csv: "
        f"{len(difference)} linhas; "
        f"n_resamples={metadata['n_resamples']}; seed={metadata['seed']}; "
        f"domain_manifest_sha256={metadata['domain_manifest_sha256']}; "
        f"dataset_sha256={metadata['dataset_sha256']}; "
        f"paired_contrasts_sha256={metadata['paired_contrasts_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
