"""CLI dos contrastes de substituição composicional."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from compositional_contrasts import write_compositional_analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help="substitui outputs divergentes somente em tabelas_physical_v1",
    )
    args = parser.parse_args(argv)
    command = "python " + subprocess.list2cmdline(sys.argv)
    contrasts, water, metadata = write_compositional_analysis(
        args.dataset,
        args.domain_manifest,
        args.table_dir,
        command=command,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in contrasts.itertuples(index=False):
        print(
            f"[RESULT] season={row.season}; source={row.source}; "
            f"target={row.target}; substitution_pp={row.substitution_pp:g}; "
            f"estimate={row.estimate:.6g}; "
            f"ci95=[{row.ci_low:.6g},{row.ci_high:.6g}]; "
            f"n_pairs={row.n_pairs}; n_cities={row.n_cities}; "
            f"status={row.status}"
        )
    monotonic = (
        bool(water["monotonic_increasing"].iloc[0])
        if len(water)
        else False
    )
    print(
        f"[WATER] bin_version={metadata['water_bin_version']}; "
        f"monotonic_increasing={monotonic}; "
        "evidence_type=indirect_convergent"
    )
    print(
        f"[OK] tabS_compositional_substitution.csv: {len(contrasts)} linhas; "
        f"tab_water_control.csv: {len(water)} linhas; "
        f"dataset_sha256={metadata['dataset_sha256']}; "
        f"domain_manifest_sha256={metadata['domain_manifest_sha256']}; "
        f"code_sha256={metadata['code_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
