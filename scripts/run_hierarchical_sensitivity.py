"""CLI dos modelos hierárquicos de sensibilidade."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from hierarchical_sensitivity import write_hierarchical_sensitivity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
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
    hierarchical, continuous, metadata = write_hierarchical_sensitivity(
        args.dataset,
        args.domain_manifest,
        args.table_dir,
        command=command,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    for row in hierarchical.itertuples(index=False):
        print(
            f"[RESULT] analysis={row.analysis}; season={row.season}; "
            f"term={row.term}; estimate={row.estimate:.6g}; "
            f"ci95=[{row.ci_low:.6g},{row.ci_high:.6g}]; "
            f"p={row.p:.6g}; n_cells={row.n_cells}; "
            f"n_cities={row.n_cities}; status={row.status}; "
            f"model={row.model}"
        )
    for row in continuous.itertuples(index=False):
        print(
            f"[RESULT] analysis={row.analysis}; season={row.season}; "
            f"term={row.term}; effect_per_10pp="
            f"{row.effect_per_10pp:.6g}; "
            f"ci95=[{row.ci_low:.6g},{row.ci_high:.6g}]; "
            f"p={row.p:.6g}; n_cells={row.n_cells}; "
            f"n_cities={row.n_cities}; status={row.status}; "
            f"model={row.model}; unit={row.unit}"
        )
    consistency = metadata["conclusion_consistency"]
    for season, result in consistency["seasons"].items():
        print(
            f"[CONSISTENCY] season={season}; "
            f"primary={result['primary_direction']}; "
            f"hierarchical={result['sensitivity_direction']}; "
            f"conclusion_consistent={result['conclusion_consistent']}"
        )
    global_result = consistency["global"]
    print(
        f"[CONSISTENCY] global="
        f"{global_result['conclusion_consistent']}; "
        f"primary_gate={global_result['primary_gate_status']}; "
        f"sensitivity_reversal_support="
        f"{global_result['sensitivity_reversal_support']}; "
        f"allowed_conclusion={global_result['allowed_conclusion']}"
    )
    print(
        f"[OK] tabS_hierarchical_interaction.csv: "
        f"{len(hierarchical)} linhas; "
        f"tabS_continuous_urban_purity.csv: {len(continuous)} linhas; "
        f"domain_manifest_sha256={metadata['domain_manifest_sha256']}; "
        f"dataset_sha256={metadata['dataset_sha256']}; "
        f"primary_bootstrap_sha256="
        f"{metadata['primary_bootstrap_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
