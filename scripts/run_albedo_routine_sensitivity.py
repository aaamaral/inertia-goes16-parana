"""CLI da sensibilidade à fração de recuperações de rotina do albedo."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    from .albedo_routine_sensitivity import (
        build_sensitivity_table,
        load_routine_domain,
        write_sensitivity,
    )
except ImportError:
    from albedo_routine_sensitivity import (
        build_sensitivity_table,
        load_routine_domain,
        write_sensitivity,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument(
        "--baseline-paired-contrasts", type=Path, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--overwrite-physical-v1", action="store_true")
    args = parser.parse_args(argv)

    baseline_sidecar = args.baseline_paired_contrasts.with_name(
        f"{args.baseline_paired_contrasts.name}.meta.json"
    )
    baseline_metadata = json.loads(
        baseline_sidecar.read_text(encoding="utf-8")
    )
    domain = load_routine_domain(
        args.dataset,
        args.domain_manifest,
        expected_dataset_sha256=baseline_metadata["dataset_sha256"],
        expected_manifest_sha256=baseline_metadata[
            "domain_manifest_sha256"
        ],
    )
    result, scenario_hashes = build_sensitivity_table(
        domain,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    command = "python " + subprocess.list2cmdline(sys.argv)
    _, metadata = write_sensitivity(
        result,
        args.output,
        dataset_path=args.dataset,
        domain_manifest_path=args.domain_manifest,
        baseline_paired_contrasts_path=args.baseline_paired_contrasts,
        scenario_contrasts_sha256=scenario_hashes,
        command=command,
        seed=args.seed,
        n_resamples=args.n_resamples,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    print(
        f"[OK] {args.output.name}: {len(result)} linhas; "
        f"output_sha256={metadata['output_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
