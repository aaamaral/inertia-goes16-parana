"""CLI da representatividade municipal da amostra pareada."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from .city_representativeness import (
        build_city_representativeness_frame,
        build_representativeness_summary,
        load_representativeness_domain,
        write_representativeness,
    )
except ImportError:
    from city_representativeness import (
        build_city_representativeness_frame,
        build_representativeness_summary,
        load_representativeness_domain,
        write_representativeness,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite-physical-v1", action="store_true")
    args = parser.parse_args(argv)

    domain = load_representativeness_domain(
        args.dataset,
        args.domain_manifest,
    )
    city_frame = build_city_representativeness_frame(domain)
    summary = build_representativeness_summary(city_frame)
    command = "python " + subprocess.list2cmdline(sys.argv)
    _, metadata = write_representativeness(
        summary,
        args.output,
        dataset_path=args.dataset,
        domain_manifest_path=args.domain_manifest,
        command=command,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    print(
        f"[OK] {args.output.name}: {len(summary)} linhas; "
        f"n_cidades={int(summary['n_cities_total'].iloc[0])}; "
        f"pareadas={int(summary['n_cities_paired'].iloc[0])}; "
        f"output_sha256={metadata['output_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
