"""CLI da sensibilidade determinística à transmitância."""

from __future__ import annotations

import argparse
from pathlib import Path

from transmittance_sensitivity import write_transmittance_sensitivity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasonal", type=Path, required=True)
    parser.add_argument("--difference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--overwrite-physical-v1",
        action="store_true",
        help="substitui explicitamente um produto physical_v1 divergente",
    )
    args = parser.parse_args(argv)

    result, metadata = write_transmittance_sensitivity(
        args.seasonal,
        args.difference,
        args.out,
        overwrite_physical_v1=args.overwrite_physical_v1,
    )
    print(
        f"[OK] {args.out.name}: {len(result)} linhas; "
        f"tau0={metadata['tau0']}; scenarios={metadata['scenarios']}; "
        f"output_sha256={metadata['output_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
