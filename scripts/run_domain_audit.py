"""CLI da auditoria do domínio da inversão física."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from domain_audit import write_domain_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    command = "python " + subprocess.list2cmdline(sys.argv)
    summary, manifest, metadata = write_domain_audit(
        args.dataset,
        args.out,
        command=command,
        seed=None,
    )
    print(
        f"[OK] {args.out.name}: {len(summary)} linhas; "
        f"inversion_domain_manifest.csv: {len(manifest)} linhas; "
        f"failure_pct={metadata['failure_pct']:.6f}; "
        f"domain_gate={metadata['domain_gate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
