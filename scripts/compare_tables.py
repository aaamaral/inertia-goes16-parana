"""Compare reproduced result tables against the archived ones.

Usage: python scripts/compare_tables.py repro/tabelas_physical_v1 tabelas_physical_v1

For every CSV in the first folder that also exists in the second, reports the
largest relative difference across numeric columns and any text column that
differs. Exit code 1 if any table differs beyond ``--rtol`` (default 1e-9).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(new: Path, ref: Path, rtol: float) -> tuple[bool, str]:
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False, f"structure differs: {a.shape} vs {b.shape}"
    worst, text = 0.0, []
    for col in a.columns:
        x_num = pd.api.types.is_numeric_dtype(a[col])
        y_num = pd.api.types.is_numeric_dtype(b[col])
        if x_num and y_num:
            x, y = a[col].to_numpy(float), b[col].to_numpy(float)
            if (np.isfinite(x) != np.isfinite(y)).any():
                text.append(f"{col} (missing values)")
            both = np.isfinite(x) & np.isfinite(y)
            if both.any():
                rel = np.abs(x[both] - y[both]) / np.maximum(np.abs(y[both]), 1e-12)
                worst = max(worst, float(rel.max()))
        elif not a[col].astype(str).equals(b[col].astype(str)):
            text.append(col)
    ok = worst <= rtol and not text
    return ok, f"max relative difference {worst:.2e}; differing text columns {text}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("archived", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args(argv)
    failures = 0
    for new in sorted(args.reproduced.glob("*.csv")):
        ref = args.archived / new.name
        if not ref.exists():
            print(f"[SKIP] {new.name}: no archived table")
            continue
        ok, detail = compare(new, ref, args.rtol)
        failures += not ok
        print(f"[{'SAME' if ok else 'DIFF'}] {new.name}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
