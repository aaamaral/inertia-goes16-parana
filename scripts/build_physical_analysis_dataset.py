"""Cria dataset analítico versionado com P físico como resposta ativa."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from physical_inertia_schema import PHYSICAL_REQUIRED_COLS


KEYS = ["city_id", "goes_pixel_id", "year", "month"]
FIT_DIAGNOSTICS = ["n_valid_hours", "dtc_r2", "dtc_rmse", "converged"]
REQUIRED_OUTPUT = [
    *KEYS,
    "P",
    "P_previous_analysis",
    *FIT_DIAGNOSTICS,
    *(f"{column}_previous" for column in FIT_DIAGNOSTICS),
    *PHYSICAL_REQUIRED_COLS,
]


def merge_physical_response(
    analysis: pd.DataFrame, physical: pd.DataFrame
) -> pd.DataFrame:
    """Preserva a resposta anterior e ativa P_physical sem perder linhas."""
    for name, frame in (("analysis", analysis), ("physical", physical)):
        if frame.duplicated(KEYS).any():
            raise ValueError(f"chaves duplicadas em {name}")
        if frame[KEYS].isna().any().any():
            raise ValueError(f"chaves nulas em {name}")
    physical_cols = [
        column for column in PHYSICAL_REQUIRED_COLS
        if column in physical.columns
    ]
    required = {"P_physical", "P_legacy", "formula_version", "time_reference"}
    if not required <= set(physical_cols):
        raise KeyError(f"colunas físicas ausentes: {sorted(required-set(physical_cols))}")
    missing_diagnostics = set(FIT_DIAGNOSTICS) - set(physical.columns)
    if missing_diagnostics:
        raise KeyError(
            f"diagnósticos físicos ausentes: {sorted(missing_diagnostics)}"
        )
    previous_names = {
        column: f"{column}_previous" for column in FIT_DIAGNOSTICS
    }
    out = analysis.rename(
        columns={"P": "P_previous_analysis", **previous_names}
    ).merge(
        physical[KEYS + FIT_DIAGNOSTICS + physical_cols],
        on=KEYS,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    out["P"] = out["P_physical"]
    return out


def _parquet_has_cols(path: Path, columns: list[str]) -> bool:
    import pyarrow.parquet as pq

    try:
        return set(columns).issubset(
            pq.ParquetFile(path).schema_arrow.names
        )
    except Exception:
        return False


def build_dataset(
    source_path: Path, physical_path: Path, output_path: Path
) -> pd.DataFrame:
    if output_path.exists() and _parquet_has_cols(output_path, REQUIRED_OUTPUT):
        print(
            f"[SKIP] {output_path.name} já existe com as colunas "
            "obrigatórias — não reprocessado."
        )
        return pd.read_parquet(output_path)
    result = merge_physical_response(
        pd.read_parquet(source_path),
        pd.read_parquet(physical_path),
    )
    if result.empty:
        print(f"[WARN] {output_path.name}: zero pixels válidos")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    print(f"[OK] {output_path.name}: {len(result)} linhas")
    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=base / "dados" / "dataset_modelagem_abi.parquet",
    )
    parser.add_argument(
        "--physical",
        type=Path,
        default=base / "dados" / "dtc_pixel_mes_physical_v1.parquet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base / "dados" / "dataset_modelagem_physical_v1.parquet",
    )
    args = parser.parse_args()
    build_dataset(args.source, args.physical, args.output)
