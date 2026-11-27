"""Cria cópias analíticas com albedo ABI sem refazer o ajuste GOT01."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


BASE = Path(__file__).resolve().parent.parent
BANCO = Path(os.environ.get("INERTIA_BANCO_DIR", "banco"))
CANONICAL_DTC = BASE / "dados" / "dtc_pixel_mes.parquet"
CANONICAL_MODEL = BASE / "dados" / "dataset_modelagem.parquet"
CANONICAL_ABI = (
    BANCO / "tematico" / "goes_thermal_inertia_monthly_abi.parquet"
)
DEFAULT_DTC_OUT = BASE / "dados" / "dtc_pixel_mes_abi.parquet"
DEFAULT_MODEL_OUT = BASE / "dados" / "dataset_modelagem_abi.parquet"
DEFAULT_QC_OUT = BASE / "dados" / "qc_abi_analysis" / "dataset_summary.csv"
QC_COLUMNS = ["dataset", "metric", "value", "status"]
KEYS = ["city_id", "goes_pixel_id", "year", "month"]
ABI_REQUIRED = [
    *KEYS,
    "albedo_abi",
    "P_abi",
    "albedo_abi_src",
    "albedo_abi_n_obs",
    "albedo_abi_n_hours",
    "albedo_abi_frac_routine",
    "albedo_landsat_src",
]
ABI_JOIN_COLS = ABI_REQUIRED
DTC_ADDED = [
    "albedo_src",
    "albedo_landsat",
    "P_landsat",
    "albedo_landsat_src",
    "albedo_abi",
    "P_abi",
    "albedo_abi_src",
    "albedo_abi_n_obs",
    "albedo_abi_n_hours",
    "albedo_abi_frac_routine",
]
MODEL_ADDED = [
    "albedo_src",
    "albedo_landsat",
    "P_landsat",
    "albedo_landsat_src",
    "albedo_landsat_fonte",
    "ati_landsat",
    "albedo_abi",
    "P_abi",
    "ati_abi",
    "albedo_abi_src",
    "albedo_abi_n_obs",
    "albedo_abi_n_hours",
    "albedo_abi_frac_routine",
]


def dtc_output_cols(source_cols) -> list[str]:
    columns = [*source_cols, *DTC_ADDED]
    if len(columns) != len(set(columns)):
        raise ValueError("DTC: colunas de saída já existentes na origem")
    return columns


def model_output_cols(source_cols) -> list[str]:
    columns = [*source_cols, *MODEL_ADDED]
    if len(columns) != len(set(columns)):
        raise ValueError("Modelagem: colunas de saída já existentes na origem")
    return columns


def _require_columns(frame: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label}: colunas obrigatórias ausentes: {missing}")


def _validate_keys(frame: pd.DataFrame, label: str) -> None:
    if frame.empty:
        raise ValueError(f"{label}: produto vazio")
    if frame[KEYS].isna().any(axis=None):
        raise ValueError(f"{label}: chaves nulas")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{label}: chaves duplicadas")


def _coerce_keys_losslessly(
    right: pd.DataFrame, left: pd.DataFrame, label: str
) -> pd.DataFrame:
    coerced = right.copy()
    for column in KEYS:
        original = coerced[column]
        try:
            converted = original.astype(left[column].dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{label}.{column}: coerção lossless impossível"
            ) from exc
        if pd.api.types.is_numeric_dtype(original.dtype):
            equal = np.asarray(original) == np.asarray(converted)
        else:
            equal = original.astype("string").eq(converted.astype("string")).to_numpy()
        if not bool(np.all(equal)):
            raise ValueError(f"{label}.{column}: coerção lossless impossível")
        coerced[column] = converted
    return coerced


def build_dtc_abi(dtc: pd.DataFrame, abi: pd.DataFrame) -> pd.DataFrame:
    """Substitui albedo/P ativos pela versão ABI e preserva o baseline Landsat."""
    _require_columns(dtc, [*KEYS, "albedo", "P"], "DTC")
    _require_columns(abi, ABI_REQUIRED, "ABI")
    _validate_keys(dtc, "DTC")
    _validate_keys(abi, "ABI")
    output_cols = dtc_output_cols(dtc.columns)
    collisions = [column for column in DTC_ADDED if column in dtc.columns]
    if collisions:
        raise ValueError(f"DTC: colunas ABI já existentes: {collisions}")
    abi_join = _coerce_keys_losslessly(abi[ABI_JOIN_COLS], dtc, "ABI")

    result = dtc.copy()
    result["albedo_landsat"] = result["albedo"]
    result["P_landsat"] = result["P"]
    result = result.merge(
        abi_join,
        how="left",
        on=KEYS,
        validate="one_to_one",
        sort=False,
    )
    result["albedo"] = result["albedo_abi"]
    result["P"] = result["P_abi"]
    result["albedo_src"] = result["albedo_abi_src"]
    if any(column.endswith(("_x", "_y")) for column in result.columns):
        raise ValueError("DTC: sufixo de colisão no schema de saída")
    return result[output_cols]


def build_modeling_abi(model: pd.DataFrame, abi: pd.DataFrame) -> pd.DataFrame:
    """Cria cópia de modelagem ABI com ATI coerente e baseline preservado."""
    required = [*KEYS, "albedo", "P", "ati", "dlst", "albedo_fonte"]
    _require_columns(model, required, "Modelagem")
    _require_columns(abi, ABI_REQUIRED, "ABI")
    _validate_keys(model, "Modelagem")
    _validate_keys(abi, "ABI")
    output_cols = model_output_cols(model.columns)
    collisions = [column for column in MODEL_ADDED if column in model.columns]
    if collisions:
        raise ValueError(f"Modelagem: colunas ABI já existentes: {collisions}")
    abi_join = _coerce_keys_losslessly(abi[ABI_JOIN_COLS], model, "ABI")

    result = model.copy()
    result["albedo_landsat"] = result["albedo"]
    result["P_landsat"] = result["P"]
    result["ati_landsat"] = result["ati"]
    result["albedo_landsat_fonte"] = result["albedo_fonte"]
    result = result.merge(
        abi_join,
        how="left",
        on=KEYS,
        validate="one_to_one",
        sort=False,
    )
    valid_ati = (
        result["albedo_abi"].between(0, 1, inclusive="neither")
        & np.isfinite(result["dlst"])
        & result["dlst"].ge(2)
    )
    result["ati_abi"] = np.where(
        valid_ati, (1 - result["albedo_abi"]) / result["dlst"], np.nan
    )
    result["albedo"] = result["albedo_abi"]
    result["P"] = result["P_abi"]
    result["ati"] = result["ati_abi"]
    result["albedo_src"] = result["albedo_abi_src"]
    result["albedo_fonte"] = result["albedo_abi_src"]
    if any(column.endswith(("_x", "_y")) for column in result.columns):
        raise ValueError("Modelagem: sufixo de colisão no schema de saída")
    return result[output_cols]


def _series_identical(left: pd.Series, right: pd.Series) -> bool:
    return left.dtype == right.dtype and left.equals(right)


def validate_abi_datasets(
    dtc_source: pd.DataFrame,
    model_source: pd.DataFrame,
    abi: pd.DataFrame,
    dtc_out: pd.DataFrame,
    model_out: pd.DataFrame,
) -> pd.DataFrame:
    """Valida invariantes e retorna um resumo longo de QC."""
    checks: list[tuple[str, str, object, bool]] = []
    for name, source, output in [
        ("dtc", dtc_source, dtc_out),
        ("model", model_source, model_out),
    ]:
        checks.extend(
            [
                (name, "rows", len(output), len(output) == len(source)),
                (
                    name,
                    "unique_keys",
                    output.drop_duplicates(KEYS).shape[0],
                    output.drop_duplicates(KEYS).shape[0] == len(source),
                ),
                (
                    name,
                    "valid_P_abi",
                    int(output["P_abi"].notna().sum()),
                    True,
                ),
                (
                    name,
                    "missing_P_abi",
                    int(output["P_abi"].isna().sum()),
                    True,
                ),
                (
                    name,
                    "merge_suffixes",
                    sum(c.endswith(("_x", "_y")) for c in output.columns),
                    not any(c.endswith(("_x", "_y")) for c in output.columns),
                ),
            ]
        )
        active = {"albedo", "P", "ati", "albedo_fonte"}
        for column in source.columns:
            if column not in active:
                checks.append(
                    (
                        name,
                        f"preserved:{column}",
                        str(output[column].dtype),
                        _series_identical(output[column], source[column]),
                    )
                )
        matched = output["P_abi"].notna()
        checks.append(
            (
                name,
                "P_equals_P_abi",
                int(matched.sum()),
                output.loc[matched, "P"].equals(output.loc[matched, "P_abi"]),
            )
        )
        if "strata" in output:
            for stratum, count in (
                output.loc[output["P_abi"].isna(), "strata"].value_counts().items()
            ):
                checks.append((name, f"missing_strata:{stratum}", int(count), True))

    ati_valid = model_out["ati_abi"].notna()
    checks.append(
        (
            "model",
            "ati_equals_ati_abi",
            int(ati_valid.sum()),
            model_out.loc[ati_valid, "ati"].equals(
                model_out.loc[ati_valid, "ati_abi"]
            ),
        )
    )
    failed = [f"{dataset}/{metric}" for dataset, metric, _, ok in checks if not ok]
    if failed:
        raise ValueError(f"QC falhou: {failed}")
    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "metric": metric,
                "value": value,
                "status": "PASS",
            }
            for dataset, metric, value, _ in checks
        ],
        columns=QC_COLUMNS,
    )


def _parquet_has_cols(path: Path, required: list[str]) -> bool:
    try:
        columns = set(pq.read_schema(path).names)
    except Exception:
        return False
    return set(required).issubset(columns)


def _csv_has_cols(path: Path, required: list[str]) -> bool:
    try:
        columns = set(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return False
    return set(required).issubset(columns)


def output_state(
    dtc_out: Path,
    model_out: Path,
    qc_out: Path,
    dtc_required: list[str],
    model_required: list[str],
) -> str:
    """Retorna absent/complete; estado parcial exige patch local."""
    exists = [path.exists() for path in (dtc_out, model_out, qc_out)]
    if not any(exists):
        return "absent"
    complete = (
        all(exists)
        and _parquet_has_cols(dtc_out, dtc_required)
        and _parquet_has_cols(model_out, model_required)
        and _csv_has_cols(qc_out, QC_COLUMNS)
    )
    if complete:
        return "complete"
    raise RuntimeError(
        "Destinos ABI em estado parcial/incompleto; faça patch local antes de executar."
    )


def validate_paths(
    dtc_source: Path,
    model_source: Path,
    abi_source: Path,
    dtc_out: Path,
    model_out: Path,
    qc_out: Path,
) -> None:
    sources = {
        path.resolve()
        for path in (dtc_source, model_source, abi_source, CANONICAL_DTC, CANONICAL_MODEL)
    }
    outputs = [dtc_out.resolve(), model_out.resolve(), qc_out.resolve()]
    if len(outputs) != len(set(outputs)) or any(path in sources for path in outputs):
        raise ValueError("Destinos devem ser distintos das fontes, baselines e entre si")


def _stage_parquet(frame: pd.DataFrame, destination: Path) -> Path:
    if frame.empty:
        print(f"[WARN] {destination.name}: zero pixels válidos")
        raise ValueError(f"{destination.name}: saída vazia não será gravada")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(name)
    frame.to_parquet(temporary, index=False)
    reread = pd.read_parquet(temporary)
    if len(reread) != len(frame) or list(reread.columns) != list(frame.columns):
        raise ValueError(f"{destination.name}: validação do temporário falhou")
    return temporary


def _stage_csv(frame: pd.DataFrame, destination: Path) -> Path:
    if frame.empty:
        print(f"[WARN] {destination.name}: zero pixels válidos")
        raise ValueError(f"{destination.name}: saída vazia não será gravada")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(name)
    frame.to_csv(temporary, index=False)
    if list(pd.read_csv(temporary, nrows=0).columns) != list(frame.columns):
        raise ValueError(f"{destination.name}: validação do temporário falhou")
    return temporary


def write_outputs_atomic(
    dtc: pd.DataFrame,
    model: pd.DataFrame,
    qc: pd.DataFrame,
    dtc_out: Path,
    model_out: Path,
    qc_out: Path,
) -> None:
    destinations = [dtc_out, model_out, qc_out]
    if any(path.exists() for path in destinations):
        raise RuntimeError("Gravação exige os três destinos ausentes")
    staged: list[Path] = []
    promoted: list[Path] = []
    try:
        staged = [
            _stage_parquet(dtc, dtc_out),
            _stage_parquet(model, model_out),
            _stage_csv(qc, qc_out),
        ]
        for temporary, destination in zip(staged, destinations):
            os.replace(temporary, destination)
            promoted.append(destination)
    except Exception:
        for destination in promoted:
            destination.unlink(missing_ok=True)
        raise
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)


def _canonical_gates(dtc_out: pd.DataFrame, model_out: pd.DataFrame) -> None:
    for name, frame in (("DTC", dtc_out), ("Modelagem", model_out)):
        missing = frame["P_abi"].isna()
        urban_missing = int(
            (missing & frame["strata"].astype("string").str.lower().eq("urban")).sum()
        )
        observed = (len(frame), int((~missing).sum()), int(missing.sum()), urban_missing)
        expected = (209_326, 208_048, 1_278, 0)
        if observed != expected:
            raise ValueError(f"{name}: gates canônicos {observed} != {expected}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtc-source", type=Path, default=CANONICAL_DTC)
    parser.add_argument("--model-source", type=Path, default=CANONICAL_MODEL)
    parser.add_argument("--abi-source", type=Path, default=CANONICAL_ABI)
    parser.add_argument("--dtc-out", type=Path, default=DEFAULT_DTC_OUT)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--qc-out", type=Path, default=DEFAULT_QC_OUT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    validate_paths(
        args.dtc_source,
        args.model_source,
        args.abi_source,
        args.dtc_out,
        args.model_out,
        args.qc_out,
    )
    if not args.preflight:
        dtc_source_cols = pq.read_schema(args.dtc_source).names
        model_source_cols = pq.read_schema(args.model_source).names
        state = output_state(
            args.dtc_out,
            args.model_out,
            args.qc_out,
            dtc_output_cols(dtc_source_cols),
            model_output_cols(model_source_cols),
        )
        if state == "complete":
            print("[SKIP] Os três destinos ABI têm schemas completos.")
            return 0

    dtc_source = pd.read_parquet(args.dtc_source)
    model_source = pd.read_parquet(args.model_source)
    abi = pd.read_parquet(args.abi_source)
    dtc = build_dtc_abi(dtc_source, abi)
    model = build_modeling_abi(model_source, abi)
    qc = validate_abi_datasets(dtc_source, model_source, abi, dtc, model)
    canonical = (
        args.dtc_source.resolve() == CANONICAL_DTC.resolve()
        and args.model_source.resolve() == CANONICAL_MODEL.resolve()
        and args.abi_source.resolve() == CANONICAL_ABI.resolve()
    )
    if canonical:
        _canonical_gates(dtc, model)
    if args.preflight:
        print(qc.to_string(index=False))
        return 0
    write_outputs_atomic(dtc, model, qc, args.dtc_out, args.model_out, args.qc_out)
    print(f"[OK] {args.dtc_out}")
    print(f"[OK] {args.model_out}")
    print(f"[OK] {args.qc_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
