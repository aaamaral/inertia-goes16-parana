"""Recalcula P com albedo mensal GOES-16 ABI sem refazer o ajuste GOT01."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


BANCO = Path(os.environ.get("INERTIA_BANCO_DIR", "banco"))
ABI_HOURLY = BANCO / "tematico" / "goes_abi_albedo_hourly.parquet"
INERTIA_MONTHLY = BANCO / "tematico" / "goes_thermal_inertia_monthly.parquet"
OUT = BANCO / "tematico" / "goes_thermal_inertia_monthly_abi.parquet"
DEFAULT_QC_DIR = (
    Path(__file__).resolve().parent.parent / "dados" / "qc_abi_inertia"
)

HOURLY_KEYS = ["city_id", "goes_pixel_id", "year", "month", "hour_utc"]
MONTHLY_KEYS = ["city_id", "goes_pixel_id", "year", "month"]
HOURLY_REQUIRED = [
    *HOURLY_KEYS,
    "albedo_mean",
    "albedo_n_obs",
    "frac_routine",
]
INERTIA_REQUIRED = [
    *MONTHLY_KEYS,
    "Ta",
    "S1",
    "albedo_used",
    "P",
    "albedo_src",
]
ABI_OUTPUT_COLS = [
    "albedo_abi",
    "albedo_abi_n_obs",
    "albedo_abi_n_hours",
    "albedo_abi_frac_routine",
    "P_abi",
    "albedo_abi_src",
]
RENAMES = {
    "albedo_used": "albedo_landsat",
    "P": "P_landsat",
    "albedo_src": "albedo_landsat_src",
}


def aggregate_abi_monthly(
    hourly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agrega as médias horárias usando o número de observações como peso."""
    d = hourly.copy()
    missing = [col for col in HOURLY_REQUIRED if col not in d.columns]
    if missing:
        raise KeyError(f"colunas ausentes: {missing}")
    if d[HOURLY_KEYS].isna().any().any():
        raise ValueError("chave horária nula")
    if d.duplicated(HOURLY_KEYS).any():
        raise ValueError("chaves horárias duplicadas")

    for col in ["albedo_mean", "albedo_n_obs", "frac_routine"]:
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")

    albedo_ok = np.isfinite(d["albedo_mean"]) & d["albedo_mean"].between(
        0.0, 1.0, inclusive="neither"
    )
    n_obs_ok = (
        np.isfinite(d["albedo_n_obs"])
        & (d["albedo_n_obs"] > 0)
        & (d["albedo_n_obs"] == np.floor(d["albedo_n_obs"]))
    )
    routine_ok = np.isfinite(d["frac_routine"]) & d["frac_routine"].between(
        0.0, 1.0, inclusive="both"
    )
    reasons = np.select(
        [
            ~albedo_ok,
            albedo_ok & ~n_obs_ok,
            albedo_ok & n_obs_ok & ~routine_ok,
        ],
        ["invalid_albedo", "invalid_n_obs", "invalid_frac_routine"],
        default="valid",
    )
    d["_reason"] = reasons

    qc = (
        d.groupby(["city_id", "year", "month", "_reason"], dropna=False)
        .size()
        .rename("n_rows")
        .reset_index()
        .rename(columns={"_reason": "reason"})
    )
    valid = d.loc[d["_reason"].eq("valid")].copy()
    valid_groups = valid[MONTHLY_KEYS].drop_duplicates()
    all_groups = d[MONTHLY_KEYS].drop_duplicates()
    lost_groups = all_groups.merge(
        valid_groups, on=MONTHLY_KEYS, how="left", indicator=True
    )
    lost_groups = lost_groups.loc[lost_groups["_merge"].eq("left_only")]
    if not lost_groups.empty:
        lost_qc = (
            lost_groups.groupby(["city_id", "year", "month"])
            .size()
            .rename("n_rows")
            .reset_index()
        )
        lost_qc["reason"] = "monthly_groups_without_valid_rows"
        qc = pd.concat(
            [qc, lost_qc[["city_id", "year", "month", "reason", "n_rows"]]],
            ignore_index=True,
        )

    if valid.empty:
        columns = [
            *MONTHLY_KEYS,
            "albedo_abi_n_obs",
            "albedo_abi_n_hours",
            "albedo_abi",
            "albedo_abi_frac_routine",
        ]
        return pd.DataFrame(columns=columns), qc

    d = valid
    d["_albedo_weighted"] = d["albedo_mean"] * d["albedo_n_obs"]
    d["_routine_weighted"] = d["frac_routine"] * d["albedo_n_obs"]
    grouped = d.groupby(MONTHLY_KEYS, sort=True, observed=True)
    monthly = grouped.agg(
        _albedo_weighted=("_albedo_weighted", "sum"),
        albedo_abi_n_obs=("albedo_n_obs", "sum"),
        albedo_abi_n_hours=("hour_utc", "size"),
        _routine_weighted=("_routine_weighted", "sum"),
    ).reset_index()
    monthly["albedo_abi"] = (
        monthly.pop("_albedo_weighted") / monthly["albedo_abi_n_obs"]
    )
    monthly["albedo_abi_frac_routine"] = (
        monthly.pop("_routine_weighted") / monthly["albedo_abi_n_obs"]
    )
    return monthly, qc


def compute_p_abi(monthly: pd.DataFrame) -> pd.Series:
    """Calcula P para operandos físicos válidos e mantém lacunas como NaN."""
    albedo = pd.to_numeric(monthly["albedo_abi"], errors="coerce").astype(
        "float64"
    )
    ta = pd.to_numeric(monthly["Ta"], errors="coerce").astype("float64")
    s1 = pd.to_numeric(monthly["S1"], errors="coerce").astype("float64")
    valid = (
        np.isfinite(albedo)
        & albedo.between(0.0, 1.0, inclusive="neither")
        & np.isfinite(ta)
        & (ta > 0)
        & np.isfinite(s1)
        & (s1 > 0)
    )
    result = pd.Series(np.nan, index=monthly.index, dtype="float64")
    omega_d = 2.0 * np.pi / 86400.0
    result.loc[valid] = (
        (1.0 - albedo.loc[valid])
        * s1.loc[valid]
        / (ta.loc[valid] * np.sqrt(omega_d))
    )
    return result


def _coerce_join_keys_lossless(
    right: pd.DataFrame,
    left: pd.DataFrame,
    keys: list[str],
) -> pd.DataFrame:
    """Converte as chaves da direita para os dtypes da esquerda sem perda."""
    out = right.copy()
    for key in keys:
        target = left[key].dtype
        original = out[key]
        try:
            converted = original.astype(target)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"conversão lossless impossível para {key}") from exc
        if pd.api.types.is_numeric_dtype(target):
            try:
                source_numeric = pd.to_numeric(original, errors="raise")
                same = np.array_equal(
                    source_numeric.to_numpy(dtype="float64"),
                    converted.to_numpy(dtype="float64"),
                    equal_nan=True,
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypeError(
                    f"conversão lossless impossível para {key}"
                ) from exc
            if not same:
                raise TypeError(f"conversão lossless impossível para {key}")
        out[key] = converted
    return out


def build_abi_inertia_product(
    inertia: pd.DataFrame,
    abi_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """Preserva o produto GOT01 e acrescenta albedo e P derivados do ABI."""
    missing = [col for col in INERTIA_REQUIRED if col not in inertia.columns]
    if missing:
        raise KeyError(f"colunas GOT01 ausentes: {missing}")
    for name, frame in [("GOT01", inertia), ("ABI mensal", abi_monthly)]:
        if frame[MONTHLY_KEYS].isna().any().any():
            raise ValueError(f"chave mensal nula em {name}")
        if frame.duplicated(MONTHLY_KEYS).any():
            raise ValueError(f"chaves mensais duplicadas em {name}")

    left = inertia.rename(columns=RENAMES).copy()
    right = _coerce_join_keys_lossless(
        abi_monthly, inertia, MONTHLY_KEYS
    )
    out = left.merge(
        right,
        on=MONTHLY_KEYS,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    out["P_abi"] = compute_p_abi(out)
    out["albedo_abi_src"] = pd.Series(
        np.where(
            out["albedo_abi"].notna(),
            "goes16_abi_lsaf_pixel_monthly",
            None,
        ),
        index=out.index,
        dtype="object",
    )
    return out


def validate_formulae(product: pd.DataFrame) -> dict[str, bool | int]:
    """Valida as fórmulas Landsat, ABI e a identidade da razão entre elas."""
    omega = np.sqrt(2.0 * np.pi / 86400.0)
    base = (
        np.isfinite(product["Ta"])
        & (product["Ta"] > 0)
        & np.isfinite(product["S1"])
        & (product["S1"] > 0)
    )
    landsat_mask = (
        base
        & np.isfinite(product["albedo_landsat"])
        & product["albedo_landsat"].between(
            0.0, 1.0, inclusive="neither"
        )
        & np.isfinite(product["P_landsat"])
    )
    abi_mask = (
        base
        & np.isfinite(product["albedo_abi"])
        & product["albedo_abi"].between(0.0, 1.0, inclusive="neither")
        & np.isfinite(product["P_abi"])
    )
    expected_landsat = (
        (1.0 - product.loc[landsat_mask, "albedo_landsat"])
        * product.loc[landsat_mask, "S1"]
        / (product.loc[landsat_mask, "Ta"] * omega)
    )
    expected_abi = (
        (1.0 - product.loc[abi_mask, "albedo_abi"])
        * product.loc[abi_mask, "S1"]
        / (product.loc[abi_mask, "Ta"] * omega)
    )
    paired = landsat_mask & abi_mask & product["P_landsat"].ne(0)
    actual_ratio = (
        product.loc[paired, "P_abi"]
        / product.loc[paired, "P_landsat"]
    )
    expected_ratio = (
        (1.0 - product.loc[paired, "albedo_abi"])
        / (1.0 - product.loc[paired, "albedo_landsat"])
    )
    kwargs = {"rtol": 1e-10, "atol": 1e-8, "equal_nan": True}
    return {
        "landsat_formula_ok": bool(
            np.allclose(
                product.loc[landsat_mask, "P_landsat"],
                expected_landsat,
                **kwargs,
            )
        ),
        "abi_formula_ok": bool(
            np.allclose(
                product.loc[abi_mask, "P_abi"], expected_abi, **kwargs
            )
        ),
        "ratio_identity_ok": bool(
            np.allclose(actual_ratio, expected_ratio, **kwargs)
        ),
        "landsat_n_compared": int(landsat_mask.sum()),
        "abi_n_compared": int(abi_mask.sum()),
        "paired_n_compared": int(paired.sum()),
    }


def _strata(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [
                frame["pct_urbano"].ge(70),
                frame["pct_periurbano"].ge(70),
            ],
            ["urban", "periurban"],
            default="mixed",
        ),
        index=frame.index,
        dtype="object",
    )


def _paired_stats(frame: pd.DataFrame, label: str) -> dict[str, object]:
    paired = frame.loc[
        np.isfinite(frame["albedo_landsat"])
        & np.isfinite(frame["albedo_abi"])
        & np.isfinite(frame["P_landsat"])
        & np.isfinite(frame["P_abi"])
    ].copy()
    if paired.empty:
        return {"strata": label, "n": 0}
    diff = paired["P_abi"] - paired["P_landsat"]
    rel = diff / paired["P_landsat"]
    ratio = paired["P_abi"] / paired["P_landsat"]
    correlation = (
        float(paired["P_abi"].corr(paired["P_landsat"]))
        if len(paired) >= 2
        else float("nan")
    )
    return {
        "strata": label,
        "n": int(len(paired)),
        "correlation": correlation,
        "p_landsat_median": float(paired["P_landsat"].median()),
        "p_abi_median": float(paired["P_abi"].median()),
        "p_abi_q25": float(paired["P_abi"].quantile(0.25)),
        "p_abi_q75": float(paired["P_abi"].quantile(0.75)),
        "diff_median": float(diff.median()),
        "relative_diff_median": float(rel.median()),
        "ratio_median": float(ratio.median()),
    }


def build_qc_report(
    hourly: pd.DataFrame,
    inertia: pd.DataFrame,
    abi_monthly: pd.DataFrame,
    product: pd.DataFrame,
    aggregation_qc: pd.DataFrame,
) -> dict[str, pd.DataFrame | dict]:
    """Produz todas as tabelas de auditoria sem modificar os dados."""
    audited = product.copy()
    audited["strata"] = _strata(audited)
    audited["_matched"] = audited["albedo_abi"].notna()
    summary = {
        "hourly_rows": int(len(hourly)),
        "abi_monthly_rows": int(len(abi_monthly)),
        "inertia_rows": int(len(inertia)),
        "product_rows": int(len(product)),
        "matched_rows": int(audited["_matched"].sum()),
        "missing_abi_rows": int((~audited["_matched"]).sum()),
    }
    coverage_month = (
        audited.groupby(["year", "month"], observed=True)["_matched"]
        .agg(matches="sum", total="size")
        .reset_index()
    )
    coverage_month["missing"] = (
        coverage_month["total"] - coverage_month["matches"]
    )
    coverage_city = (
        audited.groupby("city_id", observed=True)["_matched"]
        .agg(matches="sum", total="size")
        .reset_index()
    )
    coverage_city["missing"] = (
        coverage_city["total"] - coverage_city["matches"]
    )
    coverage_strata = (
        audited.groupby("strata", observed=True)["_matched"]
        .agg(matches="sum", total="size")
        .reset_index()
    )
    coverage_strata["missing"] = (
        coverage_strata["total"] - coverage_strata["matches"]
    )

    valid_hourly = hourly.loc[
        np.isfinite(hourly["albedo_mean"])
        & hourly["albedo_mean"].between(0, 1, inclusive="neither")
        & np.isfinite(hourly["albedo_n_obs"])
        & (hourly["albedo_n_obs"] > 0)
        & np.isfinite(hourly["frac_routine"])
        & hourly["frac_routine"].between(0, 1, inclusive="both")
    ]
    hour_distribution = (
        valid_hourly.groupby("hour_utc")
        .size()
        .rename("n_rows")
        .reset_index()
    )

    paired_rows = [_paired_stats(audited, "all")]
    for label, group in audited.groupby("strata", observed=True):
        paired_rows.append(_paired_stats(group, str(label)))
    paired_summary = pd.DataFrame(paired_rows)

    hourly_groups = hourly[MONTHLY_KEYS].drop_duplicates()
    abi_groups = abi_monthly[MONTHLY_KEYS].drop_duplicates()
    losses = hourly_groups.merge(
        abi_groups, on=MONTHLY_KEYS, how="left", indicator=True
    )
    losses = losses.loc[losses["_merge"].eq("left_only")].drop(
        columns="_merge"
    )
    if not losses.empty:
        meta = inertia[
            [*MONTHLY_KEYS, "pct_urbano", "pct_periurbano"]
        ].drop_duplicates(MONTHLY_KEYS)
        losses = losses.merge(
            meta, on=MONTHLY_KEYS, how="left", validate="one_to_one"
        )
        losses["strata"] = _strata(losses)

    coverage_distribution = (
        abi_monthly[["albedo_abi_n_obs", "albedo_abi_n_hours"]]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .T.reset_index(names="metric")
    )
    physical_ranges = {
        "albedo_abi_outside_0_1": int(
            (
                audited["albedo_abi"].notna()
                & ~audited["albedo_abi"].between(
                    0, 1, inclusive="neither"
                )
            ).sum()
        ),
        "p_abi_negative": int((audited["P_abi"] < 0).sum()),
        "p_abi_outside_100_20000": int(
            (
                audited["P_abi"].notna()
                & ~audited["P_abi"].between(100, 20000)
            ).sum()
        ),
    }
    invalid_hourly = aggregation_qc.loc[
        ~aggregation_qc["reason"].isin(
            ["valid", "monthly_groups_without_valid_rows"]
        )
    ].copy()
    return {
        "summary": summary,
        "invalid_hourly": invalid_hourly,
        "coverage_month": coverage_month,
        "coverage_city": coverage_city,
        "coverage_strata": coverage_strata,
        "hour_distribution": hour_distribution,
        "paired_summary": paired_summary,
        "formula_checks": validate_formulae(audited),
        "aggregation_losses": losses,
        "abi_coverage_distribution": coverage_distribution,
        "physical_ranges": physical_ranges,
    }


def write_qc_report(
    report: dict[str, pd.DataFrame | dict],
    output_dir: Path,
    stem: str = "abi_inertia",
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in report.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(output_dir / f"{stem}_{name}.csv", index=False)
        else:
            path = output_dir / f"{stem}_{name}.json"
            path.write_text(
                json.dumps(value, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


def _expected_output_cols(inertia_path: Path) -> set[str]:
    source_cols = set(pq.read_schema(inertia_path).names)
    return {RENAMES.get(col, col) for col in source_cols} | set(
        ABI_OUTPUT_COLS
    )


def _parquet_has_cols(path: Path, required: set[str]) -> bool:
    """Verifica somente o schema, nunca o conteúdo."""
    return required.issubset(set(pq.read_schema(path).names))


def _validate_written_product(
    path: Path,
    expected: pd.DataFrame,
    inertia: pd.DataFrame,
) -> None:
    written = pd.read_parquet(path)
    if len(written) != len(expected):
        raise ValueError("cardinalidade mudou após gravação")
    if not written[MONTHLY_KEYS].equals(expected[MONTHLY_KEYS]):
        raise ValueError("chaves mudaram após gravação")
    for source_col in inertia.columns:
        target_col = RENAMES.get(source_col, source_col)
        if not written[target_col].equals(expected[target_col]):
            raise ValueError(f"coluna preservada mudou: {target_col}")
        if written[target_col].dtype != expected[target_col].dtype:
            raise ValueError(f"dtype preservado mudou: {target_col}")
    missing = set(expected.columns) - set(written.columns)
    if missing:
        raise ValueError(f"colunas ausentes após gravação: {sorted(missing)}")


def _write_atomic(
    product: pd.DataFrame,
    out_path: Path,
    inertia: pd.DataFrame,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        delete=False,
        dir=out_path.parent,
        suffix=".tmp.parquet",
    )
    temp_path = Path(handle.name)
    handle.close()
    try:
        product.to_parquet(temp_path, index=False)
        _validate_written_product(temp_path, product, inertia)
        os.replace(temp_path, out_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def run(
    abi_hourly_path: Path = ABI_HOURLY,
    inertia_path: Path = INERTIA_MONTHLY,
    out_path: Path = OUT,
) -> str:
    """Monta e grava o produto ABI, com skip estritamente por schema."""
    abi_hourly_path = Path(abi_hourly_path)
    inertia_path = Path(inertia_path)
    out_path = Path(out_path)
    required = _expected_output_cols(inertia_path)
    if out_path.exists():
        try:
            complete = _parquet_has_cols(out_path, required)
        except Exception as exc:
            raise RuntimeError(
                f"{out_path.name} corrompido; faça patch/backup local"
            ) from exc
        if complete:
            print(f"[SKIP] {out_path.name}")
            return "SKIP"
        raise RuntimeError(
            f"{out_path.name} tem schema incompleto; faça patch/backup local"
        )

    inertia = pd.read_parquet(inertia_path)
    hourly = pd.read_parquet(abi_hourly_path)
    abi_monthly, _ = aggregate_abi_monthly(hourly)
    product = build_abi_inertia_product(inertia, abi_monthly)
    if product.empty:
        print(f"[WARN] {out_path.name}: zero pixels válidos")
        return "EMPTY"
    _write_atomic(product, out_path, inertia)
    print(f"[DONE] {out_path}")
    return "DONE"


def preflight(
    abi_hourly_path: Path,
    inertia_path: Path,
    qc_dir: Path,
) -> dict[str, pd.DataFrame | dict]:
    inertia = pd.read_parquet(inertia_path)
    hourly = pd.read_parquet(abi_hourly_path)
    abi_monthly, aggregation_qc = aggregate_abi_monthly(hourly)
    product = build_abi_inertia_product(inertia, abi_monthly)
    report = build_qc_report(
        hourly, inertia, abi_monthly, product, aggregation_qc
    )
    write_qc_report(report, qc_dir, "abi_inertia")
    summary = report["summary"]
    print(
        f"[PREFLIGHT] {summary['matched_rows']:,}/"
        f"{summary['product_rows']:,} linhas com ABI"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--abi-hourly", type=Path, default=ABI_HOURLY)
    parser.add_argument(
        "--inertia-monthly", type=Path, default=INERTIA_MONTHLY
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--qc-dir", type=Path, default=DEFAULT_QC_DIR)
    args = parser.parse_args()
    if args.preflight:
        preflight(args.abi_hourly, args.inertia_monthly, args.qc_dir)
    else:
        run(args.abi_hourly, args.inertia_monthly, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
