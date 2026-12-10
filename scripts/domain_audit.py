"""Auditoria do domínio da inversão física Liu/Xue."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


KEY_COLUMNS = ["city_id", "goes_pixel_id", "year", "month"]
STATUS_ORDER = (
    "valid",
    "nonconverged",
    "missing_albedo",
    "nonfinite_operand",
    "phase_singularity",
    "nonpositive_delta_t",
    "nonfinite_P",
)
SUMMARY_REQUIRED_COLUMNS = [
    "season",
    "strata",
    "status",
    "n",
    "denominator",
    "pct",
]
MANIFEST_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "domain_status",
    "domain_valid",
]
REQUIRED_COLUMNS = {
    "summary": SUMMARY_REQUIRED_COLUMNS,
    "manifest": MANIFEST_REQUIRED_COLUMNS,
}
DATASET_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "season",
    "strata",
    "n_valid_hours_previous",
    "dtc_r2_previous",
    "converged_previous",
    "n_valid_hours",
    "dtc_r2",
    "converged",
    "albedo_abi",
    "t_min_solar",
    "t_max_solar",
    "delta_t_fit",
    "transmittance",
    "solar_constant",
    "omega0",
    "P",
]
PHYSICAL_OPERANDS = [
    "t_min_solar",
    "t_max_solar",
    "delta_t_fit",
    "transmittance",
    "solar_constant",
    "omega0",
]
LST_FILL_VALUES_K = (-999.0, 0.0, 65535.0)


def lst_kelvin_to_celsius_qc(values, dqf=None) -> np.ndarray:
    """Aplica QC físico em Kelvin, converte e limita a faixa de uso em Celsius."""
    kelvin = np.asarray(values, dtype=float)
    valid = np.isfinite(kelvin)
    valid &= ~np.isin(kelvin, LST_FILL_VALUES_K)
    valid &= (kelvin >= 200.0) & (kelvin <= 360.0)
    if dqf is not None:
        quality = np.asarray(dqf)
        if quality.shape != kelvin.shape:
            raise ValueError("DQF e LST devem ter a mesma forma")
        valid &= quality == 0

    celsius = kelvin - 273.15
    valid &= np.isfinite(celsius)
    valid &= (celsius >= 0.0) & (celsius <= 70.0)
    return np.where(valid, celsius, np.nan)


def _require_columns(frame: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label}: colunas obrigatórias ausentes: {missing}")


def _numeric_array(series: pd.Series) -> np.ndarray:
    """Normaliza inclusive dtypes anuláveis para float64 com NaN explícito."""
    return pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )


def _true_array(series: pd.Series) -> np.ndarray:
    """Converte booleanos anuláveis; ausente nunca é tratado como verdadeiro."""
    return series.eq(True).fillna(False).to_numpy(dtype=bool)


def _phase_singularity(frame: pd.DataFrame) -> pd.Series:
    omega = _numeric_array(frame["omega0"])
    t_max = _numeric_array(frame["t_max_solar"])
    # origem no meio-dia solar (Xue & Cracknell, 1995); tan tem período π, logo b não muda
    theta = omega * (t_max - 12.0) * 3600.0
    tan_theta = np.tan(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = tan_theta / (1.0 - tan_theta)
        singular = (
            (np.abs(1.0 - tan_theta) < 1e-12)
            | (np.abs(b) < 1e-12)
            | (np.abs(1.0 + b) < 1e-12)
            | (np.abs(1.0 + b * np.sqrt(2.0)) < 1e-12)
        )
        den1_sq = 1.0 + 1.0 / b + 1.0 / (2.0 * b**2)
        den2_sq = 2.0 + np.sqrt(2.0) / b + 1.0 / (2.0 * b**2)
        singular |= (den1_sq <= 0.0) | (den2_sq <= 0.0)
    singular &= np.isfinite(omega) & np.isfinite(t_max)
    return pd.Series(singular, index=frame.index)


def classify_domain(frame: pd.DataFrame) -> pd.Series:
    """Classifica cada linha elegível em exatamente um status de domínio."""
    _require_columns(frame, DATASET_REQUIRED_COLUMNS, "dataset analítico")
    status = pd.Series(pd.NA, index=frame.index, dtype="string")

    def assign(mask, value: str) -> None:
        status.loc[status.isna() & mask] = value

    albedo = _numeric_array(frame["albedo_abi"])
    missing_albedo = ~np.isfinite(albedo)
    converged = np.where(
        missing_albedo,
        _true_array(frame["converged_previous"]),
        _true_array(frame["converged"]),
    )
    assign(~converged, "nonconverged")
    assign(missing_albedo, "missing_albedo")

    finite_operands = np.ones(len(frame), dtype=bool)
    for column in PHYSICAL_OPERANDS:
        finite_operands &= np.isfinite(_numeric_array(frame[column]))
    assign(~finite_operands, "nonfinite_operand")

    assign(_phase_singularity(frame), "phase_singularity")

    delta_t = _numeric_array(frame["delta_t_fit"])
    assign(delta_t <= 0.0, "nonpositive_delta_t")

    active_p = _numeric_array(frame["P"])
    assign(~np.isfinite(active_p), "nonfinite_P")
    status = status.fillna("valid")
    return status


def _summarize(domain: pd.DataFrame) -> pd.DataFrame:
    if domain.empty:
        detail = pd.DataFrame(columns=SUMMARY_REQUIRED_COLUMNS)
    else:
        detail = (
            domain.groupby(
                ["season", "strata", "domain_status"],
                dropna=False,
                observed=True,
            )
            .size()
            .rename("n")
            .reset_index()
            .rename(columns={"domain_status": "status"})
        )
        denominators = (
            domain.groupby(["season", "strata"], dropna=False)
            .size()
            .rename("denominator")
            .reset_index()
        )
        detail = detail.merge(
            denominators, on=["season", "strata"], validate="many_to_one"
        )
        detail["pct"] = 100.0 * detail["n"] / detail["denominator"]
        detail["_status_order"] = pd.Categorical(
            detail["status"], categories=STATUS_ORDER, ordered=True
        )
        detail = detail.sort_values(
            ["season", "strata", "_status_order"], kind="stable"
        ).drop(columns="_status_order")

    denominator = len(domain)
    total = pd.DataFrame(
        [
            {
                "season": "TOTAL",
                "strata": "TOTAL",
                "status": "total",
                "n": denominator,
                "denominator": denominator,
                "pct": 100.0 if denominator else 0.0,
            }
        ]
    )
    return pd.concat([detail, total], ignore_index=True)[
        SUMMARY_REQUIRED_COLUMNS
    ]


def audit_domain(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | str]]:
    """Constrói manifesto, resumo e gate sem condicionar o denominador a P."""
    _require_columns(dataset, DATASET_REQUIRED_COLUMNS, "dataset analítico")
    missing_albedo = ~np.isfinite(_numeric_array(dataset["albedo_abi"]))
    active_eligible = (
        ~missing_albedo
        & (_numeric_array(dataset["n_valid_hours"]) >= 18)
        & (_numeric_array(dataset["dtc_r2"]) >= 0.95)
    )
    fallback_eligible = (
        missing_albedo
        & (_numeric_array(dataset["n_valid_hours_previous"]) >= 18)
        & (_numeric_array(dataset["dtc_r2_previous"]) >= 0.95)
    )
    denominator = dataset.loc[active_eligible | fallback_eligible].copy()
    if denominator.duplicated(KEY_COLUMNS).any():
        raise ValueError("manifesto de domínio contém chaves duplicadas")

    denominator["domain_status"] = classify_domain(denominator)
    denominator["domain_valid"] = denominator["domain_status"].eq("valid")
    manifest = denominator[MANIFEST_REQUIRED_COLUMNS].reset_index(drop=True)
    summary = _summarize(denominator)

    failure_pct = (
        100.0 * float((~manifest["domain_valid"]).sum()) / len(manifest)
        if len(manifest)
        else 0.0
    )
    gate = {
        "domain_gate": "PASS" if failure_pct <= 5.0 else "RESTRICTED",
        "failure_pct": failure_pct,
    }
    return manifest, summary, gate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.meta.json")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if frame.empty:
        print(f'[WARN] {path.name}: zero pixels válidos')


def _write_sidecar(path: Path, metadata: dict) -> None:
    _sidecar_path(path).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_domain_audit(
    dataset_path: Path,
    out_path: Path,
    *,
    command: str,
    seed: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê o dataset analítico e grava resumo, manifesto e sidecars verificáveis."""
    dataset_path = Path(dataset_path)
    out_path = Path(out_path)
    manifest_path = out_path.parent / "inversion_domain_manifest.csv"
    dataset = pd.read_parquet(
        dataset_path, columns=DATASET_REQUIRED_COLUMNS
    )
    manifest, summary, gate = audit_domain(dataset)

    _write_csv(manifest, manifest_path)
    _write_csv(summary, out_path)

    dataset_hash = sha256_file(dataset_path)
    manifest_hash = sha256_file(manifest_path)
    common = {
        "dataset_sha256": dataset_hash,
        "domain_manifest_sha256": manifest_hash,
        "command": command,
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        **gate,
    }
    _write_sidecar(
        manifest_path,
        {**common, "output_sha256": manifest_hash},
    )
    _write_sidecar(
        out_path,
        {**common, "output_sha256": sha256_file(out_path)},
    )
    return summary, manifest, common


def _read_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def read_domain_audit(
    out_path: Path,
    dataset_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê outputs somente após validar schemas, sidecars e hashes."""
    out_path = Path(out_path)
    manifest_path = out_path.parent / "inversion_domain_manifest.csv"
    summary_meta = _read_sidecar(out_path)
    manifest_meta = _read_sidecar(manifest_path)

    for key in ("dataset_sha256", "domain_manifest_sha256"):
        if (
            not isinstance(summary_meta.get(key), str)
            or summary_meta.get(key) != manifest_meta.get(key)
        ):
            raise ValueError(f"{key} divergente entre sidecars")

    actual_manifest_hash = sha256_file(manifest_path)
    if any(
        meta.get("domain_manifest_sha256") != actual_manifest_hash
        for meta in (summary_meta, manifest_meta)
    ):
        raise ValueError("hash do manifesto de domínio divergente")
    if summary_meta.get("output_sha256") != sha256_file(out_path):
        raise ValueError("hash da tabela de resumo divergente")
    if manifest_meta.get("output_sha256") != actual_manifest_hash:
        raise ValueError("hash do manifesto divergente")
    if dataset_path is not None:
        dataset_hash = sha256_file(Path(dataset_path))
        if any(
            meta.get("dataset_sha256") != dataset_hash
            for meta in (summary_meta, manifest_meta)
        ):
            raise ValueError("hash do dataset divergente")

    summary = pd.read_csv(out_path)
    manifest = pd.read_csv(manifest_path)
    if list(summary.columns) != SUMMARY_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de resumo divergente")
    if list(manifest.columns) != MANIFEST_REQUIRED_COLUMNS:
        raise ValueError("schema do manifesto divergente")
    if manifest.duplicated(KEY_COLUMNS).any():
        raise ValueError("manifesto de domínio contém chaves duplicadas")
    if not manifest["domain_valid"].eq(
        manifest["domain_status"].eq("valid")
    ).all():
        raise ValueError("domain_valid diverge de domain_status")
    return summary, manifest, summary_meta
