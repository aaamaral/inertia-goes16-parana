"""Sensibilidade determinística da inferência física à transmitância."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from paired_contrasts import read_primary_inference


TAU0 = 0.75
SCENARIOS = (0.70, 0.75, 0.80)
OUTPUT_NAME = "tab_transmittance_sensitivity.csv"
SEASONS = ("DJF", "MAM", "JJA", "SON")
ESTIMATOR = "primary_equal_city_mean"
OUTPUT_COLUMNS = (
    "contrast",
    "season",
    "tau",
    "scale_factor",
    "estimate",
    "ci_low",
    "ci_high",
    "interval_type",
    "n_cities",
    "n_pairs",
    "estimator",
    "status",
    "allowed_wording",
    "gate_status",
    "gate_reasons",
)
INFERENCE_FIELDS = (
    "estimate",
    "ci_low",
    "ci_high",
    "n_cities",
    "n_pairs",
    "estimator",
    "status",
    "allowed_wording",
    "gate_status",
    "gate_reasons",
)
SIDECAR_FIELDS = {
    "seasonal_source_sha256",
    "difference_source_sha256",
    "code_sha256",
    "output_sha256",
    "tau0",
    "scenarios",
    "unit",
    "estimator",
    "timestamp_utc",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.meta.json")


def _positive_finite(value: float, label: str) -> float:
    numeric = float(value)
    if not np.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{label} deve ser finito e estritamente positivo")
    return numeric


def _validate_sources(
    seasonal: pd.DataFrame, difference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seasonal_required = ("season", *INFERENCE_FIELDS)
    difference_required = ("contrast", *INFERENCE_FIELDS)
    for frame, required, label in (
        (seasonal, seasonal_required, "tabela sazonal"),
        (difference, difference_required, "tabela de diferença"),
    ):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{label} sem colunas obrigatórias: {missing}")
    seasonal = seasonal.loc[seasonal["estimator"].eq(ESTIMATOR)].copy()
    difference = difference.loc[difference["estimator"].eq(ESTIMATOR)].copy()
    if seasonal.empty or difference.empty:
        raise ValueError(f"estimator ausente: {ESTIMATOR}")
    for frame, required, label in (
        (seasonal, seasonal_required, "tabela sazonal"),
        (difference, difference_required, "tabela de diferença"),
    ):
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{label} contém NA nos campos inferenciais")

    if seasonal.duplicated(["season", "estimator"]).any():
        raise ValueError("tabela sazonal contém chaves duplicadas")
    if difference.duplicated(["contrast", "estimator"]).any():
        raise ValueError("tabela de diferença contém chaves duplicadas")
    if set(seasonal["season"]) != set(SEASONS) or len(seasonal) != len(
        SEASONS
    ):
        raise ValueError(f"estações devem ser exatamente {SEASONS}")
    if difference["contrast"].tolist() != ["SON-DJF"]:
        raise ValueError("diferença deve ser exatamente SON-DJF")

    seasonal_ordered = (
        seasonal.set_index("season").loc[list(SEASONS)].reset_index()
    )
    return seasonal_ordered, difference.reset_index(drop=True)


def build_transmittance_sensitivity(
    seasonal: pd.DataFrame,
    difference: pd.DataFrame,
    scenarios: Iterable[float] = SCENARIOS,
    *,
    tau0: float = TAU0,
) -> pd.DataFrame:
    """Reescala estimativas e ICs pela razão linear ``tau / tau0``."""
    baseline = _positive_finite(tau0, "tau0")
    scenario_values = tuple(
        _positive_finite(value, "cenário de transmitância")
        for value in scenarios
    )
    if not scenario_values:
        raise ValueError("cenários de transmitância não podem ser vazios")
    if len(set(scenario_values)) != len(scenario_values):
        raise ValueError("cenários de transmitância contêm duplicatas")
    seasonal_valid, difference_valid = _validate_sources(
        seasonal, difference
    )

    sources = [
        *[
            ("urban-minus-surroundings", season, row)
            for season, row in zip(
                SEASONS, seasonal_valid.to_dict("records"), strict=True
            )
        ],
        ("SON-DJF", "SON-DJF", difference_valid.iloc[0].to_dict()),
    ]
    rows = []
    for contrast, season, source in sources:
        for tau in scenario_values:
            factor = tau / baseline
            rows.append(
                {
                    "contrast": contrast,
                    "season": season,
                    "tau": tau,
                    "scale_factor": factor,
                    "estimate": float(source["estimate"]) * factor,
                    "ci_low": float(source["ci_low"]) * factor,
                    "ci_high": float(source["ci_high"]) * factor,
                    "interval_type": "sample_BCa_95CI",
                    "n_cities": source["n_cities"],
                    "n_pairs": source["n_pairs"],
                    "estimator": source["estimator"],
                    "status": source["status"],
                    "allowed_wording": source["allowed_wording"],
                    "gate_status": source["gate_status"],
                    "gate_reasons": source["gate_reasons"],
                }
            )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def load_primary_sources(
    seasonal_path: Path, difference_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Abre as duas entradas pelo leitor canônico e seus sidecars."""
    seasonal_path = Path(seasonal_path)
    difference_path = Path(difference_path)
    if seasonal_path.parent != difference_path.parent:
        raise ValueError("entradas primárias devem estar no mesmo diretório")
    if seasonal_path.name != "tab_primary_bootstrap.csv":
        raise ValueError("arquivo sazonal canônico divergente")
    if difference_path.name != "tab_primary_djf_son_difference.csv":
        raise ValueError("arquivo de diferença canônico divergente")
    seasonal, difference, _ = read_primary_inference(seasonal_path.parent)
    return seasonal, difference


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _json_bytes(metadata: dict) -> bytes:
    return (
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _atomic_write_pair(payloads: dict[Path, bytes]) -> None:
    staged: dict[Path, Path] = {}
    try:
        for destination, content in payloads.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, raw_path = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".stage",
                dir=destination.parent,
            )
            stage = Path(raw_path)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            staged[destination] = stage
        for destination, stage in staged.items():
            os.replace(stage, destination)
    finally:
        for stage in staged.values():
            if stage.exists():
                stage.unlink()


def write_transmittance_sensitivity(
    seasonal_path: Path,
    difference_path: Path,
    out_path: Path,
    *,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Gera a tabela canônica e seu sidecar sem overwrite implícito."""
    seasonal_path = Path(seasonal_path)
    difference_path = Path(difference_path)
    out_path = Path(out_path)
    if out_path.name != OUTPUT_NAME:
        raise ValueError(f"saída deve se chamar {OUTPUT_NAME}")
    if out_path.parent.name != "tabelas_physical_v1":
        raise ValueError("saída deve ficar em tabelas_physical_v1")

    seasonal, difference = load_primary_sources(
        seasonal_path, difference_path
    )
    result = build_transmittance_sensitivity(seasonal, difference)
    csv_payload = _csv_bytes(result)
    metadata = {
        "seasonal_source_sha256": sha256_file(seasonal_path),
        "difference_source_sha256": sha256_file(difference_path),
        "code_sha256": sha256_file(Path(__file__)),
        "output_sha256": hashlib.sha256(csv_payload).hexdigest(),
        "tau0": TAU0,
        "scenarios": list(SCENARIOS),
        "unit": "J m-2 K-1 s-1/2",
        "estimator": ESTIMATOR,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    sidecar = _sidecar_path(out_path)
    if out_path.exists() or sidecar.exists():
        identical = (
            out_path.exists()
            and sidecar.exists()
            and out_path.read_bytes() == csv_payload
        )
        if identical:
            stored = json.loads(sidecar.read_text(encoding="utf-8"))
            comparable = {
                key: value
                for key, value in metadata.items()
                if key != "timestamp_utc"
            }
            stored_comparable = {
                key: value
                for key, value in stored.items()
                if key != "timestamp_utc"
            }
            identical = comparable == stored_comparable
        if identical:
            return pd.read_csv(out_path), stored
        if not overwrite_physical_v1:
            raise FileExistsError(
                "output divergente; use overwrite_physical_v1 explicitamente"
            )

    _atomic_write_pair(
        {out_path: csv_payload, sidecar: _json_bytes(metadata)}
    )
    if result.empty:
        print(f"[WARN] {out_path.name}: zero pixels válidos")
    return pd.read_csv(out_path), metadata


def read_transmittance_sensitivity(
    out_path: Path,
    *,
    seasonal_path: Path | None = None,
    difference_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Lê a sensibilidade após validar schema, sidecar e hashes."""
    out_path = Path(out_path)
    sidecar = _sidecar_path(out_path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if set(metadata) != SIDECAR_FIELDS:
        raise ValueError("schema do sidecar divergente")
    if metadata["output_sha256"] != sha256_file(out_path):
        raise ValueError("hash da saída divergente")
    if metadata["code_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("hash do código divergente")
    if seasonal_path is not None and metadata[
        "seasonal_source_sha256"
    ] != sha256_file(Path(seasonal_path)):
        raise ValueError("hash da entrada sazonal divergente")
    if difference_path is not None and metadata[
        "difference_source_sha256"
    ] != sha256_file(Path(difference_path)):
        raise ValueError("hash da entrada de diferença divergente")
    frame = pd.read_csv(out_path)
    if tuple(frame.columns) != OUTPUT_COLUMNS:
        raise ValueError("schema da sensibilidade divergente")
    if frame.duplicated(["contrast", "season", "tau"]).any():
        raise ValueError("sensibilidade contém chaves duplicadas")
    return frame, metadata
