"""Contrastes de substituição composicional no domínio físico congelado."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

try:
    from .paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        MANIFEST_REQUIRED_COLUMNS,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        sha256_file,
    )
except ImportError:
    from paired_contrasts import (
        FROZEN_DOMAIN_MANIFEST_SHA256,
        KEY_COLUMNS,
        MANIFEST_REQUIRED_COLUMNS,
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _reject_duplicate_keys,
        _require_columns,
        _sha256_bytes,
        _sidecar_path,
        _transactional_replace,
        sha256_file,
    )


COMPOSITION = {
    "urbano": "frac_urbano",
    "floresta": "frac_floresta",
    "agropecuaria": "frac_agropecuaria",
    "agua": "frac_agua",
    "outros": "frac_outros",
}
COMPOSITION_COLUMNS = list(COMPOSITION.values())
TERRESTRIAL_PARTS = ("urbano", "floresta", "agropecuaria", "outros")
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
SUBSTITUTION_PP = 10.0
ZERO_REPLACEMENT = 0.001
ZERO_REPLACEMENT_METHOD = "multiplicative_0.1pp"
WATER_BIN_VERSION = "water_fraction_bins_v1"
WATER_LABELS = ("<1", "1-5", "5-15", "15-30", "30-50", ">50")
WATER_EDGES = (0.0, 1.0, 5.0, 15.0, 30.0, 50.0, 100.0)
WATER_BIN_DEFINITION = (
    "[0,1), [1,5), [5,15), [15,30), [30,50], (50,100]"
)

DATASET_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "season",
    "strata",
    "P",
    "n_valid_hours",
    "dtc_r2",
    *COMPOSITION_COLUMNS,
]
CONTRAST_REQUIRED_COLUMNS = [
    "source",
    "target",
    "substitution_pp",
    "season",
    "estimate",
    "ci_low",
    "ci_high",
    "n_pairs",
    "n_cities",
    "status",
    "unit",
]
WATER_REQUIRED_COLUMNS = [
    "bin_version",
    "water_bin",
    "lower_pp",
    "upper_pp",
    "median_P",
    "n",
    "n_cities",
    "monotonic_increasing",
    "evidence_type",
    "status",
    "unit",
]
OUTPUT_NAMES = {
    "contrasts": "tabS_compositional_substitution.csv",
    "water": "tab_water_control.csv",
}


def _numeric_frame(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.column_stack(
        [
            pd.to_numeric(frame[column], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            for column in columns
        ]
    )


def normalize_composition(
    frame: pd.DataFrame,
    *,
    zero_replacement: float = ZERO_REPLACEMENT,
) -> pd.DataFrame:
    """Fecha cinco frações em 1 e substitui zeros multiplicativamente.

    Linhas com NA, infinito, parte negativa ou fechamento nulo são devolvidas
    integralmente como NA. A substituição dá 0,1 ponto percentual a cada zero
    e reduz proporcionalmente apenas as partes originalmente positivas.
    """
    _require_columns(frame, COMPOSITION_COLUMNS, "composição")
    if not 0.0 < zero_replacement < 1.0 / len(COMPOSITION_COLUMNS):
        raise ValueError("zero_replacement incompatível com o fechamento")
    raw = _numeric_frame(frame, COMPOSITION_COLUMNS)
    result = np.full(raw.shape, np.nan, dtype=float)
    totals = np.sum(raw, axis=1)
    valid = (
        np.isfinite(raw).all(axis=1)
        & (raw >= 0.0).all(axis=1)
        & np.isfinite(totals)
        & (totals > 0.0)
    )
    closed = raw[valid] / totals[valid, None]
    for row_index, row in enumerate(closed):
        zero = row == 0.0
        n_zero = int(zero.sum())
        if n_zero:
            row = row.copy()
            row[zero] = zero_replacement
            row[~zero] *= 1.0 - n_zero * zero_replacement
        result[np.flatnonzero(valid)[row_index]] = row / row.sum()
    return pd.DataFrame(
        result, columns=COMPOSITION_COLUMNS, index=frame.index
    )


def ilr_coordinates(composition: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Transforma uma composição estritamente positiva em coordenadas ILR."""
    values = np.asarray(composition, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(COMPOSITION_COLUMNS):
        raise ValueError("composição deve ter cinco partes")
    if not np.isfinite(values).all() or (values <= 0.0).any():
        raise ValueError("ILR requer composição positiva e finita")
    return np.log(values) @ helmert(values.shape[1], full=False).T


def _empty_contrasts() -> pd.DataFrame:
    return pd.DataFrame(columns=CONTRAST_REQUIRED_COLUMNS)


def estimate_substitution_contrasts(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Estima efeitos preditivos de trocar 10 pp entre coberturas terrestres.

    Cada estação tem um modelo linear em coordenadas ILR. O contraste é a
    diferença média entre as predições após e antes da substituição nas linhas
    observadas com pelo menos 10 pp da cobertura de origem. O IC usa covariância
    robusta com `city_id` como cluster; coeficientes ILR não são reportados como
    propriedades isoladas das coberturas.
    """
    required = [
        "city_id",
        "season",
        "P",
        *COMPOSITION_COLUMNS,
    ]
    _require_columns(frame, required, "dataset composicional")
    if frame.empty:
        return _empty_contrasts()
    rows = []
    part_index = {
        name: COMPOSITION_COLUMNS.index(column)
        for name, column in COMPOSITION.items()
    }
    for season in SEASON_ORDER:
        seasonal = frame.loc[frame["season"].astype(str).eq(season)].copy()
        composition = normalize_composition(seasonal)
        response = pd.to_numeric(seasonal["P"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        city_valid = seasonal["city_id"].notna().to_numpy()
        valid = (
            np.isfinite(composition.to_numpy()).all(axis=1)
            & np.isfinite(response)
            & city_valid
        )
        seasonal = seasonal.loc[valid].reset_index(drop=True)
        values = composition.loc[valid].to_numpy()
        response = response[valid]
        if seasonal.empty:
            continue
        coordinates = ilr_coordinates(values)
        design = add_constant(coordinates, has_constant="add")
        groups = seasonal["city_id"].to_numpy()
        n_model_cities = int(pd.Series(groups).nunique())
        fitted = None
        if (
            n_model_cities >= 2
            and len(seasonal) > design.shape[1]
            and np.linalg.matrix_rank(design) == design.shape[1]
        ):
            try:
                fitted = OLS(response, design).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": groups, "use_correction": True},
                )
            except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
                fitted = None

        for source in TERRESTRIAL_PARTS:
            source_index = part_index[source]
            eligible = values[:, source_index] >= SUBSTITUTION_PP / 100.0
            for target in TERRESTRIAL_PARTS:
                if source == target:
                    continue
                target_index = part_index[target]
                n_pairs = int(eligible.sum())
                n_cities = int(
                    seasonal.loc[eligible, "city_id"].nunique()
                )
                record = {
                    "source": source,
                    "target": target,
                    "substitution_pp": SUBSTITUTION_PP,
                    "season": season,
                    "estimate": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_pairs": n_pairs,
                    "n_cities": n_cities,
                    "status": "insufficient_data",
                    "unit": "P per 10 percentage-point substitution",
                }
                if fitted is not None and n_pairs and n_cities >= 2:
                    counterfactual = values[eligible].copy()
                    counterfactual[:, source_index] -= SUBSTITUTION_PP / 100.0
                    counterfactual[:, target_index] += SUBSTITUTION_PP / 100.0
                    counterfactual = normalize_composition(
                        pd.DataFrame(
                            counterfactual,
                            columns=COMPOSITION_COLUMNS,
                        )
                    ).to_numpy()
                    before = coordinates[eligible]
                    after = ilr_coordinates(counterfactual)
                    contrast = np.r_[0.0, (after - before).mean(axis=0)]
                    estimate = float(contrast @ fitted.params)
                    variance = float(contrast @ fitted.cov_params() @ contrast)
                    if np.isfinite(estimate) and np.isfinite(variance):
                        se = float(np.sqrt(max(variance, 0.0)))
                        critical = float(norm.ppf(0.975))
                        record.update(
                            estimate=estimate,
                            ci_low=estimate - critical * se,
                            ci_high=estimate + critical * se,
                            status="ok",
                        )
                rows.append(record)
    return pd.DataFrame(rows, columns=CONTRAST_REQUIRED_COLUMNS)


def build_water_control(frame: pd.DataFrame) -> pd.DataFrame:
    """Resume P por bins versionados de água e testa monotonicidade observada."""
    _require_columns(
        frame, ["city_id", "P", "frac_agua"], "controle de água"
    )
    if frame.empty:
        return pd.DataFrame(columns=WATER_REQUIRED_COLUMNS)
    prepared = frame.copy()
    prepared["P"] = pd.to_numeric(prepared["P"], errors="coerce")
    prepared["frac_agua"] = pd.to_numeric(
        prepared["frac_agua"], errors="coerce"
    )
    prepared = prepared.loc[
        np.isfinite(prepared["P"])
        & np.isfinite(prepared["frac_agua"])
        & prepared["frac_agua"].between(0.0, 100.0)
        & prepared["city_id"].notna()
    ].copy()
    if prepared.empty:
        return pd.DataFrame(columns=WATER_REQUIRED_COLUMNS)
    water = prepared["frac_agua"]
    prepared["water_bin"] = pd.Categorical(
        np.select(
            [
                water.lt(1.0),
                water.ge(1.0) & water.lt(5.0),
                water.ge(5.0) & water.lt(15.0),
                water.ge(15.0) & water.lt(30.0),
                water.ge(30.0) & water.le(50.0),
                water.gt(50.0),
            ],
            WATER_LABELS,
            default=None,
        ),
        categories=WATER_LABELS,
        ordered=True,
    )
    summaries = (
        prepared.groupby("water_bin", observed=False)
        .agg(
            median_P=("P", "median"),
            n=("P", "size"),
            n_cities=("city_id", "nunique"),
        )
        .reindex(WATER_LABELS)
    )
    observed_medians = summaries.loc[summaries["n"].gt(0), "median_P"]
    monotonic = bool(
        len(observed_medians) < 2
        or np.diff(observed_medians.to_numpy(dtype=float)).min() >= 0.0
    )
    rows = []
    for index, label in enumerate(WATER_LABELS):
        summary = summaries.loc[label]
        n = int(summary["n"])
        rows.append(
            {
                "bin_version": WATER_BIN_VERSION,
                "water_bin": label,
                "lower_pp": WATER_EDGES[index],
                "upper_pp": WATER_EDGES[index + 1],
                "median_P": float(summary["median_P"]) if n else np.nan,
                "n": n,
                "n_cities": int(summary["n_cities"]),
                "monotonic_increasing": monotonic,
                "evidence_type": "indirect_convergent",
                "status": "ok" if n else "no_data",
                "unit": "P",
            }
        )
    return pd.DataFrame(rows, columns=WATER_REQUIRED_COLUMNS)


def load_compositional_domain(
    dataset_path: Path,
    domain_manifest_path: Path,
    *,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
) -> pd.DataFrame:
    """Lê o physical_v1 e aplica manifesto, horas e R² explicitamente."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    actual_hash = sha256_file(domain_manifest_path)
    if actual_hash.lower() != expected_manifest_sha256.lower():
        raise ValueError(
            "hash do manifesto de domínio divergente: "
            f"esperado={expected_manifest_sha256}; observado={actual_hash}"
        )
    manifest = pd.read_csv(domain_manifest_path)
    _require_columns(
        manifest, MANIFEST_REQUIRED_COLUMNS, "manifesto de domínio"
    )
    _reject_duplicate_keys(manifest, "manifesto de domínio")
    if len(manifest) and not pd.api.types.is_bool_dtype(
        manifest["domain_valid"]
    ):
        raise ValueError("domain_valid deve ser booleano")
    dataset = pd.read_parquet(
        dataset_path, columns=DATASET_REQUIRED_COLUMNS
    )
    _reject_duplicate_keys(dataset, "dataset physical_v1")
    valid_keys = manifest.loc[manifest["domain_valid"], KEY_COLUMNS]
    domain = dataset.merge(
        valid_keys,
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )
    hours = pd.to_numeric(domain["n_valid_hours"], errors="coerce")
    r2 = pd.to_numeric(domain["dtc_r2"], errors="coerce")
    quality = hours.ge(18) & r2.ge(0.95)
    return domain.loc[quality].reset_index(drop=True)


def _paths(table_dir: Path) -> dict[str, Path]:
    return {
        name: Path(table_dir) / filename
        for name, filename in OUTPUT_NAMES.items()
    }


def _warn_if_empty(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        print(f"[WARN] {path.name}: zero pixels válidos")


def write_compositional_analysis(
    dataset_path: Path,
    domain_manifest_path: Path,
    table_dir: Path,
    *,
    command: str,
    expected_manifest_sha256: str = FROZEN_DOMAIN_MANIFEST_SHA256,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Grava contrastes e controle de água numa transação atômica."""
    dataset_path = Path(dataset_path)
    domain_manifest_path = Path(domain_manifest_path)
    table_dir = Path(table_dir)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    domain = load_compositional_domain(
        dataset_path,
        domain_manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    contrasts = estimate_substitution_contrasts(domain)
    water = build_water_control(domain)
    paths = _paths(table_dir)
    payloads = {
        "contrasts": _csv_bytes(
            contrasts, paths["contrasts"], CONTRAST_REQUIRED_COLUMNS
        ),
        "water": _csv_bytes(
            water, paths["water"], WATER_REQUIRED_COLUMNS
        ),
    }
    provenance = {
        "dataset_sha256": sha256_file(dataset_path),
        "domain_manifest_sha256": sha256_file(domain_manifest_path),
        "code_sha256": sha256_file(Path(__file__)),
        "command": command,
        "composition_parts": list(COMPOSITION),
        "closure": "sum_to_one",
        "zero_replacement_method": ZERO_REPLACEMENT_METHOD,
        "zero_replacement_fraction": ZERO_REPLACEMENT,
        "substitution_pp": SUBSTITUTION_PP,
        "inference": "ILR OLS with city-clustered covariance",
        "evidence_type_water": "indirect_convergent",
        "water_bin_version": WATER_BIN_VERSION,
        "water_bin_definition": WATER_BIN_DEFINITION,
    }
    states = {
        name: _existing_state(path, payloads[name], provenance)
        for name, path in paths.items()
    }
    divergent = [
        paths[name].name
        for name, (state, _) in states.items()
        if state == "divergent"
    ]
    if divergent and not overwrite_physical_v1:
        raise FileExistsError(
            "outputs divergentes já existem; use "
            "--overwrite-physical-v1 para substituir: "
            + ", ".join(divergent)
        )
    if all(state == "identical" for state, _ in states.values()):
        return contrasts, water, states["contrasts"][1]

    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    contents: dict[Path, bytes] = {}
    for name, path in paths.items():
        metadata = {
            **provenance,
            "timestamp_utc": timestamp,
            "output_sha256": _sha256_bytes(payloads[name]),
        }
        contents[path] = payloads[name]
        contents[_sidecar_path(path)] = _json_bytes(metadata)
    _transactional_replace(contents)
    _warn_if_empty(contrasts, paths["contrasts"])
    _warn_if_empty(water, paths["water"])
    return contrasts, water, {
        **provenance,
        "timestamp_utc": timestamp,
        "output_sha256": _sha256_bytes(payloads["contrasts"]),
    }


write_compositional_contrasts = write_compositional_analysis


def _read_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def read_compositional_analysis(
    table_dir: Path,
    *,
    dataset_path: Path | None = None,
    domain_manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê outputs somente após verificar schemas, chaves e hashes."""
    paths = _paths(Path(table_dir))
    metadata = {name: _read_sidecar(path) for name, path in paths.items()}
    common_keys = (
        "dataset_sha256",
        "domain_manifest_sha256",
        "code_sha256",
        "command",
        "composition_parts",
        "closure",
        "zero_replacement_method",
        "zero_replacement_fraction",
        "substitution_pp",
        "inference",
        "evidence_type_water",
        "water_bin_version",
        "water_bin_definition",
        "timestamp_utc",
    )
    for key in common_keys:
        values = {
            json.dumps(meta.get(key), sort_keys=True)
            for meta in metadata.values()
        }
        if len(values) != 1:
            raise ValueError(f"{key} divergente entre sidecars")
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")
    if dataset_path is not None and metadata["contrasts"][
        "dataset_sha256"
    ] != sha256_file(Path(dataset_path)):
        raise ValueError("hash do dataset divergente")
    if domain_manifest_path is not None and metadata["contrasts"][
        "domain_manifest_sha256"
    ] != sha256_file(Path(domain_manifest_path)):
        raise ValueError("hash do manifesto de domínio divergente")
    contrasts = pd.read_csv(paths["contrasts"])
    water = pd.read_csv(paths["water"])
    if list(contrasts.columns) != CONTRAST_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela composicional divergente")
    if list(water.columns) != WATER_REQUIRED_COLUMNS:
        raise ValueError("schema da tabela de controle de água divergente")
    contrast_keys = ["source", "target", "season"]
    if contrasts[contrast_keys].isna().any().any():
        raise ValueError("tabela composicional contém chaves nulas")
    if contrasts.duplicated(contrast_keys).any():
        raise ValueError("tabela composicional contém chaves duplicadas")
    if water["water_bin"].isna().any():
        raise ValueError("tabela de água contém chave nula")
    if water["water_bin"].duplicated().any():
        raise ValueError("tabela de água contém chaves duplicadas")
    return contrasts, water, metadata["contrasts"]
