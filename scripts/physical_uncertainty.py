"""Recuperação sintética e incerteza paramétrica da inversão Liu/Xue."""

from __future__ import annotations

import itertools
import hashlib
import json
import math
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

try:
    from .domain_audit import lst_kelvin_to_celsius_qc
    from .paired_contrasts import (
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _sidecar_path,
        _transactional_replace,
        sha256_file,
    )
    from .thermal_inertia import (
        LIUXUE_OMEGA_D,
        SOLAR_NOON_H,
        S0,
        thermal_inertia_liuxue,
    )
except ImportError:
    from domain_audit import lst_kelvin_to_celsius_qc
    from paired_contrasts import (
        _csv_bytes,
        _existing_state,
        _json_bytes,
        _sidecar_path,
        _transactional_replace,
        sha256_file,
    )
    from thermal_inertia import (
        LIUXUE_OMEGA_D,
        SOLAR_NOON_H,
        S0,
        thermal_inertia_liuxue,
    )


KEY_COLUMNS = ["city_id", "goes_pixel_id", "year", "month"]
PAIR_COLUMNS = ["city_id", "year", "month"]
DTC_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "season",
    "strata",
    "albedo_abi",
    "dtc_rmse",
    "t_min_solar",
    "t_max_solar",
    "temperature_min_fit",
    "temperature_max_fit",
    "lat",
    "doy",
]
MANIFEST_REQUIRED_COLUMNS = [
    *KEY_COLUMNS,
    "domain_status",
    "domain_valid",
]
PAIRS_REQUIRED_COLUMNS = [
    *PAIR_COLUMNS,
    "season",
    "P_urban",
    "P_surroundings",
    "delta",
    "n_urban",
    "n_surroundings",
]
UNCERTAINTY_REQUIRED_COLUMNS = [
    "claim",
    "season",
    "median",
    "p2_5",
    "p97_5",
    "n_pixels",
    "n_pairs",
    "n_cities",
    "n_draws",
    "invalid_draw_fraction",
    "invalid_pixel_draw_fraction",
    "status",
    "gate_status",
    "gate_reasons",
]
SYNTHETIC_REQUIRED_COLUMNS = [
    "case_id",
    "lat_deg",
    "doy",
    "albedo",
    "delta_t",
    "t_max_solar",
    "t_min_solar",
    "expected_P",
    "recovered_P",
    "noiseless_relative_error_pct",
    "noisy_median_P",
    "noisy_p2_5",
    "noisy_p97_5",
    "noisy_relative_error_pct",
    "n_replicas",
    "invalid_replicas",
    "invalid_replica_fraction",
    "status",
    "domain_reason",
    "gate_median_error_pct",
    "gate_p95_error_pct",
    "gate_status",
]
OUTPUT_NAMES = {
    "uncertainty": "tab_physical_uncertainty.csv",
    "synthetic": "tab_synthetic_recovery.csv",
}
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
UNCERTAINTY_STREAM_NAMES = (
    "albedo",
    "temperature_min",
    "temperature_max",
    "t_min",
    "t_max",
)
UNCERTAINTY_STREAM_IDS = MappingProxyType(
    {
        "albedo": 101,
        "temperature_min": 102,
        "temperature_max": 103,
        "t_min": 104,
        "t_max": 105,
    }
)
UNCERTAINTY_MODEL_VERSION = "physical_uncertainty_v2_fixed_tau"
TAU0 = 0.75
SYNTHETIC_LEVELS = {
    "lat_deg": (-30.0, -25.0, -20.0),
    "doy": (15, 105, 196, 288),
    "albedo": (0.10, 0.20, 0.35),
    "delta_t": (3.0, 10.0, 20.0, 30.0),
    "t_max_solar": (12.5, 13.5, 14.5),
    "t_min_solar": (4.0, 5.0, 6.0),
}
SYNTHETIC_DOMAIN_PROBES = (
    {
        "lat_deg": -25.0,
        "doy": 105,
        "albedo": -0.01,
        "delta_t": 10.0,
        "t_max_solar": 13.5,
        "t_min_solar": 5.0,
    },
    {
        "lat_deg": -25.0,
        "doy": 105,
        "albedo": 0.20,
        "delta_t": 0.0,
        "t_max_solar": 13.5,
        "t_min_solar": 5.0,
    },
    {
        "lat_deg": -25.0,
        "doy": 0,
        "albedo": 0.20,
        "delta_t": 10.0,
        "t_max_solar": 13.5,
        "t_min_solar": 5.0,
    },
    {
        "lat_deg": -25.0,
        "doy": 105,
        "albedo": 0.20,
        "delta_t": 10.0,
        "t_max_solar": 12.0,  # meio-dia solar: b = 0
        "t_min_solar": 5.0,
    },
)


@dataclass
class UncertaintyRNGBundle:
    seed: int
    stream_names: tuple[str, ...]
    generators: dict[str, np.random.Generator]

    @property
    def names(self) -> tuple[str, ...]:
        return self.stream_names

    def __getitem__(self, name: str) -> np.random.Generator:
        return self.generators[name]


def make_uncertainty_rng_bundle(
    seed: int,
    names: tuple[str, ...] = UNCERTAINTY_STREAM_NAMES,
) -> UncertaintyRNGBundle:
    effective_names = tuple(names)
    return UncertaintyRNGBundle(
        seed=seed,
        stream_names=effective_names,
        generators={
            name: np.random.default_rng(
                np.random.SeedSequence(
                    seed, spawn_key=(UNCERTAINTY_STREAM_IDS[name],)
                )
            )
            for name in effective_names
        },
    )


def _require_columns(
    frame: pd.DataFrame, required: list[str], label: str
) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label}: colunas obrigatórias ausentes: {missing}")


def _reject_bad_keys(
    frame: pd.DataFrame, columns: list[str], label: str
) -> None:
    nulls = [column for column in columns if frame[column].isna().any()]
    if nulls:
        raise ValueError(f"{label} contém NA nas chaves obrigatórias: {nulls}")
    if frame.duplicated(columns).any():
        raise ValueError(f"{label} contém chaves duplicadas")


def _numeric(
    frame: pd.DataFrame, column: str, label: str
) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: {column} contém valor não finito")
    return values


def independent_liuxue_oracle(
    *,
    albedo: float,
    delta_t: float,
    t_max_solar: float,
    t_min_solar: float,
    lat_deg: float,
    doy: int,
    transmittance: float = 0.75,
    solar_constant: float = 1367.0,
    omega_d: float = 7.272e-5,
) -> dict[str, float | str]:
    """Transcreve as equações publicadas sem usar a implementação produtiva."""
    values = (
        albedo,
        delta_t,
        t_max_solar,
        t_min_solar,
        lat_deg,
        doy,
        transmittance,
        solar_constant,
        omega_d,
    )
    if not all(math.isfinite(value) for value in values):
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": "nonfinite_operand",
        }
    if not 0.0 <= albedo <= 1.0:
        reason = "albedo_out_of_range"
    elif delta_t <= 0.0:
        reason = "nonpositive_delta_t"
    elif not -90.0 <= lat_deg <= 90.0 or not 1 <= int(doy) <= 366:
        reason = "solar_geometry_out_of_range"
    elif transmittance <= 0.0 or solar_constant <= 0.0 or omega_d <= 0.0:
        reason = "nonpositive_radiative_operand"
    else:
        reason = ""
    if reason:
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": reason,
        }

    gamma = 2.0 * math.pi * (int(doy) - 1.0) / 365.25
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )
    latitude = math.radians(lat_deg)
    phi_argument = math.tan(declination) * math.tan(latitude)
    if not -1.0 <= phi_argument <= 1.0:
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": "polar_geometry",
        }
    phi = math.acos(phi_argument)
    a1 = (
        2.0
        / math.pi
        * math.sin(declination)
        * math.sin(latitude)
        * math.sin(phi)
        + math.cos(declination)
        * math.cos(latitude)
        * (math.sin(2.0 * phi) + 2.0 * phi)
        / (2.0 * math.pi)
    )
    a2 = (
        math.sin(declination)
        * math.sin(latitude)
        * math.sin(2.0 * phi)
        / math.pi
        + 2.0
        * math.cos(declination)
        * math.cos(latitude)
        / (3.0 * math.pi)
        * (
            2.0 * math.sin(2.0 * phi) * math.cos(phi)
            - math.cos(2.0 * phi) * math.sin(phi)
        )
    )
    theta_max = omega_d * (t_max_solar - SOLAR_NOON_H) * 3600.0  # origem no meio-dia (Xue & Cracknell, 1995)
    tangent = math.tan(theta_max)
    if abs(1.0 - tangent) < 1e-12:
        reason = "phase_singularity"
    else:
        b = tangent / (1.0 - tangent)
        reason = (
            "phase_singularity"
            if (
                abs(b) < 1e-12
                or abs(1.0 + b) < 1e-12
                or abs(1.0 + b * math.sqrt(2.0)) < 1e-12
            )
            else ""
        )
    if reason:
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": reason,
        }
    delta1 = math.atan(b / (1.0 + b))
    delta2 = math.atan(
        b * math.sqrt(2.0) / (1.0 + b * math.sqrt(2.0))
    )
    denominator1 = 1.0 + 1.0 / b + 1.0 / (2.0 * b**2)
    denominator2 = (
        2.0 + math.sqrt(2.0) / b + 1.0 / (2.0 * b**2)
    )
    if denominator1 <= 0.0 or denominator2 <= 0.0:
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": "negative_phase_denominator",
        }
    theta_min = omega_d * (t_min_solar - SOLAR_NOON_H) * 3600.0
    harmonic = (
        a1
        * (
            math.cos(theta_min - delta1)
            - math.cos(theta_max - delta1)
        )
        / math.sqrt(denominator1)
        + a2
        * (
            math.cos(2.0 * theta_min - delta2)
            - math.cos(2.0 * theta_max - delta2)
        )
        / math.sqrt(denominator2)
    )
    expected = (
        (1.0 - albedo)
        * solar_constant
        * transmittance
        / (delta_t * math.sqrt(omega_d))
        * abs(harmonic)
    )
    if not math.isfinite(expected):
        return {
            "expected_P": float("nan"),
            "status": "out_of_domain",
            "domain_reason": "nonfinite_P",
        }
    return {
        "expected_P": float(expected),
        "status": "valid",
        "domain_reason": "none",
    }


def _liuxue_arrays(
    *,
    albedo,
    delta_t,
    t_max_solar,
    t_min_solar,
    lat_deg,
    doy,
    transmittance,
    solar_constant: float = S0,
    omega_d: float = LIUXUE_OMEGA_D,
) -> np.ndarray:
    """Versão vetorizada, numericamente equivalente à função produtiva."""
    albedo, delta_t, t_max_solar, t_min_solar, lat_deg, doy, tau = (
        np.broadcast_arrays(
            np.asarray(albedo, dtype=float),
            np.asarray(delta_t, dtype=float),
            np.asarray(t_max_solar, dtype=float),
            np.asarray(t_min_solar, dtype=float),
            np.asarray(lat_deg, dtype=float),
            np.asarray(doy, dtype=float),
            np.asarray(transmittance, dtype=float),
        )
    )
    valid = (
        np.isfinite(albedo)
        & np.isfinite(delta_t)
        & np.isfinite(t_max_solar)
        & np.isfinite(t_min_solar)
        & np.isfinite(lat_deg)
        & np.isfinite(doy)
        & np.isfinite(tau)
        & (albedo >= 0.0)
        & (albedo <= 1.0)
        & (delta_t > 0.0)
        & (lat_deg >= -90.0)
        & (lat_deg <= 90.0)
        & (doy >= 1.0)
        & (doy <= 366.0)
        & (tau > 0.0)
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gamma = 2.0 * np.pi * (doy.astype(int) - 1.0) / 365.25
        declination = (
            0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2.0 * gamma)
            + 0.000907 * np.sin(2.0 * gamma)
            - 0.002697 * np.cos(3.0 * gamma)
            + 0.001480 * np.sin(3.0 * gamma)
        )
        latitude = np.radians(lat_deg)
        phi_argument = np.tan(declination) * np.tan(latitude)
        valid &= (phi_argument >= -1.0) & (phi_argument <= 1.0)
        phi = np.arccos(np.clip(phi_argument, -1.0, 1.0))
        a1 = (
            2.0
            / np.pi
            * np.sin(declination)
            * np.sin(latitude)
            * np.sin(phi)
            + np.cos(declination)
            * np.cos(latitude)
            * (np.sin(2.0 * phi) + 2.0 * phi)
            / (2.0 * np.pi)
        )
        a2 = (
            np.sin(declination)
            * np.sin(latitude)
            * np.sin(2.0 * phi)
            / np.pi
            + 2.0
            * np.cos(declination)
            * np.cos(latitude)
            / (3.0 * np.pi)
            * (
                2.0 * np.sin(2.0 * phi) * np.cos(phi)
                - np.cos(2.0 * phi) * np.sin(phi)
            )
        )
        theta_max = omega_d * (t_max_solar - SOLAR_NOON_H) * 3600.0  # origem no meio-dia (Xue & Cracknell, 1995)
        tangent = np.tan(theta_max)
        b = tangent / (1.0 - tangent)
        valid &= (
            (np.abs(1.0 - tangent) >= 1e-12)
            & (np.abs(b) >= 1e-12)
            & (np.abs(1.0 + b) >= 1e-12)
            & (np.abs(1.0 + b * np.sqrt(2.0)) >= 1e-12)
        )
        delta1 = np.arctan(b / (1.0 + b))
        delta2 = np.arctan(
            b * np.sqrt(2.0) / (1.0 + b * np.sqrt(2.0))
        )
        denominator1 = 1.0 + 1.0 / b + 1.0 / (2.0 * b**2)
        denominator2 = (
            2.0 + np.sqrt(2.0) / b + 1.0 / (2.0 * b**2)
        )
        valid &= (denominator1 > 0.0) & (denominator2 > 0.0)
        theta_min = omega_d * (t_min_solar - SOLAR_NOON_H) * 3600.0
        harmonic = (
            a1
            * (
                np.cos(theta_min - delta1)
                - np.cos(theta_max - delta1)
            )
            / np.sqrt(denominator1)
            + a2
            * (
                np.cos(2.0 * theta_min - delta2)
                - np.cos(2.0 * theta_max - delta2)
            )
            / np.sqrt(denominator2)
        )
        result = (
            (1.0 - albedo)
            * solar_constant
            * tau
            / (delta_t * np.sqrt(omega_d))
            * np.abs(harmonic)
        )
    valid &= np.isfinite(result) & (result >= 0.0)
    return np.where(valid, result, np.nan)


def evaluate_uncertainty_operands(
    *,
    albedo,
    temperature_min,
    temperature_max,
    t_min_solar,
    t_max_solar,
    lat_deg,
    doy,
    transmittance,
) -> np.ndarray:
    """Avalia operandos explícitos sem gerar novas inovações aleatórias."""
    return _liuxue_arrays(
        albedo=albedo,
        delta_t=np.asarray(temperature_max) - np.asarray(temperature_min),
        t_max_solar=t_max_solar,
        t_min_solar=t_min_solar,
        lat_deg=lat_deg,
        doy=doy,
        transmittance=transmittance,
    )


def recovery_gate(relative_errors_pct) -> dict[str, float | str]:
    errors = np.asarray(relative_errors_pct, dtype=float)
    errors = errors[np.isfinite(errors)]
    if not len(errors):
        return {
            "median_relative_error_pct": float("nan"),
            "p95_relative_error_pct": float("nan"),
            "gate_status": "RESTRICTED",
        }
    median = float(np.median(errors))
    p95 = float(np.percentile(errors, 95.0))
    return {
        "median_relative_error_pct": median,
        "p95_relative_error_pct": p95,
        "gate_status": (
            "PASS" if median <= 5.0 and p95 <= 15.0 else "RESTRICTED"
        ),
    }


def build_synthetic_recovery(
    *, replicas: int = 1000, seed: int = 42
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Executa o fatorial prescrito e registra casos fora do domínio."""
    if replicas <= 0:
        raise ValueError("replicas deve ser positivo")
    rng = np.random.default_rng(seed)
    names = tuple(SYNTHETIC_LEVELS)
    records = []
    factorial_cases = []
    for case_index, levels in enumerate(
        itertools.product(*(SYNTHETIC_LEVELS[name] for name in names)),
        start=1,
    ):
        factorial_cases.append(
            (f"S{case_index:04d}", dict(zip(names, levels)))
        )
    domain_cases = [
        (f"D{index:03d}", dict(case))
        for index, case in enumerate(SYNTHETIC_DOMAIN_PROBES, start=1)
    ]
    for case_id, case in [*factorial_cases, *domain_cases]:
        oracle = independent_liuxue_oracle(**case)
        base = {
            "case_id": case_id,
            **case,
            "expected_P": oracle["expected_P"],
        }
        if oracle["status"] != "valid":
            records.append(
                {
                    **base,
                    "recovered_P": float("nan"),
                    "noiseless_relative_error_pct": float("nan"),
                    "noisy_median_P": float("nan"),
                    "noisy_p2_5": float("nan"),
                    "noisy_p97_5": float("nan"),
                    "noisy_relative_error_pct": float("nan"),
                    "n_replicas": replicas,
                    "invalid_replicas": replicas,
                    "invalid_replica_fraction": 1.0,
                    "status": "out_of_domain",
                    "domain_reason": oracle["domain_reason"],
                }
            )
            continue

        recovered = thermal_inertia_liuxue(
            albedo=case["albedo"],
            delta_t=case["delta_t"],
            t_max_solar=case["t_max_solar"],
            t_min_solar=case["t_min_solar"],
            lat_deg=case["lat_deg"],
            doy=case["doy"],
        )
        temperature_min = rng.normal(0.0, 0.647, size=replicas)
        temperature_max = rng.normal(
            case["delta_t"], 0.647, size=replicas
        )
        noisy = _liuxue_arrays(
            albedo=case["albedo"],
            delta_t=temperature_max - temperature_min,
            t_max_solar=rng.normal(
                case["t_max_solar"], 10.0 / 60.0, size=replicas
            ),
            t_min_solar=rng.normal(
                case["t_min_solar"], 10.0 / 60.0, size=replicas
            ),
            lat_deg=case["lat_deg"],
            doy=case["doy"],
            transmittance=0.75,
        )
        finite = noisy[np.isfinite(noisy)]
        noisy_median = (
            float(np.median(finite)) if len(finite) else float("nan")
        )
        expected = float(oracle["expected_P"])
        records.append(
            {
                **base,
                "recovered_P": recovered,
                "noiseless_relative_error_pct": (
                    100.0 * abs(recovered - expected) / expected
                ),
                "noisy_median_P": noisy_median,
                "noisy_p2_5": (
                    float(np.percentile(finite, 2.5))
                    if len(finite)
                    else float("nan")
                ),
                "noisy_p97_5": (
                    float(np.percentile(finite, 97.5))
                    if len(finite)
                    else float("nan")
                ),
                "noisy_relative_error_pct": (
                    100.0 * abs(noisy_median - expected) / expected
                    if np.isfinite(noisy_median)
                    else float("nan")
                ),
                "n_replicas": replicas,
                "invalid_replicas": int(replicas - len(finite)),
                "invalid_replica_fraction": float(
                    (replicas - len(finite)) / replicas
                ),
                "status": "valid",
                "domain_reason": "none",
            }
        )

    recovery = pd.DataFrame(records)
    gate = recovery_gate(
        recovery.loc[
            recovery["status"].eq("valid"), "noisy_relative_error_pct"
        ]
    )
    recovery["gate_median_error_pct"] = gate[
        "median_relative_error_pct"
    ]
    recovery["gate_p95_error_pct"] = gate["p95_relative_error_pct"]
    recovery["gate_status"] = gate["gate_status"]
    return recovery[SYNTHETIC_REQUIRED_COLUMNS], gate


def select_uncertainty_universe(
    dtc: pd.DataFrame,
    manifest: pd.DataFrame,
    pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Seleciona todos os pixels dos pares por inner join com domínio válido."""
    _require_columns(dtc, DTC_REQUIRED_COLUMNS, "DTC")
    _require_columns(manifest, MANIFEST_REQUIRED_COLUMNS, "manifesto")
    _require_columns(pairs, PAIRS_REQUIRED_COLUMNS, "pares")
    _reject_bad_keys(dtc, KEY_COLUMNS, "DTC")
    _reject_bad_keys(manifest, KEY_COLUMNS, "manifesto")
    _reject_bad_keys(pairs, PAIR_COLUMNS, "pares")
    if manifest["domain_valid"].isna().any():
        raise ValueError("domain_valid contém NA no manifesto")
    if not pd.api.types.is_bool_dtype(manifest["domain_valid"]):
        raise ValueError("domain_valid deve ser booleano")

    pair_cells = pairs[[*PAIR_COLUMNS, "season"]].copy()
    valid_keys = manifest.loc[manifest["domain_valid"], KEY_COLUMNS]
    expected_valid_keys = valid_keys.merge(
        pair_cells[PAIR_COLUMNS],
        on=PAIR_COLUMNS,
        how="inner",
        validate="many_to_one",
    )
    missing_dtc = expected_valid_keys.merge(
        dtc[KEY_COLUMNS],
        on=KEY_COLUMNS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    n_missing_dtc = int(missing_dtc["_merge"].eq("left_only").sum())
    if n_missing_dtc:
        raise ValueError(
            "pixels válidos ausentes do DTC para os pares: "
            f"{n_missing_dtc}"
        )
    universe = (
        dtc[DTC_REQUIRED_COLUMNS]
        .merge(valid_keys, on=KEY_COLUMNS, how="inner", validate="one_to_one")
        .merge(
            pair_cells,
            on=PAIR_COLUMNS,
            how="inner",
            validate="many_to_one",
            suffixes=("", "_pair"),
        )
    )
    if not universe["season"].astype(str).eq(
        universe["season_pair"].astype(str)
    ).all():
        raise ValueError("season do DTC diverge dos pares")
    universe = universe.drop(columns="season_pair")

    observed_cells = pd.MultiIndex.from_frame(universe[PAIR_COLUMNS])
    expected_cells = pd.MultiIndex.from_frame(pairs[PAIR_COLUMNS])
    missing = expected_cells.difference(observed_cells)
    if len(missing):
        raise ValueError(f"pares sem pixels no domínio válido: {len(missing)}")

    contrast = universe.loc[
        universe["strata"].isin(["urban", "periurban"])
    ]
    coverage = (
        contrast.groupby(PAIR_COLUMNS, sort=False)["strata"]
        .agg(lambda values: frozenset(values))
        .reindex(expected_cells)
    )
    bad_coverage = coverage.map(
        lambda labels: labels != frozenset(("urban", "periurban"))
    )
    if bad_coverage.any():
        raise ValueError(
            "pares sem ambos os estratos urban/periurban no domínio válido: "
            f"{int(bad_coverage.sum())}"
        )
    actual_counts = (
        contrast.groupby([*PAIR_COLUMNS, "strata"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(
            pd.MultiIndex.from_frame(pairs[PAIR_COLUMNS]),
            fill_value=0,
        )
    )
    expected_urban = pd.to_numeric(
        pairs["n_urban"], errors="coerce"
    ).to_numpy(dtype=float)
    expected_surroundings = pd.to_numeric(
        pairs["n_surroundings"], errors="coerce"
    ).to_numpy(dtype=float)
    actual_urban = actual_counts.get(
        "urban", pd.Series(0, index=actual_counts.index)
    ).to_numpy(dtype=float)
    actual_surroundings = actual_counts.get(
        "periurban", pd.Series(0, index=actual_counts.index)
    ).to_numpy(dtype=float)
    count_drift = (
        ~np.isfinite(expected_urban)
        | ~np.isfinite(expected_surroundings)
        | (actual_urban != expected_urban)
        | (actual_surroundings != expected_surroundings)
    )
    if count_drift.any():
        raise ValueError(
            "contagens urban/periurban divergem dos pares: "
            f"{int(count_drift.sum())}"
        )

    for column in (
        "albedo_abi",
        "dtc_rmse",
        "t_min_solar",
        "t_max_solar",
        "temperature_min_fit",
        "temperature_max_fit",
        "lat",
        "doy",
    ):
        _numeric(universe, column, "universo de incerteza")
    if (_numeric(universe, "dtc_rmse", "universo de incerteza") < 0.0).any():
        raise ValueError("dtc_rmse deve ser não negativo")
    return universe.sort_values(
        [*PAIR_COLUMNS, "goes_pixel_id"], kind="stable"
    ).reset_index(drop=True)


def simulate_pixel_uncertainty(
    pixels: pd.DataFrame,
    *,
    draws: int,
    rng_bundle: UncertaintyRNGBundle,
) -> np.ndarray:
    """Gera exatamente ``draws`` valores de P para cada pixel."""
    if draws <= 0:
        raise ValueError("draws deve ser positivo")
    required = [
        "albedo_abi",
        "dtc_rmse",
        "temperature_min_fit",
        "temperature_max_fit",
        "t_min_solar",
        "t_max_solar",
        "lat",
        "doy",
    ]
    _require_columns(pixels, required, "pixels")
    values = {
        column: _numeric(pixels, column, "pixels")[:, None]
        for column in required
    }
    if (values["dtc_rmse"] < 0.0).any():
        raise ValueError("dtc_rmse deve ser não negativo")
    shape = (len(pixels), draws)
    albedo = rng_bundle["albedo"].normal(
        values["albedo_abi"], 0.02, size=shape
    )
    np.clip(albedo, 0.0, 1.0, out=albedo)
    transmittance = np.full(shape, TAU0, dtype=float)
    temperature_min = rng_bundle["temperature_min"].normal(
        values["temperature_min_fit"], values["dtc_rmse"], size=shape
    )
    temperature_max = rng_bundle["temperature_max"].normal(
        values["temperature_max_fit"], values["dtc_rmse"], size=shape
    )
    t_min = rng_bundle["t_min"].normal(
        values["t_min_solar"], 10.0 / 60.0, size=shape
    )
    t_max = rng_bundle["t_max"].normal(
        values["t_max_solar"], 10.0 / 60.0, size=shape
    )
    return evaluate_uncertainty_operands(
        albedo=albedo,
        temperature_min=temperature_min,
        temperature_max=temperature_max,
        t_max_solar=t_max,
        t_min_solar=t_min,
        lat_deg=values["lat"],
        doy=values["doy"],
        transmittance=transmittance,
    )


def _nanmedian(values: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _ordered_seasons(values) -> list[str]:
    present = {str(value) for value in values}
    ordered = [season for season in SEASON_ORDER if season in present]
    return ordered + sorted(present.difference(SEASON_ORDER))


def propagate_monte_carlo(
    universe: pd.DataFrame,
    pairs: pd.DataFrame,
    *,
    draws: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Propaga P até o contraste sazonal com pesos iguais entre cidades."""
    if draws <= 0:
        raise ValueError("draws deve ser positivo")
    _require_columns(universe, DTC_REQUIRED_COLUMNS, "universo")
    _require_columns(pairs, PAIRS_REQUIRED_COLUMNS, "pares")
    _reject_bad_keys(universe, KEY_COLUMNS, "universo")
    _reject_bad_keys(pairs, PAIR_COLUMNS, "pares")

    ordered_pairs = pairs.sort_values(PAIR_COLUMNS, kind="stable").reset_index(
        drop=True
    )
    groups = {
        key: group.reset_index(drop=True)
        for key, group in universe.groupby(PAIR_COLUMNS, sort=False)
    }
    shape = (len(ordered_pairs), draws)
    pair_values = {
        "P_urban": np.full(shape, np.nan),
        "P_surroundings": np.full(shape, np.nan),
        "paired_contrast": np.full(shape, np.nan),
    }
    rng_bundle = make_uncertainty_rng_bundle(seed)
    invalid_pixel_draws = 0
    total_pixel_draws = len(universe) * draws
    pixels_per_pair = np.zeros(len(ordered_pairs), dtype=int)

    for pair_index, pair in enumerate(
        ordered_pairs.itertuples(index=False)
    ):
        key = (pair.city_id, pair.year, pair.month)
        if key not in groups:
            raise ValueError(f"par sem pixels no universo: {key}")
        pixels = groups[key]
        pixels_per_pair[pair_index] = len(pixels)
        values = simulate_pixel_uncertainty(
            pixels, draws=draws, rng_bundle=rng_bundle
        )
        invalid_pixel_draws += int((~np.isfinite(values)).sum())
        urban = values[pixels["strata"].eq("urban").to_numpy()]
        surroundings = values[
            pixels["strata"].eq("periurban").to_numpy()
        ]
        if not len(urban) or not len(surroundings):
            raise ValueError(f"par sem ambos os estratos: {key}")
        pair_values["P_urban"][pair_index] = _nanmedian(urban, axis=0)
        pair_values["P_surroundings"][pair_index] = _nanmedian(
            surroundings, axis=0
        )
        pair_values["paired_contrast"][pair_index] = (
            pair_values["P_urban"][pair_index]
            - pair_values["P_surroundings"][pair_index]
        )

    invalid_pixel_fraction = (
        invalid_pixel_draws / total_pixel_draws
        if total_pixel_draws
        else float("nan")
    )
    records = []
    for season in _ordered_seasons(ordered_pairs["season"]):
        pair_mask = ordered_pairs["season"].astype(str).eq(season).to_numpy()
        selected_pairs = ordered_pairs.loc[pair_mask]
        city_ids = sorted(selected_pairs["city_id"].unique())
        for claim, all_values in pair_values.items():
            selected = all_values[pair_mask]
            city_values = np.full((len(city_ids), draws), np.nan)
            for city_index, city_id in enumerate(city_ids):
                city_mask = selected_pairs["city_id"].eq(city_id).to_numpy()
                city_values[city_index] = _nanmedian(
                    selected[city_mask], axis=0
                )
            complete_draw = np.isfinite(city_values).all(axis=0)
            propagated = np.full(draws, np.nan)
            propagated[complete_draw] = city_values[
                :, complete_draw
            ].mean(axis=0)
            finite = propagated[np.isfinite(propagated)]
            invalid_fraction = float(1.0 - len(finite) / draws)
            reasons = []
            if invalid_pixel_fraction > 0.05:
                reasons.append("invalid_pixel_draw_fraction_gt_5pct")
            if invalid_fraction > 0.05:
                reasons.append("invalid_claim_draw_fraction_gt_5pct")
            gate_status = "PASS" if not reasons else "RESTRICTED"
            records.append(
                {
                    "claim": claim,
                    "season": season,
                    "median": (
                        float(np.median(finite))
                        if len(finite)
                        else float("nan")
                    ),
                    "p2_5": (
                        float(np.percentile(finite, 2.5))
                        if len(finite)
                        else float("nan")
                    ),
                    "p97_5": (
                        float(np.percentile(finite, 97.5))
                        if len(finite)
                        else float("nan")
                    ),
                    "n_pixels": int(pixels_per_pair[pair_mask].sum()),
                    "n_pairs": int(pair_mask.sum()),
                    "n_cities": int(len(city_ids)),
                    "n_draws": int(draws),
                    "invalid_draw_fraction": invalid_fraction,
                    "invalid_pixel_draw_fraction": float(
                        invalid_pixel_fraction
                    ),
                    "status": (
                        "failed"
                        if not len(finite)
                        else (
                            "partial_invalid_draws"
                            if invalid_fraction > 0.0
                            else "ok"
                        )
                    ),
                    "gate_status": gate_status,
                    "gate_reasons": (
                        ";".join(reasons) if reasons else "none"
                    ),
                }
            )
    result = pd.DataFrame(records, columns=UNCERTAINTY_REQUIRED_COLUMNS)
    metadata = {
        "n_pixels": int(len(universe)),
        "n_pairs": int(len(ordered_pairs)),
        "n_cities": int(ordered_pairs["city_id"].nunique()),
        "n_draws": int(draws),
        "invalid_pixel_draws": int(invalid_pixel_draws),
        "total_pixel_draws": int(total_pixel_draws),
        "invalid_pixel_draw_fraction": float(invalid_pixel_fraction),
    }
    return result, metadata


def benchmark_monte_carlo(
    universe: pd.DataFrame,
    *,
    draws: int = 2000,
    seed: int = 42,
    sample_pixels: int = 100,
) -> dict[str, float | int]:
    """Cronometra 100 pixels e extrapola linearmente o núcleo vetorizado."""
    if universe.empty:
        raise ValueError("universo vazio")
    n_sample = min(int(sample_pixels), len(universe))
    sample = universe.iloc[:n_sample].reset_index(drop=True)
    started = time.perf_counter()
    rng_bundle = make_uncertainty_rng_bundle(seed)
    simulate_pixel_uncertainty(sample, draws=draws, rng_bundle=rng_bundle)
    elapsed = time.perf_counter() - started
    projected = elapsed * len(universe) / n_sample
    return {
        "sample_pixels": n_sample,
        "draws": int(draws),
        "elapsed_seconds": float(elapsed),
        "universe_pixels": int(len(universe)),
        "projected_seconds": float(projected),
    }


def _validate_input_sidecar(path: Path) -> dict:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        raise FileNotFoundError(f"sidecar ausente: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("output_sha256") != sha256_file(path):
        raise ValueError(f"hash divergente no sidecar de {path.name}")
    return metadata


def _canonical_rng_provenance(seed: int) -> dict:
    return {
        "root_seed": int(seed),
        "bit_generator": "PCG64",
        "streams": [
            {"name": name, "stream_id": UNCERTAINTY_STREAM_IDS[name]}
            for name in UNCERTAINTY_STREAM_NAMES
        ],
    }


def _canonical_output_provenance(seed: int) -> dict:
    return {
        "transmittance_treatment": "fixed_normalization",
        "tau0": TAU0,
        "uncertainty_model_version": UNCERTAINTY_MODEL_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "rng": _canonical_rng_provenance(seed),
    }


def _warn_if_empty(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        print(f"[WARN] {path.name}: zero pixels válidos")


def write_physical_uncertainty(
    dtc_path: Path,
    domain_manifest_path: Path,
    pairs_path: Path,
    table_dir: Path,
    *,
    command: str,
    draws: int = 2000,
    seed: int = 42,
    overwrite_physical_v1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calcula e grava os dois produtos em uma única transação atômica."""
    if draws != 2000 or seed != 42:
        raise ValueError(
            "outputs canônicos exigem draws=2000 e seed=42"
        )
    dtc_path = Path(dtc_path)
    domain_manifest_path = Path(domain_manifest_path)
    pairs_path = Path(pairs_path)
    table_dir = Path(table_dir)
    if table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError(
            "table_dir deve ser o diretório tabelas_physical_v1; "
            "nenhuma tabela fora dele será alterada"
        )
    _validate_input_sidecar(domain_manifest_path)
    pairs_meta = _validate_input_sidecar(pairs_path)
    manifest_hash = sha256_file(domain_manifest_path)
    if pairs_meta.get("domain_manifest_sha256") != manifest_hash:
        raise ValueError(
            "hash do manifesto diverge da proveniência dos pares"
        )

    dtc = pd.read_parquet(dtc_path, columns=DTC_REQUIRED_COLUMNS)
    manifest = pd.read_csv(domain_manifest_path)
    pairs = pd.read_csv(pairs_path)
    universe = select_uncertainty_universe(dtc, manifest, pairs)
    uncertainty, monte_carlo = propagate_monte_carlo(
        universe, pairs, draws=draws, seed=seed
    )
    synthetic, recovery = build_synthetic_recovery(
        replicas=1000, seed=seed
    )
    paths = {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }
    payloads = {
        "uncertainty": _csv_bytes(
            uncertainty,
            paths["uncertainty"],
            UNCERTAINTY_REQUIRED_COLUMNS,
        ),
        "synthetic": _csv_bytes(
            synthetic,
            paths["synthetic"],
            SYNTHETIC_REQUIRED_COLUMNS,
        ),
    }
    provenance = {
        "dtc_sha256": sha256_file(dtc_path),
        "domain_manifest_sha256": manifest_hash,
        "paired_contrasts_sha256": sha256_file(pairs_path),
        "command": command,
        "draws": int(draws),
        "synthetic_replicas": 1000,
        "seed": int(seed),
        **_canonical_output_provenance(seed),
    }
    states = {
        name: _existing_state(paths[name], payloads[name], provenance)
        for name in paths
    }
    divergent = [
        paths[name].name
        for name, (state, _) in states.items()
        if state == "divergent"
    ]
    if divergent and not overwrite_physical_v1:
        raise FileExistsError(
            "outputs existentes divergem e não foram alterados: "
            f"{divergent}. Use --overwrite-physical-v1 para substituir "
            "explicitamente dentro de tabelas_physical_v1"
        )
    existing_metadata = next(
        (
            metadata
            for state, metadata in states.values()
            if state == "identical" and metadata is not None
        ),
        None,
    )
    rewrite_all = bool(divergent and overwrite_physical_v1)
    timestamp = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        if rewrite_all or existing_metadata is None
        else existing_metadata["timestamp_utc"]
    )
    common = {
        **provenance,
        "timestamp_utc": timestamp,
        "synthetic_gate_status": recovery["gate_status"],
        "synthetic_median_relative_error_pct": recovery[
            "median_relative_error_pct"
        ],
        "synthetic_p95_relative_error_pct": recovery[
            "p95_relative_error_pct"
        ],
        **monte_carlo,
    }
    transaction = {}
    written = []
    for name, path in paths.items():
        state, _ = states[name]
        if state == "identical" and not rewrite_all:
            continue
        metadata = {
            **common,
            "output_sha256": hashlib.sha256(payloads[name]).hexdigest(),
        }
        transaction[path] = payloads[name]
        transaction[_sidecar_path(path)] = _json_bytes(metadata)
        written.append(name)
    if transaction:
        _transactional_replace(transaction)
    for name in written:
        frame = uncertainty if name == "uncertainty" else synthetic
        _warn_if_empty(frame, paths[name])
    if not transaction and existing_metadata is not None:
        common = existing_metadata
    return uncertainty, synthetic, common


def read_physical_uncertainty(
    table_dir: Path,
    *,
    dtc_path: Path | None = None,
    domain_manifest_path: Path | None = None,
    pairs_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Lê produtos somente após validar schemas, sidecars e hashes."""
    table_dir = Path(table_dir)
    paths = {
        name: table_dir / output_name
        for name, output_name in OUTPUT_NAMES.items()
    }
    metadata = {
        name: json.loads(
            _sidecar_path(path).read_text(encoding="utf-8")
        )
        for name, path in paths.items()
    }
    provenance_keys = (
        "dtc_sha256",
        "domain_manifest_sha256",
        "paired_contrasts_sha256",
        "draws",
        "synthetic_replicas",
        "seed",
    )
    reference = metadata["uncertainty"]
    for key in provenance_keys:
        if any(meta.get(key) != reference.get(key) for meta in metadata.values()):
            raise ValueError(f"{key} divergente entre sidecars")
    if (
        reference.get("draws") != 2000
        or reference.get("seed") != 42
        or reference.get("synthetic_replicas") != 1000
    ):
        raise ValueError(
            "outputs canônicos exigem draws=2000, seed=42 e "
            "synthetic_replicas=1000"
        )
    canonical_provenance = _canonical_output_provenance(reference["seed"])
    for name, sidecar_metadata in metadata.items():
        for key, expected in canonical_provenance.items():
            if sidecar_metadata.get(key) != expected:
                raise ValueError(
                    f"{key} divergente no sidecar de {paths[name].name}"
                )
    for name, path in paths.items():
        if metadata[name].get("output_sha256") != sha256_file(path):
            raise ValueError(f"hash de {path.name} divergente")
    checks = (
        (dtc_path, "dtc_sha256"),
        (domain_manifest_path, "domain_manifest_sha256"),
        (pairs_path, "paired_contrasts_sha256"),
    )
    for source, key in checks:
        if source is not None and sha256_file(Path(source)) != reference[key]:
            raise ValueError(f"{key} diverge da entrada informada")
    uncertainty = pd.read_csv(paths["uncertainty"])
    synthetic = pd.read_csv(paths["synthetic"])
    if list(uncertainty.columns) != UNCERTAINTY_REQUIRED_COLUMNS:
        raise ValueError("schema de tab_physical_uncertainty.csv divergente")
    if list(synthetic.columns) != SYNTHETIC_REQUIRED_COLUMNS:
        raise ValueError("schema de tab_synthetic_recovery.csv divergente")
    return uncertainty, synthetic, reference
