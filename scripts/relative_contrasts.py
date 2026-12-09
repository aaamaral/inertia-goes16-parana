"""Contraste urbano-entorno em escala relativa: ln(P_urbano / P_entorno).

Motivação (revisão simulada de 2026-12-08). Entre estações, quase toda a
variação de ln P vem do termo de fase |H| da inversão de Liu/Xue, que depende
da geometria solar e não da superfície. Dentro de uma mesma cidade e mês, cidade
e entorno compartilham latitude, data e forçamento. A razão entre eles cancela a
escala comum, inclusive a transmitância e a constante solar quando estas são
comuns à cidade-mês. Por decisão do autor, esta escala passa a ser a análise
primária. O critério absoluto pré-especificado (``paired_contrasts.py``) fica
como análise secundária.

O pareamento, os estimadores, o bootstrap BCa por cidade e o critério sazonal
são os mesmos de ``paired_contrasts.py``. Só a resposta da cidade-mês muda:
``delta = ln(mediana P_urbano) - ln(mediana P_entorno)``.

Produtos, todos em ``tabelas_physical_v1``:

* ``tab_relative_bootstrap.csv`` e ``tab_relative_djf_son_difference.csv``:
  inferência primária, nos três estimadores.
* ``tab_relative_sensitivity.csv``: variantes do contraste relativo (amplitude
  com a mínima observada, cidades com ≥2 pixels urbanos, limiares de 80% e 90%,
  transmitância de céu claro do ERA5), sempre no estimador primário.
* ``tab_lnP_decomposition.csv``: decomposição de ln P em ln(1−α), −ln ΔT e
  ln|H|, por estação e estrato, e da razão urbano/entorno pelos mesmos termos.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from paired_contrasts import (
    KEY_COLUMNS,
    SEASON_ORDER,
    build_city_month_contrasts,
    infer_primary_seasonal,
    load_analysis_domain,
    sha256_file,
)


PRIMARY_ESTIMATOR = "primary_equal_city_mean"
EXTRA_COLUMNS = [
    "pct_urbano",
    "albedo",
    "delta_t_fit",
    "temperature_max_fit",
    "lst_min",
    "transmittance",
    "solar_constant",
    "omega0",
]
SENSITIVITY_COLUMNS = [
    "variant",
    "description",
    "contrast",
    "season",
    "estimate",
    "ci_low",
    "ci_high",
    "relative_pct",
    "n_cities",
    "n_pairs",
    "gate_status",
    "gate_reasons",
]
OUTPUTS = {
    "seasonal": "tab_relative_bootstrap.csv",
    "difference": "tab_relative_djf_son_difference.csv",
    "sensitivity": "tab_relative_sensitivity.csv",
    "decomposition": "tab_lnP_decomposition.csv",
}


def relative_from_contrasts(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Troca o contraste absoluto pelo log da razão urbano/entorno."""
    urban = pd.to_numeric(contrasts["P_urban"], errors="coerce")
    surroundings = pd.to_numeric(contrasts["P_surroundings"], errors="coerce")
    if not ((urban > 0) & (surroundings > 0)).all():
        raise ValueError("ln da razão exige P_urbano e P_entorno positivos")
    relative = contrasts.copy()
    relative["delta"] = np.log(urban) - np.log(surroundings)
    return relative


def relative_inference(domain: pd.DataFrame, *, n_resamples: int, seed: int):
    contrasts = relative_from_contrasts(build_city_month_contrasts(domain))
    seasonal, difference = infer_primary_seasonal(
        contrasts, n_resamples=n_resamples, seed=seed
    )
    return contrasts, seasonal, difference


def _with_extra_columns(domain: pd.DataFrame, dataset_path: Path) -> pd.DataFrame:
    extra = pd.read_parquet(dataset_path, columns=[*KEY_COLUMNS, *EXTRA_COLUMNS])
    merged = domain.merge(extra, on=KEY_COLUMNS, how="left", validate="one_to_one")
    if merged[EXTRA_COLUMNS].isna().any().any():
        missing = merged[EXTRA_COLUMNS].isna().sum()
        raise ValueError(f"colunas extras ausentes no domínio: {missing[missing > 0].to_dict()}")
    return merged


def variant_observed_minimum(domain: pd.DataFrame) -> pd.DataFrame:
    """P com ΔT = T_max ajustado − mínima observada do composto horário.

    O GOT01 extrapola a mínima até o nascer do sol, abaixo da observada. P é
    inversamente proporcional a ΔT; t_min (dentro de |H|) é mantido.
    """
    observed_dt = domain["temperature_max_fit"] - domain["lst_min"]
    if not (observed_dt > 0).all():
        raise ValueError("ΔT observado não positivo")
    out = domain.copy()
    out["P"] = out["P"] * out["delta_t_fit"] / observed_dt
    return out


def variant_min_urban_pixels(domain: pd.DataFrame, minimum: int = 2) -> pd.DataFrame:
    """Mantém só as cidades que resolvem ao menos ``minimum`` pixels urbanos."""
    urban = domain.loc[domain["strata"].eq("urban")]
    counts = urban.groupby("city_id")["goes_pixel_id"].nunique()
    keep = counts.index[counts >= minimum]
    return domain.loc[domain["city_id"].isin(keep)].copy()


def variant_purity_threshold(domain: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Estrato urbano com fração urbana ≥ ``threshold``; 70%–limiar sai da análise."""
    out = domain.copy()
    urban = out["strata"].eq("urban")
    out.loc[urban & (out["pct_urbano"] < threshold), "strata"] = "excluded"
    return out


def variant_clearsky_tau(domain: pd.DataFrame, clearsky: pd.DataFrame) -> pd.DataFrame:
    """Transmitância de céu claro do ERA5 por pixel-mês no lugar de τ0."""
    keys = ["goes_pixel_id", "year", "month"]
    merged = domain.merge(
        clearsky[[*keys, "tau_era5_clearsky"]], on=keys, how="left", validate="many_to_one"
    )
    if merged["tau_era5_clearsky"].isna().any():
        raise ValueError("pixels-mês sem transmitância de céu claro")
    merged["P"] = merged["P"] * merged["tau_era5_clearsky"] / merged["transmittance"]
    return merged.drop(columns=["tau_era5_clearsky"])


def _primary_rows(variant, description, seasonal, difference):
    rows = []
    for frame, contrast in ((seasonal, "urban-over-surroundings"), (difference, "SON-DJF")):
        selected = frame.loc[frame["estimator"].eq(PRIMARY_ESTIMATOR)]
        for row in selected.to_dict("records"):
            rows.append({
                "variant": variant,
                "description": description,
                "contrast": contrast,
                "season": row.get("season", "SON-DJF"),
                "estimate": row["estimate"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "relative_pct": 100 * (np.exp(row["estimate"]) - 1)
                if contrast != "SON-DJF" else np.nan,
                "n_cities": row["n_cities"],
                "n_pairs": row["n_pairs"],
                "gate_status": row["gate_status"],
                "gate_reasons": row["gate_reasons"],
            })
    return rows


def build_sensitivity(domain, clearsky, *, n_resamples, seed):
    variants = [
        ("baseline", "escala relativa, domínio primário", domain),
        ("observed_minimum", "ΔT com a mínima observada do composto horário",
         variant_observed_minimum(domain)),
        ("min_2_urban_pixels", "só cidades com ≥2 pixels urbanos",
         variant_min_urban_pixels(domain, 2)),
        ("purity_80", "estrato urbano com fração urbana ≥80%",
         variant_purity_threshold(domain, 80.0)),
        ("purity_90", "estrato urbano com fração urbana ≥90%",
         variant_purity_threshold(domain, 90.0)),
    ]
    if clearsky is not None:
        variants.append((
            "era5_clearsky_tau", "transmitância de céu claro do ERA5 por pixel-mês",
            variant_clearsky_tau(domain, clearsky),
        ))
    rows = []
    for name, description, frame in variants:
        _, seasonal, difference = relative_inference(
            frame, n_resamples=n_resamples, seed=seed
        )
        rows.extend(_primary_rows(name, description, seasonal, difference))
    return pd.DataFrame(rows, columns=SENSITIVITY_COLUMNS)


def lnP_terms(domain: pd.DataFrame) -> pd.DataFrame:
    """Termos aditivos de ln P = ln(1−α) − ln ΔT + ln|H| + constante."""
    terms = domain[[*KEY_COLUMNS, "season", "strata"]].copy()
    terms["ln_P"] = np.log(domain["P"])
    terms["ln_one_minus_albedo"] = np.log(1 - domain["albedo"])
    terms["minus_ln_delta_t"] = -np.log(domain["delta_t_fit"])
    constant = (
        np.log(domain["solar_constant"] * domain["transmittance"])
        - 0.5 * np.log(domain["omega0"])
    )
    terms["ln_H"] = (
        terms["ln_P"] - terms["ln_one_minus_albedo"] - terms["minus_ln_delta_t"] - constant
    )
    return terms


TERM_COLUMNS = ["ln_P", "ln_one_minus_albedo", "minus_ln_delta_t", "ln_H"]


def build_decomposition(domain: pd.DataFrame) -> pd.DataFrame:
    terms = lnP_terms(domain)
    rows = []
    # (a) Nível: média dos termos por estação e estrato, pixel-mês.
    for (season, stratum), group in terms.groupby(["season", "strata"]):
        rows.append({"analysis": "level", "season": season, "stratum": stratum,
                     **{c: group[c].mean() for c in TERM_COLUMNS},
                     "n": len(group)})
    # (b) Razão urbano/entorno: mediana de cada termo por estrato na cidade-mês,
    # diferença urbano − entorno, média por cidade e depois entre cidades.
    paired = terms.loc[terms["strata"].isin(["urban", "periurban"])]
    cell = paired.groupby(["city_id", "year", "month", "season", "strata"])[TERM_COLUMNS].median()
    wide = cell.unstack("strata").dropna()
    diff = pd.DataFrame({c: wide[(c, "urban")] - wide[(c, "periurban")] for c in TERM_COLUMNS})
    city = diff.groupby(["season", "city_id"]).mean()
    for season, group in city.groupby("season"):
        rows.append({"analysis": "urban_minus_surroundings", "season": season,
                     "stratum": "urban-periurban",
                     **{c: group[c].mean() for c in TERM_COLUMNS},
                     "n": group.shape[0]})
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SEASON_ORDER)}
    return out.sort_values(["analysis", "season", "stratum"],
                           key=lambda s: s.map(order) if s.name == "season" else s)


def _write(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")
    if frame.empty:
        print(f"[WARN] {path.name}: zero linhas")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--clearsky", type=Path, default=None)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    if args.table_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("table_dir deve se chamar tabelas_physical_v1")

    domain = _with_extra_columns(
        load_analysis_domain(args.dataset, args.domain_manifest), args.dataset
    )
    clearsky = pd.read_parquet(args.clearsky) if args.clearsky else None

    _, seasonal, difference = relative_inference(
        domain, n_resamples=args.n_resamples, seed=args.seed
    )
    sensitivity = build_sensitivity(
        domain, clearsky, n_resamples=args.n_resamples, seed=args.seed
    )
    decomposition = build_decomposition(domain)

    args.table_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: args.table_dir / v for k, v in OUTPUTS.items()}
    _write(seasonal, paths["seasonal"])
    _write(difference, paths["difference"])
    _write(sensitivity, paths["sensitivity"])
    _write(decomposition, paths["decomposition"])

    meta = {
        "command": "python " + subprocess.list2cmdline(sys.argv),
        "dataset_sha256": sha256_file(args.dataset),
        "domain_manifest_sha256": sha256_file(args.domain_manifest),
        "clearsky_sha256": sha256_file(args.clearsky) if args.clearsky else None,
        "code_sha256": sha256_file(Path(__file__)),
        "outputs_sha256": {k: sha256_file(p) for k, p in paths.items()},
        "scale": "ln(P_urban / P_surroundings)",
        "primary_estimator": PRIMARY_ESTIMATOR,
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    sidecar = paths["seasonal"].with_name(paths["seasonal"].name + ".meta.json")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    print(seasonal.loc[seasonal["estimator"].eq(PRIMARY_ESTIMATOR),
                       ["season", "estimate", "ci_low", "ci_high", "gate_status", "gate_reasons"]]
          .to_string(index=False))
    print(difference[["estimator", "estimate", "ci_low", "ci_high"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
