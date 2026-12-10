"""Resolução temporal do horário da máxima recuperado pelo GOT01 (Etapa B).

Pergunta: com médias horárias mensais de céu claro, o ajuste GOT01 distingue
diferenças de poucos minutos no horário da máxima entre a cidade e o entorno?
O termo de fase do contraste vem só desse horário (``tab_phase_timing``), com
atrasos médios de 1,5 a 5 min.

Desenho (recuperação sintética com ruído empírico):

1. Verdade conhecida: parâmetros GOT01 de pixels-mês reais do domínio, por
   estrato e estação. O horário da máxima é deslocado por um Δ conhecido.
2. Ruído: o vetor de resíduos de OUTRO pixel-mês real (mesmo estrato e estação),
   com as mesmas horas ausentes. Ele carrega nuvem, lacunas, número desigual de
   dias por hora, média mensal, desajuste do modelo e correlação entre horas.
   Resíduos de mínimos quadrados subestimam o ruído; por isso são inflados por
   √(n/(n−5)), com 5 parâmetros livres.
3. Mesmo processamento do artigo: ``fit_got01`` com ancoragem no dia solar,
   filtros n_valid_hours ≥ 18 e R² ≥ 0,95, extremos por ``got01_extrema``.
4. Agregação idêntica à do contraste: mediana dos pixels de cada estrato na
   cidade-mês, diferença, média por cidade e média entre cidades, com as
   contagens reais de pixels, cidades-mês e cidades.

Erros de pixels distintos são sorteados de forma independente. Pixels da mesma
cidade-mês compartilham os dias de céu claro; parte do erro real é comum aos dois
estratos e se cancela na diferença. A independência é, portanto, conservadora
para a diferença cidade − entorno.

Produtos em ``tabelas_physical_v1``:
* ``tab_phase_resolution_pixel.csv``: erro do horário da máxima por pixel-mês;
* ``tab_phase_resolution.csv``: erro da diferença agregada por estação, diferença
  mínima detectável e comparação com o atraso observado.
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

from build_dataset import MIN_N_OBS, utc_to_local
from paired_contrasts import SEASON_ORDER, load_analysis_domain, sha256_file
from thermal_inertia import fit_got01, got01, got01_extrema

KEYS = ["city_id", "goes_pixel_id", "year", "month"]
PARAMS = ["T0", "Ta", "tm", "ts", "dT", "day_length", "sunrise_clock"]
STRATA = {"urban": "urban", "periurban": "surroundings"}
N_FREE_PARAMS = 5
MIN_VALID_HOURS = 18
MIN_R2 = 0.95
# Poder de 80% num teste bilateral a 5%: (1,96 + 0,84) × erro-padrão.
MDD_FACTOR = 2.80
MAX_POOL = 5000


def anchor(hour: float, sunrise: float) -> float:
    """Leva um horário local ao dia solar [sunrise, sunrise + 24)."""
    value = float(hour)
    while value < sunrise:
        value += 24.0
    while value >= sunrise + 24.0:
        value -= 24.0
    return value


def true_cycle(hours: np.ndarray, p: dict, shift_h: float = 0.0) -> np.ndarray:
    """Ciclo GOT01 nas horas locais, com o horário do máximo deslocado."""
    sunrise = p["sunrise_clock"]
    h = np.where(hours < sunrise, hours + 24.0, hours)
    tm = anchor(p["tm"], sunrise) + shift_h
    ts = anchor(p["ts"], sunrise)
    return got01(h, p["T0"], p["Ta"], tm, ts, p["dT"], p["day_length"])


def true_t_max(p: dict, shift_h: float = 0.0) -> float:
    sunrise = p["sunrise_clock"]
    tm = anchor(p["tm"], sunrise) + shift_h
    ext = got01_extrema(p["T0"], p["Ta"], tm, anchor(p["ts"], sunrise), p["dT"],
                        p["day_length"], sunrise)
    return ext["t_max"]


def donor_residuals(hourly: pd.DataFrame, params: pd.DataFrame) -> list[np.ndarray]:
    """Resíduo do ajuste real de cada pixel-mês nas 24 horas (NaN = hora ausente)."""
    merged = hourly.merge(params, on=KEYS, how="inner")
    out = []
    for _, group in merged.groupby(KEYS, sort=False):
        p = group.iloc[0][PARAMS].to_dict()
        hours = group["hour_local"].to_numpy(dtype=float)
        resid = group["lst_mean"].to_numpy(dtype=float) - true_cycle(hours, p)
        n = np.isfinite(resid).sum()
        if n < MIN_VALID_HOURS:
            continue
        vector = np.full(24, np.nan)
        vector[hours.astype(int)] = resid * np.sqrt(n / (n - N_FREE_PARAMS))
        out.append(vector)
    return out


def simulate_pixel_errors(
    templates: list[dict],
    donors: list[np.ndarray],
    rng: np.random.Generator,
    n_sim: int,
    shifts_min: tuple[float, ...] = (0.0,),
    noise_scale: float = 1.0,
) -> pd.DataFrame:
    """Erro t̂_max − t_max (min) de ajustes a ciclos sintéticos com ruído real.

    Cada sorteio usa o mesmo par modelo-ruído para todos os deslocamentos
    (números aleatórios comuns), o que isola o efeito do deslocamento.
    """
    rows = []
    hours = np.arange(24, dtype=float)
    for i in range(n_sim):
        p = templates[rng.integers(len(templates))]
        noise = donors[rng.integers(len(donors))] * noise_scale
        valid = np.isfinite(noise)
        for shift in shifts_min:
            shift_h = shift / 60.0
            y = true_cycle(hours, p, shift_h) + noise
            fit = fit_got01(hours[valid], y[valid], omega=p["day_length"],
                            sunrise=p["sunrise_clock"])
            ok = bool(fit["converged"]) and fit["r2"] >= MIN_R2 and valid.sum() >= MIN_VALID_HOURS
            error = np.nan
            if ok:
                ext = got01_extrema(fit["T0"], fit["Ta"], fit["tm"], fit["ts"], fit["dT"],
                                    p["day_length"], p["sunrise_clock"])
                error = 60.0 * (ext["t_max"] - true_t_max(p, shift_h))
            rows.append({"draw": i, "shift_min": shift, "passes_quality": ok,
                         "error_min": error})
    return pd.DataFrame(rows)


def aggregate_null(
    structure: pd.DataFrame,
    errors_urban: np.ndarray,
    errors_surroundings: np.ndarray,
    rng: np.random.Generator,
    n_rep: int,
    persistent: bool = False,
) -> np.ndarray:
    """Distribuição do erro da diferença agregada (min) sob a estrutura real.

    ``structure``: uma linha por cidade-mês, com city_id, n_urban e n_surroundings.
    Para cada réplica: mediana de n pixels por estrato, diferença, média por
    cidade e média entre cidades, como no estimador do artigo.

    ``persistent=True`` é o cenário conservador: o erro de cada estrato se
    repete em todos os meses da mesma cidade (desajuste próprio do lugar), e só
    a média entre cidades o reduz.
    """
    city_sums: dict = {}
    city_counts: dict = {}
    fixed: dict = {}
    for row in structure.itertuples(index=False):
        if persistent and row.city_id in fixed:
            eu, es = fixed[row.city_id]
        else:
            eu = np.median(rng.choice(errors_urban, size=(n_rep, row.n_urban)), axis=1)
            es = np.median(rng.choice(errors_surroundings, size=(n_rep, row.n_surroundings)),
                           axis=1)
            fixed[row.city_id] = (eu, es)
        city_sums[row.city_id] = city_sums.get(row.city_id, 0.0) + (eu - es)
        city_counts[row.city_id] = city_counts.get(row.city_id, 0) + 1
    city_means = [city_sums[c] / city_counts[c] for c in city_sums]
    return np.mean(np.vstack(city_means), axis=0)


def _write(table: pd.DataFrame, path: Path, inputs: dict[str, Path]) -> None:
    table.to_csv(path, index=False, lineterminator="\n")
    if table.empty:
        print(f"[WARN] {path.name}: zero linhas")
    meta = {
        "command": "python " + subprocess.list2cmdline(sys.argv),
        **{f"{name}_sha256": sha256_file(p) for name, p in inputs.items()},
        "code_sha256": sha256_file(Path(__file__)),
        "output_sha256": sha256_file(path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.with_name(path.name + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dtc", type=Path, required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--domain-manifest", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True, help="tab_phase_timing.csv observada")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-sim", type=int, default=1500)
    parser.add_argument("--n-rep", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.out_dir.name.casefold() != "tabelas_physical_v1":
        raise ValueError("out_dir deve se chamar tabelas_physical_v1")
    rng = np.random.default_rng(args.seed)

    domain = load_analysis_domain(args.dataset, args.domain_manifest)
    domain = domain.loc[domain["strata"].isin(list(STRATA))]
    params = pd.read_parquet(args.dtc, columns=[*KEYS, *PARAMS])
    domain = domain[[*KEYS, "season", "strata"]].merge(params, on=KEYS, how="left",
                                                       validate="one_to_one")
    # Só cidades-mês com os dois estratos entram no contraste.
    both = domain.groupby(["city_id", "year", "month"])["strata"].transform("nunique").eq(2)
    domain = domain.loc[both]

    hourly = pd.read_parquet(args.hourly, columns=[*KEYS, "hour_utc", "lst_mean", "lst_n_obs"])
    hourly = hourly.loc[hourly["lst_mean"].between(0.0, 70.0) & hourly["lst_n_obs"].ge(MIN_N_OBS)]
    hourly = hourly.merge(domain[KEYS], on=KEYS, how="inner")
    hourly["hour_local"] = hourly["hour_utc"].astype(int).map(utc_to_local)
    hourly = hourly.drop_duplicates([*KEYS, "hour_local"])

    timing = pd.read_csv(args.timing).set_index("season")
    pixel_rows, agg_rows = [], []
    for season in SEASON_ORDER:
        cell = domain.loc[domain["season"].eq(season)]
        pools = {}
        for stratum, label in STRATA.items():
            sub = cell.loc[cell["strata"].eq(stratum)]
            # O entorno tem ~30 mil pixels-mês por estação; 5 mil sorteados bastam.
            if len(sub) > MAX_POOL:
                sub = sub.sample(MAX_POOL, random_state=args.seed)
            templates = sub[PARAMS].dropna().to_dict("records")
            donors = donor_residuals(hourly, sub[[*KEYS, *PARAMS]])
            for scale in (1.0, 1.5, 2.0):
                shifts = (0.0, 5.0, 15.0) if scale == 1.0 else (0.0,)
                sim = simulate_pixel_errors(templates, donors, rng, args.n_sim, shifts, scale)
                for shift, part in sim.groupby("shift_min"):
                    err = part["error_min"].dropna().to_numpy()
                    pixel_rows.append({
                        "season": season, "stratum": label, "noise_scale": scale,
                        "shift_min": shift, "n_sim": len(part),
                        "pass_fraction": part["passes_quality"].mean(),
                        "bias_min": err.mean(), "sd_min": err.std(ddof=1),
                        "q05_min": np.quantile(err, 0.05), "q95_min": np.quantile(err, 0.95),
                        "n_templates": len(templates), "n_donors": len(donors),
                    })
                    if shift == 0.0:
                        pools[(label, scale)] = err
        structure = (
            cell.groupby(["city_id", "year", "month", "strata"]).size().unstack("strata")
            .rename(columns=STRATA).reset_index()
            .rename(columns={"urban": "n_urban", "surroundings": "n_surroundings"})
        )
        observed = float(timing.loc[season, "dt_max_min"])
        for scale, persistent in [(1.0, False), (1.5, False), (2.0, False),
                                  (1.0, True), (2.0, True)]:
            null = aggregate_null(structure, pools[("urban", scale)],
                                  pools[("surroundings", scale)], rng, args.n_rep,
                                  persistent=persistent)
            se = null.std(ddof=1)
            agg_rows.append({
                "season": season, "noise_scale": scale,
                "error_structure": "city_persistent" if persistent else "independent",
                "n_cities": structure["city_id"].nunique(), "n_city_months": len(structure),
                "median_urban_pixels": structure["n_urban"].median(),
                "median_surroundings_pixels": structure["n_surroundings"].median(),
                "null_bias_min": null.mean(), "null_sd_min": se,
                "null_q025_min": np.quantile(null, 0.025), "null_q975_min": np.quantile(null, 0.975),
                "mdd_min": MDD_FACTOR * se,
                "observed_dt_max_min": observed,
                "p_two_sided": float(np.mean(np.abs(null - null.mean()) >= abs(observed))),
                "observed_over_sd": observed / se,
            })
        print(f"[{season}] ok")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {"dataset": args.dataset, "dtc": args.dtc, "hourly": args.hourly,
              "domain_manifest": args.domain_manifest, "timing": args.timing}
    pixel = pd.DataFrame(pixel_rows)
    agg = pd.DataFrame(agg_rows)
    _write(pixel, args.out_dir / "tab_phase_resolution_pixel.csv", inputs)
    _write(agg, args.out_dir / "tab_phase_resolution.csv", inputs)
    print(pixel.round(3).to_string(index=False))
    print(agg.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
