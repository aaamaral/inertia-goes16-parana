# Effective thermal inertia contrast between cities and agricultural surroundings in the State of Paraná, Brazil, from the GOES-16 diurnal cycle

Code accompanying the article:

> Amaral, A. A.; Andrade, A. R. *Effective thermal inertia contrast between cities and agricultural surroundings in the State of Paraná, Brazil, from the GOES-16 diurnal cycle* (working title). [JOURNAL, YEAR, DOI — to be filled on acceptance.]

The pipeline fits the GOT01 diurnal temperature cycle model (Göttsche & Olesen, 2001) to the 24 monthly mean hourly values of GOES-16 ABI land surface temperature, per pixel and month, for 357 cities of Paraná (Oct 2021 – Dec 2024). It then applies the full Liu et al. (2015) / Xue & Cracknell (1995) phase-based inversion, with ABI albedo from the same pixel, to obtain an effective thermal inertia index *P* (TIU, J m⁻² K⁻¹ s⁻¹ᐟ²). The analyses:
- compare urban and surrounding pixels as a ratio within the same city and month, ln(P_urban/P_surroundings) (primary analysis);
- decompose that ratio into amplitude (−ln ΔT), phase (ln|H|) and albedo terms;
- relate the contrast to the spectral state of the surrounding cropland;
- test whether surroundings variables add predictive skill beyond the calendar, both between cities and within each city.

The data needed to reproduce every table and figure are archived separately on Zenodo, version 1.2.0: [doi:10.5281/zenodo.25014097](https://doi.org/10.5281/zenodo.25014097) (all versions: [doi:10.5281/zenodo.24574171](https://doi.org/10.5281/zenodo.24574171)). The analysis code, without the figure scripts, is also archived on Zenodo: [doi:10.5281/zenodo.25014094](https://doi.org/10.5281/zenodo.25014094).

**Correction in this version.** Versions up to code 1.0.0 / data 1.1.0 evaluated the phase function of the Liu et al. (2015) / Xue & Cracknell (1995) inversion with time counted from local solar midnight. In Xue & Cracknell (1995, Eqs. 6 and 19) time is counted from local solar noon. Counting from midnight flips the sign of the first-order term (ω·12 h = π) but not of the second-order term, which created a spurious zero of |H| for winter maxima and an artificial seasonal fall of *P*. `thermal_inertia_liuxue` now converts solar hours to lags from solar noon (`formula_version = liu2015_eq1_xue1995_eq44_v2_noon_origin`). The GOT01 fits and all stored operands are unchanged; *P* and every table that depends on it were recomputed (`scripts/patch_noon_origin.py`).

## Repository layout

| Path | Content |
|---|---|
| `scripts/` | Construction, inference, sensitivity and figure scripts (`run_*.py` are command-line entry points) |
| `tests/` | Unit and regression tests (`python -m pytest tests -q`) |
| `notebooks/` | Exploratory and inferential notebooks (descriptive tables, Kruskal–Wallis/Dunn, XGBoost/SHAP, unmixing, MGWR) |
| `tabelas_physical_v1/` | Final result tables, each with a `.meta.json` sidecar recording input/code hashes, seed and command |
| `docs/path_parametrization.csv` | Files whose hard-coded local paths were replaced by environment variables for this release (see below) |

## Installation

Python 3.12 was used. Install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`shap` and `mgwr` are only needed by the inferential notebook. SHAP values in the scripts are computed with XGBoost's native TreeSHAP (`pred_contribs=True`), so the scripts do not depend on the `shap` package.

## Getting the data

Download the Zenodo archive and unzip it **at the repository root**. It creates the folders the scripts expect by default:

```
dados/            pixel-month analytic datasets, ERA5 clear-sky transmittance, municipalities
banco/            monthly mean hourly LST and albedo composites, city table, ERA5-Land daily (2021–2024)
geometry/         urban patches, surroundings buffers (3× max urban radius), GOES-16 pixel grid
figuras_physical_v1/  final figures
```

Default locations can be overridden with environment variables:

| Variable | Default | Used for |
|---|---|---|
| `INERTIA_BANCO_DIR` | `banco` | hourly composites, city table, ERA5-Land |
| `INERTIA_DATASET` | `dados/dataset_modelagem.parquet` | analytic dataset read by notebooks and regional figures — **set it to `dados/dataset_modelagem_physical_v1.parquet`** |
| `INERTIA_DTC_DATASET` | `dados/dtc_pixel_mes.parquet` | GOT01 fit table read by the exploratory notebook — **set it to `dados/dtc_pixel_mes_physical_v1.parquet`** |
| `INERTIA_TAB_DIR`, `INERTIA_FIG_DIR` | `tabelas`, `figuras` | output folders of notebooks and figure scripts |
| `INERTIA_GEOMETRY_DIR` | `geometry` | study-area figure |
| `INERTIA_BR_UF_SHP` | `geometry/BR_UF_2025/BR_UF_2025.shp` | Brazilian states (IBGE, 2025), only for the study-area inset map; download from IBGE |

## Reproducing the results

All commands are run from the repository root. For safety, the inference scripts only write into a folder named `tabelas_physical_v1`. They also refuse to overwrite an existing, different output unless `--overwrite-physical-v1` is given. To compare against the archived tables, write to a new folder with that name, e.g. `repro/tabelas_physical_v1`, and then run `python scripts/compare_tables.py repro/tabelas_physical_v1 tabelas_physical_v1`.

```bash
export D=dados/dataset_modelagem_physical_v1.parquet
export M=tabelas_physical_v1/inversion_domain_manifest.csv
export A=tabelas_physical_v1          # archived tables (frozen pairs are read from here)
export T=repro/tabelas_physical_v1 && mkdir -p $T

# 0. Primary analysis: relative contrast, estimators, variants, ln P decomposition, GEE,
#    phase-term timing, surroundings state and within-city ablation
python scripts/relative_contrasts.py --dataset $D --domain-manifest $M \n    --clearsky dados/era5_clearsky_tau_pixel_month.parquet --table-dir $T
python scripts/relative_hierarchical.py --dataset $D --domain-manifest $M --out-dir $T
python scripts/phase_term_timing.py --dataset $D --dtc dados/dtc_pixel_mes_physical_v1.parquet \n    --domain-manifest $M --out-dir $T
python scripts/surroundings_state_mechanism.py --dataset $D --domain-manifest $M --table-dir $A --out-dir $T
python scripts/within_city_prediction.py --dataset $D --domain-manifest $M --table-dir $A --out-dir $T

# 1. Pre-specified absolute-scale contrasts (frozen pairs), BCa bootstrap over cities and seasonal gate
python scripts/run_paired_contrasts.py --dataset $D --domain-manifest $M --table-dir $T --seed 42
python scripts/run_paired_analysis.py --dataset $D --domain-manifest $M --table-dir $T --seed 42 --n-resamples 10000

# 2. Synthetic recovery and Monte Carlo uncertainty of the Liu/Xue inversion
python scripts/run_physical_uncertainty.py --dtc dados/dtc_pixel_mes_physical_v1.parquet \
    --domain-manifest $M --pairs $T/tab_primary_paired_contrasts.csv --table-dir $T --draws 2000 --seed 42

# 3. Transmittance: fixed scenarios (0.70/0.75/0.80) and monthly ERA5 clear-sky / ERA5-Land scenarios
python scripts/run_transmittance_sensitivity.py --seasonal $T/tab_primary_bootstrap.csv \
    --difference $T/tab_primary_djf_son_difference.csv --out $T/tab_transmittance_sensitivity.csv
python scripts/monthly_transmittance.py --dataset $D --domain-manifest $M \
    --era5 banco/tematico/era5_land_daily.parquet --clearsky dados/era5_clearsky_tau_pixel_month.parquet --table-dir $T

# 4. Other sensitivities and controls
python scripts/run_albedo_routine_sensitivity.py --dataset $D --domain-manifest $M \
    --baseline-paired-contrasts $T/tab_primary_paired_contrasts.csv \
    --output $T/tab_albedo_routine_fraction_sensitivity.csv --seed 42 --n-resamples 10000
python scripts/run_compositional_contrasts.py --dataset $D --domain-manifest $M --table-dir $T
python scripts/run_hierarchical_sensitivity.py --dataset $D --domain-manifest $M --table-dir $T
python scripts/run_city_representativeness.py --dataset $D --domain-manifest $M --output $T/tab_city_representativeness.csv
python scripts/validate_p_era5.py --dataset $D --domain-manifest $M --table-dir $T

# 5. Calendar vs. biophysical ablation of the paired contrast (XGBoost, spatial and temporal CV)
python scripts/run_contrast_prediction.py --dataset $D --domain-manifest $M --table-dir $T --seed 42

# 6. Notebooks (descriptive tables, KW/Dunn, XGBoost/SHAP on P, unmixing, MGWR)
export INERTIA_DATASET=$D INERTIA_DTC_DATASET=dados/dtc_pixel_mes_physical_v1.parquet
export INERTIA_TAB_DIR=$T INERTIA_FIG_DIR=figs
python scripts/run_notebook.py nb_inercia_exploratoria_physical_v1
python scripts/run_notebook.py nb_inercia_inferencial_physical_v1

# 7. Figures
python scripts/make_relative_figures.py --dataset $D --domain-manifest $M --table-dir tabelas_physical_v1 --fig-dir figs
python scripts/make_paired_result_figures.py --table-dir tabelas_physical_v1 --fig-dir figs
python scripts/make_regional_figs.py
python scripts/make_study_area_fig.py
```

**Expected agreement.** With the pinned environment, every inference table reproduces the archived one up to floating-point round-off, with one exception: `tab_contrast_ablation.csv`, the cross-validated XGBoost ablation. The archived table was produced on 2026-07-29 with an earlier numerical stack. Rerunning the same code (`code_sha256` in its sidecar) under `requirements.txt` changes the out-of-fold metrics in the second or third decimal: for example, the spatial ΔR² is +0.312 instead of +0.310, and the temporal ΔR² +0.507 instead of +0.514. The `PASS` decision of the pre-specified biophysical gate is the same in both runs, and so is every conclusion drawn from the table.

`scripts/run_domain_audit.py` regenerates `inversion_domain_manifest.csv`. The analysis scripts check that manifest against a frozen SHA-256, so a rebuilt manifest must be byte-identical to the archived one.

## Construction of the analytic datasets (provenance)

The pixel-month datasets on Zenodo were built from the doctoral thesis database, itself assembled from public sources: GOES-16 ABI L2 LST and LSA (NOAA, AWS Open Data), MapBiomas Collection 9, Landsat 8/9 Collection 2 Level 2, ERA5 and ERA5-Land (Copernicus), and IBGE boundaries. The scripts below record that construction, in the order they were run. Running them requires the raw inputs and is not needed to reproduce the article's results:

1. `build_dataset.py`: hourly LST composites → GOT01 fit, legacy inertia, moderators (composition, cohesion, soil texture, OPTRAM, crop-stage PLAND)
2. `patch_phase_lag_solar.py`: phase lag referenced to true solar noon
3. `extract_abi_albedo.py`: ABI LSA albedo, monthly mean hourly composites per pixel
4. `recompute_p_with_abi_albedo.py` and `build_abi_analysis_datasets.py`: same-pixel ABI albedo
5. `build_physical_inertia_v1.py` (with `thermal_inertia.py`, `physical_inertia_schema.py`): solar-day-anchored GOT01 refit and full Liu/Xue inversion → `dtc_pixel_mes_physical_v1.parquet`
6. `build_physical_analysis_dataset.py`: analytic dataset with the physical *P* as response → `dataset_modelagem_physical_v1.parquet`
7. `extract_era5_clearsky_tau.py`: monthly ERA5 clear-sky transmittance per pixel (Google Earth Engine; requires `--project`)

`banco/tematico/goes_lst_hourly.parquet` (on Zenodo) holds the 24 monthly mean hourly LST values per pixel, so step 5 (the GOT01 fit and the inversion) can be rerun from the archived data.

## Note on path parametrization

In the working repository, some scripts and the two notebooks pointed to absolute paths on the author's machine. For this release, those literals were replaced by the environment variables above. No other line was changed. As a result, the SHA-256 of those files differs from the `code_sha256` recorded in some `.meta.json` sidecars. `docs/path_parametrization.csv` lists the original and released hash of every affected file. Notebook outputs were cleared.

## Tests

```bash
python -m pytest tests -q
```

## License

Code: MIT (see `LICENSE`). Data on Zenodo: CC BY 4.0.

## How to cite

See `CITATION.cff`. Please cite the article, the Zenodo software record and the Zenodo data record.
