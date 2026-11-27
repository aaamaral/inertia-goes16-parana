from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image


ARTICLE = Path(__file__).resolve().parents[1]
SCRIPTS = ARTICLE / "scripts"
MANUSCRIPT = ARTICLE / "manuscript_abi"
sys.path.insert(0, str(SCRIPTS))

import make_paired_result_figures as figures  # noqa: E402


def _write_inputs(table_dir: Path) -> None:
    pd.DataFrame(
        [
            {
                "season": season,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "estimator": "primary_equal_city_mean",
                "n_cities": 45,
                "n_pairs": 100,
            }
            for season, estimate, low, high in [
                ("DJF", -100, -130, -70),
                ("MAM", 5, -10, 20),
                ("JJA", -10, -15, -5),
                ("SON", 15, -20, 40),
            ]
        ]
    ).to_csv(table_dir / "tab_primary_bootstrap.csv", index=False)
    pd.DataFrame(
        [
            {
                "validation": validation,
                "model": model,
                "metric": metric,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
            }
            for validation in ("spatial", "temporal")
            for model, metric, estimate, low, high in [
                ("calendar", "R2", 0.2, None, None),
                ("combined", "R2", 0.5, None, None),
                ("combined_minus_calendar", "mae_reduction", 0.2, 0.1, 0.3),
            ]
        ]
    ).to_csv(table_dir / "tab_contrast_ablation.csv", index=False)
    pd.DataFrame(
        [
            {
                "claim": "paired_contrast",
                "season": season,
                "median": estimate,
                "p2_5": low,
                "p97_5": high,
            }
            for season, estimate, low, high in [
                ("DJF", -100, -120, -80),
                ("MAM", 5, -3, 13),
                ("JJA", -7, -10, -2),
                ("SON", 15, 1, 30),
            ]
        ]
    ).to_csv(table_dir / "tab_physical_uncertainty.csv", index=False)
    pd.DataFrame(
        [
            {"season": "DJF", "strata": "urban", "status": "valid", "n": 100},
            {"season": "DJF", "strata": "urban", "status": "invalid", "n": 2},
            {"season": "SON", "strata": "periurban", "status": "valid", "n": 200},
            {"season": "SON", "strata": "periurban", "status": "invalid", "n": 1},
        ]
    ).to_csv(table_dir / "tab_inversion_domain.csv", index=False)


def test_load_figure_data_uses_canonical_tables(tmp_path):
    _write_inputs(tmp_path)

    data = figures.load_figure_data(tmp_path)

    assert data["contrast"]["estimate"].tolist() == [-100, 5, -10, 15]
    assert set(data["ablation"]["validation"]) == {"spatial", "temporal"}
    assert data["uncertainty"]["claim"].eq("paired_contrast").all()
    assert data["domain"]["n"].sum() == 303


def test_make_figures_creates_three_300_dpi_pngs(tmp_path):
    table_dir = tmp_path / "tables"
    fig_dir = tmp_path / "figures"
    table_dir.mkdir()
    _write_inputs(table_dir)

    paths = figures.make_figures(table_dir, fig_dir)

    assert {path.name for path in paths} == set(figures.FIGURE_NAMES)
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 5_000
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width >= 1800
            assert image.info["dpi"][0] >= 299


def test_loader_rejects_empty_canonical_table(tmp_path):
    _write_inputs(tmp_path)
    (tmp_path / "tab_primary_bootstrap.csv").write_text(
        "season,estimate,ci_low,ci_high,estimator,n_cities,n_pairs\n",
        encoding="utf-8",
    )

    try:
        figures.load_figure_data(tmp_path)
    except ValueError as error:
        assert "zero pixels válidos" in str(error)
    else:
        raise AssertionError("tabela vazia deveria impedir figura silenciosa")
