import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_dataset import (diurnal_metrics, classify_strata, compute_ati,
                           month_to_season, utc_to_local,
                           mask_impossible_albedo, fill_albedo_climatology,
                           compose_albedo)

def _cycle(hours_utc, temps, n_obs=10):
    return pd.DataFrame({"hour_utc": hours_utc,
                         "lst_mean": temps,
                         "lst_n_obs": n_obs})

def test_utc_to_local():
    assert utc_to_local(3) == 0
    assert utc_to_local(2) == 23  # wrap

def test_month_to_season():
    assert month_to_season(12) == "DJF" and month_to_season(2) == "DJF"
    assert month_to_season(4) == "MAM" and month_to_season(7) == "JJA"
    assert month_to_season(10) == "SON"

def test_diurnal_metrics_basic():
    # ciclo com min 15°C às 6h local e max 35°C às 14h local
    h_local = np.arange(24)
    temps = 15 + 20*np.clip(np.sin((h_local-6)/8*np.pi/2), 0, None)
    df = _cycle((h_local + 3) % 24, temps)
    m = diurnal_metrics(df, min_n_obs=5)
    assert m["n_valid_hours"] == 24
    assert m["lst_max"] == pytest.approx(35, abs=0.5)
    assert m["dlst"] == pytest.approx(20, abs=1.0)
    assert m["peak_hour_local"] == pytest.approx(14, abs=1)
    assert m["heat_rate"] > 0
    assert m["cool_rate"] < 0

def test_diurnal_metrics_invalid_month():
    df = _cycle([3, 4, 5], [20, 21, 22])  # só 3 horas
    m = diurnal_metrics(df, min_n_obs=5)
    assert m["n_valid_hours"] == 3
    # métricas devem ser NaN quando < 15 horas válidas (MIN_STORE_HOURS)
    assert np.isnan(m["dlst"])

def test_diurnal_metrics_filters_low_nobs():
    h = np.arange(24)
    df = _cycle((h+3) % 24, np.linspace(10, 30, 24), n_obs=3)  # tudo < 5 obs
    m = diurnal_metrics(df, min_n_obs=5)
    assert m["n_valid_hours"] == 0

def test_diurnal_metrics_nan_lst_mean():
    # 24 horas com n_obs=10, mas 10 temperaturas NaN → só 14 horas usáveis
    h = np.arange(24)
    temps = np.linspace(10, 30, 24)
    temps[:10] = np.nan
    m = diurnal_metrics(_cycle((h + 3) % 24, temps), min_n_obs=5)
    assert m["n_valid_hours"] == 14
    assert np.isnan(m["dlst"])

def test_diurnal_metrics_duplicate_hours():
    # 14 horas distintas + 1 duplicada não pode inflar n_valid_hours para 15
    hours_utc = list(range(14)) + [0]
    temps = list(np.linspace(10, 30, 14)) + [99.0]
    m = diurnal_metrics(_cycle(hours_utc, temps), min_n_obs=5)
    assert m["n_valid_hours"] == 14
    assert np.isnan(m["dlst"])

def test_diurnal_metrics_boundary_15_hours():
    # exatamente 15 horas válidas → métricas SÃO computadas
    h = np.arange(15)
    temps = 15 + 20*np.clip(np.sin((h-6)/8*np.pi/2), 0, None)
    m = diurnal_metrics(_cycle((h + 3) % 24, temps), min_n_obs=5)
    assert m["n_valid_hours"] == 15
    assert np.isfinite(m["dlst"])

def test_diurnal_metrics_flat_cycle_and_ati():
    # temperaturas todas iguais em >=15 horas → dlst == 0; ATI com dlst 0 é NaN
    h = np.arange(18)
    m = diurnal_metrics(_cycle((h + 3) % 24, np.full(18, 25.0)), min_n_obs=5)
    assert m["dlst"] == 0.0
    assert np.isnan(compute_ati(albedo=0.15, dlst=0.0))

def test_classify_strata():
    assert classify_strata(75.0, 10.0, threshold=70.0) == "urban"
    assert classify_strata(10.0, 82.0, threshold=70.0) == "periurban"
    assert classify_strata(50.0, 45.0, threshold=70.0) == "mixed"

def test_compute_ati():
    assert compute_ati(albedo=0.15, dlst=10.0, min_dlst=2.0) == pytest.approx(0.085)
    assert np.isnan(compute_ati(albedo=0.15, dlst=1.5, min_dlst=2.0))
    assert np.isnan(compute_ati(albedo=np.nan, dlst=10.0, min_dlst=2.0))


def test_compute_ati_rejects_nonphysical_albedo():
    """Albedo fora de (0,1) é fisicamente impossível — ATI deve ser NaN.

    Regressão: -0.2 é a assinatura de fill do Landsat SR (DN*2.75e-5 - 0.2 com
    DN=0). Antes, compute_ati só checava isfinite e devolvia
    (1-(-0.11))/dLST — ~25% superestimado, em silêncio.
    """
    assert np.isnan(compute_ati(albedo=-0.2, dlst=10.0))
    assert np.isnan(compute_ati(albedo=-0.11, dlst=10.0))
    assert np.isnan(compute_ati(albedo=0.0, dlst=10.0))    # limite exclusivo
    assert np.isnan(compute_ati(albedo=1.0, dlst=10.0))    # limite exclusivo
    assert np.isnan(compute_ati(albedo=1.5, dlst=10.0))


# --- máscara de albedo não físico + climatologia ---------------------------
def test_mask_impossible_albedo():
    s = pd.Series([-0.2, 0.0, 0.15, 0.99, 1.0, 1.5, np.nan])
    m = mask_impossible_albedo(s)
    assert m.isna().tolist() == [True, True, False, False, True, True, True]
    assert m.iloc[2] == pytest.approx(0.15)
    assert m.iloc[3] == pytest.approx(0.99)


def test_fill_albedo_climatology_excludes_impossible_from_mean():
    """A climatologia NÃO pode ser contaminada pelos -0.2 mascarados."""
    df = pd.DataFrame({"city_id": [1, 1, 1], "month": [1, 1, 1],
                       "year": [2021, 2022, 2023],
                       "alb": [0.10, 0.20, -0.2]})
    filled, fonte, n_masked = fill_albedo_climatology(df, "alb")
    assert n_masked == 1
    # média dos VÁLIDOS = 0.15; se o -0.2 entrasse seria 0.0333
    assert filled.iloc[2] == pytest.approx(0.15)
    assert list(fonte) == ["obs", "obs", "clim"]


def test_fill_albedo_climatology_all_invalid_stays_nan():
    df = pd.DataFrame({"city_id": [1, 1], "month": [1, 1], "year": [2021, 2022],
                       "alb": [-0.2, -0.2]})
    filled, fonte, n_masked = fill_albedo_climatology(df, "alb")
    assert n_masked == 2
    assert filled.isna().all()
    assert list(fonte) == ["na", "na"]


def test_fill_albedo_climatology_is_per_city_month():
    df = pd.DataFrame({"city_id": [1, 1, 2, 2], "month": [1, 1, 1, 1],
                       "year": [2021, 2022, 2021, 2022],
                       "alb": [0.10, -0.2, 0.50, -0.2]})
    filled, fonte, n_masked = fill_albedo_climatology(df, "alb")
    assert n_masked == 2
    assert filled.iloc[1] == pytest.approx(0.10)   # climatologia da cidade 1
    assert filled.iloc[3] == pytest.approx(0.50)   # climatologia da cidade 2


def test_compose_albedo_urban_uses_urban_only():
    a = compose_albedo(pd.Series(["urban"]), pd.Series([95.0]),
                       pd.Series([0.12]), pd.Series([0.30]))
    assert a.iloc[0] == pytest.approx(0.12)


def test_compose_albedo_periurban_is_weighted_composite():
    # pct_urbano=0 -> composto = albedo_solo puro
    a = compose_albedo(pd.Series(["periurban"]), pd.Series([0.0]),
                       pd.Series([0.12]), pd.Series([0.30]))
    assert a.iloc[0] == pytest.approx(0.30)
    # pct_urbano=50 -> média das duas
    b = compose_albedo(pd.Series(["mixed"]), pd.Series([50.0]),
                       pd.Series([0.10]), pd.Series([0.30]))
    assert b.iloc[0] == pytest.approx(0.20)


def test_compose_albedo_falls_back_to_urban_when_solo_nan():
    a = compose_albedo(pd.Series(["periurban"]), pd.Series([0.0]),
                       pd.Series([0.12]), pd.Series([np.nan]))
    assert a.iloc[0] == pytest.approx(0.12)
