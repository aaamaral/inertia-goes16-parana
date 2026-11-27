import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from scripts import build_abi_analysis_datasets as module


def _dtc():
    return pd.DataFrame(
        {
            "city_id": pd.Series([1, 1], dtype="int64"),
            "goes_pixel_id": ["R1_C1", "R1_C2"],
            "year": pd.Series([2024, 2024], dtype="int64"),
            "month": pd.Series([1, 1], dtype="int64"),
            "strata": ["urban", "periurban"],
            "Ta": [10.0, 12.0],
            "S1": [500.0, 520.0],
            "k": [2.0, 2.2],
            "phase_lag": [0.8, 0.9],
            "converged": [True, False],
            "arbitrary": pd.Series([7, 8], dtype="int32"),
            "albedo": [0.15, 0.20],
            "P": [5000.0, 4000.0],
        }
    )


def _abi():
    return pd.DataFrame(
        {
            "city_id": pd.Series([1], dtype="int16"),
            "goes_pixel_id": ["R1_C1"],
            "year": pd.Series([2024], dtype="int16"),
            "month": pd.Series([1], dtype="int8"),
            "albedo_abi": [0.25],
            "P_abi": [4400.0],
            "albedo_abi_src": ["goes16_abi_lsaf_pixel_monthly"],
            "albedo_abi_n_obs": [200.0],
            "albedo_abi_n_hours": [10.0],
            "albedo_abi_frac_routine": [0.8],
            "albedo_landsat_src": ["landsat_city_monthly"],
        }
    )


def _model():
    frame = _dtc()
    frame["dlst"] = [10.0, 1.0]
    frame["ati"] = [0.085, 0.80]
    frame["albedo_fonte"] = ["obs", "clim"]
    frame["moderator"] = pd.Series([3, 4], dtype="int32")
    return frame


def test_build_dtc_abi_preserves_baseline_and_updates_active_columns():
    assert hasattr(module, "build_dtc_abi")
    source = _dtc()

    got = module.build_dtc_abi(source, _abi())

    assert len(got) == len(source)
    assert got[module.KEYS].equals(source[module.KEYS])
    assert got.loc[0, "albedo"] == 0.25
    assert got.loc[0, "P"] == 4400.0
    assert pd.isna(got.loc[1, "albedo"])
    assert pd.isna(got.loc[1, "P"])
    assert got["albedo_landsat"].equals(source["albedo"])
    assert got["P_landsat"].equals(source["P"])
    for col in [
        "Ta",
        "S1",
        "k",
        "phase_lag",
        "converged",
        "arbitrary",
    ]:
        assert got[col].equals(source[col])
        assert got[col].dtype == source[col].dtype
    assert not any(c.endswith(("_x", "_y")) for c in got.columns)
    assert "ati" not in got.columns


@pytest.mark.parametrize("which", ["dtc_null", "abi_null", "dtc_duplicate", "abi_duplicate"])
def test_build_dtc_abi_rejects_invalid_keys(which):
    dtc, abi = _dtc(), _abi()
    if which == "dtc_null":
        dtc.loc[0, "goes_pixel_id"] = None
    elif which == "abi_null":
        abi.loc[0, "goes_pixel_id"] = None
    elif which == "dtc_duplicate":
        dtc.loc[1, module.KEYS] = dtc.loc[0, module.KEYS].to_numpy()
    else:
        abi = pd.concat([abi, abi], ignore_index=True)

    with pytest.raises(ValueError, match="chaves"):
        module.build_dtc_abi(dtc, abi)


def test_build_dtc_abi_rejects_missing_schema_and_empty_product():
    with pytest.raises(ValueError, match="colunas obrigatórias"):
        module.build_dtc_abi(_dtc().drop(columns="P"), _abi())
    with pytest.raises(ValueError, match="vazio"):
        module.build_dtc_abi(_dtc(), _abi().iloc[0:0])


@pytest.mark.parametrize("bad_value", [1.5, 40000])
def test_build_dtc_abi_rejects_non_lossless_or_overflow_key(bad_value):
    dtc = _dtc()
    if bad_value == 40000:
        dtc["city_id"] = dtc["city_id"].astype("int16")
    abi = _abi()
    abi["city_id"] = bad_value
    with pytest.raises(ValueError, match="coerção lossless"):
        module.build_dtc_abi(dtc, abi)


def test_build_dtc_abi_rejects_output_collision():
    dtc = _dtc()
    dtc["albedo_abi"] = 0.3
    with pytest.raises(ValueError, match="já existentes"):
        module.build_dtc_abi(dtc, _abi())


def test_build_modeling_abi_recalculates_ati_and_preserves_landsat():
    source = _model()

    got = module.build_modeling_abi(source, _abi())

    assert len(got) == len(source)
    assert got[module.KEYS].equals(source[module.KEYS])
    assert got.loc[0, "ati_abi"] == pytest.approx((1 - 0.25) / 10)
    assert got.loc[0, "ati"] == got.loc[0, "ati_abi"]
    assert pd.isna(got.loc[1, "ati"])
    assert got["ati_landsat"].equals(source["ati"])
    assert got["albedo_landsat_fonte"].equals(source["albedo_fonte"])
    assert got.loc[0, "albedo_landsat_src"] == "landsat_city_monthly"
    assert got.loc[0, "albedo_src"] == got.loc[0, "albedo_abi_src"]
    assert got.loc[0, "albedo_fonte"] == got.loc[0, "albedo_abi_src"]
    assert got["moderator"].equals(source["moderator"])
    assert got["moderator"].dtype == source["moderator"].dtype


def test_build_modeling_abi_keeps_unmatched_row_without_fallback():
    source = _model()

    got = module.build_modeling_abi(source, _abi())

    for column in ["albedo", "P", "ati", "albedo_fonte", "albedo_src"]:
        assert pd.isna(got.loc[1, column])
    assert got.loc[1, "albedo_landsat"] == source.loc[1, "albedo"]
    assert got.loc[1, "P_landsat"] == source.loc[1, "P"]
    assert got.loc[1, "ati_landsat"] == source.loc[1, "ati"]
    assert got.loc[1, "albedo_landsat_fonte"] == source.loc[1, "albedo_fonte"]


def _outputs():
    dtc, model, abi = _dtc(), _model(), _abi()
    return (
        dtc,
        model,
        abi,
        module.build_dtc_abi(dtc, abi),
        module.build_modeling_abi(model, abi),
    )


def test_validate_abi_datasets_reports_derived_counts_and_detects_change():
    dtc, model, abi, dtc_out, model_out = _outputs()
    qc = module.validate_abi_datasets(dtc, model, abi, dtc_out, model_out)
    metrics = qc.set_index(["dataset", "metric"])["value"]
    assert metrics[("dtc", "rows")] == 2
    assert metrics[("dtc", "valid_P_abi")] == 1
    assert metrics[("dtc", "missing_P_abi")] == 1
    broken = dtc_out.copy()
    broken.loc[0, "Ta"] = -999
    with pytest.raises(ValueError, match="QC falhou"):
        module.validate_abi_datasets(dtc, model, abi, broken, model_out)


def test_output_state_uses_schema_and_qc_header_only(tmp_path):
    dtc, model, _, dtc_out, model_out = _outputs()
    dp, mp, qp = tmp_path / "d.parquet", tmp_path / "m.parquet", tmp_path / "q.csv"
    dtc_out.to_parquet(dp)
    model_out.to_parquet(mp)
    pd.DataFrame(columns=module.QC_COLUMNS).to_csv(qp, index=False)
    assert module.output_state(
        dp,
        mp,
        qp,
        module.dtc_output_cols(dtc.columns),
        module.model_output_cols(model.columns),
    ) == "complete"
    qp.unlink()
    with pytest.raises(RuntimeError, match="patch local"):
        module.output_state(
            dp,
            mp,
            qp,
            module.dtc_output_cols(dtc.columns),
            module.model_output_cols(model.columns),
        )


def test_atomic_write_creates_all_outputs(tmp_path):
    *_, dtc_out, model_out = _outputs()
    qc = pd.DataFrame([["all", "ok", 1, "PASS"]], columns=module.QC_COLUMNS)
    dp, mp, qp = tmp_path / "d.parquet", tmp_path / "m.parquet", tmp_path / "q.csv"
    module.write_outputs_atomic(dtc_out, model_out, qc, dp, mp, qp)
    assert all(path.exists() for path in (dp, mp, qp))
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("fail_at", [2, 3])
def test_atomic_write_rolls_back_if_promotion_fails(tmp_path, monkeypatch, fail_at):
    *_, dtc_out, model_out = _outputs()
    qc = pd.DataFrame([["all", "ok", 1, "PASS"]], columns=module.QC_COLUMNS)
    dp, mp, qp = tmp_path / "d.parquet", tmp_path / "m.parquet", tmp_path / "q.csv"
    original = module.os.replace
    calls = 0

    def failing_replace(source, destination):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise OSError("simulated")
        return original(source, destination)

    monkeypatch.setattr(module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated"):
        module.write_outputs_atomic(dtc_out, model_out, qc, dp, mp, qp)
    assert not any(path.exists() for path in (dp, mp, qp))


def test_empty_output_warns_and_is_not_written(tmp_path, capsys):
    destination = tmp_path / "empty.parquet"
    with pytest.raises(ValueError, match="vazia"):
        module._stage_parquet(pd.DataFrame(), destination)
    assert f"[WARN] {destination.name}: zero pixels válidos" in capsys.readouterr().out
    assert not destination.exists()


def test_validate_paths_rejects_sources_and_duplicate_destinations(tmp_path):
    source = tmp_path / "source.parquet"
    other = tmp_path / "other.parquet"
    with pytest.raises(ValueError, match="distintos"):
        module.validate_paths(source, other, tmp_path / "abi", source, tmp_path / "m", tmp_path / "q")
    with pytest.raises(ValueError, match="distintos"):
        module.validate_paths(source, other, tmp_path / "abi", tmp_path / "same", tmp_path / "same", tmp_path / "q")


def test_main_preflight_does_not_write(tmp_path):
    dtc, model, abi, _, _ = _outputs()
    ds, ms, abis = tmp_path / "ds.parquet", tmp_path / "ms.parquet", tmp_path / "abi.parquet"
    dp, mp, qp = tmp_path / "do.parquet", tmp_path / "mo.parquet", tmp_path / "q.csv"
    dtc.to_parquet(ds)
    model.to_parquet(ms)
    abi.to_parquet(abis)
    result = module.main(
        [
            "--dtc-source", str(ds),
            "--model-source", str(ms),
            "--abi-source", str(abis),
            "--dtc-out", str(dp),
            "--model-out", str(mp),
            "--qc-out", str(qp),
            "--preflight",
        ]
    )
    assert result == 0
    assert not any(path.exists() for path in (dp, mp, qp))


def test_main_complete_skip_does_not_read_contents(tmp_path, monkeypatch):
    dtc, model, abi, dtc_out, model_out = _outputs()
    ds, ms, abis = tmp_path / "ds.parquet", tmp_path / "ms.parquet", tmp_path / "abi.parquet"
    dp, mp, qp = tmp_path / "do.parquet", tmp_path / "mo.parquet", tmp_path / "q.csv"
    dtc.to_parquet(ds)
    model.to_parquet(ms)
    abi.to_parquet(abis)
    dtc_out.to_parquet(dp)
    model_out.to_parquet(mp)
    pd.DataFrame(columns=module.QC_COLUMNS).to_csv(qp, index=False)

    monkeypatch.setattr(
        module.pd,
        "read_parquet",
        lambda *args, **kwargs: pytest.fail("skip não deve ler conteúdo"),
    )
    assert module.main(
        [
            "--dtc-source", str(ds),
            "--model-source", str(ms),
            "--abi-source", str(abis),
            "--dtc-out", str(dp),
            "--model-out", str(mp),
            "--qc-out", str(qp),
        ]
    ) == 0
