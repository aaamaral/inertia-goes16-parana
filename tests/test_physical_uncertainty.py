import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import physical_uncertainty as module  # noqa: E402
import paired_contrasts as paired_module  # noqa: E402


KEYS = ["city_id", "goes_pixel_id", "year", "month"]


def _dtc() -> pd.DataFrame:
    records = []
    for city_id in (1, 2):
        for month, season in ((1, "DJF"), (2, "DJF"), (9, "SON")):
            for index, strata in enumerate(
                ("urban", "urban", "periurban", "periurban", "mixed")
            ):
                records.append(
                    {
                        "city_id": city_id,
                        "goes_pixel_id": f"{city_id}-{month}-{index}",
                        "year": 2022,
                        "month": month,
                        "season": season,
                        "strata": strata,
                        "albedo_abi": 0.18 + 0.01 * index,
                        "dtc_rmse": 0.5,
                        "t_min_solar": 5.0,
                        "t_max_solar": 13.5,
                        "temperature_min_fit": 18.0 + index,
                        "temperature_max_fit": 30.0 + index,
                        "lat": -25.0,
                        "doy": 15 if month == 1 else (46 if month == 2 else 258),
                    }
                )
    return pd.DataFrame(records)


def _manifest(dtc: pd.DataFrame) -> pd.DataFrame:
    result = dtc[KEYS].copy()
    result["domain_status"] = "valid"
    result["domain_valid"] = True
    return result


def _pairs() -> pd.DataFrame:
    records = []
    for city_id in (1, 2):
        for month, season in ((1, "DJF"), (2, "DJF"), (9, "SON")):
            records.append(
                {
                    "city_id": city_id,
                    "year": 2022,
                    "month": month,
                    "season": season,
                    "P_urban": 500.0,
                    "P_surroundings": 450.0,
                    "delta": 50.0,
                    "n_urban": 2,
                    "n_surroundings": 2,
                }
            )
    return pd.DataFrame(records)


def test_independent_oracle_is_not_affected_by_production_monkeypatch(
    monkeypatch,
):
    before = module.independent_liuxue_oracle(
        albedo=0.2,
        delta_t=10.0,
        t_max_solar=13.5,
        t_min_solar=5.0,
        lat_deg=-25.0,
        doy=105,
    )
    monkeypatch.setattr(module, "thermal_inertia_liuxue", lambda **_: -123.0)
    after = module.independent_liuxue_oracle(
        albedo=0.2,
        delta_t=10.0,
        t_max_solar=13.5,
        t_min_solar=5.0,
        lat_deg=-25.0,
        doy=105,
    )
    assert before["status"] == "valid"
    assert after == before
    assert before["expected_P"] > 0.0


def test_synthetic_factorial_and_noise_recovery_pass_prespecified_gates():
    recovery, gate = module.build_synthetic_recovery(replicas=1000, seed=42)
    factorial_size = 3 * 4 * 3 * 4 * 3 * 3
    assert len(recovery) == factorial_size + len(
        module.SYNTHETIC_DOMAIN_PROBES
    )
    assert list(recovery.columns) == module.SYNTHETIC_REQUIRED_COLUMNS
    valid = recovery.loc[recovery["status"].eq("valid")]
    invalid = recovery.loc[recovery["status"].eq("out_of_domain")]
    assert len(valid) == factorial_size
    assert len(invalid) == len(module.SYNTHETIC_DOMAIN_PROBES)
    assert invalid["domain_reason"].ne("none").all()
    assert valid["noiseless_relative_error_pct"].max() < 1e-8
    assert gate["median_relative_error_pct"] <= 5.0
    assert gate["p95_relative_error_pct"] <= 15.0
    assert gate["gate_status"] == "PASS"
    assert recovery["gate_status"].eq("PASS").all()


def test_recovery_gate_rejects_either_threshold():
    assert module.recovery_gate(np.array([1.0, 2.0, 20.0]))["gate_status"] == (
        "RESTRICTED"
    )


def test_oracle_registers_nonfinite_doy_as_out_of_domain():
    result = module.independent_liuxue_oracle(
        albedo=0.2,
        delta_t=10.0,
        t_max_solar=13.5,
        t_min_solar=5.0,
        lat_deg=-25.0,
        doy=float("nan"),
    )
    assert result == {
        "expected_P": pytest.approx(float("nan"), nan_ok=True),
        "status": "out_of_domain",
        "domain_reason": "nonfinite_operand",
    }
    assert module.recovery_gate(np.array([6.0, 6.0, 6.0]))["gate_status"] == (
        "RESTRICTED"
    )


def test_lst_qc_filters_fills_and_physical_ranges_before_conversion():
    kelvin = np.array(
        [-999.0, 0.0, 65535.0, 199.0, 200.0, 273.15, 343.15, 344.0, 360.0]
    )
    got = module.lst_kelvin_to_celsius_qc(kelvin)
    assert np.isnan(got[[0, 1, 2, 3, 4, 7, 8]]).all()
    assert got[5] == pytest.approx(0.0)
    assert got[6] == pytest.approx(70.0)


def test_universe_is_inner_valid_all_pixels_and_rejects_bad_keys():
    dtc = _dtc()
    manifest = _manifest(dtc)
    manifest.loc[4, ["domain_status", "domain_valid"]] = ["nonfinite_P", False]
    universe = module.select_uncertainty_universe(dtc, manifest, _pairs())
    assert len(universe) == len(dtc) - 1
    assert set(universe["strata"]) == {"urban", "periurban", "mixed"}
    assert universe[KEYS].notna().all().all()

    bad = dtc.copy()
    bad.loc[0, "goes_pixel_id"] = pd.NA
    with pytest.raises(ValueError, match="NA nas chaves"):
        module.select_uncertainty_universe(bad, _manifest(dtc), _pairs())


def test_universe_rejects_nullable_domain_valid_na_even_for_mixed_pixel():
    dtc = _dtc()
    manifest = _manifest(dtc).astype({"domain_valid": "boolean"})
    manifest.loc[4, "domain_valid"] = pd.NA
    with pytest.raises(ValueError, match="domain_valid.*NA"):
        module.select_uncertainty_universe(dtc, manifest, _pairs())


def test_universe_requires_every_pair_and_both_contrast_strata():
    dtc = _dtc()
    pairs = _pairs()
    with pytest.raises(ValueError, match="pares sem pixels"):
        module.select_uncertainty_universe(
            dtc.loc[~dtc["month"].eq(9)],
            _manifest(dtc.loc[~dtc["month"].eq(9)]),
            pairs,
        )
    no_urban = dtc.loc[
        ~(
            dtc["city_id"].eq(1)
            & dtc["month"].eq(1)
            & dtc["strata"].eq("urban")
        )
    ]
    with pytest.raises(ValueError, match="estratos"):
        module.select_uncertainty_universe(
            no_urban, _manifest(no_urban), pairs
        )


def test_universe_rejects_silent_valid_pixel_loss_and_pair_count_drift():
    dtc = _dtc()
    manifest = _manifest(dtc)
    pairs = _pairs()
    missing_row = dtc.iloc[[0]]
    shortened = dtc.drop(index=missing_row.index)
    with pytest.raises(ValueError, match="pixels válidos ausentes"):
        module.select_uncertainty_universe(shortened, manifest, pairs)

    shortened_manifest = _manifest(shortened)
    with pytest.raises(ValueError, match="contagens.*divergem"):
        module.select_uncertainty_universe(
            shortened, shortened_manifest, pairs
        )


def test_monte_carlo_is_deterministic_and_keeps_low_positive_p():
    dtc = _dtc()
    universe = module.select_uncertainty_universe(
        dtc, _manifest(dtc), _pairs()
    )
    first, first_meta = module.propagate_monte_carlo(
        universe, _pairs(), draws=80, seed=42
    )
    second, second_meta = module.propagate_monte_carlo(
        universe, _pairs(), draws=80, seed=42
    )
    pd.testing.assert_frame_equal(first, second)
    assert first_meta == second_meta
    assert list(first.columns) == module.UNCERTAINTY_REQUIRED_COLUMNS
    assert set(first["claim"]) == {
        "P_urban",
        "P_surroundings",
        "paired_contrast",
    }
    assert set(first["season"]) == {"DJF", "SON"}
    assert first["n_draws"].eq(80).all()

    draws = module.simulate_pixel_uncertainty(
        pd.DataFrame(
            {
                "albedo_abi": [0.99],
                "dtc_rmse": [0.0],
                "temperature_min_fit": [10.0],
                "temperature_max_fit": [70.0],
                "t_min_solar": [5.0],
                "t_max_solar": [13.5],
                "lat": [-25.0],
                "doy": [105],
            }
        ),
        draws=20,
        rng_bundle=module.make_uncertainty_rng_bundle(seed=7),
    )
    finite = draws[np.isfinite(draws)]
    assert len(finite) == 20
    assert (finite < 100.0).all()
    assert (finite >= 0.0).all()


def test_rng_bundle_is_reproducible_and_streams_do_not_overlap():
    first = module.make_uncertainty_rng_bundle(seed=42)
    second = module.make_uncertainty_rng_bundle(seed=42)

    assert first.names == module.UNCERTAINTY_STREAM_NAMES
    for name in first.names:
        assert np.array_equal(
            first[name].normal(size=8),
            second[name].normal(size=8),
        )
    assert not np.array_equal(
        module.make_uncertainty_rng_bundle(42)["albedo"].normal(size=8),
        module.make_uncertainty_rng_bundle(42)["t_min"].normal(size=8),
    )
    with pytest.raises(TypeError):
        module.UNCERTAINTY_STREAM_IDS["albedo"] = 999


def test_rng_bundle_streams_keep_sequences_when_names_are_reordered_or_subset():
    canonical = module.make_uncertainty_rng_bundle(seed=42)
    requested_names = ("t_max", "albedo")
    requested = module.make_uncertainty_rng_bundle(
        seed=42, names=requested_names
    )

    assert requested.names == requested_names
    for name in requested_names:
        assert np.array_equal(
            canonical[name].normal(size=8), requested[name].normal(size=8)
        )


def test_rng_bundle_reuses_advanced_states_without_cross_stream_interference():
    advanced = module.make_uncertainty_rng_bundle(seed=42)
    pristine = module.make_uncertainty_rng_bundle(seed=42)

    first_group = advanced["temperature_min"].normal(size=8)
    second_group = advanced["temperature_min"].normal(size=8)
    assert not np.array_equal(first_group, second_group)

    isolated = module.make_uncertainty_rng_bundle(seed=42)
    isolated["albedo"].normal(size=20)
    assert np.array_equal(
        isolated["temperature_min"].normal(size=8),
        pristine["temperature_min"].normal(size=8),
    )


def test_rng_bundle_reproduces_complete_propagation():
    dtc = _dtc()
    universe = module.select_uncertainty_universe(
        dtc, _manifest(dtc), _pairs()
    )

    first, first_metadata = module.propagate_monte_carlo(
        universe, _pairs(), draws=24, seed=42
    )
    second, second_metadata = module.propagate_monte_carlo(
        universe, _pairs(), draws=24, seed=42
    )

    pd.testing.assert_frame_equal(first, second)
    assert first_metadata == second_metadata


def test_propagation_reuses_one_rng_bundle_for_consecutive_groups(monkeypatch):
    dtc = _dtc()
    universe = module.select_uncertainty_universe(
        dtc, _manifest(dtc), _pairs()
    )
    pairs = _pairs().loc[
        lambda frame: frame["city_id"].eq(1)
        & frame["month"].isin([1, 2])
    ].reset_index(drop=True)
    original_make_bundle = module.make_uncertainty_rng_bundle
    original_simulate = module.simulate_pixel_uncertainty
    made = []
    simulated_with = []
    albedo_states = []

    def make_bundle_spy(seed, names=module.UNCERTAINTY_STREAM_NAMES):
        bundle = original_make_bundle(seed, names)
        made.append(bundle)
        return bundle

    def simulate_spy(pixels, *, draws, rng_bundle):
        before = copy.deepcopy(rng_bundle["albedo"].bit_generator.state)
        result = original_simulate(
            pixels, draws=draws, rng_bundle=rng_bundle
        )
        after = copy.deepcopy(rng_bundle["albedo"].bit_generator.state)
        simulated_with.append(rng_bundle)
        albedo_states.append((before, after))
        return result

    monkeypatch.setattr(module, "make_uncertainty_rng_bundle", make_bundle_spy)
    monkeypatch.setattr(module, "simulate_pixel_uncertainty", simulate_spy)
    module.propagate_monte_carlo(universe, pairs, draws=8, seed=42)

    assert len(made) == 1
    assert simulated_with == [made[0], made[0]]
    assert albedo_states[0][0] != albedo_states[0][1]
    assert albedo_states[0][1] == albedo_states[1][0]


def test_fixed_tau_does_not_draw_triangular_transmittance():
    class NoTriangular:
        def normal(self, loc=0.0, scale=1.0, size=None):
            return np.broadcast_to(np.asarray(loc), size).copy()

        def triangular(self, *args, **kwargs):
            raise AssertionError("tau não pode ser sorteada")

    pixels = pd.DataFrame(
        {
            "albedo_abi": [0.2],
            "dtc_rmse": [0.0],
            "temperature_min_fit": [18.0],
            "temperature_max_fit": [30.0],
            "t_min_solar": [5.0],
            "t_max_solar": [13.5],
            "lat": [-25.0],
            "doy": [105],
        }
    )
    sentinel = NoTriangular()
    rng_bundle = module.UncertaintyRNGBundle(
        seed=42,
        stream_names=module.UNCERTAINTY_STREAM_NAMES,
        generators={name: sentinel for name in module.UNCERTAINTY_STREAM_NAMES},
    )

    actual = module.simulate_pixel_uncertainty(
        pixels, draws=4, rng_bundle=rng_bundle
    )
    expected = module._liuxue_arrays(
        albedo=np.full((1, 4), 0.2),
        delta_t=np.full((1, 4), 12.0),
        t_max_solar=np.full((1, 4), 13.5),
        t_min_solar=np.full((1, 4), 5.0),
        lat_deg=np.array([[-25.0]]),
        doy=np.array([[105.0]]),
        transmittance=np.full((1, 4), 0.75),
    )
    assert module.TAU0 == 0.75
    assert np.array_equal(actual, expected, equal_nan=True)


def test_common_random_numbers_isolate_transmittance_effect():
    operands = {
        "albedo": np.array([[0.20, 0.25, 0.30, 0.35]]),
        "temperature_min": np.array([[18.0, 19.0, 31.0, 20.0]]),
        "temperature_max": np.array([[30.0, 32.0, 30.0, 35.0]]),
        "t_min_solar": np.array([[5.0, 5.2, 5.4, 5.6]]),
        "t_max_solar": np.array([[13.0, 13.3, 13.6, 13.9]]),
        "lat_deg": np.array([[-25.0]]),
        "doy": np.array([[15.0]]),
    }
    legacy_tau = np.array([[0.70, 0.72, 0.78, 0.80]])
    corrected_tau = np.full_like(legacy_tau, module.TAU0)

    legacy = module.evaluate_uncertainty_operands(
        **operands, transmittance=legacy_tau
    )
    corrected = module.evaluate_uncertainty_operands(
        **operands, transmittance=corrected_tau
    )

    assert np.array_equal(
        np.isnan(corrected), np.isnan(legacy)
    )
    assert np.allclose(
        corrected,
        legacy / legacy_tau * module.TAU0,
        equal_nan=True,
    )


def test_albedo_draws_are_clipped(monkeypatch):
    seen = {}
    original = module._liuxue_arrays

    def spy(*, albedo, **kwargs):
        seen["minimum"] = float(np.nanmin(albedo))
        seen["maximum"] = float(np.nanmax(albedo))
        return original(albedo=albedo, **kwargs)

    monkeypatch.setattr(module, "_liuxue_arrays", spy)
    pixels = pd.DataFrame(
        {
            "albedo_abi": [-2.0, 3.0],
            "dtc_rmse": [0.0, 0.0],
            "temperature_min_fit": [18.0, 18.0],
            "temperature_max_fit": [30.0, 30.0],
            "t_min_solar": [5.0, 5.0],
            "t_max_solar": [13.5, 13.5],
            "lat": [-25.0, -25.0],
            "doy": [105, 105],
        }
    )
    module.simulate_pixel_uncertainty(
        pixels,
        draws=5,
        rng_bundle=module.make_uncertainty_rng_bundle(seed=42),
    )
    assert seen == {"minimum": 0.0, "maximum": 1.0}


def _write_input_sidecar(path: Path, **extra) -> None:
    meta = {"output_sha256": module.sha256_file(path), **extra}
    path.with_name(path.name + ".meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )


def _expected_rng_provenance(seed: int) -> dict:
    return {
        "root_seed": seed,
        "bit_generator": "PCG64",
        "streams": [
            {"name": name, "stream_id": module.UNCERTAINTY_STREAM_IDS[name]}
            for name in module.UNCERTAINTY_STREAM_NAMES
        ],
    }


def _write_physical_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    dtc = _dtc()
    manifest = _manifest(dtc)
    pairs = _pairs()
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "inversion_domain_manifest.csv"
    pairs_path = tmp_path / "tab_primary_paired_contrasts.csv"
    table_dir = tmp_path / "tabelas_physical_v1"
    dtc.to_parquet(dtc_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    pairs.to_csv(pairs_path, index=False)
    _write_input_sidecar(manifest_path)
    _write_input_sidecar(
        pairs_path,
        domain_manifest_sha256=module.sha256_file(manifest_path),
    )
    return dtc_path, manifest_path, pairs_path, table_dir


def _canonical_physical_metadata() -> dict:
    return {
        "transmittance_treatment": "fixed_normalization",
        "tau0": 0.75,
        "uncertainty_model_version": "physical_uncertainty_v2_fixed_tau",
        "code_sha256": module.sha256_file(Path(module.__file__)),
        "rng": _expected_rng_provenance(seed=42),
    }


def test_writer_reader_atomic_idempotent_and_provenance(tmp_path):
    dtc_path, manifest_path, pairs_path, table_dir = _write_physical_inputs(
        tmp_path
    )

    kwargs = {
        "command": "python run.py",
        "draws": 2000,
        "seed": 42,
    }
    uncertainty, synthetic, meta = module.write_physical_uncertainty(
        dtc_path, manifest_path, pairs_path, table_dir, **kwargs
    )
    before = {
        path.name: path.read_bytes()
        for path in table_dir.iterdir()
    }
    again = module.write_physical_uncertainty(
        dtc_path, manifest_path, pairs_path, table_dir, **kwargs
    )
    after = {
        path.name: path.read_bytes()
        for path in table_dir.iterdir()
    }
    assert before == after
    pd.testing.assert_frame_equal(uncertainty, again[0])
    pd.testing.assert_frame_equal(synthetic, again[1])
    assert len(meta["dtc_sha256"]) == 64
    assert len(meta["domain_manifest_sha256"]) == 64
    assert len(meta["paired_contrasts_sha256"]) == 64
    expected_provenance = _canonical_physical_metadata()
    for output_name in module.OUTPUT_NAMES.values():
        sidecar = table_dir / f"{output_name}.meta.json"
        sidecar_metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        for key, expected in expected_provenance.items():
            assert sidecar_metadata[key] == expected

    loaded = module.read_physical_uncertainty(
        table_dir,
        dtc_path=dtc_path,
        domain_manifest_path=manifest_path,
        pairs_path=pairs_path,
    )
    pd.testing.assert_frame_equal(loaded[0], uncertainty)
    pd.testing.assert_frame_equal(loaded[1], synthetic)

    uncertainty_path = table_dir / "tab_physical_uncertainty.csv"
    uncertainty_path.write_text("tampered", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        module.write_physical_uncertainty(
            dtc_path, manifest_path, pairs_path, table_dir, **kwargs
        )


def test_canonical_reader_rejects_divergent_fixed_tau_provenance_in_each_sidecar(
    tmp_path,
):
    dtc_path, manifest_path, pairs_path, table_dir = _write_physical_inputs(
        tmp_path
    )
    module.write_physical_uncertainty(
        dtc_path,
        manifest_path,
        pairs_path,
        table_dir,
        command="test",
    )
    expected = _canonical_physical_metadata()
    divergent_values = {
        "transmittance_treatment": "triangular_draw",
        "tau0": 0.70,
        "uncertainty_model_version": "physical_uncertainty_v1",
        "code_sha256": "0" * 64,
        "rng": {
            **expected["rng"],
            "streams": [
                {"name": "albedo", "stream_id": 999},
                *expected["rng"]["streams"][1:],
            ],
        },
    }
    for output_name in module.OUTPUT_NAMES.values():
        sidecar = table_dir / f"{output_name}.meta.json"
        original = json.loads(sidecar.read_text(encoding="utf-8"))
        for field, divergent_value in divergent_values.items():
            invalid = {**original, field: divergent_value}
            sidecar.write_text(json.dumps(invalid), encoding="utf-8")
            with pytest.raises(ValueError, match=field):
                module.read_physical_uncertainty(table_dir)
        sidecar.write_text(json.dumps(original), encoding="utf-8")


def test_legacy_physical_products_require_explicit_overwrite_as_one_transaction(
    tmp_path, monkeypatch
):
    dtc_path, manifest_path, pairs_path, table_dir = _write_physical_inputs(
        tmp_path
    )
    kwargs = {"command": "test"}
    module.write_physical_uncertainty(
        dtc_path, manifest_path, pairs_path, table_dir, **kwargs
    )
    for output_name in module.OUTPUT_NAMES.values():
        sidecar = table_dir / f"{output_name}.meta.json"
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        metadata.update(
            {
                "transmittance_treatment": "triangular_draw",
                "tau0": None,
                "uncertainty_model_version": "physical_uncertainty_v1",
            }
        )
        sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    legacy = {path.name: path.read_bytes() for path in table_dir.iterdir()}

    with pytest.raises(FileExistsError, match="overwrite"):
        module.write_physical_uncertainty(
            dtc_path, manifest_path, pairs_path, table_dir, **kwargs
        )
    assert {path.name: path.read_bytes() for path in table_dir.iterdir()} == legacy

    replaced = set()

    def record_transaction(contents):
        replaced.update(contents)
        paired_module._transactional_replace(contents)

    monkeypatch.setattr(module, "_transactional_replace", record_transaction)
    module.write_physical_uncertainty(
        dtc_path,
        manifest_path,
        pairs_path,
        table_dir,
        overwrite_physical_v1=True,
        **kwargs,
    )
    expected_replacements = {
        table_dir / output_name
        for output_name in module.OUTPUT_NAMES.values()
    }
    expected_replacements.update(
        path.with_name(f"{path.name}.meta.json")
        for path in tuple(expected_replacements)
    )
    assert replaced == expected_replacements
    for output_name in module.OUTPUT_NAMES.values():
        sidecar = table_dir / f"{output_name}.meta.json"
        assert sidecar.read_bytes() != legacy[sidecar.name]
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        assert metadata["transmittance_treatment"] == "fixed_normalization"
        assert metadata["tau0"] == 0.75
        assert (
            metadata["uncertainty_model_version"]
            == "physical_uncertainty_v2_fixed_tau"
        )


def test_empty_csv_is_warned(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    module._csv_bytes(
        pd.DataFrame(columns=module.UNCERTAINTY_REQUIRED_COLUMNS),
        path,
        module.UNCERTAINTY_REQUIRED_COLUMNS,
    )
    module._warn_if_empty(
        pd.DataFrame(columns=module.UNCERTAINTY_REQUIRED_COLUMNS), path
    )
    assert (
        "[WARN] empty.csv: zero pixels válidos"
        in capsys.readouterr().out
    )


def test_transaction_rolls_back_every_output_after_injected_promotion_failure(
    tmp_path, monkeypatch
):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    real_replace = paired_module.os.replace
    failed = {"done": False}

    def fail_second_install(source, target):
        source_path = Path(source)
        if (
            source_path.suffix == ".stage"
            and Path(target) == second
            and not failed["done"]
        ):
            failed["done"] = True
            raise OSError("falha injetada")
        return real_replace(source, target)

    monkeypatch.setattr(paired_module.os, "replace", fail_second_install)
    with pytest.raises(OSError, match="falha injetada"):
        module._transactional_replace(
            {first: b"new-first", second: b"new-second"}
        )
    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert not list(tmp_path.glob(".*.stage"))
    assert not list(tmp_path.glob(".*.backup"))


def test_canonical_writer_rejects_nonprespecified_draws_or_seed(tmp_path):
    dtc = _dtc()
    manifest = _manifest(dtc)
    pairs = _pairs()
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "manifest.csv"
    pairs_path = tmp_path / "pairs.csv"
    table_dir = tmp_path / "tabelas_physical_v1"
    dtc.to_parquet(dtc_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    pairs.to_csv(pairs_path, index=False)
    _write_input_sidecar(manifest_path)
    _write_input_sidecar(
        pairs_path,
        domain_manifest_sha256=module.sha256_file(manifest_path),
    )
    with pytest.raises(ValueError, match="draws=2000 e seed=42"):
        module.write_physical_uncertainty(
            dtc_path,
            manifest_path,
            pairs_path,
            table_dir,
            command="test",
            draws=40,
            seed=42,
        )
    with pytest.raises(ValueError, match="draws=2000 e seed=42"):
        module.write_physical_uncertainty(
            dtc_path,
            manifest_path,
            pairs_path,
            table_dir,
            command="test",
            draws=2000,
            seed=7,
        )
def test_cli_preflight_stops_before_full_run_when_projection_exceeds_hour(
    monkeypatch, tmp_path, capsys
):
    import importlib

    cli = importlib.import_module("run_physical_uncertainty")
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "manifest.csv"
    pairs_path = tmp_path / "pairs.csv"
    table_dir = tmp_path / "tabelas_physical_v1"
    dtc_path.touch()
    manifest_path.touch()
    pairs_path.touch()
    universe = _dtc()
    monkeypatch.setattr(cli, "_load_universe", lambda *_: (universe, _pairs()))
    monkeypatch.setattr(
        cli,
        "benchmark_monte_carlo",
        lambda *_args, **_kwargs: {
            "sample_pixels": 100,
            "draws": 2000,
            "elapsed_seconds": 3.0,
            "universe_pixels": len(universe),
            "projected_seconds": 3601.0,
        },
    )
    called = {"writer": False}

    def forbidden(*_args, **_kwargs):
        called["writer"] = True

    monkeypatch.setattr(cli, "write_physical_uncertainty", forbidden)
    result = cli.main(
        [
            "--dtc",
            str(dtc_path),
            "--domain-manifest",
            str(manifest_path),
            "--pairs",
            str(pairs_path),
            "--table-dir",
            str(table_dir),
        ]
    )
    output = capsys.readouterr().out
    assert result == 2
    assert not called["writer"]
    assert "STOP" in output
    assert "skip/manifesto correto" in output
    assert "WARN de vazios" in output
    assert "fills filtrados antes da conversão" in output
    assert "schemas em todos os escritores" in output


def test_cli_preflight_only_never_calls_writer_or_changes_outputs(
    monkeypatch, tmp_path, capsys
):
    import importlib

    cli = importlib.import_module("run_physical_uncertainty")
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "manifest.csv"
    pairs_path = tmp_path / "pairs.csv"
    table_dir = tmp_path / "tabelas_physical_v1"
    table_dir.mkdir()
    sentinel = table_dir / "sentinel.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    before = {
        path.name: path.read_bytes()
        for path in table_dir.iterdir()
        if path.is_file()
    }
    universe = _dtc()
    monkeypatch.setattr(cli, "_load_universe", lambda *_: (universe, _pairs()))
    monkeypatch.setattr(
        cli,
        "benchmark_monte_carlo",
        lambda *_args, **_kwargs: {
            "sample_pixels": 100,
            "draws": 2000,
            "elapsed_seconds": 0.1,
            "universe_pixels": len(universe),
            "projected_seconds": 120.0,
        },
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("writer must not be instantiated during preflight")

    monkeypatch.setattr(cli, "write_physical_uncertainty", forbidden)
    result = cli.main(
        [
            "--dtc",
            str(dtc_path),
            "--domain-manifest",
            str(manifest_path),
            "--pairs",
            str(pairs_path),
            "--table-dir",
            str(table_dir),
            "--preflight-only",
        ]
    )
    after = {
        path.name: path.read_bytes()
        for path in table_dir.iterdir()
        if path.is_file()
    }
    output = capsys.readouterr().out
    assert result == 0
    assert before == after
    assert "[PREFLIGHT]" in output
    assert "[PREFLIGHT-ONLY]" in output


def test_cli_confirm_over_one_hour_proceeds_to_writer(
    monkeypatch, tmp_path, capsys
):
    import importlib

    cli = importlib.import_module("run_physical_uncertainty")
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "manifest.csv"
    pairs_path = tmp_path / "pairs.csv"
    table_dir = tmp_path / "tabelas_physical_v1"
    universe = _dtc()
    monkeypatch.setattr(cli, "_load_universe", lambda *_: (universe, _pairs()))
    monkeypatch.setattr(
        cli,
        "benchmark_monte_carlo",
        lambda *_args, **_kwargs: {
            "sample_pixels": 100,
            "draws": 2000,
            "elapsed_seconds": 3.0,
            "universe_pixels": len(universe),
            "projected_seconds": 3601.0,
        },
    )
    called = {"writer": False}

    def fake_writer(*_args, **_kwargs):
        called["writer"] = True
        return (
            pd.DataFrame(columns=module.UNCERTAINTY_REQUIRED_COLUMNS),
            pd.DataFrame(columns=module.SYNTHETIC_REQUIRED_COLUMNS),
            {
                "synthetic_median_relative_error_pct": 1.0,
                "synthetic_p95_relative_error_pct": 2.0,
                "synthetic_gate_status": "PASS",
                "invalid_pixel_draw_fraction": 0.0,
                "dtc_sha256": "d" * 64,
                "domain_manifest_sha256": "m" * 64,
                "paired_contrasts_sha256": "p" * 64,
            },
        )

    monkeypatch.setattr(cli, "write_physical_uncertainty", fake_writer)
    result = cli.main(
        [
            "--dtc",
            str(dtc_path),
            "--domain-manifest",
            str(manifest_path),
            "--pairs",
            str(pairs_path),
            "--table-dir",
            str(table_dir),
            "--confirm-over-1h",
        ]
    )
    assert result == 0
    assert called["writer"]
    assert "[STOP]" not in capsys.readouterr().out


def test_cli_preflight_validates_frozen_input_sidecars(tmp_path):
    import importlib

    cli = importlib.import_module("run_physical_uncertainty")
    dtc = _dtc()
    manifest = _manifest(dtc)
    pairs = _pairs()
    dtc_path = tmp_path / "dtc.parquet"
    manifest_path = tmp_path / "manifest.csv"
    pairs_path = tmp_path / "pairs.csv"
    dtc.to_parquet(dtc_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    pairs.to_csv(pairs_path, index=False)
    with pytest.raises(FileNotFoundError, match="sidecar ausente"):
        cli._load_universe(dtc_path, manifest_path, pairs_path)
