from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import within_city_prediction as module  # noqa: E402


def test_within_transform_removes_each_city_mean_from_response_and_predictors():
    frame = pd.DataFrame({
        "city_id": [1, 1, 2, 2],
        "delta": [0.1, 0.3, -0.5, -0.1],
        "optram": [0.2, 0.4, np.nan, 0.9],
        "month_sin": [0.5, -0.5, 0.5, -0.5],
    })
    out = module.within_transform(frame, ["optram"])
    assert out.groupby("city_id")["delta"].mean().abs().max() == pytest.approx(0.0)
    assert out["delta"].tolist() == pytest.approx([-0.1, 0.1, -0.2, 0.2])
    # Ausente continua ausente; a média da cidade ignora a ausência.
    assert np.isnan(out.loc[2, "optram"]) and out.loc[3, "optram"] == pytest.approx(0.0)
    # Calendário não é transformado.
    assert out["month_sin"].tolist() == frame["month_sin"].tolist()


def test_relative_model_frame_swaps_response_and_rejects_missing_cells():
    model_frame = pd.DataFrame({"city_id": [1], "year": [2022], "month": [1],
                                "delta": [-100.0], "optram": [0.3]})
    relative = pd.DataFrame({"city_id": [1], "year": [2022], "month": [1],
                             "delta": [np.log(0.8)]})
    out = module.relative_model_frame(model_frame, relative)
    assert out["delta"].iloc[0] == pytest.approx(np.log(0.8))
    with pytest.raises(ValueError, match="sem contraste relativo"):
        module.relative_model_frame(model_frame, relative.iloc[:0])
