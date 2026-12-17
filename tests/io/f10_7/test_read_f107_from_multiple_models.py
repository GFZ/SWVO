# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
#
# SPDX-License-Identifier: Apache-2.0

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swvo.io.exceptions import ModelError
from swvo.io.f10_7 import F107OMNI, F107SWPC, read_f107_from_multiple_models

TEST_DIR = os.path.dirname(__file__)
DATA_DIR = Path(os.path.join(TEST_DIR, "data/"))


ENV_VAR_NAMES = {
    "OMNI_LOW_RES_STREAM_DIR": f"{str(DATA_DIR)}",
    "RT_SWPC_F107_DIR": f"{str(DATA_DIR)}/swpc",
}


for key, var in ENV_VAR_NAMES.items():
    os.environ[key] = ENV_VAR_NAMES[key]


class TestReadF107FromMultipleModels:
    @pytest.fixture
    def sample_times(self):
        now = datetime(2024, 11, 25).replace(tzinfo=timezone.utc, minute=0, second=0, microsecond=0)
        return {
            "past_start": now - timedelta(days=5),
            "past_end": now - timedelta(days=2),
            "future_start": now + timedelta(days=1),
            "future_end": now + timedelta(days=3),
            "test_time_now": now,
        }

    def test_read_single_time_stamp(self, tmp_path):
        day = datetime(2020, 3, 5, tzinfo=timezone.utc)
        pd.DataFrame({"f107": [70.0], "kp": [1.0], "dst": [-5.0]}, index=pd.Index([day], name="timestamp")).to_csv(
            tmp_path / "OMNI_LOW_RES_2020.csv"
        )

        data = read_f107_from_multiple_models(day, day, model_order=[F107OMNI(data_dir=tmp_path)])

        assert list(data.index) == [day]
        assert data["f107"].iloc[0] == 70.0

    def test_basic_historical_read(self, sample_times):
        data = read_f107_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["past_end"],
            model_order=[F107OMNI()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert isinstance(data, pd.DataFrame)
        assert "f107" in data.columns
        assert "model" in data.columns
        assert "file_name" in data.columns
        assert not data["f107"].isna().all()

    def test_basic_forecast_read(self, sample_times):
        data = read_f107_from_multiple_models(
            start_time=sample_times["future_start"],
            end_time=sample_times["future_end"],
            model_order=[F107SWPC()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert isinstance(data, pd.DataFrame)
        assert "f107" in data.columns
        assert "model" in data.columns

    def test_time_ordering(self, sample_times):
        start = sample_times["past_start"]
        end = sample_times["future_end"]

        data = read_f107_from_multiple_models(
            start_time=start,
            end_time=end,
            model_order=[F107OMNI(), F107SWPC()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert data.index.is_monotonic_increasing
        assert data.index.min() >= start
        assert data.index.max() <= end

    def test_invalid_time_range(self, sample_times):
        with pytest.raises(ValueError):
            read_f107_from_multiple_models(
                start_time=sample_times["future_end"],
                end_time=sample_times["past_start"],
                model_order=[F107OMNI()],
            )

    def test_model_transition_1(self, sample_times):
        """Test that the model transition works correctly if the omni data is only available in the past and the swpc data is only available in the future and there is gap in data between the two models."""
        data = read_f107_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["future_end"],
            model_order=[F107OMNI(), F107SWPC()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert data.loc["2024-11-22 00:00:00+00:00"].model == "omni"
        assert data.loc["2024-11-23 00:00:00+00:00"].model is np.nan
        assert data.loc["2024-11-25 00:00:00+00:00"].model != "swpc"
        assert data.loc["2024-11-26 00:00:00+00:00"].model == "swpc"

    def test_model_transition_2(self, sample_times):
        """Test that the model transition works correctly if the omni data is only available in the past and the swpc data is only available in the future and there is no gap in data between the two models."""
        data = read_f107_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["future_end"],
            model_order=[F107OMNI(), F107SWPC()],
            historical_data_cutoff_time=sample_times["test_time_now"] + timedelta(days=-2),
        )

        assert data.loc["2024-11-22 00:00:00+00:00"].model == "omni"
        assert data.loc["2024-11-23 00:00:00+00:00"].model != "swpc"
        assert data.loc["2024-11-24 00:00:00+00:00"].model == "swpc"

    def test_data_consistency(self, sample_times):
        params = {
            "start_time": sample_times["past_start"],
            "end_time": sample_times["past_end"],
            "model_order": [F107OMNI()],
            "historical_data_cutoff_time": sample_times["test_time_now"],
        }

        data1 = read_f107_from_multiple_models(**params)
        data2 = read_f107_from_multiple_models(**params)

        pd.testing.assert_frame_equal(data1, data2)

    def test_model_check_with_wrong_class(self, sample_times):
        class FakeModel:
            pass

        fake = FakeModel()
        with pytest.raises(ModelError, match="Unknown or incompatible model"):
            read_f107_from_multiple_models(
                start_time=sample_times["past_start"],
                end_time=sample_times["future_end"],
                model_order=[fake],
            )


@pytest.mark.parametrize("order", [(F107OMNI, F107SWPC), (F107SWPC, F107OMNI)])
def test_omni_up_to_and_including_cutoff_then_swpc(order, monkeypatch):
    days = pd.date_range("2024-11-01", "2024-11-10", freq="D", tz="UTC")

    def fake_read(value):
        def read(self, start_time, end_time, download=False):
            frame = pd.DataFrame({"f107": value, "file_name": "fake"}, index=days)
            return frame.loc[start_time:end_time].copy()

        return read

    monkeypatch.setattr(F107OMNI, "read", fake_read(100.0))
    monkeypatch.setattr(F107SWPC, "read", fake_read(200.0))

    data = read_f107_from_multiple_models(
        start_time=days[0].to_pydatetime(),
        end_time=days[-1].to_pydatetime(),
        model_order=[model() for model in order],
        historical_data_cutoff_time=days[6].to_pydatetime(),
    )

    assert list(data.index) == list(days)
    assert list(data["f107"]) == [100.0] * 7 + [200.0] * 3
    assert list(data["model"]) == ["omni"] * 7 + ["swpc"] * 3
