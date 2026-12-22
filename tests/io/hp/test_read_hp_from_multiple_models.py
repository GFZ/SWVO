# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
#
# SPDX-License-Identifier: Apache-2.0

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swvo.io.dst.read_dst_from_multiple_models import ModelError
from swvo.io.hp import (
    Hp30Ensemble,
    Hp30GFZ,
    Hp60Ensemble,
    Hp60GFZ,
    read_hp_from_multiple_models,
)

TEST_DIR = os.path.dirname(__file__)
DATA_DIR = Path(os.path.join(TEST_DIR, "data/"))


@pytest.fixture(scope="session", autouse=True)
def set_env_var():
    ENV_VAR_NAMES = {
        "RT_HP_GFZ_STREAM_DIR": f"{str(DATA_DIR)}/gfz",
        "HP30_ENSEMBLE_FORECAST_DIR": f"{str(DATA_DIR)}/ensemble/hp30",
        "HP60_ENSEMBLE_FORECAST_DIR": f"{str(DATA_DIR)}/ensemble/hp60",
    }

    for key, var in ENV_VAR_NAMES.items():
        os.environ[key] = ENV_VAR_NAMES[key]


@pytest.fixture
def sample_times():
    now = datetime(2024, 11, 25).replace(tzinfo=timezone.utc, minute=0, second=0, microsecond=0)
    return {
        "past_start": now - timedelta(days=5),
        "past_end": now - timedelta(days=2),
        "future_start": now + timedelta(days=1),
        "future_end": now + timedelta(days=3),
        "test_time_now": now,
    }


@pytest.mark.parametrize(
    "hp_index,models",
    [("hp30", [Hp30GFZ, Hp30Ensemble]), ("hp60", [Hp60GFZ, Hp60Ensemble])],
)
class TestHpFromMultipleModels:
    def test_read_single_time_stamp(self, tmp_path, hp_index, models):
        time = datetime(2020, 3, 5, 12, tzinfo=timezone.utc)
        file_path = tmp_path / hp_index / f"Hp{hp_index[2:]}_GFZ_2020.csv"
        file_path.parent.mkdir()
        file_path.write_text(f"{time},2.0\n")

        data = read_hp_from_multiple_models(time, time, model_order=[models[0](data_dir=tmp_path)], hp_index=hp_index)

        assert list(data.index) == [time]
        assert data[hp_index].iloc[0] == 2.0

    def test_basic_historical_read(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["past_end"],
            hp_index=hp_index,
            model_order=[models[0]()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert isinstance(data, pd.DataFrame)
        assert hp_index in data.columns
        assert "model" in data.columns
        assert not data[hp_index].isna().all()
        assert data["model"].unique() == ["gfz"]

    def test_basic_forecast_read(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["future_start"],
            end_time=sample_times["future_end"],
            hp_index=hp_index,
            model_order=[models[1]()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert all(isinstance(d, pd.DataFrame) for d in data)
        assert all(hp_index in d.columns for d in data)
        assert all("model" in d.columns for d in data)
        assert all(all(d.model == "ensemble") for d in data)

    def test_ensemble_reduce_mean(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["future_start"],
            end_time=sample_times["future_end"],
            hp_index=hp_index,
            model_order=[models[1]()],
            reduce_ensemble="mean",
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert isinstance(data, pd.DataFrame)
        assert hp_index in data.columns
        assert not data[hp_index].isna().all()
        assert "ensemble" in data["model"].unique()

    def test_full_ensemble(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["future_start"],
            end_time=sample_times["future_end"],
            hp_index=hp_index,
            model_order=[models[1]()],
            reduce_ensemble=None,
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        assert isinstance(data, list)
        assert len(data) > 1
        assert all(isinstance(d, pd.DataFrame) for d in data)
        assert all(hp_index in d.columns for d in data)
        assert all("model" in d.columns for d in data)

    def test_time_ordering(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["future_end"],
            hp_index=hp_index,
            model_order=[models[0](), models[1]()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )

        for d in data:
            assert d.index.is_monotonic_increasing

    def test_invalid_time_range(self, sample_times, hp_index, models):
        with pytest.raises(ValueError):
            read_hp_from_multiple_models(
                start_time=sample_times["future_end"],
                end_time=sample_times["past_start"],
                hp_index=hp_index,
                model_order=[models[0]()],
            )

    def test_model_transition(self, sample_times, hp_index, models):
        data = read_hp_from_multiple_models(
            start_time=sample_times["past_start"],
            end_time=sample_times["future_end"],
            hp_index=hp_index,
            model_order=[models[0](), models[1]()],
            historical_data_cutoff_time=sample_times["test_time_now"],
        )
        # the observation at the cutoff time is kept, the forecast follows it
        assert all([df.loc["2024-11-25 00:00:00+00:00"].model == "gfz" for df in data])
        assert all([df.loc["2024-11-25 01:00:00+00:00"].model == "ensemble" for df in data])
        assert all([df.loc["2024-11-24 21:00:00+00:00"].model == "gfz" for df in data])

    def test_data_consistency(self, sample_times, hp_index, models):
        params = {
            "start_time": sample_times["past_start"],
            "end_time": sample_times["past_end"],
            "hp_index": hp_index,
            "model_order": [models[0]()],
            "historical_data_cutoff_time": sample_times["test_time_now"],
        }

        data1 = read_hp_from_multiple_models(**params)
        data2 = read_hp_from_multiple_models(**params)

        pd.testing.assert_frame_equal(data1, data2)

    def test_model_check_with_wrong_class(self, sample_times, hp_index, models):
        _ = models

        class FakeModel:
            pass

        fake = FakeModel()
        with pytest.raises(ModelError, match="Unknown or incompatible model"):
            read_hp_from_multiple_models(
                start_time=sample_times["past_start"],
                end_time=sample_times["future_end"],
                hp_index=hp_index,
                model_order=[fake],
            )


def test_invalid_hp_index():
    with pytest.raises(
        ValueError,
        match="Requested invalid_index index does not exist! Possible options: hp30, hp60",
    ):
        read_hp_from_multiple_models(
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc) + timedelta(days=1),
            hp_index="invalid_index",
        )


def test_historical_value_at_cutoff_is_kept(monkeypatch):
    times = pd.date_range("2024-11-01 00:00", "2024-11-01 03:00", freq="30min", tz="UTC")

    def read(self, start_time, end_time, download=False):
        frame = pd.DataFrame({"hp30": 2.0, "file_name": "fake"}, index=times)
        return frame.loc[start_time:end_time].copy()

    monkeypatch.setattr(Hp30GFZ, "read", read)

    data = read_hp_from_multiple_models(
        start_time=times[0].to_pydatetime(),
        end_time=times[-1].to_pydatetime(),
        model_order=[Hp30GFZ()],
        hp_index="hp30",
        historical_data_cutoff_time=times[3].to_pydatetime(),
    )

    assert list(data["hp30"].notna()) == [True] * 4 + [False] * 3


def _write_ensemble(data_dir, run_time, values, members=2, index="Hp30"):
    day_dir = data_dir / run_time.strftime("%Y/%m/%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    for member in range(1, members + 1):
        path = day_dir / f"FORECAST_{index}_{run_time:%Y%m%dT%H0000}_ensemble_{member}.csv"
        path.write_text("".join(f"{time:%Y-%m-%d %H:%M:%S},{value}\n" for time, value in values))


def test_newest_ensemble_run_is_used(tmp_path):
    midnight = datetime(2024, 11, 1, tzinfo=timezone.utc)
    newest = midnight + timedelta(hours=13)
    _write_ensemble(tmp_path, midnight, [(newest, 1.0)])
    _write_ensemble(tmp_path, newest, [(newest, 2.0)])

    # no file exists for 14:00, so the reader steps back to 13:00
    cutoff = newest + timedelta(hours=1, minutes=20, microseconds=5)
    data = read_hp_from_multiple_models(
        newest,
        newest + timedelta(hours=3),
        model_order=[Hp30Ensemble(data_dir=tmp_path)],
        reduce_ensemble="mean",
        historical_data_cutoff_time=cutoff,
    )

    assert data.loc[newest, "hp30"] == 2.0


def test_duplicate_ensemble_time_stamps_keep_first(tmp_path):
    run = datetime(2024, 11, 1, 12, tzinfo=timezone.utc)
    later = run + timedelta(minutes=30)
    _write_ensemble(tmp_path, run, [(run, 1.0), (run, 3.0), (later, 2.0), (later, 4.0)])

    data = read_hp_from_multiple_models(
        run,
        later,
        model_order=[Hp30Ensemble(data_dir=tmp_path)],
        historical_data_cutoff_time=run,
    )

    assert all(list(member["hp30"]) == [1.0, 2.0] for member in data)


@pytest.mark.parametrize("reduce_ensemble", ["mean", "median", None])
@pytest.mark.parametrize("hp_index,models", [("hp30", [Hp30GFZ, Hp30Ensemble]), ("hp60", [Hp60GFZ, Hp60Ensemble])])
def test_gap_between_observation_and_forecast_is_filled(monkeypatch, tmp_path, reduce_ensemble, hp_index, models):
    times = pd.date_range("2024-11-01 06:00", periods=13, freq=f"{hp_index[2:]}min", tz="UTC")
    run = times[6]
    # observations at the first and third time step, with a gap between them
    observed = pd.DataFrame({hp_index: [1.0, 2.0]}, index=times[[0, 2]]).reindex(times)

    monkeypatch.setattr(models[0], "read", lambda self, start, end, download=False: observed.copy())
    _write_ensemble(tmp_path, run, [(time, 5.0) for time in times[6:9]], index=hp_index.title())

    data = read_hp_from_multiple_models(
        times[0].to_pydatetime(),
        times[-1].to_pydatetime(),
        model_order=[models[0](data_dir=tmp_path), models[1](data_dir=tmp_path)],
        hp_index=hp_index,
        reduce_ensemble=reduce_ensemble,
        historical_data_cutoff_time=run.to_pydatetime(),
    )

    for df in data if reduce_ensemble is None else [data]:
        assert np.isnan(df.loc[times[1], hp_index])
        assert list(df.loc[times[3] : times[5], hp_index]) == [2.0] * 3
        assert list(df.loc[times[3] : times[5], "model"]) == ["last_observation_fill"] * 3
        assert list(df.loc[times[6] : times[8], "model"]) == ["ensemble"] * 3
        assert df.loc[times[9] :, hp_index].isna().all()
