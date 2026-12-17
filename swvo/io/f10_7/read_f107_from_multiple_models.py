# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
#
# SPDX-License-Identifier: Apache-2.0

"""Function to read F10.7 from multiple models."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from swvo.io.exceptions import ModelError
from swvo.io.f10_7 import F107OMNI, F107SWPC
from swvo.io.utils import any_nans, construct_updated_data_frame, enforce_utc_timezone, validate_time_range

logger = logging.getLogger(__name__)

F107Model = F107OMNI | F107SWPC

logging.captureWarnings(True)


def read_f107_from_multiple_models(
    start_time: datetime,
    end_time: datetime,
    model_order: Sequence[F107Model] | None = None,
    historical_data_cutoff_time: datetime | None = None,
    *,
    download: bool = False,
) -> pd.DataFrame:
    """
    Read F107 data from multiple models.

    The model order represents the priorities of models. The first model in the
    model order is read. If there are still NaNs in the resulting data, the next
    model will be read, and so on. For ensemble predictions, a list will be
    returned; otherwise, a plain data frame will be returned.

    Parameters
    ----------
    start_time : datetime
        Start time of the data request.
    end_time : datetime
        End time of the data request.
    model_order : Sequence or None, optional
        Order in which data will be read from the models. Defaults to [OMNI, SWPC].
    historical_data_cutoff_time : datetime or None, optional
        Time representing "now". After this time, no data will be taken from
        historical models (OMNI, SWPC). Defaults to None.
    download : bool, optional
        Flag indicating whether new data should be downloaded. Defaults to False.

    Returns
    -------
    :class:`pandas.DataFrame`
        A data frame containing data for the requested
        period.
    """
    validate_time_range(start_time, end_time)

    start_time = enforce_utc_timezone(start_time)
    end_time = enforce_utc_timezone(end_time)
    if historical_data_cutoff_time is not None:
        historical_data_cutoff_time = enforce_utc_timezone(historical_data_cutoff_time)

    if historical_data_cutoff_time is None:
        historical_data_cutoff_time = min(datetime.now(timezone.utc), end_time)

    if model_order is None:
        model_order = [F107OMNI(), F107SWPC()]
        logger.warning("No model order specified, using default order: OMNI, SWPC")

    data_out = pd.DataFrame()

    for model in model_order:
        if not isinstance(model, F107Model):
            raise ModelError(f"Unknown or incompatible model: {type(model).__name__}")
        if isinstance(model, F107OMNI):
            logger.info(f"Reading {model.LABEL} from {start_time} to {end_time}")
            data_one_model = model.read(start_time, end_time, download=download)

            # keep a single requested time stamp which is not in the future
            if not start_time == end_time <= historical_data_cutoff_time:
                index_range = pd.date_range(start=historical_data_cutoff_time, end=end_time, freq="D")
                data_one_model = data_one_model.reindex(data_one_model.index.union(index_range))

                data_one_model.loc[data_one_model.index > historical_data_cutoff_time, "f107"] = np.nan
                data_one_model.loc[data_one_model.index > historical_data_cutoff_time, "file_name"] = np.nan
                logger.info(f"Setting NaNs in {model.LABEL} from {historical_data_cutoff_time} to {end_time}")

        if isinstance(model, F107SWPC):
            logger.info(
                f"Reading swpc from {historical_data_cutoff_time.replace(hour=0, minute=0, second=0)} to {end_time}"
            )
            data_one_model = model.read(
                historical_data_cutoff_time.replace(hour=0, minute=0, second=0),
                end_time,
                download=download,
            )
            # SWPC applies only after the cutoff; up to and including the cutoff the values come from OMNI
            data_one_model = data_one_model.loc[data_one_model.index > historical_data_cutoff_time]

        # every source covers the whole requested period, so that the order of the sources does not shorten the result
        days = pd.date_range(start_time.replace(hour=0, minute=0, second=0), end_time, freq="d")
        data_one_model = data_one_model.reindex(data_one_model.index.union(days))

        data_out = construct_updated_data_frame(data_out, data_one_model, model.LABEL)

        # if no NaNs are present anymore, we don't have to read backups
        if not any_nans(data_out):
            break

    if len(data_out) == 1:
        data_out = data_out[0]

    return data_out
