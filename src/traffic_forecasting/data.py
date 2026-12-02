"""Data loading, normalization, and chronological window construction."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


TIMESTAMP_ALIASES = ("timestamp", "datetime", "date_time", "time", "date")
SENSOR_ALIASES = ("sensor_id", "sensor", "link_id", "detector_id", "site_id", "station_id")
SPEED_ALIASES = ("speed_kmh", "speed_kph", "speed", "average_speed", "avg_speed", "mean_speed")


def normalize_column_name(value):
    """Normalize a column label for alias matching."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value).strip())
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def find_column(columns, aliases):
    """Return the first column whose normalized name matches an alias."""
    lookup = {normalize_column_name(column): column for column in columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    return None


def read_csv_files(source):
    """Read one CSV or concatenate all CSV files under a directory."""
    source_path = Path(source)
    if source_path.is_file():
        paths = [source_path] if source_path.suffix.lower() == ".csv" else []
    elif source_path.is_dir():
        paths = sorted(source_path.rglob("*.csv"))
    else:
        raise FileNotFoundError(f"Data path does not exist: {source_path}")

    if not paths:
        raise ValueError(f"No CSV files found at: {source_path}")

    frames = [pd.read_csv(path, low_memory=False) for path in paths]
    return pd.concat(frames, ignore_index=True, sort=False)


def parse_timestamps(values):
    """Parse timestamps, treating naive values as Singapore local time."""
    timestamps = pd.to_datetime(values, errors="coerce")
    if timestamps.isna().all():
        raise ValueError("No valid timestamps found in the input data.")

    try:
        timezone = timestamps.dt.tz
    except AttributeError as error:
        raise ValueError(
            "Timestamps use mixed timezone formats; normalize them to one timezone first."
        ) from error

    if timezone is None:
        timestamps = timestamps.dt.tz_localize(
            "Asia/Singapore", ambiguous="NaT", nonexistent="shift_forward"
        )
    return timestamps.dt.tz_convert("UTC")


def to_long_format(frame):
    """Convert recognized long- or wide-format data to timestamp/sensor/speed rows."""
    timestamp_column = find_column(frame.columns, TIMESTAMP_ALIASES)
    if timestamp_column is None:
        raise ValueError(
            "Could not identify a timestamp column. Expected one of: "
            + ", ".join(TIMESTAMP_ALIASES)
        )

    sensor_column = find_column(frame.columns, SENSOR_ALIASES)
    speed_column = find_column(frame.columns, SPEED_ALIASES)

    if sensor_column is not None and speed_column is not None:
        result = frame[[timestamp_column, sensor_column, speed_column]].copy()
        result.columns = ["timestamp", "sensor_id", "speed_kmh"]
    elif sensor_column is not None:
        minimum_column = find_column(frame.columns, ("minimum_speed", "min_speed"))
        maximum_column = find_column(frame.columns, ("maximum_speed", "max_speed"))
        if minimum_column is None or maximum_column is None:
            raise ValueError(
                "Long-format input needs a measured speed column, or both "
                "MinimumSpeed and MaximumSpeed columns."
            )
        result = frame[[timestamp_column, sensor_column, minimum_column, maximum_column]].copy()
        result["speed_kmh"] = (
            pd.to_numeric(result[minimum_column], errors="coerce")
            + pd.to_numeric(result[maximum_column], errors="coerce")
        ) / 2.0
        result = result[[timestamp_column, sensor_column, "speed_kmh"]]
        result.columns = ["timestamp", "sensor_id", "speed_kmh"]
    else:
        sensor_columns = [column for column in frame.columns if column != timestamp_column]
        if not sensor_columns:
            raise ValueError("Wide-format input has no sensor columns.")
        result = frame[[timestamp_column] + sensor_columns].melt(
            id_vars=[timestamp_column],
            var_name="sensor_id",
            value_name="speed_kmh",
        )
        result = result.rename(columns={timestamp_column: "timestamp"})

    result["timestamp"] = parse_timestamps(result["timestamp"])
    result["sensor_id"] = result["sensor_id"].astype("string").str.strip()
    result["speed_kmh"] = pd.to_numeric(result["speed_kmh"], errors="coerce")
    result = result.dropna(subset=["timestamp", "sensor_id", "speed_kmh"])
    result = result[result["sensor_id"] != ""]
    result = result[np.isfinite(result["speed_kmh"])]
    result = result[result["speed_kmh"] >= 0]
    if result.empty:
        raise ValueError("No valid, non-negative sensor speed observations remain.")
    return result


def load_speed_matrix(source, interval="5min", sensor_ids=None):
    """Load CSV data and return a regular timestamp-by-sensor speed matrix."""
    observations = to_long_format(read_csv_files(source))
    speeds = observations.pivot_table(
        index="timestamp", columns="sensor_id", values="speed_kmh", aggfunc="mean"
    ).sort_index()
    if sensor_ids is not None:
        speeds = speeds.reindex(columns=list(sensor_ids))
    speeds = speeds.resample(interval).mean()
    if speeds.empty:
        raise ValueError("No sensor observations remain after resampling.")
    return speeds


def create_time_features(index):
    """Create local Singapore hour/day cyclical features for each time step."""
    local_index = index.tz_convert("Asia/Singapore")
    minute_of_day = local_index.hour * 60 + local_index.minute
    day_of_week = local_index.dayofweek
    return np.column_stack(
        (
            np.sin(2 * np.pi * minute_of_day / 1440),
            np.cos(2 * np.pi * minute_of_day / 1440),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7),
        )
    ).astype(np.float32)


def fit_normalization(speeds, train_end):
    """Fit per-sensor mean and standard deviation on training rows only."""
    training = speeds.iloc[:train_end].to_numpy(dtype=np.float64)
    observed = np.isfinite(training)
    counts = observed.sum(axis=0)
    means = np.divide(
        np.nansum(training, axis=0),
        counts,
        out=np.zeros(training.shape[1], dtype=np.float64),
        where=counts > 0,
    )
    filled = np.where(np.isfinite(training), training, means)
    scales = np.std(filled, axis=0)
    scales = np.where(np.isfinite(scales) & (scales > 1e-6), scales, 1.0)
    return means.astype(np.float32), scales.astype(np.float32)


def normalize_speeds(speeds, means, scales):
    """Impute missing speed rows with training means and standardize them."""
    values = speeds.to_numpy(dtype=np.float32)
    values = np.where(np.isfinite(values), values, means.reshape(1, -1))
    return ((values - means.reshape(1, -1)) / scales.reshape(1, -1)).astype(np.float32)


class TrafficWindowDataset(Dataset):
    """On-demand sliding windows over the normalized multivariate speed matrix."""

    def __init__(self, speeds, time_features, input_steps, horizons, start, end):
        self.speeds = speeds
        self.time_features = time_features
        self.input_steps = input_steps
        self.horizons = tuple(horizons)
        self.targets = np.arange(
            max(start, input_steps),
            min(end - max(self.horizons) + 1, len(speeds) - max(self.horizons) + 1),
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        target_time = self.targets[index]
        history_start = target_time - self.input_steps
        history = self.speeds[history_start:target_time]
        time = self.time_features[history_start:target_time]
        features = np.concatenate((history, time), axis=1)
        future_indices = target_time + np.asarray(self.horizons) - 1
        target = self.speeds[future_indices]
        return torch.from_numpy(features), torch.from_numpy(target)
