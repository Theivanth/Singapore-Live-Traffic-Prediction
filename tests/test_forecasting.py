import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_forecasting.data import (
    TrafficWindowDataset,
    fit_normalization,
    load_speed_matrix,
    normalize_speeds,
    to_long_format,
)
from traffic_forecasting.model import TrafficForecaster
from traffic_forecasting.train import build_datasets, pd_interval_minutes


class TrafficDataTests(unittest.TestCase):
    def test_long_format_speed_aliases_and_singapore_time(self):
        source = pd.DataFrame(
            {
                "DateTime": ["2025-01-01 08:00:00", "2025-01-01 08:05:00"],
                "LinkID": [101, 101],
                "AverageSpeed": [50, 55],
            }
        )
        rows = to_long_format(source)
        self.assertEqual(list(rows.columns), ["timestamp", "sensor_id", "speed_kmh"])
        self.assertEqual(rows["sensor_id"].tolist(), ["101", "101"])
        self.assertEqual(rows["speed_kmh"].tolist(), [50, 55])
        self.assertEqual(str(rows["timestamp"].dt.tz), "UTC")
        self.assertEqual(rows["timestamp"].iloc[0].hour, 0)

    def test_wide_csv_resampling_and_sensor_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speeds.csv"
            pd.DataFrame(
                {
                    "timestamp": [
                        "2025-01-01 08:00:00",
                        "2025-01-01 08:05:00",
                        "2025-01-01 08:05:00",
                    ],
                    "sensor_b": [60, 55, 50],
                    "sensor_a": [40, 45, 55],
                }
            ).to_csv(path, index=False)
            speeds = load_speed_matrix(path, sensor_ids=["sensor_a", "sensor_b"])
        self.assertEqual(list(speeds.columns), ["sensor_a", "sensor_b"])
        self.assertEqual(len(speeds), 2)
        self.assertAlmostEqual(speeds.iloc[1, 0], 50.0)
        self.assertAlmostEqual(speeds.iloc[1, 1], 52.5)

    def test_training_statistics_use_only_training_rows(self):
        speeds = pd.DataFrame(
            {
                "a": [1.0, 3.0, 1000.0],
                "b": [np.nan, 2.0, np.nan],
                "c": [np.nan, np.nan, 4.0],
            }
        )
        means, scales = fit_normalization(speeds, train_end=2)
        normalized = normalize_speeds(speeds, means, scales)
        self.assertEqual(means[0], 2.0)
        self.assertEqual(means[1], 2.0)
        self.assertEqual(means[2], 0.0)
        self.assertAlmostEqual(float(normalized[0, 1]), 0.0)
        self.assertGreater(float(normalized[2, 0]), 100.0)
        self.assertTrue(np.all(scales > 0))

    def test_windows_have_expected_input_and_forecast_shapes(self):
        speeds = np.arange(60 * 3, dtype=np.float32).reshape(60, 3)
        times = np.zeros((60, 4), dtype=np.float32)
        dataset = TrafficWindowDataset(
            speeds, times, input_steps=6, horizons=(3, 6), start=0, end=50
        )
        features, target = dataset[0]
        self.assertEqual(tuple(features.shape), (6, 7))
        self.assertEqual(tuple(target.shape), (2, 3))
        np.testing.assert_array_equal(target[0].numpy(), speeds[8])

    def test_chronological_splits_and_interval_conversion(self):
        index = pd.date_range("2025-01-01", periods=300, freq="5min", tz="UTC")
        speeds = pd.DataFrame({"a": np.arange(300.0), "b": np.arange(300.0)}, index=index)
        datasets, means, scales, train_end, validation_end = build_datasets(
            speeds, input_steps=12, horizons=(3, 6, 9, 12)
        )
        self.assertEqual(train_end, 210)
        self.assertEqual(validation_end, 240)
        self.assertTrue(all(len(dataset) > 0 for dataset in datasets))
        self.assertEqual(means.shape, (2,))
        self.assertEqual(scales.shape, (2,))
        self.assertEqual(pd_interval_minutes("5min"), 5)


class TrafficModelTests(unittest.TestCase):
    def test_model_returns_all_sensor_horizons(self):
        model = TrafficForecaster(sensor_count=5, horizon_count=4, hidden_size=16)
        predictions = model(torch.zeros(2, 12, 9))
        self.assertEqual(tuple(predictions.shape), (2, 4, 5))


if __name__ == "__main__":
    unittest.main()
