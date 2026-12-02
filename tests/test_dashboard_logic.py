import unittest

import numpy as np
import pandas as pd

from traffic_forecasting.dashboard_logic import (
    build_forecast_summary,
    build_impact_factors,
    classify_speed,
    generate_demo_forecast,
    generate_demo_speeds,
    mask_stale_sensor_forecasts,
    recent_sensor_speeds,
    singapore_period,
)


class DashboardLogicTests(unittest.TestCase):
    def test_speed_classification_thresholds_and_missing_values(self):
        self.assertEqual(classify_speed(70), "Moving")
        self.assertEqual(classify_speed(40), "Slow")
        self.assertEqual(classify_speed(20), "Congested")
        self.assertEqual(classify_speed(np.nan), "No recent data")

    def test_forecast_summary_counts_slow_and_congested_sensors(self):
        index = pd.DatetimeIndex(
            [pd.Timestamp("2026-11-30 01:00", tz="UTC")]
        )
        forecast = pd.DataFrame(
            [[70.0, 40.0, 20.0]], index=index, columns=["a", "b", "c"]
        )
        summary = build_forecast_summary(forecast)
        row = summary.iloc[0]
        self.assertEqual(row["sensors_reporting"], 3)
        self.assertEqual(row["slow_or_congested"], 2)
        self.assertEqual(row["congested"], 1)
        self.assertEqual(row["status"], "Congested")

    def test_demo_preview_is_reproducible_in_shape_and_future_timestamps(self):
        now = pd.Timestamp("2026-11-29 14:15", tz="Asia/Singapore")
        speeds = generate_demo_speeds(sensor_count=4, days=2, now=now)
        forecast = generate_demo_forecast(speeds)
        self.assertEqual(speeds.shape, (2 * 24 * 12, 4))
        self.assertEqual(forecast.shape, (4, 4))
        self.assertTrue((forecast.index > speeds.index[-1]).all())
        self.assertEqual(list(speeds.columns)[0], "DEMO_EXPRESSWAY_01")

    def test_impact_factors_explain_sensor_evidence(self):
        index = pd.date_range(
            "2026-11-30 00:00", periods=13, freq="5min", tz="UTC"
        )
        speeds = pd.DataFrame(
            {"a": np.linspace(70, 50, 13), "b": np.linspace(65, 45, 13)},
            index=index,
        )
        forecast = pd.DataFrame(
            [[48.0, 42.0]],
            index=[index[-1] + pd.Timedelta(minutes=15)],
            columns=speeds.columns,
        )
        factors = build_impact_factors(speeds, forecast, interval_minutes=5)
        titles = [item["factor"] for item in factors[forecast.index[0]]]
        self.assertIn("Recent network speed trend", titles)
        self.assertIn("Lowest-speed forecast sensors", titles)
        self.assertIn("weekday", singapore_period(forecast.index[0]))

    def test_recent_sensor_speeds_and_forecast_mask_exclude_stale_inputs(self):
        index = pd.date_range(
            "2026-11-30 00:00", periods=5, freq="5min", tz="UTC"
        )
        speeds = pd.DataFrame(
            {
                "fresh": [60, 59, 58, 57, 56],
                "stale": [50, 49, np.nan, np.nan, np.nan],
                "missing": [np.nan] * 5,
            },
            index=index,
        )
        forecast = pd.DataFrame(
            [[55.0, 40.0, 30.0]],
            index=[index[-1] + pd.Timedelta(minutes=15)],
            columns=speeds.columns,
        )
        current = recent_sensor_speeds(speeds, interval_minutes=5)
        masked = mask_stale_sensor_forecasts(speeds, forecast, interval_minutes=5)
        self.assertEqual(current["fresh"], 56)
        self.assertTrue(np.isnan(current["stale"]))
        self.assertTrue(np.isnan(current["missing"]))
        self.assertEqual(masked["fresh"].iloc[0], 55)
        self.assertTrue(masked["stale"].isna().all())
        self.assertTrue(masked["missing"].isna().all())


if __name__ == "__main__":
    unittest.main()
