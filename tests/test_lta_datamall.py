import unittest
from unittest.mock import Mock

import pandas as pd
import requests

from traffic_forecasting.lta_datamall import (
    append_live_speed_snapshot,
    build_forecast_history,
    fetch_datamall_endpoint,
    fetch_lta_live_data,
    normalize_cameras,
    normalize_incidents,
    normalize_speed_bands,
    summarize_speed_status,
)


class FakeResponse:
    def __init__(self, value, status_code=200, text=""):
        self.payload = {"value": value}
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return self.payload


class LtaDataMallTests(unittest.TestCase):
    def test_speed_band_normalization_preserves_range_and_link_id(self):
        bands = normalize_speed_bands(
            [
                {
                    "LinkID": 123,
                    "RoadName": "PIE",
                    "RoadCategory": "Expressway",
                    "SpeedBand": 3,
                    "MinimumSpeed": 40,
                    "MaximumSpeed": 60,
                    "StartLat": 1.3,
                    "StartLon": 103.8,
                },
                {"RoadName": "missing ID"},
                {
                    "LinkID": 456,
                    "MinimumSpeed": None,
                    "MaximumSpeed": 10,
                },
            ]
        )
        self.assertEqual(len(bands), 1)
        self.assertEqual(bands.loc[0, "sensor_id"], "123")
        self.assertEqual(bands.loc[0, "speed_kmh"], 50)
        self.assertEqual(bands.loc[0, "road_name"], "PIE")

    def test_status_uses_range_and_midpoint_without_implying_exact_speed(self):
        bands = normalize_speed_bands(
            [
                {"LinkID": 1, "MinimumSpeed": 10, "MaximumSpeed": 20},
                {"LinkID": 2, "MinimumSpeed": 20, "MaximumSpeed": 40},
                {"LinkID": 3, "MinimumSpeed": 60, "MaximumSpeed": 80},
            ]
        )
        summary = summarize_speed_status(bands, slow_threshold=55, congested_threshold=30)
        self.assertEqual(summary["links"], 3)
        self.assertEqual(summary["congested_links"], 1)
        self.assertEqual(summary["slow_links"], 2)
        self.assertAlmostEqual(summary["average_midpoint"], 38.333333, places=4)

    def test_incident_and_camera_normalizers_keep_details_and_safe_urls(self):
        incidents = normalize_incidents(
            [{"Type": "Accident", "RoadName": "AYE", "Message": "Lane blocked"}]
        )
        cameras = normalize_cameras(
            [
                {
                    "CameraID": 123,
                    "ImageLink": "https://example.test/camera.jpg",
                    "Latitude": 1.3,
                    "Longitude": 103.8,
                },
                {"CameraID": 124, "ImageLink": "javascript:alert(1)"},
            ]
        )
        self.assertEqual(incidents.loc[0, "message"], "Lane blocked")
        self.assertEqual(len(cameras), 1)
        self.assertEqual(cameras.loc[0, "camera_id"], "123")

    def test_empty_incident_feed_has_stable_columns(self):
        incidents = normalize_incidents([])
        self.assertTrue(incidents.empty)
        self.assertIn("type", incidents.columns)
        self.assertIn("message", incidents.columns)

    def test_endpoint_uses_account_key_and_paginates(self):
        session = Mock()
        session.get.side_effect = [
            FakeResponse([{"LinkID": index} for index in range(500)]),
            FakeResponse([{"LinkID": 500}]),
        ]
        records = fetch_datamall_endpoint("v4/TrafficSpeedBands", "secret", session)
        self.assertEqual(len(records), 501)
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(
            session.get.call_args_list[0].kwargs["headers"]["AccountKey"], "secret"
        )
        self.assertTrue(
            session.get.call_args_list[0].args[0].endswith("/v4/TrafficSpeedBands")
        )
        self.assertEqual(
            session.get.call_args_list[1].kwargs["params"], {"$skip": 500}
        )
        self.assertEqual(
            session.get.call_args_list[0].kwargs["timeout"], 20
        )

    def test_endpoint_surfaces_invalid_key_and_service_errors(self):
        with self.assertRaisesRegex(ValueError, "LTA_ACCOUNT_KEY"):
            fetch_datamall_endpoint("TrafficIncidents", "")

        session = Mock()
        session.get.return_value = FakeResponse([], status_code=403)
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            fetch_datamall_endpoint("TrafficIncidents", "secret", session)

    def test_endpoint_retries_transient_server_errors(self):
        session = Mock()
        session.get.side_effect = [
            FakeResponse([], status_code=500),
            FakeResponse([{"LinkID": "ok"}]),
        ]
        with unittest.mock.patch("traffic_forecasting.lta_datamall.time.sleep"):
            result = fetch_datamall_endpoint(
                "TrafficIncidents", "secret", session
            )
        self.assertEqual(result, [{"LinkID": "ok"}])
        self.assertEqual(session.get.call_count, 2)

    def test_quota_fault_is_not_retried(self):
        session = Mock()
        session.get.return_value = FakeResponse(
            [],
            status_code=500,
            text='{"fault":{"faultstring":"Rate limit quota violation"}}',
        )
        with self.assertRaisesRegex(RuntimeError, "quota was reached"):
            fetch_datamall_endpoint("TrafficIncidents", "secret", session)
        self.assertEqual(session.get.call_count, 1)

    def test_incident_failure_does_not_hide_live_speeds(self):
        session = Mock()
        session.get.side_effect = [
            FakeResponse([{"LinkID": "a", "MinimumSpeed": 50, "MaximumSpeed": 60}]),
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
            FakeResponse([]),
        ]
        with unittest.mock.patch("traffic_forecasting.lta_datamall.time.sleep"):
            result = fetch_lta_live_data("secret", session)
        self.assertEqual(
            session.get.call_args_list[0].args[0].endswith("/v4/TrafficSpeedBands"),
            True,
        )
        self.assertEqual(session.get.call_count, 5)
        self.assertEqual(len(result["speed_bands"]), 1)
        self.assertEqual(result["incidents"], [])
        self.assertEqual(result["cameras"], [])
        self.assertIn("incidents", result["errors"])
        self.assertIsNotNone(result["fetched_at"])

    def test_speed_failure_does_not_hide_live_incidents(self):
        session = Mock()
        session.get.side_effect = [
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
            FakeResponse([{"Type": "Accident", "Message": "Lane blocked"}]),
            FakeResponse([{"CameraID": 1, "ImageLink": "https://example.test/1.jpg"}]),
        ]
        with unittest.mock.patch("traffic_forecasting.lta_datamall.time.sleep"):
            result = fetch_lta_live_data("secret", session)
        self.assertEqual(result["speed_bands"], [])
        self.assertEqual(len(result["incidents"]), 1)
        self.assertEqual(len(result["cameras"]), 1)
        self.assertIn("speed_bands", result["errors"])
        self.assertNotIn("incidents", result["errors"])
        self.assertNotIn("cameras", result["errors"])

    def test_camera_failure_does_not_hide_speed_or_incident_feeds(self):
        session = Mock()
        session.get.side_effect = [
            FakeResponse([{"LinkID": "a", "MinimumSpeed": 50, "MaximumSpeed": 60}]),
            FakeResponse([{"Type": "Accident", "Message": "Lane blocked"}]),
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
            FakeResponse([], status_code=503),
        ]
        with unittest.mock.patch("traffic_forecasting.lta_datamall.time.sleep"):
            result = fetch_lta_live_data("secret", session)
        self.assertEqual(len(result["speed_bands"]), 1)
        self.assertEqual(len(result["incidents"]), 1)
        self.assertEqual(result["cameras"], [])
        self.assertIn("cameras", result["errors"])
        self.assertNotIn("speed_bands", result["errors"])
        self.assertNotIn("incidents", result["errors"])

    def test_live_snapshots_build_only_complete_regular_forecast_window(self):
        history = None
        start = pd.Timestamp("2026-11-29 06:00", tz="UTC")
        for index in range(3):
            snapshot = normalize_speed_bands(
                [
                    {"LinkID": "link_a", "MinimumSpeed": 40 + index, "MaximumSpeed": 60 + index},
                    {"LinkID": "link_b", "MinimumSpeed": 50 + index, "MaximumSpeed": 70 + index},
                ]
            )
            history = append_live_speed_snapshot(
                history, snapshot, start + pd.Timedelta(minutes=index * 5), 5
            )
        self.assertIsNone(
            build_forecast_history(history, ["link_a", "link_b"], 4, 5)
        )

        for index in range(3, 6):
            snapshot = normalize_speed_bands(
                [
                    {"LinkID": "link_a", "MinimumSpeed": 40, "MaximumSpeed": 60},
                    {"LinkID": "link_b", "MinimumSpeed": 50, "MaximumSpeed": 70},
                ]
            )
            history = append_live_speed_snapshot(
                history, snapshot, start + pd.Timedelta(minutes=index * 5), 5
            )
        window = build_forecast_history(history, ["link_a", "link_b"], 4, 5)
        self.assertEqual(window.shape, (4, 2))
        self.assertTrue(window.notna().all().all())
        self.assertEqual(window.index.freq, pd.offsets.Minute(5))


if __name__ == "__main__":
    unittest.main()
