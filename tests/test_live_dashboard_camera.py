import unittest

from app import build_major_road_camera_feed
from traffic_forecasting.lta_datamall import normalize_cameras, normalize_speed_bands


class LiveDashboardCameraTests(unittest.TestCase):
    def test_selects_five_distinct_nearby_roads_prioritizing_expressways(self):
        roads = [
            ("PIE", "Expressway", 1.3000),
            ("AYE", "Expressway", 1.3100),
            ("CTE", "Expressway", 1.3200),
            ("ECP", "Expressway", 1.3300),
            ("KPE", "Expressway", 1.3400),
            ("Orchard Road", "Road", 1.3500),
        ]
        speed_bands = normalize_speed_bands(
            [
                {
                    "LinkID": f"{road}-{index}",
                    "RoadName": road,
                    "RoadCategory": category,
                    "MinimumSpeed": 50,
                    "MaximumSpeed": 60,
                    "StartLat": latitude,
                    "StartLon": 103.8,
                }
                for road, category, latitude in roads
                for index in range(2 if road == "Orchard Road" else 1)
            ]
        )
        cameras = normalize_cameras(
            [
                {
                    "CameraID": index,
                    "ImageLink": f"https://example.test/{road}.jpg",
                    "Latitude": latitude + 0.00005,
                    "Longitude": 103.8,
                }
                for index, (road, _, latitude) in enumerate(roads, start=1)
            ]
        )

        feed = build_major_road_camera_feed(cameras, speed_bands)

        self.assertEqual(len(feed), 5)
        self.assertEqual(feed["road_name"].nunique(), 5)
        self.assertEqual(
            set(feed["road_name"]),
            {"PIE", "AYE", "CTE", "ECP", "KPE"},
        )
        self.assertTrue((feed["distance_km"] <= 0.3).all())

    def test_ignores_cameras_too_far_from_monitored_roads(self):
        speed_bands = normalize_speed_bands(
            [
                {
                    "LinkID": "pie",
                    "RoadName": "PIE",
                    "RoadCategory": "Expressway",
                    "MinimumSpeed": 50,
                    "MaximumSpeed": 60,
                    "StartLat": 1.3,
                    "StartLon": 103.8,
                }
            ]
        )
        cameras = normalize_cameras(
            [
                {
                    "CameraID": 1,
                    "ImageLink": "https://example.test/far.jpg",
                    "Latitude": 1.4,
                    "Longitude": 103.9,
                }
            ]
        )

        feed = build_major_road_camera_feed(cameras, speed_bands)

        self.assertTrue(feed.empty)


if __name__ == "__main__":
    unittest.main()
