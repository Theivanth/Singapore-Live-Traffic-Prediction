import unittest

import pandas as pd

from app import build_congestion_map


class LiveDashboardMapTests(unittest.TestCase):
    def test_map_contains_only_congested_links_for_table_roads(self):
        speed_bands = pd.DataFrame(
            [
                ("a1", "Road A", 10, 20, 1.30, 103.80),
                ("b1", "Road B", 10, 20, 1.31, 103.81),
                ("c1", "Road C", 10, 20, 1.32, 103.82),
                ("a2", "Road A", 40, 50, 1.33, 103.83),
            ],
            columns=[
                "sensor_id",
                "road_name",
                "minimum_speed_kmh",
                "maximum_speed_kmh",
                "start_latitude",
                "start_longitude",
            ],
        )

        points = build_congestion_map(speed_bands, ["Road A", "Road B"])

        self.assertEqual(len(points), 2)
        self.assertEqual(
            points[["latitude", "longitude"]].values.tolist(),
            [[1.30, 103.80], [1.31, 103.81]],
        )

    def test_map_is_empty_when_table_has_no_roads(self):
        speed_bands = pd.DataFrame(
            columns=[
                "road_name",
                "maximum_speed_kmh",
                "start_latitude",
                "start_longitude",
            ]
        )

        points = build_congestion_map(speed_bands, [])

        self.assertTrue(points.empty)
        self.assertEqual(list(points.columns), ["latitude", "longitude"])


if __name__ == "__main__":
    unittest.main()
