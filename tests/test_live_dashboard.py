import unittest

import pandas as pd

from app import build_heavy_traffic_feed


class LiveDashboardTests(unittest.TestCase):
    def test_heavy_traffic_feed_ranks_roads_by_congested_links(self):
        speed_bands = pd.DataFrame(
            [
                ("a1", "Road A", 10, 20),
                ("a2", "Road A", 15, 25),
                ("a3", "Road A", 10, 40),
                ("b1", "Road B", 5, 15),
                ("c1", "Road C", 10, 30),
            ],
            columns=[
                "sensor_id",
                "road_name",
                "minimum_speed_kmh",
                "maximum_speed_kmh",
            ],
        )

        feed = build_heavy_traffic_feed(speed_bands)

        self.assertEqual(list(feed.columns), [
            "Road",
            "Congested links",
            "Slowest speed band",
        ])
        self.assertEqual(feed["Road"].tolist(), ["Road A", "Road B"])
        self.assertEqual(feed["Congested links"].tolist(), [2, 1])
        self.assertEqual(feed.loc[0, "Slowest speed band"], "10–20 km/h")

    def test_heavy_traffic_feed_is_empty_when_no_link_is_congested(self):
        speed_bands = pd.DataFrame(
            [("a1", "Road A", 10, 30)],
            columns=[
                "sensor_id",
                "road_name",
                "minimum_speed_kmh",
                "maximum_speed_kmh",
            ],
        )

        feed = build_heavy_traffic_feed(speed_bands)

        self.assertTrue(feed.empty)
        self.assertEqual(list(feed.columns), [
            "Road",
            "Congested links",
            "Slowest speed band",
        ])


if __name__ == "__main__":
    unittest.main()
