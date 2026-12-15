import unittest
from datetime import date

from hkjc_racing.leakage import LeakageError, assert_no_future, assert_pure_features, strictly_before

RUNS = [
    {"race_date": "2026-12-06", "rating": 50},
    {"race_date": "2026-12-13", "rating": 52},
    {"race_date": "2026-12-16", "rating": 58},
]


class LeakageTests(unittest.TestCase):
    def test_strictly_before_excludes_same_day_and_future(self):
        got = strictly_before(RUNS, "2026-12-13")
        self.assertEqual([r["rating"] for r in got], [50])  # 同日（12-13）都唔可以用

    def test_assert_no_future_raises(self):
        with self.assertRaises(LeakageError):
            assert_no_future(RUNS, date(2026, 12, 14))
        assert_no_future(strictly_before(RUNS, date(2026, 12, 14)), date(2026, 12, 14))

    def test_pure_feature_guard_blocks_market_fields(self):
        assert_pure_features({"draw": 3, "rating": 52, "last400_speed": 17.1})
        for bad in ("market_final_win_odds", "win_odds", "place_dividend", "pool_investment", "is_hot_favourite"):
            with self.assertRaises(LeakageError, msg=bad):
                assert_pure_features({bad: 1})


if __name__ == "__main__":
    unittest.main()
