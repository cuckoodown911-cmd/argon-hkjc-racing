import unittest
from datetime import date

from pathlib import Path

from hkjc_racing import parsers as P
from hkjc_racing.leakage import LeakageError, assert_no_future, assert_pure_features, strip_market_fields, strictly_before

FIX = Path(__file__).parent / "fixtures"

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

    def test_parsed_fixtures_isolate_market_fields(self):
        res = P.parse_results((FIX / "results.html").read_text("utf-8", errors="replace"), "2026-12-13", "ST", 1)
        # 賽果 runner 只有 market_ 前綴嘅欄位先可以含賠率
        for runner in res["runners"]:
            non_market = {k: v for k, v in runner.items() if not k.startswith("market_")}
            assert_pure_features(non_market)
        assert_pure_features(strip_market_fields(res["race"]))

        horse = P.parse_horse((FIX / "horse.html").read_text("utf-8", errors="replace"), "HK_2024_K586")
        assert_pure_features(horse["profile"])
        for run in horse["runs"]:
            non_market = {k: v for k, v in run.items() if not k.startswith("market_")}
            assert_pure_features(non_market)

        for v in P.parse_vet_horse((FIX / "ove.html").read_text("utf-8", errors="replace"), "HK_2022_H439"):
            assert_pure_features(v)

        for s in P.parse_sectional((FIX / "sect.html").read_text("utf-8", errors="replace")).values():
            assert_pure_features(s)

        for t in P.parse_barrier_trials((FIX / "bt.html").read_text("utf-8", errors="replace"), "2026-12-08"):
            assert_pure_features(t)

        for rc in P.parse_racecard_zh((FIX / "racecard.html").read_text("utf-8", errors="replace")):
            assert_pure_features(rc)


if __name__ == "__main__":
    unittest.main()
