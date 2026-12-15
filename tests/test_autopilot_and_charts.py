from datetime import datetime, timedelta, timezone
import unittest

from hkjc_racing.autopilot import _settle_pick, adaptive_interval_minutes, classify_stage
from hkjc_racing.charts import compute_cancel_avoidance, render_results_svg, render_stage_svg
from hkjc_racing.raw_packet import render_daily_raw_packet

HKT = timezone(timedelta(hours=8))


class AutopilotAndChartTests(unittest.TestCase):
    def test_stage_classification(self):
        self.assertEqual(classify_stage(24.0), "DECLARATION")
        self.assertEqual(classify_stage(8.0), "MORNING")
        self.assertEqual(classify_stage(2.2), "PRE_RACE")
        self.assertEqual(classify_stage(0.75), "FINAL_GUARD")
        self.assertIsNone(classify_stage(0.02))

    def test_adaptive_cadence_scales_with_proximity_to_post_time(self):
        st = {
            "meetings": {
                "2026-12-16_HV": {
                    "settled": False,
                    "first_post_time": "2026-12-16T18:40:00+08:00",
                    "last_post_time": "2026-12-16T22:50:00+08:00",
                }
            }
        }
        # >18h (非賽日): 每 2 小時
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 15, 20, 0, tzinfo=HKT), st)[0], 120)
        # 賽日早盤 (10:00 HKT): 每 30 分鐘
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 16, 10, 0, tzinfo=HKT), st)[0], 30)
        # 賽前 3 小時 (15:40 HKT): 每 15 分鐘
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 16, 15, 40, tzinfo=HKT), st)[0], 15)
        # 臨場 60 分鐘 (17:40 HKT) 及賽程中 (20:30 HKT): 每 5 分鐘 (<=4m 閘口)
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 16, 17, 40, tzinfo=HKT), st)[1], "RACE_LIVE_5M")
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 16, 20, 30, tzinfo=HKT), st)[1], "RACE_LIVE_5M")
        # 尾場完場後等核銷 (23:40 HKT): 每 10 分鐘
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 16, 23, 40, tzinfo=HKT), st)[0], 10)

    def test_settlement_and_cancel_avoidance(self):
        divs = {
            "WIN": [{"comb": "3", "div": 42.5}],
            "PLACE": [{"comb": "3", "div": 16.5}, {"comb": "7", "div": 22.0}],
            "QUINELLA_PLACE": [{"comb": "3,7", "div": 54.0}],
        }
        self.assertEqual(_settle_pick({"bet_type": "WIN", "selection": "3"}, divs), ("HIT", 4.25, 3.25))
        self.assertEqual(_settle_pick({"bet_type": "WIN", "selection": "9"}, divs), ("MISS", 0.0, -1.0))
        self.assertEqual(_settle_pick({"bet_type": "QPL", "selection": "3,7"}, divs), ("HIT", 5.4, 4.4))

        ca = compute_cancel_avoidance(
            [
                {"stage": "CANCEL_AUDIT", "hypothetical_pnl_u": -1.0, "cancel_avoidance_u": 1.0},
                {"stage": "CANCEL_AUDIT", "hypothetical_pnl_u": 2.5, "cancel_avoidance_u": -2.5},
                {"stage": "CANCEL_AUDIT", "hypothetical_pnl_u": -1.0, "cancel_avoidance_u": 1.0},
            ]
        )
        self.assertEqual(ca["count"], 3)
        self.assertEqual(ca["avoided_losses"], 2)
        self.assertEqual(ca["missed_wins"], 1)
        self.assertAlmostEqual(ca["net_avoid_u"], -0.5)

    def test_raw_packet_is_strictly_blind(self):
        md = render_daily_raw_packet(
            {"race_date": "2026-12-16", "venue": "HV"},
            [
                {
                    "race_no": 1,
                    "post_time_hkt": "18:40",
                    "race_class": "Class 5",
                    "distance": 1200,
                    "track": "TURF",
                    "course": "C",
                    "going": "GOOD",
                    "runners": [
                        {"horse_no": 1, "horse_name": "TEST HORSE", "horse_name_ch": "測試馬", "draw": 2, "actual_wt": 130, "rating": 40}
                    ],
                    "live_odds": {"WIN": {1: 4.5}, "PLA": {1: 1.8}},
                }
            ],
            [],
        )
        for forbidden in ("模型勝率", "期望值", "EV", "主選", "焦點熱門排雷"):
            self.assertNotIn(forbidden, md)

    def test_svg_charts_render_empty_and_populated(self):
        import xml.etree.ElementTree as ET

        s_empty = render_stage_svg([])
        r_empty = render_results_svg([], [])
        ET.fromstring(s_empty)
        ET.fromstring(r_empty)

        sample_stage = [
            {"race_date": "2026-12-09", "venue": "HV", "race_no": 1, "stage": "DECLARATION", "decision": "GO", "bet_type": "PLACE", "model_prob": 0.52, "pnl_u": 0.8},
            {"race_date": "2026-12-09", "venue": "HV", "race_no": 1, "stage": "FINAL_GUARD", "decision": "GO", "bet_type": "PLACE", "model_prob": 0.52, "pnl_u": 0.8},
            {"race_date": "2026-12-13", "venue": "ST", "race_no": 4, "stage": "FINAL_GUARD", "decision": "GO", "bet_type": "WIN", "model_prob": 0.25, "pnl_u": -1.0},
            {"race_date": "2026-12-13", "venue": "ST", "race_no": 6, "stage": "CANCEL_AUDIT", "decision": "CANCEL", "hypothetical_pnl_u": -1.0, "cancel_avoidance_u": 1.0},
        ]
        sample_go = [r for r in sample_stage if r["stage"] == "FINAL_GUARD"]
        s_pop = render_stage_svg(sample_stage)
        r_pop = render_results_svg(sample_go, sample_stage)
        ET.fromstring(s_pop)
        ET.fromstring(r_pop)
        self.assertIn("<polyline", s_pop)
        self.assertIn("<polyline", r_pop)


if __name__ == "__main__":
    unittest.main()
