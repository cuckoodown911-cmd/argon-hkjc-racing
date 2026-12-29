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

    def test_p0_final_guard_never_switches_horse_and_cancels_on_drift_or_jockey(self):
        from hkjc_racing.autopilot import resolve_final_guard

        prev_stages = {
            "PRE_RACE": {
                "going": "GOOD",
                "pace_map": {"leaders": 2},
                "primary_pick": {
                    "bet_type": "PLACE",
                    "selection": "10",
                    "horse_no": 10,
                    "horse_name": "爆熱",
                    "jockey": "Z Purton",
                    "jockey_skill": 0.42,
                    "market_odds": 2.5,
                    "model_prob": 0.48,
                },
            }
        }
        pred_ok = {
            "race_no": 4,
            "going": "GOOD",
            "pace_map": {"leaders": 2},
            "runners": [
                {"horse_no": 10, "jockey": "Z Purton", "jockey_skill": 0.42, "features": {"vet_flag_recent": 0.0}, "vet_30d": 0.0, "tw_stop_work_flag": 0.0},
                {"horse_no": 11, "jockey": "H Bowman", "jockey_skill": 0.38, "features": {"vet_flag_recent": 0.0}, "vet_30d": 0.0, "tw_stop_work_flag": 0.0},
            ],
        }
        # 1) 正常情況：必保留 #10，絕不換成 #11，僅更新臨場參考水位
        dec, pk, reasons = resolve_final_guard(prev_stages, pred_ok, [], {"WIN": {10: 7.0, 11: 6.0}, "PLA": {10: 2.7, 11: 2.2}})
        self.assertEqual(dec, "GO")
        self.assertEqual(pk["selection"], "10")
        self.assertEqual(pk["market_odds"], 2.7)
        self.assertEqual(reasons, [])

        # 2) 臨場漂冷 >= +30%（2.5 -> 3.4, +36%）→ CANCEL #10，絕不換馬
        dec2, pk2, reasons2 = resolve_final_guard(prev_stages, pred_ok, [], {"WIN": {10: 12.0}, "PLA": {10: 3.4}})
        self.assertEqual(dec2, "CANCEL")
        self.assertEqual(pk2["selection"], "10")
        self.assertTrue(any("漂冷" in r for r in reasons2))

        # 3) 臨場騎師大幅降級（0.42 -> 0.25, -0.17 <= -0.08）→ CANCEL #10
        pred_jdrop = dict(pred_ok, runners=[dict(pred_ok["runners"][0], jockey="Weak Rider", jockey_skill=0.25)])
        dec3, pk3, reasons3 = resolve_final_guard(prev_stages, pred_jdrop, [], {"PLA": {10: 2.6}})
        self.assertEqual(dec3, "CANCEL")
        self.assertEqual(pk3["selection"], "10")
        self.assertTrue(any("騎師大幅降級" in r for r in reasons3))

        # 4) 前期完全無鎖定心水 → FINAL_GUARD 只能 PASS，絕不臨場新開單
        dec4, pk4, _ = resolve_final_guard({"PRE_RACE": {"primary_pick": None}}, pred_ok, [], {"PLA": {10: 2.5}})
        self.assertEqual(dec4, "PASS")
        self.assertIsNone(pk4)

    def test_p0_sim_tag_shown_when_validation_gate_not_passed(self):
        from hkjc_racing.autopilot import SIM_TAG, render_autopilot_latest_md
        from hkjc_racing.model import PlackettLuceModel

        m_fail = PlackettLuceModel()
        m_fail.validation_gate_passed = False
        md_fail = render_autopilot_latest_md({"race_date": "2026-12-23", "venue": "HV"}, [], {"races": {}}, m_fail, [])
        self.assertIn(SIM_TAG, md_fail)

        m_pass = PlackettLuceModel()
        m_pass.validation_gate_passed = True
        md_pass = render_autopilot_latest_md({"race_date": "2026-12-23", "venue": "HV"}, [], {"races": {}}, m_pass, [])
        self.assertNotIn(SIM_TAG, md_pass)

    def test_notifications_only_sent_on_hk_racing_day(self):
        from hkjc_racing.autopilot import is_racing_day_for_notify

        # 排位日（早 2 日）及賽前一日晚間早盤 → 必須靜音
        self.assertFalse(is_racing_day_for_notify(datetime(2026, 12, 24, 10, 38, tzinfo=HKT), {"date": "2026-12-26", "venueCode": "ST"}, []))
        self.assertFalse(is_racing_day_for_notify(datetime(2026, 12, 25, 19, 0, tzinfo=HKT), {"date": "2026-12-26", "venueCode": "ST"}, []))
        # 海外越洋轉播日 S1 → 唔算香港賽日，必須靜音
        self.assertFalse(is_racing_day_for_notify(datetime(2026, 12, 27, 9, 44, tzinfo=HKT), {"date": "2026-12-27", "venueCode": "S1"}, []))
        # 香港本地賽日 ST / HV 當日 → 准許發送
        self.assertTrue(is_racing_day_for_notify(datetime(2026, 12, 26, 8, 30, tzinfo=HKT), {"date": "2026-12-26", "venueCode": "ST"}, []))
        self.assertTrue(is_racing_day_for_notify(datetime(2026, 12, 23, 21, 15, tzinfo=HKT), {"date": "2026-12-23", "venueCode": "HV"}, []))
        # 夜馬尾場後即晚核銷（00:39 HKT）→ 准許發送；翌日白天遲來核銷 → 靜音
        self.assertTrue(is_racing_day_for_notify(datetime(2026, 12, 24, 0, 39, tzinfo=HKT), None, [{"meeting": "2026-12-23_HV"}]))
        self.assertFalse(is_racing_day_for_notify(datetime(2026, 12, 24, 10, 0, tzinfo=HKT), None, [{"meeting": "2026-12-23_HV"}]))
        # adaptive_interval_minutes 忽略海外轉播 S1
        st_s1 = {
            "meetings": {
                "2026-12-27_S1": {
                    "venue": "S1",
                    "settled": False,
                    "first_post_time": "2026-12-27T10:00:00+08:00",
                    "last_post_time": "2026-12-27T14:40:00+08:00",
                }
            }
        }
        self.assertEqual(adaptive_interval_minutes(datetime(2026, 12, 27, 9, 50, tzinfo=HKT), st_s1)[1], "OFF_DAY_2H")

    def test_final_guard_cancels_on_shrink_negative_ev_and_telegram_matches_locked_pick(self):
        from hkjc_racing.autopilot import build_notification_message, resolve_final_guard

        prev_stages = {
            "PRE_RACE": {
                "going": "GOOD",
                "pace_map": {"leaders": 1},
                "primary_pick": {
                    "bet_type": "PLACE",
                    "selection": "3",
                    "horse_no": 3,
                    "horse_name": "風將",
                    "jockey": "D B McMonagle",
                    "jockey_skill": 0.013,
                    "model_prob": 0.54,
                    "fair_odds": 1.85,
                    "market_odds": 2.2,
                    "ev": 0.188,
                },
            }
        }
        pred_ok = {
            "race_no": 7,
            "going": "GOOD",
            "pace_map": {"leaders": 1},
            "runners": [
                {"horse_no": 3, "jockey": "D B McMonagle", "jockey_skill": 0.013, "features": {"vet_flag_recent": 0.0}, "vet_30d": 0.0, "tw_stop_work_flag": 0.0}
            ],
        }
        # 1) 縮水至 1.50（公平 1.85，EV = -19% < -5%）→ 必須 CANCEL
        dec, pk, reasons = resolve_final_guard(prev_stages, pred_ok, [], {"PLA": {3: 1.5}})
        self.assertEqual(dec, "CANCEL")
        self.assertEqual(pk["selection"], "3")
        self.assertTrue(any("縮水跌穿公平底線" in r for r in reasons))

        # 2) 輕微回落至 1.90（EV = +2.6% >= -5%）→ GO 並同步更新 EV（唔再留舊 EV +18.8%）
        dec_ok, pk_ok, _ = resolve_final_guard(prev_stages, pred_ok, [], {"PLA": {3: 1.9}})
        self.assertEqual(dec_ok, "GO")
        self.assertAlmostEqual(pk_ok["ev"], 0.026, places=3)

        # 3) Telegram 單一真相測試：R7 FINAL_GUARD 鎖定 PLACE #3，即使重算 ev 變成 QPL #5,7，Telegram 必須只顯示 PLACE #3！
        mstate = {
            "races": {
                "7": {
                    "stages": {
                        "FINAL_GUARD": {
                            "decision": "GO",
                            "primary_pick": pk_ok,
                            "cancel_reasons": [],
                        }
                    }
                }
            }
        }
        evals = [
            {
                "race_no": 7,
                "distance": 1650,
                "post_time": "2026-12-29T21:45:00+08:00",
                "pace_map": {"label": "EVEN"},
                "primary_pick": {
                    "bet_type": "QPL",
                    "selection": "5,7",
                    "horse_name": "金錢遊戲 + 細水長流",
                    "model_prob": 0.25,
                    "fair_odds": 4.0,
                    "market_odds": 4.6,
                    "ev": 0.15,
                    "reasons": [],
                },
                "favourite_traps": [],
                "top_ranked": [],
            }
        ]
        _, html_msg = build_notification_message(
            now=datetime(2026, 12, 29, 21, 46, tzinfo=HKT),
            active_meeting={"date": "2026-12-29", "venueCode": "HV"},
            evaluations=evals,
            mstate=mstate,
            new_locks=[],
            go_alerts=[],
            cancel_alerts=[],
            settled=[],
        )
        self.assertIn("風將", html_msg)
        self.assertIn("已開跑・鎖定留證", html_msg)
        self.assertNotIn("金錢遊戲 + 細水長流", html_msg)


if __name__ == "__main__":
    unittest.main()
