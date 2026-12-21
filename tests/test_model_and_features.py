import math
import unittest

from hkjc_racing.features import FEATURE_NAMES, HistoryIndex
from hkjc_racing.model import PlackettLuceModel, calibrated_place_and_qpl
from hkjc_racing.strategy import StrategyConfig, check_red_lines, detect_favourite_traps


class ModelAndFeatureTests(unittest.TestCase):
    def test_calibrated_place_and_qpl_conservation_and_small_field_rule(self):
        # 12 匹大場：位置機率總和必須 == 3.0；位置Q 組合總和必須 == 3.0
        w12 = [0.25, 0.18, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.035, 0.025, 0.02, 0.02]
        p12, q12 = calibrated_place_and_qpl(w12, gamma=0.82)
        self.assertAlmostEqual(sum(p12), 3.0, places=5)
        self.assertAlmostEqual(sum(q12.values()), 3.0, places=5)
        # 頭馬機率應高於冷門位置率
        self.assertGreater(p12[0], p12[-1])

        # 7 匹細場（香港馬會規則只派頭 2 名）：位置總和 == 2.0，位置Q 總和 == 1.0
        w7 = [0.30, 0.22, 0.16, 0.12, 0.09, 0.06, 0.05]
        p7, q7 = calibrated_place_and_qpl(w7, gamma=0.82)
        self.assertAlmostEqual(sum(p7), 2.0, places=5)
        self.assertAlmostEqual(sum(q7.values()), 1.0, places=5)

    def test_history_index_blocks_lookahead_and_builds_pure_features(self):
        idx = HistoryIndex()
        race1 = {
            "race_date": "2026-01-01",
            "venue": "ST",
            "race_no": 1,
            "track": "TURF",
            "course": "A",
            "distance": 1200,
            "going": "GOOD",
            "race_class": "Class 4",
        }
        runners1 = [
            {
                "horse_no": i,
                "horse_id": f"HK_2023_H{i:03d}",
                "horse_name": f"H{i}",
                "draw": i,
                "actual_wt": 125,
                "jockey": f"J{i}",
                "trainer": f"T{i}",
                "place": i,
                "lbw": 0.0 if i == 1 else float(i),
                "finish_time": 69.5 + 0.2 * i,
                "sec_time": [23.5, 22.8, 23.2 + 0.1 * i],
                "sec_pos": [i, i, i],
            }
            for i in range(1, 9)
        ]
        feat1 = idx.build_race_features(race1, runners1)
        self.assertEqual(feat1["place_spots"], 3)
        self.assertEqual(len(feat1["runners"][0]["x"]), len(FEATURE_NAMES))
        idx.ingest_day([race1], {1: runners1})

        # 同日或過去日期不可再抽特徵（嚴格 Zero Lookahead）
        with self.assertRaises(AssertionError):
            idx.build_race_features(race1, runners1)

        race2 = dict(race1, race_date="2026-01-15")
        feat2 = idx.build_race_features(race2, runners1)
        # 經過首戰後，冠軍馬 H001 嘅 ewm_class_lbw 應明顯高於第 8 名 H008
        self.assertGreater(feat2["runners"][0]["features"]["ewm_class_lbw"], feat2["runners"][-1]["features"]["ewm_class_lbw"])

        # 沙田 1000m 直路外檔應走 st_1000_outer_draw 而非 turn_draw_norm
        st1000 = dict(race2, venue="ST", track="TURF", distance=1000)
        f1000 = idx.build_race_features(st1000, runners1)
        self.assertGreater(f1000["runners"][-1]["features"]["st_1000_outer_draw"], 0.9)
        self.assertEqual(f1000["runners"][-1]["features"]["turn_draw_norm"], 0.0)

    def test_benter_blend_and_trackwork_zero_lookahead(self):
        from hkjc_racing.model import benter_blend_win_probs, fit_platt_calibration
        from hkjc_racing.trackwork import extract_trackwork_features

        bw = benter_blend_win_probs([0.30, 0.20, 0.50], [0.40, 0.40, 0.20], alpha=0.5, beta=0.5)
        self.assertAlmostEqual(sum(bw), 1.0, places=6)
        a, b = fit_platt_calibration([0.7] * 30 + [0.2] * 30, [1.0] * 18 + [0.0] * 12 + [1.0] * 6 + [0.0] * 24)
        self.assertGreater(a, 0.0)

        recs = [
            {"work_date": "2026-12-10", "type": "Gallop", "is_conghua": False, "is_turf": True, "last400": 23.2, "rider": "Z Purton", "is_rb": False, "has_partner": True},
            {"work_date": "2026-12-20", "type": "Gallop", "is_conghua": False, "is_turf": False, "last400": 22.0, "rider": "H Bowman", "is_rb": False, "has_partner": False},
        ]
        # 2026-12-20 同日操練必須嚴格排除（Zero Lookahead）
        tw_f, note = extract_trackwork_features(recs, "2026-12-20", "Z Purton")
        self.assertEqual(tw_f["tw_jockey_ridden_14d"], 1.0)
        self.assertEqual(tw_f["tw_partner_or_turf_14d"], 1.0)
        self.assertEqual(tw_f["tw_stop_work_flag"], 0.0)
        self.assertIn("正選騎師親試", note or "")

        # 停操測試：近 10 日內只有游水零快跳
        stop_recs = [
            {"work_date": "2026-12-18", "type": "Swimming"},
            {"work_date": "2026-12-16", "type": "Trotting"},
            {"work_date": "2026-12-01", "type": "Gallop", "last400": 25.0, "rider": "R.B.", "is_rb": True, "has_partner": False},
        ]
        tw_stop, note_stop = extract_trackwork_features(stop_recs, "2026-12-20", "Z Purton")
        self.assertEqual(tw_stop["tw_stop_work_flag"], 1.0)
        self.assertIn("近10日零快跳", note_stop or "")

    def test_plackett_luce_recovers_positive_signal(self):
        # 構造 40 場人造賽事：特徵 0 愈高名次愈好
        races = []
        d = len(FEATURE_NAMES)
        for r in range(40):
            rns = []
            for i in range(8):
                x = [0.0] * d
                x[0] = (8 - i) / 4.0 + (0.05 if (r + i) % 3 == 0 else -0.05)
                rns.append({"horse_no": i + 1, "horse_id": f"H{i}", "horse_name": f"H{i}", "draw": i + 1, "actual_wt": 125, "jockey": "J", "trainer": "T", "n_prior_runs": 5, "run_style": "MIDFIELD", "layoff_days": 21, "vet_notes": [], "features": {}, "x_centered": x, "place": i + 1})
            races.append({"race_date": "2026-01-01", "venue": "ST", "race_no": 1, "track": "TURF", "course": "A", "distance": 1200, "going": "GOOD", "race_class": "Class 4", "n_starters": 8, "place_spots": 3, "low_exp_ratio": 0.0, "pace_map": {"label": "EVEN", "pressure": 0.25, "leaders": 1, "on_pace": 2, "closers": 2}, "runners": rns})
        m = PlackettLuceModel(l2=5.0)
        info = m.fit(races)
        self.assertGreater(m.weights[0], 0.5)
        self.assertLess(info["iters"], 25)
        pred = m.predict_race(races[0])
        self.assertGreater(pred["runners"][0]["p_win"], pred["runners"][-1]["p_win"])

    def test_favourite_trap_and_red_line_cancel(self):
        pred = {
            "race_date": "2026-12-16",
            "venue": "HV",
            "race_no": 3,
            "track": "TURF",
            "distance": 1650,
            "going": "SOFT",
            "pace_map": {"label": "FAST（多馬搶放偏快）", "leaders": 4},
            "runners": [
                {
                    "horse_no": 1,
                    "horse_name": "OVERBET FAV",
                    "horse_name_ch": "過熱熱門",
                    "draw": 12,
                    "actual_wt": 135,
                    "jockey": "Weak",
                    "jockey_skill": -0.10,
                    "n_prior_runs": 4,
                    "run_style": "LEADER",
                    "layoff_days": 120,
                    "vet_30d": 0.0,
                    "tw_stop_work_flag": 0.0,
                    "p_win": 0.14,
                    "p_place": 0.38,
                    "features": {
                        "draw_bias_top3": -0.06,
                        "pace_fit": -0.65,
                        "class_delta": 1.0,
                        "wt_rel": 0.8,
                        "layoff_long": 1.0,
                        "vet_flag_recent": 0.0,
                        "jockey_upgrade_delta": 0.0,
                    },
                },
                {
                    "horse_no": 2,
                    "horse_name": "OTHER",
                    "draw": 2,
                    "actual_wt": 122,
                    "jockey": "Sub",
                    "jockey_skill": -0.05,
                    "n_prior_runs": 5,
                    "run_style": "CLOSER",
                    "layoff_days": 21,
                    "vet_30d": 0.0,
                    "tw_stop_work_flag": 0.0,
                    "p_win": 0.22,
                    "p_place": 0.50,
                    "features": {
                        "draw_bias_top3": 0.03,
                        "pace_fit": 0.50,
                        "class_delta": 0.0,
                        "wt_rel": -0.2,
                        "layoff_long": 0.0,
                        "vet_flag_recent": 0.0,
                        "jockey_upgrade_delta": 0.0,
                    },
                },
            ],
        }
        traps = detect_favourite_traps(pred, {1: 2.1, 2: 5.0}, StrategyConfig())
        self.assertEqual(len(traps), 1)
        self.assertEqual(traps[0]["horse_no"], 1)
        self.assertEqual(traps[0]["odds_tier"], "1.5-2.8")
        self.assertGreaterEqual(len(traps[0]["flags"]), 3)

        locked = {
            "going": "GOOD",
            "pace_map": {"leaders": 1},
            "primary_pick": {"bet_type": "PLACE", "selection": "2", "horse_no": 2, "market_odds": 2.0, "jockey": "Top", "jockey_skill": 0.08},
        }
        red = check_red_lines(locked, pred, [], {"PLA": {2: 2.7}})
        # 場地轉 SOFT + 騎師降級 (-0.13) + 領放變動 + 賠率漂冷 +35%
        self.assertGreaterEqual(len(red), 4)


if __name__ == "__main__":
    unittest.main()
