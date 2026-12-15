import unittest
from pathlib import Path

from hkjc_racing import parsers as P

FX = Path(__file__).parent / "fixtures"


def rd(name: str) -> str:
    return (FX / f"{name}.html").read_text(encoding="utf-8", errors="replace")


class ConversionTests(unittest.TestCase):
    def test_lbw(self):
        self.assertEqual(P.parse_lbw("---"), 0.0)
        self.assertEqual(P.parse_lbw("1/2"), 0.5)
        self.assertEqual(P.parse_lbw("1-3/4"), 1.75)
        self.assertEqual(P.parse_lbw("6-1/2L"), 6.5)
        self.assertEqual(P.parse_lbw("5"), 5.0)
        self.assertEqual(P.parse_lbw("N"), 0.25)
        self.assertIsNone(P.parse_lbw("--"))

    def test_time(self):
        self.assertAlmostEqual(P.parse_time_secs("1:09.94"), 69.94)
        self.assertAlmostEqual(P.parse_time_secs("1.09.94"), 69.94)
        self.assertAlmostEqual(P.parse_time_secs("0.57.38"), 57.38)
        self.assertAlmostEqual(P.parse_time_secs("(23.52)"), 23.52)
        self.assertIsNone(P.parse_time_secs("---"))

    def test_date(self):
        self.assertEqual(P.dmy_to_iso("13/12/26"), "2026-12-13")
        self.assertEqual(P.dmy_to_iso("13/12/2026"), "2026-12-13")
        self.assertIsNone(P.dmy_to_iso("abc"))


class PageParserTests(unittest.TestCase):
    def test_results(self):
        r = P.parse_results(rd("results"), "2026-12-13", "ST", 1)
        race, runners = r["race"], r["runners"]
        self.assertEqual(race["distance"], 1200)
        self.assertEqual(race["going"], "GOOD TO YIELDING")
        self.assertEqual(race["track"], "TURF")
        self.assertEqual(race["course"], "A+3")
        self.assertEqual(race["race_class"], "Class 4")
        self.assertEqual(len(runners), 14)
        self.assertEqual(race["dividends"]["WIN"][0], {"comb": "9", "div": 35.5})
        self.assertEqual(len(race["dividends"]["QUINELLA_PLACE"]), 3)
        w = runners[0]
        self.assertEqual((w["place"], w["horse_no"], w["draw"], w["brand"]), (1, 9, 3, "K586"))
        self.assertEqual(w["horse_id"], "HK_2024_K586")
        self.assertAlmostEqual(w["finish_time"], 69.94)
        self.assertEqual(w["running_pos"], [1, 1, 1])
        self.assertEqual(w["market_final_win_odds"], 3.5)
        self.assertNotIn("win_odds", w)  # 市場欄位必須帶 market_ 前綴

    def test_results_missing_race(self):
        self.assertIsNone(P.parse_results("<html><body>none</body></html>", "2026-12-13", "ST", 99))

    def test_sectional(self):
        s = P.parse_sectional(rd("sect"))
        self.assertEqual(len(s), 14)
        w = s[9]
        self.assertEqual(w["sec_time"], [23.52, 22.46, 23.96])
        self.assertEqual(w["sec_200"], [[], [11.11, 11.35], [11.58, 12.38]])
        self.assertEqual(w["sec_pos"], [1, 1, 1])

    def test_horse_and_scratched_run(self):
        h = P.parse_horse(rd("horse"), "HK_2024_K586")
        self.assertEqual(h["profile"]["import_type"], "PPG")
        self.assertEqual(h["profile"]["sire"], "Zousain")
        newest = h["runs"][0]
        self.assertEqual((newest["race_date"], newest["rating"], newest["gear"]), ("2026-12-13", 52, "B/TT"))
        wv = [x for x in h["runs"] if x["place_raw"] == "WV"]
        self.assertTrue(wv)
        self.assertIsNone(wv[0]["place"])

    def test_vet(self):
        v = P.parse_vet_horse(rd("ove"), "HK_2022_H439")
        self.assertEqual(len(v), 2)
        self.assertEqual(v[0]["vet_date"], "2023-08-15")
        self.assertEqual(v[0]["passed_date"], "2023-10-21")

    def test_race_report(self):
        r = P.parse_race_report(rd("report"), "2026-12-13")
        self.assertEqual(r["going_by_race"][1], "GOOD TO YIELDING")
        self.assertEqual(r["going_by_race"][10], "GOOD")
        self.assertEqual(r["penetrometer"], [2.72, 2.74])
        self.assertEqual(len(r["incidents"]), 10)

    def test_race_report_legacy_prose(self):
        html = (
            '<script>$("#selects").val("2018/10/01");</script>'
            "<p>01/10/2018 - Sha Tin Going: Races 1,2,3: Turf - Good to Firm "
            "Race 4: All Weather Track - Wet Fast "
            "Penetrometer Reading: 2.71 Racing Stewards: Foo</p>"
        )
        r = P.parse_race_report(html, "2018-10-01")
        self.assertEqual(r["going_by_race"], {1: "GOOD TO FIRM", 2: "GOOD TO FIRM", 3: "GOOD TO FIRM", 4: "WET FAST"})
        self.assertEqual(r["penetrometer"], [2.71])

    def test_barrier_trials(self):
        t = P.parse_barrier_trials(rd("bt"), "2026-12-08")
        self.assertEqual(len(t), 38)
        self.assertEqual(t[0]["going"], "SEALED")
        self.assertEqual(t[0]["batch_sectionals"], [24.7, 23.4, 23.2])

    def test_racecard(self):
        rc = P.parse_racecard_zh(rd("racecard"))
        self.assertEqual(len(rc), 12)
        self.assertEqual(rc[0]["draw"], 2)
        self.assertEqual(rc[0]["handicap_wt"], 135)

    def test_fixture(self):
        f = P.parse_fixture(rd("fixture"), 2025, 9)
        self.assertEqual([x["race_date"] for x in f][:2], ["2025-09-07", "2025-09-10"])
        self.assertEqual({x["venue"] for x in f}, {"ST", "HV"})
        # 若查詢 8 月抖暑而頁面跳去 9/2025，必須回傳空清單而唔可以錯當 8 月
        self.assertEqual(P.parse_fixture(rd("fixture"), 2025, 8), [])


if __name__ == "__main__":
    unittest.main()
