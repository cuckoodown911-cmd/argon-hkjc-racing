"""100% 純賽馬實力特徵管線（嚴格 Zero Lookahead ＋ 零賠率污染）。

所有歷史統計透過事件時間索引 `HistoryIndex` 嚴格按 `race_date` 順序累積：
- 處理賽日 D 時，索引內只包含日期嚴格小於 D（`< D`）嘅歷史賽果、試閘同獸醫紀錄。
- 每個輸出特徵字典均通過 `leakage.assert_pure_features` 守衛，絕不接受任何賠率／彩池／派彩欄位。
- 歷史回測（Phase 3）與實戰排位（Phase 4）共用同一套特徵抽取入口，消除訓練／實戰偏差。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date
from typing import Any

from hkjc_racing.leakage import assert_pure_features

# --------------------------------------------------------------------------
# 常數與分類工具
# --------------------------------------------------------------------------
FEATURE_NAMES: tuple[str, ...] = (
    "runs_log",
    "is_debut",
    "is_low_exp",
    "ewm_lbw_score",
    "last_lbw_score",
    "best3_lbw_score",
    "ewm_top3_rate",
    "ewm_win_rate",
    "speed_fig_ewm",
    "last400_z",
    "early_speed_idx",
    "pace_fit",
    "dist_fit",
    "venue_track_fit",
    "going_fit",
    "dist_delta",
    "draw_bias_top3",
    "draw_norm",
    "wt_rel",
    "wt_delta",
    "class_delta",
    "rating_rel",
    "layoff_sweet",
    "layoff_long",
    "quick_backup",
    "jockey_top3",
    "jockey_win",
    "trainer_top3",
    "combo_top3",
    "apprentice_claim",
    "recent_trial_score",
    "vet_flag_recent",
    "vet_flag_log",
)

SERIOUS_VET_RE = re.compile(
    r"bleed|epistaxis|blood in trachea|heart|arrhythmia|lame|tendon|suspensory|fracture|roarer|wind|surgery|collic|colic",
    re.I,
)


def parse_class_num(race_class: str | None) -> float:
    """把班次轉成連續難度數值（數字愈細代表班次愈高）。"""
    if not race_class:
        return 4.0
    s = race_class.upper().strip()
    if "GROUP ONE" in s or s == "G1" or "HKG1" in s:
        return 0.0
    if "GROUP TWO" in s or s == "G2" or "HKG2" in s:
        return 0.4
    if "GROUP THREE" in s or s == "G3" or "HKG3" in s:
        return 0.7
    if "4 YEAR" in s or "FOUR" in s:
        return 1.2
    if "GRIFFIN" in s:
        return 4.5
    m = re.search(r"CLASS\s*(\d)", s)
    if m:
        return float(m.group(1))
    if s in ("1", "2", "3", "4", "5"):
        return float(s)
    return 4.0


def dist_bucket(distance: int | None) -> str:
    d = int(distance or 1200)
    if d <= 1000:
        return "1000"
    if d <= 1200:
        return "1200"
    if d <= 1400:
        return "1400"
    if d <= 1650:
        return "1600"
    if d <= 1800:
        return "1800"
    return "2000+"


def going_group(going: str | None, track: str | None) -> str:
    if (track or "").upper() == "AWT":
        return "AWT"
    g = (going or "GOOD").upper()
    if any(k in g for k in ("SOFT", "HEAVY", "YIELDING")):
        return "YIELD_SOFT"
    if "FIRM" in g:
        return "FIRM"
    return "GOOD"


def draw_bucket(draw: int | None, field_size: int) -> str:
    if not draw or draw <= 0:
        return "MID"
    n = max(field_size, draw, 4)
    ratio = (draw - 1) / max(1, n - 1)
    if draw <= 3 or ratio <= 0.22:
        return "INNER"
    if draw >= n - 2 or ratio >= 0.78:
        return "OUTER"
    if ratio <= 0.52:
        return "MID_IN"
    return "MID_OUT"


def _d(v: str | date) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v)[:10])


def _lbw_to_score(lbw: float | None, place: int | None, field_size: int) -> float:
    """把輸馬位轉為 [0, 1] 表現分數：頭馬 1.0，每輸 1 馬位平滑遞減。"""
    if place == 1:
        return 1.0
    if lbw is not None and lbw >= 0:
        return math.exp(-lbw / 4.2)
    if place is not None and field_size > 1:
        return max(0.05, 1.0 - (place - 1) / (field_size - 1))
    return 0.25


def _ewm(vals: list[float], decay: float = 0.72, prior: float = 0.0, prior_w: float = 1.5) -> float:
    """指數衰減加權平均（最新一場權重最大）並向先驗收縮。"""
    if not vals:
        return prior
    num = prior * prior_w
    den = prior_w
    w = 1.0
    for v in reversed(vals):
        num += w * v
        den += w
        w *= decay
    return num / den


def _safe_mean(vals: list[float], default: float = 0.0) -> float:
    return sum(vals) / len(vals) if vals else default


def _parse_claim(allowance: Any) -> float:
    if allowance is None:
        return 0.0
    m = re.search(r"(\d+)", str(allowance))
    return float(m.group(1)) if m else 0.0


# --------------------------------------------------------------------------
# 遞增式時間軸索引（保證嚴格 race_date < target_date）
# --------------------------------------------------------------------------
class HistoryIndex:
    """按時間推進嘅純實力歷史狀態，嚴格杜絕任何未來資料或同日洩漏。"""

    def __init__(self) -> None:
        # horse_id -> list of prior run dicts (chronological)
        self.horse_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        # jockey / trainer / combo counts: [top3_hits, wins, starts]
        self.jockey_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.trainer_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.combo_stats: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # (venue, track, dist) -> running finish_time & last400 sums [sum, sum_sq, n]
        self.time_par: dict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.last400_par: dict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # 階層貝葉斯檔位偏差統計: key -> [top3_excess_sum, n]
        self.draw_l3: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.draw_l2: dict[tuple[str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.draw_l1: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        # 額外靜態／時間戳輔助表（只按 < target_date 查閱）
        self.vet_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.trials_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.profile_by_horse: dict[str, dict[str, Any]] = {}
        self.rating_by_horse_date: dict[tuple[str, str], int] = {}
        self.last_ingested_date: str = ""

    def load_auxiliary(
        self,
        profiles: list[dict[str, Any]] | None = None,
        horse_runs_aux: list[dict[str, Any]] | None = None,
        vet_records: list[dict[str, Any]] | None = None,
        barrier_trials: list[dict[str, Any]] | None = None,
    ) -> None:
        """載入馬匹檔案、往績評分對照、獸醫紀錄及試閘（查詢時仍嚴格過濾 < target_date）。"""
        for p in profiles or []:
            hid = p.get("horse_id")
            if hid:
                self.profile_by_horse[hid] = p
        for hr in horse_runs_aux or []:
            hid, rd, rtg = hr.get("horse_id"), hr.get("race_date"), hr.get("rating")
            if hid and rd and rtg is not None:
                self.rating_by_horse_date[(hid, str(rd)[:10])] = int(rtg)
        for v in vet_records or []:
            hid = v.get("horse_id")
            if hid and v.get("vet_date"):
                self.vet_by_horse[hid].append(v)
        for t in barrier_trials or []:
            hid = t.get("horse_id")
            if hid and t.get("trial_date"):
                self.trials_by_horse[hid].append(t)

    def _draw_bias(self, venue: str, track: str, course: str, d_bkt: str, dr_bkt: str) -> float:
        """階層貝葉斯檔位偏差：L3(場地×草泥×移欄×路程) → L2(場地×草泥×路程) → L1(場地×草泥) → 0。"""
        s1, n1 = self.draw_l1[(venue, track, dr_bkt)]
        p1 = s1 / (n1 + 60.0)
        s2, n2 = self.draw_l2[(venue, track, d_bkt, dr_bkt)]
        p2 = (s2 + 35.0 * p1) / (n2 + 35.0)
        s3, n3 = self.draw_l3[(venue, track, course, d_bkt, dr_bkt)]
        return (s3 + 25.0 * p2) / (n3 + 25.0)

    def _par_stats(self, table: dict[tuple[str, str, int], list[float]], key: tuple[str, str, int]) -> tuple[float, float] | None:
        s, sq, n = table[key]
        if n < 12:
            return None
        mean = s / n
        var = max(1e-4, sq / n - mean * mean)
        return mean, math.sqrt(var)

    def _vet_features(self, horse_id: str | None, race_date: str) -> tuple[float, float, list[str]]:
        if not horse_id:
            return 0.0, 0.0, []
        recs = [v for v in self.vet_by_horse.get(horse_id, ()) if str(v.get("vet_date", "")) < race_date]
        if not recs:
            return 0.0, 0.0, []
        rd = _d(race_date)
        recent_serious = 0.0
        notes: list[str] = []
        for v in recs:
            vd = _d(v["vet_date"])
            days = (rd - vd).days
            det = str(v.get("details") or "")
            passed = v.get("passed_date")
            unpassed = (not passed) or (str(passed)[:10] >= race_date)
            is_serious = bool(SERIOUS_VET_RE.search(det))
            if (days <= 180 and is_serious) or (days <= 90 and unpassed):
                recent_serious = 1.0
                notes.append(f"{v['vet_date']}: {det[:60]}")
        return recent_serious, math.log1p(len(recs)), notes

    def _trial_score(self, horse_id: str | None, race_date: str) -> float:
        if not horse_id:
            return 0.0
        rd = _d(race_date)
        best = 0.0
        for t in self.trials_by_horse.get(horse_id, ()):
            td_s = str(t.get("trial_date") or "")[:10]
            if not td_s or td_s >= race_date:
                continue
            days = (rd - _d(td_s)).days
            if 1 <= days <= 42:
                lbw = t.get("lbw")
                sc = math.exp(-(lbw if lbw is not None and lbw >= 0 else 4.0) / 3.5)
                # 轉換為相對中性值（0.5）嘅訊號
                best = max(best, sc - 0.45)
        return best

    def _horse_early_speed(self, hid: str | None) -> tuple[float, str]:
        runs = self.horse_runs.get(hid or "", ())
        if not runs:
            return 0.45, "UNKNOWN"
        es_vals = [r["early_speed"] for r in runs[-6:] if r.get("early_speed") is not None]
        if not es_vals:
            return 0.45, "UNKNOWN"
        es = _ewm(es_vals, decay=0.75, prior=0.45, prior_w=1.0)
        if es >= 0.76:
            return es, "LEADER"
        if es >= 0.54:
            return es, "ON_PACE"
        if es >= 0.30:
            return es, "MIDFIELD"
        return es, "CLOSER"

    def build_race_features(
        self,
        race: dict[str, Any],
        runners: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """為單場賽事所有出賽馬建構純實力特徵矩陣與步速形勢圖（嚴格零賠率）。"""
        race_date = str(race["race_date"])[:10]
        if self.last_ingested_date and self.last_ingested_date >= race_date:
            raise AssertionError(f"Zero-Lookahead 違規：索引已載入 {self.last_ingested_date} >= 目標賽日 {race_date}")

        venue = str(race.get("venue") or "ST").upper()
        track = str(race.get("track") or "TURF").upper()
        course = str(race.get("course") or "A").upper()
        distance = int(race.get("distance") or 1200)
        d_bkt = dist_bucket(distance)
        g_grp = going_group(race.get("going"), track)
        cls_num = parse_class_num(race.get("race_class"))
        n_starters = len(runners)

        # 第一輪：先計全場步速形勢（Pace Map）與平均負磅／評分
        styles: dict[int, tuple[float, str]] = {}
        n_leaders = n_on_pace = n_closers = n_low_exp = 0
        wts: list[float] = []
        rtgs: list[float] = []
        for idx, rn in enumerate(runners):
            hid = rn.get("horse_id")
            es, st = self._horse_early_speed(hid)
            styles[idx] = (es, st)
            if st == "LEADER":
                n_leaders += 1
            elif st == "ON_PACE":
                n_on_pace += 1
            elif st == "CLOSER":
                n_closers += 1
            if len(self.horse_runs.get(hid or "", ())) < 2:
                n_low_exp += 1
            wt = rn.get("actual_wt") or rn.get("handicap_wt")
            if wt is not None:
                wts.append(float(wt))
            rtg = rn.get("rating")
            if rtg is None and hid:
                rtg = self.rating_by_horse_date.get((hid, race_date))
            if rtg is not None:
                rtgs.append(float(rtg))

        mean_wt = _safe_mean(wts, 124.0)
        mean_rtg = _safe_mean(rtgs, 60.0)
        pace_pressure = (n_leaders * 1.6 + n_on_pace * 0.55) / max(1, n_starters)
        if n_leaders == 0:
            pace_label = "SLOW（無正宗領放）"
        elif n_leaders == 1 and pace_pressure < 0.30:
            pace_label = "SOFT_LEAD（單頭慢放）"
        elif n_leaders >= 3 or pace_pressure >= 0.45:
            pace_label = "FAST（多馬搶放偏快）"
        else:
            pace_label = "EVEN（步速正常）"

        runner_rows: list[dict[str, Any]] = []
        rd_obj = _d(race_date)

        for idx, rn in enumerate(runners):
            hid = rn.get("horse_id")
            prior = self.horse_runs.get(hid or "", ())
            n_prior = len(prior)
            is_debut = 1.0 if n_prior == 0 else 0.0
            is_low_exp = 1.0 if n_prior < 2 else 0.0

            lbw_scores = [r["lbw_score"] for r in prior[-8:]]
            top3_flags = [1.0 if r["is_top3"] else 0.0 for r in prior[-10:]]
            win_flags = [1.0 if r["is_win"] else 0.0 for r in prior[-10:]]
            sf_vals = [r["speed_fig"] for r in prior[-6:] if r.get("speed_fig") is not None]
            l400_vals = [r["last400_z"] for r in prior[-6:] if r.get("last400_z") is not None]

            ewm_lbw = _ewm(lbw_scores, decay=0.72, prior=0.38, prior_w=2.0)
            last_lbw = lbw_scores[-1] if lbw_scores else 0.38
            best3_lbw = max(lbw_scores[-3:]) if lbw_scores else 0.38
            ewm_top3 = _ewm(top3_flags, decay=0.78, prior=0.25, prior_w=3.0)
            ewm_win = _ewm(win_flags, decay=0.78, prior=0.085, prior_w=4.0)
            speed_fig_ewm = _ewm(sf_vals, decay=0.72, prior=0.0, prior_w=2.0)
            last400_z = _ewm(l400_vals, decay=0.72, prior=0.0, prior_w=2.0)

            es, st = styles[idx]
            # 步速配搭分數
            if st in ("LEADER", "ON_PACE"):
                if n_leaders <= 1 and pace_pressure < 0.32:
                    pace_fit = 0.75 if st == "LEADER" else 0.35
                elif n_leaders >= 3 or pace_pressure >= 0.45:
                    pace_fit = -0.65 if st == "LEADER" else -0.20
                else:
                    pace_fit = 0.10
            elif st == "CLOSER":
                if n_leaders >= 3 or pace_pressure >= 0.45:
                    pace_fit = 0.55 + 0.20 * max(0.0, last400_z)
                elif n_leaders <= 1 and pace_pressure < 0.25:
                    pace_fit = -0.55
                else:
                    pace_fit = 0.0
            else:
                pace_fit = 0.0

            # 路程／場地／掛牌適應
            dist_runs = [r["lbw_score"] for r in prior if abs(r["distance"] - distance) <= 200]
            vt_runs = [r["lbw_score"] for r in prior if r["venue"] == venue and r["track"] == track]
            g_runs = [r["lbw_score"] for r in prior if r["going_group"] == g_grp]
            dist_fit = _ewm(dist_runs[-6:], decay=0.75, prior=0.38, prior_w=2.5) - 0.38
            venue_track_fit = _ewm(vt_runs[-8:], decay=0.78, prior=0.38, prior_w=2.5) - 0.38
            going_fit = _ewm(g_runs[-6:], decay=0.78, prior=0.38, prior_w=3.0) - 0.38
            dist_delta = ((distance - prior[-1]["distance"]) / 400.0) if prior else 0.0
            dist_delta = max(-2.5, min(2.5, dist_delta))

            # 檔位
            draw = rn.get("draw")
            dr_bkt = draw_bucket(draw, n_starters)
            draw_bias = self._draw_bias(venue, track, course, d_bkt, dr_bkt)
            draw_norm = ((draw - 1) / max(1, n_starters - 1)) if (draw and draw > 0) else 0.5

            # 負磅、班次升降、評分
            wt = rn.get("actual_wt") or rn.get("handicap_wt")
            wt_f = float(wt) if wt is not None else mean_wt
            wt_rel = (wt_f - mean_wt) / 10.0
            wt_delta = ((wt_f - prior[-1]["wt"]) / 10.0) if (prior and prior[-1].get("wt")) else 0.0
            class_delta = (prior[-1]["class_num"] - cls_num) if prior else 0.0  # >0 升班, <0 降班
            rtg = rn.get("rating")
            if rtg is None and hid:
                rtg = self.rating_by_horse_date.get((hid, race_date))
            rating_rel = ((float(rtg) - mean_rtg) / 10.0) if (rtg is not None and rtgs) else 0.0

            # 出賽間隔（Fitness / Layoff）
            layoff_days: int | None = None
            if prior:
                layoff_days = (rd_obj - _d(prior[-1]["race_date"])).days
            elif rn.get("days_since_last") is not None:
                layoff_days = int(rn["days_since_last"])
            layoff_sweet = 1.0 if (layoff_days is not None and 14 <= layoff_days <= 42) else 0.0
            layoff_long = 1.0 if (layoff_days is not None and layoff_days >= 90) else 0.0
            quick_backup = 1.0 if (layoff_days is not None and layoff_days <= 10) else 0.0

            # 騎師／練馬師貝葉斯收縮（見習生讓磅分開計算）
            jid = str(rn.get("jockey_id") or rn.get("jockey") or "").strip()
            tid = str(rn.get("trainer_id") or rn.get("trainer") or "").strip()
            jt3, jw, jn = self.jockey_stats[jid] if jid else (0.0, 0.0, 0.0)
            tt3, _, tn = self.trainer_stats[tid] if tid else (0.0, 0.0, 0.0)
            ct3, _, cn = self.combo_stats[(jid, tid)] if (jid and tid) else (0.0, 0.0, 0.0)

            jockey_top3 = (jt3 + 40.0 * 0.25) / (jn + 40.0) - 0.25
            jockey_win = (jw + 60.0 * 0.085) / (jn + 60.0) - 0.085
            trainer_top3 = (tt3 + 50.0 * 0.25) / (tn + 50.0) - 0.25
            combo_prior = 0.25 + 0.5 * (jockey_top3 + trainer_top3)
            combo_top3 = (ct3 + 20.0 * combo_prior) / (cn + 20.0) - 0.25
            apprentice_claim = _parse_claim(rn.get("allowance")) / 10.0

            # 試閘與獸醫紅旗（嚴格 < race_date）
            trial_sc = self._trial_score(hid, race_date)
            vet_recent, vet_log, vet_notes = self._vet_features(hid, race_date)

            feats = {
                "runs_log": math.log1p(n_prior),
                "is_debut": is_debut,
                "is_low_exp": is_low_exp,
                "ewm_lbw_score": ewm_lbw,
                "last_lbw_score": last_lbw,
                "best3_lbw_score": best3_lbw,
                "ewm_top3_rate": ewm_top3,
                "ewm_win_rate": ewm_win,
                "speed_fig_ewm": speed_fig_ewm,
                "last400_z": last400_z,
                "early_speed_idx": es,
                "pace_fit": pace_fit,
                "dist_fit": dist_fit,
                "venue_track_fit": venue_track_fit,
                "going_fit": going_fit,
                "dist_delta": dist_delta,
                "draw_bias_top3": draw_bias,
                "draw_norm": draw_norm,
                "wt_rel": wt_rel,
                "wt_delta": wt_delta,
                "class_delta": class_delta,
                "rating_rel": rating_rel,
                "layoff_sweet": layoff_sweet,
                "layoff_long": layoff_long,
                "quick_backup": quick_backup,
                "jockey_top3": jockey_top3,
                "jockey_win": jockey_win,
                "trainer_top3": trainer_top3,
                "combo_top3": combo_top3,
                "apprentice_claim": apprentice_claim,
                "recent_trial_score": trial_sc,
                "vet_flag_recent": vet_recent,
                "vet_flag_log": vet_log,
            }
            assert_pure_features(feats)
            runner_rows.append(
                {
                    "horse_no": rn.get("horse_no"),
                    "horse_id": hid,
                    "horse_name": rn.get("horse_name") or rn.get("name_en"),
                    "horse_name_ch": rn.get("horse_name_ch") or rn.get("name_ch"),
                    "draw": draw,
                    "actual_wt": wt_f,
                    "jockey": rn.get("jockey"),
                    "trainer": rn.get("trainer"),
                    "rating": rtg,
                    "n_prior_runs": n_prior,
                    "run_style": st,
                    "layoff_days": layoff_days,
                    "vet_notes": vet_notes,
                    "features": feats,
                    "x": [feats[k] for k in FEATURE_NAMES],
                }
            )

        # 同場特徵置中（Plackett-Luce 對同場常數平移不變，置中可提升數值穩定度）
        if runner_rows:
            d = len(FEATURE_NAMES)
            means = [sum(r["x"][j] for r in runner_rows) / len(runner_rows) for j in range(d)]
            for r in runner_rows:
                r["x_centered"] = [r["x"][j] - means[j] for j in range(d)]

        return {
            "race_date": race_date,
            "venue": venue,
            "race_no": race.get("race_no"),
            "track": track,
            "course": course,
            "distance": distance,
            "going": race.get("going"),
            "race_class": race.get("race_class"),
            "n_starters": n_starters,
            "place_spots": 2 if n_starters <= 7 else 3,
            "low_exp_ratio": n_low_exp / max(1, n_starters),
            "pace_map": {
                "label": pace_label,
                "pressure": round(pace_pressure, 3),
                "leaders": n_leaders,
                "on_pace": n_on_pace,
                "closers": n_closers,
            },
            "runners": runner_rows,
        }

    def ingest_day(self, races: list[dict[str, Any]], runners_by_race: dict[int, list[dict[str, Any]]]) -> None:
        """把已完賽嘅某一個賽日併入歷史索引（必須喺抽取完當日全部特徵之後先呼叫）。"""
        day_date = ""
        for race in races:
            rd = str(race["race_date"])[:10]
            day_date = max(day_date, rd)
            rno = int(race["race_no"])
            rns = runners_by_race.get(rno, [])
            finishers = [r for r in rns if r.get("place") is not None]
            if not finishers:
                continue
            venue = str(race.get("venue") or "ST").upper()
            track = str(race.get("track") or "TURF").upper()
            course = str(race.get("course") or "A").upper()
            distance = int(race.get("distance") or 1200)
            d_bkt = dist_bucket(distance)
            g_grp = going_group(race.get("going"), track)
            cls_num = parse_class_num(race.get("race_class"))
            n_fin = len(finishers)
            place_spots = 2 if n_fin <= 7 else 3
            base_top3 = min(1.0, place_spots / max(1, n_fin))

            t_par = self._par_stats(self.time_par, (venue, track, distance))
            l4_par = self._par_stats(self.last400_par, (venue, track, distance))

            for rn in finishers:
                hid = rn.get("horse_id")
                plc = int(rn["place"])
                is_win = plc == 1
                is_top3 = plc <= place_spots
                lbw_sc = _lbw_to_score(rn.get("lbw"), plc, n_fin)

                # 速度指標（以歷史同場同途均時標準化；快過均時為正）
                ft = rn.get("finish_time")
                speed_fig = None
                if ft and ft > 30 and t_par:
                    speed_fig = max(-4.0, min(4.0, (t_par[0] - float(ft)) / max(0.3, t_par[1])))

                sec_t = rn.get("sec_time") or []
                l400 = float(sec_t[-1]) if (sec_t and sec_t[-1] and 18.0 <= float(sec_t[-1]) <= 32.0) else None
                last400_z = None
                if l400 is not None and l4_par:
                    last400_z = max(-4.0, min(4.0, (l4_par[0] - l400) / max(0.2, l4_par[1])))

                # 早段位置（前段走位）
                rp = rn.get("sec_pos") or rn.get("running_pos") or []
                early_speed = None
                if rp and n_fin > 1:
                    early_speed = max(0.0, min(1.0, 1.0 - (int(rp[0]) - 1) / (n_fin - 1)))

                if hid:
                    self.horse_runs[hid].append(
                        {
                            "race_date": rd,
                            "venue": venue,
                            "track": track,
                            "course": course,
                            "distance": distance,
                            "going_group": g_grp,
                            "class_num": cls_num,
                            "wt": rn.get("actual_wt"),
                            "place": plc,
                            "is_win": is_win,
                            "is_top3": is_top3,
                            "lbw_score": lbw_sc,
                            "speed_fig": speed_fig,
                            "last400_z": last400_z,
                            "early_speed": early_speed,
                        }
                    )

                # 騎練統計
                jid = str(rn.get("jockey_id") or rn.get("jockey") or "").strip()
                tid = str(rn.get("trainer_id") or rn.get("trainer") or "").strip()
                if jid:
                    s = self.jockey_stats[jid]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0
                if tid:
                    s = self.trainer_stats[tid]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0
                if jid and tid:
                    s = self.combo_stats[(jid, tid)]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0

                # 檔位偏差超額入位
                dr_bkt = draw_bucket(rn.get("draw"), n_fin)
                excess = (1.0 if is_top3 else 0.0) - base_top3
                for tbl, key in (
                    (self.draw_l1, (venue, track, dr_bkt)),
                    (self.draw_l2, (venue, track, d_bkt, dr_bkt)),
                    (self.draw_l3, (venue, track, course, d_bkt, dr_bkt)),
                ):
                    tbl[key][0] += excess
                    tbl[key][1] += 1.0

                # 更新時間基準
                if ft and ft > 30:
                    tp = self.time_par[(venue, track, distance)]
                    tp[0] += float(ft)
                    tp[1] += float(ft) ** 2
                    tp[2] += 1.0
                if l400 is not None:
                    lp = self.last400_par[(venue, track, distance)]
                    lp[0] += l400
                    lp[1] += l400 * l400
                    lp[2] += 1.0

        if day_date:
            self.last_ingested_date = max(self.last_ingested_date, day_date)
