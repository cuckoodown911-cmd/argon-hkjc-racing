"""100% 純賽馬實力特徵管線 v2.0（嚴格 Zero Lookahead ＋ 零賠率污染）。

v2.0 升級（對應大腦審閱 P1 清單）：
1. Daily Track Variant 校正速度分（adj_speed_fig_ewm / last_adj_speed_fig / adj_last400_z）：
   僅對已完賽歷史賽日按當日 (venue, track) 各場前四名相對基準時間中位數偏差校正快慢地。
2. 消除騎師共線性＋新增騎師換強配差值（jockey_skill 單一平滑戰力＋jockey_upgrade_delta）。
3. 評分減分空間（rating_vs_last_win / rating_vs_best_top3 / rating_delta_last）。
4. 首次配備變動（first_time_blinkers / gear_change_flag）。
5. 場地×路程×檔位非線性交互（獨立拆出沙田 1000m 直路外檔優勢 st_1000_outer_draw、
   轉彎賽道檔位 turn_draw_norm、谷草外檔懲罰 hv_outer_draw_penalty、外檔領放耗力 outer_draw_x_front）。
6. 近況斜率（form_slope_3）、班次校正表現（class_adj_lbw）、馬齡與進口類別（age_peak / age_decline / is_pp_import）、
   以及賽前公佈體重變化（horse_wt_delta）。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date
from statistics import median
from typing import Any

from hkjc_racing.leakage import assert_pure_features

# --------------------------------------------------------------------------
# 常數與分類工具
# --------------------------------------------------------------------------
FEATURE_NAMES: tuple[str, ...] = (
    # 馬匹往績與班次校正表現（去共線正交拆解）
    "runs_log",
    "is_debut",
    "is_low_exp",
    "ewm_class_lbw",
    "last_form_delta",
    "best3_class_lbw",
    "ewm_pct_beaten",
    "ewm_top3_rate",
    "ewm_win_rate",
    # Daily Track Variant 校正速度與分段步速
    "adj_speed_fig_ewm",
    "last_adj_speed_fig",
    "adj_last400_z",
    "early_speed_idx",
    "pace_fit",
    # 場地／路程／掛牌適應
    "dist_fit",
    "venue_track_fit",
    "going_fit",
    "dist_delta",
    # 非線性檔位交互（修正沙田 1000m 直路外檔優勢）
    "draw_bias_top3",
    "turn_draw_norm",
    "st_1000_outer_draw",
    "hv_outer_draw_penalty",
    "outer_draw_x_front",
    # 負磅、班次、對手強度、評分減分空間、體重與配備
    "wt_rel",
    "wt_delta",
    "class_delta",
    "opp_rating_diff",
    "rating_rel",
    "rating_delta_last",
    "rating_vs_last_win",
    "rating_vs_best_top3",
    "horse_wt_delta",
    "first_time_blinkers",
    "gear_change_flag",
    # 間隔、馬齡與進口類別
    "days_log",
    "layoff_sweet",
    "layoff_long",
    "quick_backup",
    "age_peak",
    "age_decline",
    "is_pp_import",
    # 騎練長期＋近期動能（無共線）與試閘／獸醫紅旗
    "jockey_skill",
    "jockey_recent_form",
    "jockey_upgrade_delta",
    "trainer_top3",
    "trainer_recent_form",
    "combo_top3",
    "recent_trial_score",
    "vet_flag_recent",
    "vet_flag_log",
)

SERIOUS_VET_RE = re.compile(
    r"bleed|epistaxis|blood in trachea|heart|arrhythmia|lame|tendon|suspensory|fracture|roarer|wind|surgery|colic",
    re.I,
)
FIRST_BLINKER_RE = re.compile(r"(?:^|/)(?:B1|BO1|V1)(?:/|$)", re.I)
ANY_GEAR_ADD_RE = re.compile(r"(?:^|/)[A-Z]{1,3}[12](?:/|$)", re.I)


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


def _norm_gear(gear: str | None) -> str:
    g = (gear or "").strip()
    return "" if g in ("", "--", "-") else g


# --------------------------------------------------------------------------
# 遞增式時間軸索引（保證嚴格 race_date < target_date）
# --------------------------------------------------------------------------
class HistoryIndex:
    """按時間推進嘅純實力歷史狀態，嚴格杜絕任何未來資料或同日洩漏。"""

    def __init__(self) -> None:
        self.horse_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        # jockey / trainer / combo counts: [top3_hits, wins, starts]
        self.jockey_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.trainer_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # 近期衰減動能（decay=0.985/場，捕捉近 60–90 日熱冷狀態）: [decayed_top3, decayed_n]
        self.jockey_recent: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.trainer_recent: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.combo_stats: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # (venue, track, dist) -> [sum, sum_sq, n]
        self.time_par: dict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.last400_par: dict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # 階層貝葉斯檔位偏差統計: key -> [top3_excess_sum, n]
        self.draw_l3: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.draw_l2: dict[tuple[str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.draw_l1: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        # 輔助表（全部為賽前已知靜態欄位，或嚴格以 < target_date 查閱）
        self.vet_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.trials_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.profile_by_horse: dict[str, dict[str, Any]] = {}
        self.rating_by_horse_date: dict[tuple[str, str], int] = {}
        self.gear_by_horse_date: dict[tuple[str, str], str] = {}
        self.last_ingested_date: str = ""

    def load_auxiliary(
        self,
        profiles: list[dict[str, Any]] | None = None,
        horse_runs_aux: list[dict[str, Any]] | None = None,
        vet_records: list[dict[str, Any]] | None = None,
        barrier_trials: list[dict[str, Any]] | None = None,
    ) -> None:
        """載入馬匹檔案、當場評分／配備對照（排位日已知）、獸醫紀錄及試閘（嚴格 < target_date）。"""
        for p in profiles or []:
            hid = p.get("horse_id")
            if hid:
                self.profile_by_horse[hid] = p
        for hr in horse_runs_aux or []:
            hid, rd = hr.get("horse_id"), hr.get("race_date")
            if not hid or not rd:
                continue
            rdk = str(rd)[:10]
            if hr.get("rating") is not None:
                self.rating_by_horse_date[(hid, rdk)] = int(hr["rating"])
            g = _norm_gear(hr.get("gear"))
            if g:
                self.gear_by_horse_date[(hid, rdk)] = g
        for v in vet_records or []:
            hid = v.get("horse_id")
            if hid and v.get("vet_date"):
                self.vet_by_horse[hid].append(v)
        for t in barrier_trials or []:
            hid = t.get("horse_id")
            if hid and t.get("trial_date"):
                self.trials_by_horse[hid].append(t)

    def jockey_skill_score(self, jockey_key: str) -> float:
        """單一平滑騎師戰力指標（合併入圍率與勝率消除共線性，0 代表平均）。"""
        if not jockey_key:
            return 0.0
        jt3, jw, jn = self.jockey_stats[jockey_key]
        t3_s = (jt3 + 45.0 * 0.25) / (jn + 45.0) - 0.25
        w_s = (jw + 55.0 * 0.085) / (jn + 55.0) - 0.085
        return 0.65 * t3_s + 0.35 * (w_s * 2.8)

    def _draw_bias(self, venue: str, track: str, course: str, d_bkt: str, dr_bkt: str) -> float:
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

    def _vet_features(self, horse_id: str | None, race_date: str) -> tuple[float, float, float, list[str]]:
        """回傳 (recent_serious_flag, vet_30d_flag, vet_log_cnt, notes)。"""
        if not horse_id:
            return 0.0, 0.0, 0.0, []
        recs = [v for v in self.vet_by_horse.get(horse_id, ()) if str(v.get("vet_date", "")) < race_date]
        if not recs:
            return 0.0, 0.0, 0.0, []
        rd = _d(race_date)
        recent_serious = 0.0
        vet_30d = 0.0
        notes: list[str] = []
        for v in recs:
            vd = _d(v["vet_date"])
            days = (rd - vd).days
            det = str(v.get("details") or "")
            passed = v.get("passed_date")
            unpassed = (not passed) or (str(passed)[:10] >= race_date)
            is_serious = bool(SERIOUS_VET_RE.search(det))
            if days <= 30:
                vet_30d = 1.0
            if (days <= 180 and is_serious) or (days <= 90 and unpassed):
                recent_serious = 1.0
                notes.append(f"{v['vet_date']}: {det[:60]}")
        return recent_serious, vet_30d, math.log1p(len(recs)), notes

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
                rp = t.get("running_pos") or []
                if lbw is None and rp and int(rp[-1]) == 1:
                    lbw = 0.0
                elif lbw is None and str(t.get("result") or "").strip() in ("1", "01"):
                    lbw = 0.0
                sc = math.exp(-(float(lbw) if lbw is not None and float(lbw) >= 0 else 4.0) / 3.5)
                best = max(best, sc - 0.45)
        return best

    def _estimate_age_and_import(self, hid: str | None, rn: dict[str, Any], rd_obj: date) -> tuple[float | None, float]:
        prof = self.profile_by_horse.get(hid or "") or {}
        imp_type = str(rn.get("import_type") or prof.get("import_type") or "").upper()
        is_pp = 1.0 if imp_type == "PP" else 0.0
        if rn.get("age") is not None:
            return float(rn["age"]), is_pp
        imp_date_s = prof.get("import_date")
        if imp_date_s:
            try:
                yrs = (rd_obj - _d(imp_date_s)).days / 365.25
                base = 3.7 if imp_type == "PP" else 3.0
                return max(2.5, min(11.0, base + yrs)), is_pp
            except ValueError:
                pass
        # 後備：從 horse_id（例 HK_2023_J123）推算進口年份，把馬齡覆蓋率由 38% 提升至 ~99%
        if hid:
            m = re.match(r"HK_(\d{4})_", str(hid))
            if m:
                imp_yr = int(m.group(1))
                yrs = (rd_obj - date(imp_yr, 7, 1)).days / 365.25
                base = 3.7 if imp_type == "PP" else 3.0
                return max(2.5, min(11.0, base + yrs)), is_pp
        return None, is_pp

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
        """為單場賽事所有出賽馬建構 v2.0 純實力特徵矩陣與步速形勢圖（嚴格零賠率）。"""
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
        is_st_1000 = venue == "ST" and track == "TURF" and distance == 1000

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

            # 班次校正輸馬位表現（去共線正交拆解）＋ 擊敗對手比例
            c_lbw_vals = [r["class_adj_lbw"] for r in prior[-8:]]
            pct_b_vals = [r["pct_beaten"] for r in prior[-8:] if r.get("pct_beaten") is not None]
            top3_flags = [1.0 if r["is_top3"] else 0.0 for r in prior[-10:]]
            win_flags = [1.0 if r["is_win"] else 0.0 for r in prior[-10:]]
            adj_sf_vals = [r["adj_speed_fig"] for r in prior[-6:] if r.get("adj_speed_fig") is not None]
            adj_l400_vals = [r["adj_last400_z"] for r in prior[-6:] if r.get("adj_last400_z") is not None]

            ewm_class_lbw = _ewm(c_lbw_vals, decay=0.72, prior=0.38, prior_w=2.0)
            last_class_lbw = c_lbw_vals[-1] if c_lbw_vals else 0.38
            last_form_delta = max(-0.8, min(0.8, last_class_lbw - ewm_class_lbw)) if c_lbw_vals else 0.0
            best3_class_lbw = max(c_lbw_vals[-3:]) if c_lbw_vals else 0.38
            ewm_pct_beaten = _ewm(pct_b_vals, decay=0.72, prior=0.45, prior_w=2.0)

            ewm_top3 = _ewm(top3_flags, decay=0.78, prior=0.25, prior_w=3.0)
            ewm_win = _ewm(win_flags, decay=0.78, prior=0.085, prior_w=4.0)
            adj_speed_fig_ewm = _ewm(adj_sf_vals, decay=0.72, prior=0.0, prior_w=2.0)
            last_adj_speed_fig = adj_sf_vals[-1] if adj_sf_vals else 0.0
            adj_last400_z = _ewm(adj_l400_vals, decay=0.72, prior=0.0, prior_w=2.0)

            es, st = styles[idx]
            if st in ("LEADER", "ON_PACE"):
                if n_leaders <= 1 and pace_pressure < 0.32:
                    pace_fit = 0.75 if st == "LEADER" else 0.35
                elif n_leaders >= 3 or pace_pressure >= 0.45:
                    pace_fit = -0.65 if st == "LEADER" else -0.20
                else:
                    pace_fit = 0.10
            elif st == "CLOSER":
                if n_leaders >= 3 or pace_pressure >= 0.45:
                    pace_fit = 0.55 + 0.20 * max(0.0, adj_last400_z)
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

            # 非線性檔位交互（修正沙田 1000m 直路外檔優勢！）
            draw = rn.get("draw")
            dr_bkt = draw_bucket(draw, n_starters)
            draw_bias = self._draw_bias(venue, track, course, d_bkt, dr_bkt)
            raw_draw_norm = ((draw - 1) / max(1, n_starters - 1)) if (draw and draw > 0) else 0.5
            st_1000_outer_draw = raw_draw_norm if is_st_1000 else 0.0
            turn_draw_norm = 0.0 if is_st_1000 else raw_draw_norm
            hv_outer_draw_penalty = (max(0.0, (draw - 8) / 4.0) if (venue == "HV" and draw) else 0.0)
            outer_draw_x_front = turn_draw_norm * max(0.0, es - 0.50)

            # 負磅、班次升降、對手強度、評分減分空間
            wt = rn.get("actual_wt") or rn.get("handicap_wt")
            wt_f = float(wt) if wt is not None else mean_wt
            wt_rel = (wt_f - mean_wt) / 10.0
            wt_delta = ((wt_f - prior[-1]["wt"]) / 10.0) if (prior and prior[-1].get("wt")) else 0.0
            class_delta = (prior[-1]["class_num"] - cls_num) if prior else 0.0

            opp_rtgs = [r["race_avg_rating"] for r in prior[-3:] if r.get("race_avg_rating") is not None]
            opp_rating_diff = (
                max(-2.5, min(2.5, (_safe_mean(opp_rtgs) - mean_rtg) / 10.0))
                if (opp_rtgs and rtgs)
                else 0.0
            )

            rtg = rn.get("rating")
            if rtg is None and hid:
                rtg = self.rating_by_horse_date.get((hid, race_date))
            rating_rel = ((float(rtg) - mean_rtg) / 10.0) if (rtg is not None and rtgs) else 0.0
            prev_rtg = prior[-1].get("rating") if prior else None
            rating_delta_last = max(-2.0, min(2.0, (float(rtg) - float(prev_rtg)) / 10.0)) if (rtg is not None and prev_rtg is not None) else 0.0

            win_rtgs = [r["rating"] for r in prior if r["is_win"] and r.get("rating") is not None]
            top3_rtgs = [r["rating"] for r in prior if r["is_top3"] and r.get("rating") is not None]
            rating_vs_last_win = (
                max(-2.5, min(2.5, (float(rtg) - float(win_rtgs[-1])) / 10.0))
                if (rtg is not None and win_rtgs)
                else 0.0
            )
            rating_vs_best_top3 = (
                max(-2.5, min(2.5, (float(rtg) - float(max(top3_rtgs))) / 10.0))
                if (rtg is not None and top3_rtgs)
                else 0.0
            )

            # 賽前體重變化
            hwt = rn.get("declared_horse_wt")
            prev_hwt = prior[-1].get("declared_horse_wt") if prior else None
            horse_wt_delta = (
                max(-1.5, min(1.5, (float(hwt) - float(prev_hwt)) / 20.0))
                if (hwt and prev_hwt and float(hwt) > 700 and float(prev_hwt) > 700)
                else 0.0
            )

            # 配備首次變動（排位日已知）
            cur_gear = _norm_gear(rn.get("gear")) or (self.gear_by_horse_date.get((hid, race_date), "") if hid else "")
            prev_gear = prior[-1].get("gear", "") if prior else ""
            first_time_blinkers = 1.0 if (cur_gear and FIRST_BLINKER_RE.search(cur_gear)) else 0.0
            gear_change_flag = (
                1.0
                if (cur_gear and (ANY_GEAR_ADD_RE.search(cur_gear) or (prior and cur_gear != prev_gear)))
                else 0.0
            )

            # 出賽間隔＋馬齡＋進口類別
            layoff_days: int | None = None
            if prior:
                layoff_days = (rd_obj - _d(prior[-1]["race_date"])).days
            elif rn.get("days_since_last") is not None:
                layoff_days = int(rn["days_since_last"])
            days_log = math.log1p(max(0, min(365, layoff_days))) if layoff_days is not None else 3.3
            layoff_sweet = 1.0 if (layoff_days is not None and 14 <= layoff_days <= 42) else 0.0
            layoff_long = 1.0 if (layoff_days is not None and layoff_days >= 90) else 0.0
            quick_backup = 1.0 if (layoff_days is not None and layoff_days <= 10) else 0.0

            est_age, is_pp_import = self._estimate_age_and_import(hid, rn, rd_obj)
            age_peak = 1.0 if (est_age is not None and 3.5 <= est_age <= 5.5) else 0.0
            age_decline = max(0.0, min(1.5, (est_age - 6.0) / 3.0)) if (est_age is not None and est_age > 6.0) else 0.0

            # 騎練貝葉斯收縮（長期戰力＋近期 60–90 日動能）
            jid = str(rn.get("jockey_id") or rn.get("jockey") or "").strip()
            tid = str(rn.get("trainer_id") or rn.get("trainer") or "").strip()
            jockey_skill = self.jockey_skill_score(jid)
            prev_jid = prior[-1].get("jockey_key", "") if prior else ""
            jockey_upgrade_delta = (jockey_skill - self.jockey_skill_score(prev_jid)) if prev_jid else 0.0

            jr_t3, jr_n = self.jockey_recent[jid] if jid else (0.0, 0.0)
            jockey_recent_form = (jr_t3 + 25.0 * (0.25 + jockey_skill)) / (jr_n + 25.0) - (0.25 + jockey_skill)

            tt3, _, tn = self.trainer_stats[tid] if tid else (0.0, 0.0, 0.0)
            trainer_top3 = (tt3 + 50.0 * 0.25) / (tn + 50.0) - 0.25
            tr_t3, tr_n = self.trainer_recent[tid] if tid else (0.0, 0.0)
            trainer_recent_form = (tr_t3 + 25.0 * (0.25 + trainer_top3)) / (tr_n + 25.0) - (0.25 + trainer_top3)

            ct3, _, cn = self.combo_stats[(jid, tid)] if (jid and tid) else (0.0, 0.0, 0.0)
            combo_prior = 0.25 + 0.5 * (jockey_skill + trainer_top3)
            combo_top3 = (ct3 + 20.0 * combo_prior) / (cn + 20.0) - 0.25

            # 試閘與獸醫紅旗（嚴格 < race_date）
            trial_sc = self._trial_score(hid, race_date)
            vet_recent, vet_30d, vet_log, vet_notes = self._vet_features(hid, race_date)
            last_lbw_raw = prior[-1].get("lbw") if prior else None

            feats = {
                "runs_log": math.log1p(n_prior),
                "is_debut": is_debut,
                "is_low_exp": is_low_exp,
                "ewm_class_lbw": ewm_class_lbw,
                "last_form_delta": last_form_delta,
                "best3_class_lbw": best3_class_lbw,
                "ewm_pct_beaten": ewm_pct_beaten,
                "ewm_top3_rate": ewm_top3,
                "ewm_win_rate": ewm_win,
                "adj_speed_fig_ewm": adj_speed_fig_ewm,
                "last_adj_speed_fig": last_adj_speed_fig,
                "adj_last400_z": adj_last400_z,
                "early_speed_idx": es,
                "pace_fit": pace_fit,
                "dist_fit": dist_fit,
                "venue_track_fit": venue_track_fit,
                "going_fit": going_fit,
                "dist_delta": dist_delta,
                "draw_bias_top3": draw_bias,
                "turn_draw_norm": turn_draw_norm,
                "st_1000_outer_draw": st_1000_outer_draw,
                "hv_outer_draw_penalty": hv_outer_draw_penalty,
                "outer_draw_x_front": outer_draw_x_front,
                "wt_rel": wt_rel,
                "wt_delta": wt_delta,
                "class_delta": class_delta,
                "opp_rating_diff": opp_rating_diff,
                "rating_rel": rating_rel,
                "rating_delta_last": rating_delta_last,
                "rating_vs_last_win": rating_vs_last_win,
                "rating_vs_best_top3": rating_vs_best_top3,
                "horse_wt_delta": horse_wt_delta,
                "first_time_blinkers": first_time_blinkers,
                "gear_change_flag": gear_change_flag,
                "days_log": days_log,
                "layoff_sweet": layoff_sweet,
                "layoff_long": layoff_long,
                "quick_backup": quick_backup,
                "age_peak": age_peak,
                "age_decline": age_decline,
                "is_pp_import": is_pp_import,
                "jockey_skill": jockey_skill,
                "jockey_recent_form": jockey_recent_form,
                "jockey_upgrade_delta": jockey_upgrade_delta,
                "trainer_top3": trainer_top3,
                "trainer_recent_form": trainer_recent_form,
                "combo_top3": combo_top3,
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
                    "jockey_id": jid,
                    "jockey_skill": round(jockey_skill, 4),
                    "trainer": rn.get("trainer"),
                    "rating": rtg,
                    "gear": cur_gear or None,
                    "n_prior_runs": n_prior,
                    "run_style": st,
                    "layoff_days": layoff_days,
                    "last_lbw": last_lbw_raw,
                    "vet_30d": vet_30d,
                    "vet_notes": vet_notes,
                    "features": feats,
                    "x": [feats[k] for k in FEATURE_NAMES],
                }
            )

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
        """把已完賽嘅某一個賽日併入歷史索引（含 Daily Track Variant 校正；必須於當日特徵抽取後呼叫）。"""
        day_date = ""
        # 第一步：計當日各 (venue, track) 嘅 Daily Track Variant（每秒/200m 快慢地偏差與末段400m偏差）
        vt_time_devs: dict[tuple[str, str], list[float]] = defaultdict(list)
        vt_l400_devs: dict[tuple[str, str], list[float]] = defaultdict(list)
        for race in races:
            rno = int(race["race_no"])
            rns = runners_by_race.get(rno, [])
            top4 = [r for r in rns if r.get("place") is not None and int(r["place"]) <= 4]
            if not top4:
                continue
            venue = str(race.get("venue") or "ST").upper()
            track = str(race.get("track") or "TURF").upper()
            distance = int(race.get("distance") or 1200)
            t_par = self._par_stats(self.time_par, (venue, track, distance))
            l4_par = self._par_stats(self.last400_par, (venue, track, distance))
            if t_par:
                fts = [float(r["finish_time"]) for r in top4 if r.get("finish_time") and float(r["finish_time"]) > 30]
                if fts:
                    # 正數代表當日偏慢、負數代表當日偏快
                    vt_time_devs[(venue, track)].append((_safe_mean(fts) - t_par[0]) / max(1.0, distance / 200.0))
            if l4_par:
                l4s = []
                for r in top4:
                    st = r.get("sec_time") or []
                    if st and st[-1] and 18.0 <= float(st[-1]) <= 32.0:
                        l4s.append(float(st[-1]))
                if l4s:
                    vt_l400_devs[(venue, track)].append(_safe_mean(l4s) - l4_par[0])

        day_time_var = {k: median(v) for k, v in vt_time_devs.items() if len(v) >= 2}
        day_l400_var = {k: median(v) for k, v in vt_l400_devs.items() if len(v) >= 2}

        # 第二步：逐場入庫並更新歷史基準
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
            t_var = day_time_var.get((venue, track), 0.0) * (distance / 200.0)
            l4_var = day_l400_var.get((venue, track), 0.0)

            fin_rtgs: list[float] = []
            for rn in finishers:
                r0 = rn.get("rating")
                if r0 is None and rn.get("horse_id"):
                    r0 = self.rating_by_horse_date.get((rn["horse_id"], rd))
                if r0 is not None:
                    fin_rtgs.append(float(r0))
            race_avg_rtg = _safe_mean(fin_rtgs) if fin_rtgs else None

            for rn in finishers:
                hid = rn.get("horse_id")
                plc = int(rn["place"])
                is_win = plc == 1
                is_top3 = plc <= place_spots
                lbw_sc = _lbw_to_score(rn.get("lbw"), plc, n_fin)
                pct_beaten = max(0.0, min(1.0, (n_fin - plc) / max(1, n_fin - 1)))
                # 班次校正表現分（高班賽事嘅近距離落敗高於低班）
                class_adj_lbw = lbw_sc + 0.06 * (4.0 - cls_num)

                ft = rn.get("finish_time")
                adj_speed_fig = None
                if ft and ft > 30 and t_par:
                    adj_par = t_par[0] + t_var
                    adj_speed_fig = max(-4.0, min(4.0, (adj_par - float(ft)) / max(0.3, t_par[1])))

                sec_t = rn.get("sec_time") or []
                l400 = float(sec_t[-1]) if (sec_t and sec_t[-1] and 18.0 <= float(sec_t[-1]) <= 32.0) else None
                adj_last400_z = None
                if l400 is not None and l4_par:
                    adj_l4_par = l4_par[0] + l4_var
                    adj_last400_z = max(-4.0, min(4.0, (adj_l4_par - l400) / max(0.2, l4_par[1])))

                rp = rn.get("sec_pos") or rn.get("running_pos") or []
                early_speed = None
                if rp and n_fin > 1:
                    early_speed = max(0.0, min(1.0, 1.0 - (int(rp[0]) - 1) / (n_fin - 1)))

                jid = str(rn.get("jockey_id") or rn.get("jockey") or "").strip()
                tid = str(rn.get("trainer_id") or rn.get("trainer") or "").strip()
                rtg = rn.get("rating")
                if rtg is None and hid:
                    rtg = self.rating_by_horse_date.get((hid, rd))
                gear = _norm_gear(rn.get("gear")) or (self.gear_by_horse_date.get((hid, rd), "") if hid else "")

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
                            "declared_horse_wt": rn.get("declared_horse_wt"),
                            "rating": rtg,
                            "race_avg_rating": race_avg_rtg,
                            "gear": gear,
                            "jockey_key": jid,
                            "place": plc,
                            "lbw": rn.get("lbw"),
                            "is_win": is_win,
                            "is_top3": is_top3,
                            "lbw_score": lbw_sc,
                            "pct_beaten": pct_beaten,
                            "class_adj_lbw": class_adj_lbw,
                            "adj_speed_fig": adj_speed_fig,
                            "adj_last400_z": adj_last400_z,
                            "last400_z": adj_last400_z,  # 保持向下相容（供 raw_packet 讀取）
                            "early_speed": early_speed,
                        }
                    )

                if jid:
                    s = self.jockey_stats[jid]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0
                    jr = self.jockey_recent[jid]
                    jr[0] = jr[0] * 0.985 + (1.0 if is_top3 else 0.0)
                    jr[1] = jr[1] * 0.985 + 1.0
                if tid:
                    s = self.trainer_stats[tid]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0
                    tr = self.trainer_recent[tid]
                    tr[0] = tr[0] * 0.985 + (1.0 if is_top3 else 0.0)
                    tr[1] = tr[1] * 0.985 + 1.0
                if jid and tid:
                    s = self.combo_stats[(jid, tid)]
                    s[0] += 1.0 if is_top3 else 0.0
                    s[1] += 1.0 if is_win else 0.0
                    s[2] += 1.0

                dr_bkt = draw_bucket(rn.get("draw"), n_fin)
                excess = (1.0 if is_top3 else 0.0) - base_top3
                for tbl, key in (
                    (self.draw_l1, (venue, track, dr_bkt)),
                    (self.draw_l2, (venue, track, d_bkt, dr_bkt)),
                    (self.draw_l3, (venue, track, course, d_bkt, dr_bkt)),
                ):
                    tbl[key][0] += excess
                    tbl[key][1] += 1.0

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
