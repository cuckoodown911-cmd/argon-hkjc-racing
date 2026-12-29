"""後置市場融合決策層、反 Winner's Curse 選馬紀律、分層結構排雷與臨場硬紅線 v2.0。

v2.0 升級（對應大腦審閱 P0 / P2 / P3 清單）：
1. 廢除「用純模型 EV 排序揀最高 EV（Winner's Curse 放大器）」，改為使用 Bill Benter 兩階段後置融合機率
   `p_blend` 計算 `EV_blend`，並加設 **EV 上限帽**（`min_ev <= EV_blend <= max_ev`），優先揀高可防守機率注項。
2. 重設「焦點熱門排雷區」：完全移除 `model_p < market_p`（避免誤捕 2 倍超級大熱），只用純結構性負面因子
   （非直路外檔、升班重磅、30 日內／嚴重獸醫、久休／大敗、步速燒胎、騎師降級），並按 `1.5–2.8` 與 `2.8–4.5` 兩層獨立檢驗。
3. 收緊 `FINAL_GUARD` 臨場 `CANCEL` 硬紅線：臨場漂冷 `>= +30%`、騎師降級 `<= -0.08`、退賽、易配、軟爛地、獸醫紅旗。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hkjc_racing.model import apply_benter_blend_to_pred


@dataclass
class StrategyConfig:
    """v2.0 實戰選馬與排雷門檻（所有數值須經 Walk-Forward 0 回扣盲測核實）。"""

    # 場次風險過濾（冷啟動／新馬過多）
    max_low_exp_ratio: float = 0.45
    min_pick_prior_runs: int = 2
    skip_griffin: bool = True

    # 獨贏（Win）：高勝率底線 ＋ 適度正 EV_blend 區間（加設上限帽防 Winner's Curse）
    win_min_prob: float = 0.18
    win_max_odds: float = 10.0
    win_min_ev: float = 0.03
    win_max_ev: float = 0.22

    # 位置（Place）：高可防守入圍率 ＋ 適度正 EV_blend 區間
    place_min_prob: float = 0.45
    place_max_odds: float = 4.5
    place_min_ev: float = 0.03
    place_max_ev: float = 0.22

    # 位置Q（QPL）：模型＋融合前列組合 ＋ 適度正 EV_blend 區間
    qpl_min_prob: float = 0.24
    qpl_max_odds: float = 10.0
    qpl_min_ev: float = 0.04
    qpl_max_ev: float = 0.28

    # 焦點熱門排雷範圍（只查 1.5–4.5 倍熱門，按 1.5–2.8 / 2.8–4.5 分層驗證）
    fav_min_odds: float = 1.5
    fav_max_odds: float = 4.5
    trap_min_struct_flags: int = 2

    # 臨場紅線（FINAL_GUARD 觸發 CANCEL）
    max_adverse_drift_pct: float = 0.30  # 較前期鎖定漂冷 >= +30%（聰明錢棄馬警告）
    min_final_guard_ev: float = -0.05  # 臨場縮水跌穿公平價致 EV < -5%（拒絕硬食縮水負 EV 單）
    max_jockey_downgrade: float = -0.08  # 臨時易配騎師戰力大幅降級
    bad_goings: tuple[str, ...] = ("SOFT", "HEAVY", "YIELDING TO SOFT")


def market_implied_probs(win_odds_by_no: dict[int, float]) -> dict[int, float]:
    """把獨贏賠率去抽水（正規化）成市場隱含勝率，只作後置融合與分層參考。"""
    inv = {no: 1.0 / o for no, o in win_odds_by_no.items() if o and o > 1.0}
    tot = sum(inv.values())
    if tot <= 0:
        return {}
    return {no: v / tot for no, v in inv.items()}


def odds_tier(win_odds: float) -> str:
    if win_odds < 2.8:
        return "1.5-2.8"
    return "2.8-4.5"


def detect_favourite_traps(
    pred: dict[str, Any],
    win_odds_by_no: dict[int, float],
    cfg: StrategyConfig = StrategyConfig(),
) -> list[dict[str, Any]]:
    """v2.0 純結構焦點熱門排雷區（完全移除 model_p < market_p，防誤捕超級大熱）。"""
    if not win_odds_by_no:
        return []
    mkt_probs = market_implied_probs(win_odds_by_no)
    by_no = {int(r["horse_no"]): r for r in pred["runners"] if r.get("horse_no") is not None}
    ranked_favs = sorted(
        [(o, no) for no, o in win_odds_by_no.items() if o and cfg.fav_min_odds <= o <= cfg.fav_max_odds and no in by_no],
        key=lambda t: t[0],
    )[:2]

    venue = str(pred.get("venue") or "").upper()
    track = str(pred.get("track") or "").upper()
    dist = int(pred.get("distance") or 1200)
    is_st_1000 = venue == "ST" and track == "TURF" and dist == 1000
    pace = pred["pace_map"]

    traps: list[dict[str, Any]] = []
    for rank_i, (odds, no) in enumerate(ranked_favs, start=1):
        r = by_no[no]
        f = r["features"]
        struct_flags: list[str] = []

        # 1. 非直路外檔劣勢（絕不誤罰沙田 1000m 直路外檔！）
        draw = int(r["draw"] or 0)
        if not is_st_1000 and (
            (venue == "HV" and draw >= 10)
            or (venue == "ST" and draw >= 12)
            or f.get("draw_bias_top3", 0.0) <= -0.04
        ):
            struct_flags.append(f"非直路外檔不利（{draw} 檔，歷史偏差 {f.get('draw_bias_top3', 0.0):+.1%}）")

        # 2. 升班加磅
        if f.get("class_delta", 0.0) >= 0.8 and (f.get("wt_rel", 0.0) >= 0.30 or f.get("wt_delta", 0.0) >= 0.40):
            struct_flags.append(f"升班負重（{r['actual_wt']:.0f} 磅）")

        # 3. 30 日內或嚴重獸醫紅旗
        if r.get("vet_30d", 0.0) >= 1.0 or f.get("vet_flag_recent", 0.0) >= 1.0:
            struct_flags.append("近期獸醫紀錄紅旗")

        # 4. 久休復出或上仗大敗（≥6 馬位）
        last_lbw = r.get("last_lbw")
        if f.get("layoff_long", 0.0) >= 1.0:
            struct_flags.append(f"久休復出（距上仗 {r.get('layoff_days')} 日）")
        elif last_lbw is not None and float(last_lbw) >= 6.0:
            struct_flags.append(f"上仗大敗（輸 {float(last_lbw):.1f} 馬位）")

        # 5. 步速嚴重不利（前領多馬搶放燒胎／慢步速極深後上）
        if f.get("pace_fit", 0.0) <= -0.45:
            struct_flags.append(f"步速形勢不利（{r['run_style']} 遇 {pace['label']}）")

        # 6. 騎師明顯降級
        if f.get("jockey_upgrade_delta", 0.0) <= -0.06:
            struct_flags.append("易配騎師戰力明顯降級")

        # 7. 晨操異常停操紅旗（賽前 10 日內零快跳）
        if r.get("tw_stop_work_flag", 0.0) >= 1.0:
            struct_flags.append("賽前 10 日內晨操零快跳（停操紅旗）")

        if len(struct_flags) >= cfg.trap_min_struct_flags:
            traps.append(
                {
                    "horse_no": no,
                    "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                    "horse_name_en": r.get("horse_name"),
                    "market_rank": rank_i,
                    "odds_tier": odds_tier(odds),
                    "market_win_odds": round(odds, 2),
                    "market_implied_prob": round(mkt_probs.get(no, 0.0), 4),
                    "model_win_prob": r["p_win"],
                    "model_place_prob": r["p_place"],
                    "flags": struct_flags,
                }
            )
    return traps


def evaluate_race_picks(
    pred: dict[str, Any],
    win_odds_by_no: dict[int, float] | None = None,
    place_odds_by_no: dict[int, float] | None = None,
    qpl_odds_by_pair: dict[str, float] | None = None,
    cfg: StrategyConfig = StrategyConfig(),
    blend_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按 v2.0 紀律評估單場賽事：後置 Benter 融合 ＋ EV 上限帽 ＋ 純結構排雷。"""
    win_odds = win_odds_by_no or {}
    place_odds = place_odds_by_no or {}
    qpl_odds = qpl_odds_by_pair or {}

    mkt_probs = market_implied_probs(win_odds)
    bp = blend_params or {}
    blend = apply_benter_blend_to_pred(
        pred,
        mkt_probs,
        alpha=float(bp.get("alpha", 0.25)),
        beta=float(bp.get("beta", 0.90)),
        blend_place_gammas=bp.get("blend_place_gammas") or {"small": 0.85, "mid": 0.85, "large": 0.85},
        blend_place_cal=bp.get("blend_place_cal"),
    )
    has_blend = bool(blend["has_blend"])
    blend_by_no = blend["runners"]
    blend_qpl = blend["qpl_probs"]

    traps = detect_favourite_traps(pred, win_odds, cfg)
    skip_reasons: list[str] = []

    cls_s = str(pred.get("race_class") or "").upper()
    if cfg.skip_griffin and "GRIFFIN" in cls_s:
        skip_reasons.append("新馬賽（Griffin）樣本不足")
    if pred["low_exp_ratio"] > cfg.max_low_exp_ratio:
        skip_reasons.append(f"全場超過 {pred['low_exp_ratio']:.0%} 為初出／少於兩仗馬（冷啟動風險高）")
    if any(g in str(pred.get("going") or "").upper() for g in cfg.bad_goings):
        skip_reasons.append(f"場地掛牌屬極端軟爛地（{pred.get('going')}）")

    # 輔助取值：有融合機率時用 p_blend 作決策；展示時同時保留純模型 p_win / p_place
    def _pw(r: dict[str, Any]) -> float:
        no = r.get("horse_no")
        if has_blend and no is not None and int(no) in blend_by_no:
            return blend_by_no[int(no)]["p_blend_win"]
        return r["p_win"]

    def _pp(r: dict[str, Any]) -> float:
        no = r.get("horse_no")
        if has_blend and no is not None and int(no) in blend_by_no:
            return blend_by_no[int(no)]["p_blend_place"]
        return r["p_place"]

    ranked_pure = sorted(pred["runners"], key=lambda r: (-r["p_win"], -r["p_place"]))
    ranked_dec_w = sorted(pred["runners"], key=lambda r: (-_pw(r), -r["p_win"]))
    ranked_dec_p = sorted(pred["runners"], key=lambda r: (-_pp(r), -r["p_place"]))

    picks: list[dict[str, Any]] = []

    if not skip_reasons and has_blend:
        # 1. 位置（Place）優先：高可防守入圍率 ＋ 適度正 EV_blend（帶上限帽）
        for r in ranked_dec_p[:3]:
            no = r["horse_no"]
            if no is None or r["n_prior_runs"] < cfg.min_pick_prior_runs:
                continue
            if r["features"].get("vet_flag_recent", 0.0) >= 1.0 or r.get("vet_30d", 0.0) >= 1.0:
                continue
            po = place_odds.get(int(no))
            pp = _pp(r)
            if po and po <= cfg.place_max_odds and pp >= cfg.place_min_prob:
                ev = pp * po - 1.0
                if cfg.place_min_ev <= ev <= cfg.place_max_ev:
                    picks.append(
                        {
                            "bet_type": "PLACE",
                            "selection": str(no),
                            "horse_no": int(no),
                            "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                            "jockey": r.get("jockey"),
                            "jockey_skill": r.get("jockey_skill", 0.0),
                            "model_prob": round(pp, 5),
                            "pure_model_prob": r["p_place"],
                            "fair_odds": round(1.0 / max(1e-4, pp), 2),
                            "market_odds": round(po, 2),
                            "ev": round(ev, 4),
                            "reasons": _build_reasons(r, pred),
                        }
                    )
                    break

        # 2. 位置Q（QPL）：融合前列 3 匹之間組合 ＋ 適度 EV 上限帽
        top3 = [
            r
            for r in ranked_dec_p[:3]
            if r.get("horse_no") is not None
            and r["n_prior_runs"] >= cfg.min_pick_prior_runs
            and r["features"].get("vet_flag_recent", 0.0) < 1.0
            and r.get("vet_30d", 0.0) < 1.0
        ]
        best_qpl = None
        for i in range(len(top3)):
            for j in range(i + 1, len(top3)):
                a, b = int(top3[i]["horse_no"]), int(top3[j]["horse_no"])
                key = f"{min(a, b)},{max(a, b)}"
                pr = blend_qpl.get(key, 0.0)
                qo = qpl_odds.get(key)
                if qo and qo <= cfg.qpl_max_odds and pr >= cfg.qpl_min_prob:
                    ev = pr * qo - 1.0
                    if cfg.qpl_min_ev <= ev <= cfg.qpl_max_ev:
                        if best_qpl is None or pr > best_qpl["model_prob"]:
                            n_a = top3[i].get("horse_name_ch") or top3[i].get("horse_name")
                            n_b = top3[j].get("horse_name_ch") or top3[j].get("horse_name")
                            best_qpl = {
                                "bet_type": "QPL",
                                "selection": key,
                                "horse_no": [min(a, b), max(a, b)],
                                "horse_name": f"{n_a} + {n_b}",
                                "jockey": f"{top3[i].get('jockey','')} / {top3[j].get('jockey','')}",
                                "jockey_skill": round(0.5 * (top3[i].get("jockey_skill", 0.0) + top3[j].get("jockey_skill", 0.0)), 4),
                                "model_prob": round(pr, 5),
                                "pure_model_prob": pred["qpl_probs"].get(key, 0.0),
                                "fair_odds": round(1.0 / max(1e-4, pr), 2),
                                "market_odds": round(qo, 2),
                                "ev": round(ev, 4),
                                "reasons": [f"融合前列實力組合，位置Q 機率 {pr:.1%}（EV 位於安全區間）"],
                            }
        if best_qpl:
            picks.append(best_qpl)

        # 3. 獨贏（Win）：高勝率底線 ＋ 適度正 EV_blend（帶上限帽）
        for r in ranked_dec_w[:2]:
            no = r["horse_no"]
            if no is None or r["n_prior_runs"] < cfg.min_pick_prior_runs:
                continue
            if r["features"].get("vet_flag_recent", 0.0) >= 1.0 or r.get("vet_30d", 0.0) >= 1.0:
                continue
            wo = win_odds.get(int(no))
            pw = _pw(r)
            if wo and wo <= cfg.win_max_odds and pw >= cfg.win_min_prob:
                ev = pw * wo - 1.0
                if cfg.win_min_ev <= ev <= cfg.win_max_ev:
                    picks.append(
                        {
                            "bet_type": "WIN",
                            "selection": str(no),
                            "horse_no": int(no),
                            "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                            "jockey": r.get("jockey"),
                            "jockey_skill": r.get("jockey_skill", 0.0),
                            "model_prob": round(pw, 5),
                            "pure_model_prob": r["p_win"],
                            "fair_odds": round(1.0 / max(1e-4, pw), 2),
                            "market_odds": round(wo, 2),
                            "ev": round(ev, 4),
                            "reasons": _build_reasons(r, pred),
                        }
                    )
                    break

    # 廢除「按最高 EV 排第一」！改為優先揀低波動高命中率玩法：PLACE > QPL > WIN
    primary_pick = None
    if picks:
        bt_rank = {"PLACE": 0, "QPL": 1, "WIN": 2}
        picks.sort(key=lambda p: (bt_rank.get(p["bet_type"], 9), -p["model_prob"]))
        primary_pick = picks[0]

    return {
        "race_date": pred["race_date"],
        "venue": pred["venue"],
        "race_no": pred["race_no"],
        "distance": pred["distance"],
        "track": pred["track"],
        "course": pred["course"],
        "going": pred["going"],
        "race_class": pred["race_class"],
        "n_starters": pred["n_starters"],
        "place_spots": pred["place_spots"],
        "pace_map": pred["pace_map"],
        "has_blend": has_blend,
        "skip_reasons": skip_reasons,
        "top_ranked": [
            {
                "horse_no": r["horse_no"],
                "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                "horse_name_en": r.get("horse_name"),
                "draw": r["draw"],
                "jockey": r["jockey"],
                "run_style": r["run_style"],
                "p_win": r["p_win"],
                "p_place": r["p_place"],
                "p_blend_win": blend_by_no[int(r["horse_no"])]["p_blend_win"] if (has_blend and r.get("horse_no") is not None and int(r["horse_no"]) in blend_by_no) else None,
                "p_blend_place": blend_by_no[int(r["horse_no"])]["p_blend_place"] if (has_blend and r.get("horse_no") is not None and int(r["horse_no"]) in blend_by_no) else None,
                "fair_win_odds": r["fair_win_odds"],
                "fair_place_odds": r["fair_place_odds"],
                "market_win_odds": win_odds.get(int(r["horse_no"])) if r.get("horse_no") is not None else None,
                "market_place_odds": place_odds.get(int(r["horse_no"])) if r.get("horse_no") is not None else None,
            }
            for r in ranked_pure[:4]
        ],
        "picks": picks,
        "primary_pick": primary_pick,
        "favourite_traps": traps,
    }


def _build_reasons(r: dict[str, Any], pred: dict[str, Any]) -> list[str]:
    f = r["features"]
    rs: list[str] = []
    if f.get("adj_speed_fig_ewm", 0.0) >= 0.40:
        rs.append(f"場地校正速度分突出 (+{f['adj_speed_fig_ewm']:.2f}σ)")
    if f.get("adj_last400_z", 0.0) >= 0.45:
        rs.append(f"末段 400m 標準化速度強 (+{f['adj_last400_z']:.2f}σ)")
    if f.get("jockey_upgrade_delta", 0.0) >= 0.05:
        rs.append(f"換強配騎師（{r['jockey']}）")
    if f.get("rating_vs_last_win", 0.0) <= -0.3:
        rs.append("評分已回落至上次贏馬水平以下")
    if f.get("first_time_blinkers", 0.0) >= 1.0:
        rs.append("首度加配眼罩／半罩")
    if f.get("pace_fit", 0.0) >= 0.30:
        rs.append(f"步速配合（{r['run_style']}／{pred['pace_map']['label']}）")
    if f.get("st_1000_outer_draw", 0.0) >= 0.70:
        rs.append(f"沙田直路外檔（{r['draw']} 檔）優勢")
    elif f.get("draw_bias_top3", 0.0) >= 0.025:
        rs.append(f"{r['draw']} 檔具歷史偏差優勢")
    if not rs:
        rs.append("綜合純實力與融合機率居同場前列")
    return rs[:4]


def check_red_lines(
    locked_record: dict[str, Any],
    current_pred: dict[str, Any],
    current_changes: list[dict[str, Any]],
    current_odds: dict[str, Any],
    cfg: StrategyConfig = StrategyConfig(),
) -> list[str]:
    """v2.0 臨場硬紅線安檢（任一觸發即轉 CANCEL，絕不臨場換馬）。"""
    reasons: list[str] = []
    pick = locked_record.get("primary_pick")
    if not pick:
        return reasons

    # 1. 場地掛牌突轉軟／爛地
    cur_going = str(current_pred.get("going") or "").upper()
    orig_going = str(locked_record.get("going") or "").upper()
    if cur_going != orig_going and any(g in cur_going for g in cfg.bad_goings):
        reasons.append(f"場地掛牌突變：{orig_going} → {cur_going}")

    # 2. 所選馬匹退出、獸醫異常、或臨場騎師明顯降級（<= -0.08）
    pick_nos = pick["horse_no"] if isinstance(pick["horse_no"], list) else [pick["horse_no"]]
    cur_by_no = {int(r["horse_no"]): r for r in current_pred["runners"] if r.get("horse_no") is not None}
    for pno in pick_nos:
        if pno not in cur_by_no:
            reasons.append(f"心水 {pno} 號馬已退出")
        else:
            r = cur_by_no[pno]
            if r["features"].get("vet_flag_recent", 0.0) >= 1.0 or r.get("vet_30d", 0.0) >= 1.0:
                reasons.append(f"心水 {pno} 號馬出現最新獸醫紅旗")
            if r.get("tw_stop_work_flag", 0.0) >= 1.0:
                reasons.append(f"心水 {pno} 號馬賽前 10 日內零快跳（晨操停操紅旗）")
            if len(pick_nos) == 1 and pick.get("jockey_skill") is not None:
                cur_js = float(r.get("jockey_skill", 0.0))
                orig_js = float(pick["jockey_skill"])
                if cur_js - orig_js <= cfg.max_jockey_downgrade:
                    reasons.append(f"臨時易配騎師大幅降級（{pick.get('jockey','?')} → {r.get('jockey','?')}，{cur_js - orig_js:+.2f}）")

    # 3. 官方異動清單（退出／易配）
    rno = int(current_pred["race_no"])
    scratched_count = 0
    for ch in current_changes:
        if int(ch.get("raceNo") or 0) != rno:
            continue
        desc = f"{ch.get('changeType', '')} {ch.get('details', '')}".upper()
        cno = ch.get("runnerNo")
        if any(k in desc for k in ("SCRATCH", "WITHDRAW", "退出")):
            scratched_count += 1
            if cno and int(cno) in pick_nos:
                reasons.append(f"官方公告 {cno} 號退出")
        if any(k in desc for k in ("JOCKEY", "易配")) and cno and int(cno) in pick_nos:
            reasons.append(f"官方公告 {cno} 號臨時易配（{ch.get('details', '')[:40]}）")

    if scratched_count >= 2:
        reasons.append(f"同場 {scratched_count} 匹馬退出，步速形勢改變")
    elif abs(locked_record.get("pace_map", {}).get("leaders", 0) - current_pred["pace_map"]["leaders"]) >= 2:
        reasons.append("領放馬結構出現重大變動")

    # 4. 臨場賠率大幅逆向漂冷（較前期鎖定升水 >= +30% → 聰明錢棄馬警告）
    orig_odds = float(pick.get("market_odds") or 0.0)
    cur_m_odds = None
    bt = pick["bet_type"]
    if bt == "WIN" and len(pick_nos) == 1:
        cur_m_odds = (current_odds.get("WIN") or {}).get(pick_nos[0])
    elif bt == "PLACE" and len(pick_nos) == 1:
        cur_m_odds = (current_odds.get("PLA") or {}).get(pick_nos[0])
    elif bt == "QPL":
        cur_m_odds = (current_odds.get("QPL") or {}).get(pick["selection"])

    if orig_odds > 1.0 and cur_m_odds and cur_m_odds >= orig_odds * (1.0 + cfg.max_adverse_drift_pct):
        pct = (cur_m_odds / orig_odds - 1.0) * 100.0
        reasons.append(f"臨場逆向大幅漂冷（{orig_odds:.1f} → {cur_m_odds:.1f}，+{pct:.0f}%，聰明錢棄馬警告）")

    # 5. 臨場賠率嚴重縮水跌穿公平底線（轉為顯著負 EV → 拒絕硬食縮水單）
    model_p = float(pick.get("model_prob") or 0.0)
    if model_p > 0.0 and cur_m_odds and float(cur_m_odds) > 1.0:
        cur_ev = model_p * float(cur_m_odds) - 1.0
        if cur_ev < cfg.min_final_guard_ev:
            fair_o = 1.0 / model_p
            reasons.append(
                f"臨場縮水跌穿公平底線（公平 {fair_o:.2f} → 即時 {float(cur_m_odds):.2f}，EV {cur_ev:+.1%}）"
            )

    return reasons
