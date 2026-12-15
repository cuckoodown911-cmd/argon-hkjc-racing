"""純實力模型後嘅市場對照、選馬紀律（零無謂風險）與焦點熱門排雷區。

嚴格分層：
- 馬會賠率（WIN / PLA / QPL）只允許喺本模組（模型輸出機率之後嘅最後一步）出現，
  用作計算期望值（EV）、飛數走勢對比，同埋識別「過熱大熱門陷阱（排雷）」。
- 寧缺勿濫：拒絕為紙面 EV 追極低勝率大冷門，並對新馬過多／冷啟動不確定場次自動避戰。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class StrategyConfig:
    """實戰選馬與排雷門檻（所有數值須經 Phase 3 Walk-Forward 盲測核實）。"""

    # 場次風險過濾（冷啟動／新馬過多）
    max_low_exp_ratio: float = 0.45
    min_pick_prior_runs: int = 2
    skip_griffin: bool = True

    # 獨贏（Win）：可防守勝率＋正 EV，唔博極低勝率冷門
    win_min_prob: float = 0.19
    win_max_odds: float = 12.0
    win_min_ev: float = 0.08

    # 位置（Place）：可防守入圍率＋正 EV
    place_min_prob: float = 0.45
    place_max_odds: float = 5.0
    place_min_ev: float = 0.06

    # 位置Q（QPL）：頭兩選組合入圍率＋正 EV
    qpl_min_prob: float = 0.25
    qpl_max_odds: float = 12.0
    qpl_min_ev: float = 0.08

    # 焦點熱門排雷門檻
    fav_max_odds: float = 4.5
    fav_overbet_ratio: float = 0.70  # 模型勝率 < 市場隱含勝率 × 0.70 視為明顯過熱

    # 臨場紅線（FINAL_GUARD 觸發 CANCEL）
    max_adverse_drift_pct: float = 0.35  # 賠率逆向上升 ≥35%（飛數散水）
    bad_goings: tuple[str, ...] = ("SOFT", "HEAVY", "YIELDING TO SOFT")


def market_implied_probs(win_odds_by_no: dict[int, float]) -> dict[int, float]:
    """把獨贏賠率去抽水（正規化）成市場隱含勝率，只作事後對比與排雷。"""
    inv = {no: 1.0 / o for no, o in win_odds_by_no.items() if o and o > 1.0}
    tot = sum(inv.values())
    if tot <= 0:
        return {}
    return {no: v / tot for no, v in inv.items()}


def detect_favourite_traps(
    pred: dict[str, Any],
    win_odds_by_no: dict[int, float],
    cfg: StrategyConfig = StrategyConfig(),
) -> list[dict[str, Any]]:
    """焦點熱門排雷區：檢查頭 1–2 熱門有冇客觀結構性風險（檔位、步速、升班重磅、久休、獸醫、過熱）。"""
    if not win_odds_by_no:
        return []
    mkt_probs = market_implied_probs(win_odds_by_no)
    by_no = {int(r["horse_no"]): r for r in pred["runners"] if r.get("horse_no") is not None}
    ranked_favs = sorted(
        [(o, no) for no, o in win_odds_by_no.items() if o and o > 1.0 and no in by_no],
        key=lambda t: t[0],
    )[:2]

    pace = pred["pace_map"]
    traps: list[dict[str, Any]] = []
    for rank_i, (odds, no) in enumerate(ranked_favs, start=1):
        if odds > cfg.fav_max_odds and rank_i > 1:
            continue
        r = by_no[no]
        f = r["features"]
        struct_flags: list[str] = []

        # 1. 檔位劣勢
        if f["draw_bias_top3"] <= -0.04 or (pred["venue"] == "HV" and (r["draw"] or 0) >= 11) or (pred["venue"] == "ST" and (r["draw"] or 0) >= 13):
            struct_flags.append(f"檔位不利（{r['draw']} 檔，歷史同場偏差 {f['draw_bias_top3']:+.1%}）")
        # 2. 步速不利
        if f["pace_fit"] <= -0.45:
            struct_flags.append(f"步速形勢不利（{r['run_style']} 遇 {pace['label']}）")
        # 3. 升班兼負重磅
        if f["class_delta"] >= 0.8 and f["wt_rel"] >= 0.35:
            struct_flags.append(f"升班負重（{r['actual_wt']:.0f} 磅）")
        # 4. 久休復出或獸醫紅旗
        if f["layoff_long"] >= 1.0:
            struct_flags.append(f"久休復出（距上仗 {r['layoff_days']} 日）")
        if f["vet_flag_recent"] >= 1.0:
            struct_flags.append("近期獸醫紀錄紅旗")

        # 5. 模型明顯低於市場（過熱輔助指標，單獨唔觸發排雷，須配搭客觀結構紅旗）
        mp = mkt_probs.get(no, 0.0)
        overbet = mp > 0 and r["p_win"] < mp * cfg.fav_overbet_ratio
        flags = list(struct_flags)
        if overbet:
            flags.append(f"市場過熱（模型勝率 {r['p_win']:.1%} vs 市場隱含 {mp:.1%}）")

        if len(struct_flags) >= 2 or (overbet and len(struct_flags) >= 1 and odds <= 3.5):
            traps.append(
                {
                    "horse_no": no,
                    "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                    "horse_name_en": r.get("horse_name"),
                    "market_rank": rank_i,
                    "market_win_odds": round(odds, 2),
                    "market_implied_prob": round(mp, 4),
                    "model_win_prob": r["p_win"],
                    "model_place_prob": r["p_place"],
                    "flags": flags,
                }
            )
    return traps


def evaluate_race_picks(
    pred: dict[str, Any],
    win_odds_by_no: dict[int, float] | None = None,
    place_odds_by_no: dict[int, float] | None = None,
    qpl_odds_by_pair: dict[str, float] | None = None,
    cfg: StrategyConfig = StrategyConfig(),
) -> dict[str, Any]:
    """按「零無謂風險」紀律評估單場賽事，輸出候選注項、排雷名單及棄戰原因。"""
    win_odds = win_odds_by_no or {}
    place_odds = place_odds_by_no or {}
    qpl_odds = qpl_odds_by_pair or {}

    traps = detect_favourite_traps(pred, win_odds, cfg)
    skip_reasons: list[str] = []

    cls_s = str(pred.get("race_class") or "").upper()
    if cfg.skip_griffin and "GRIFFIN" in cls_s:
        skip_reasons.append("新馬賽（Griffin）樣本不足")
    if pred["low_exp_ratio"] > cfg.max_low_exp_ratio:
        skip_reasons.append(f"全場超過 {pred['low_exp_ratio']:.0%} 為初出／少於兩仗馬（冷啟動風險高）")
    if any(g in str(pred.get("going") or "").upper() for g in cfg.bad_goings):
        skip_reasons.append(f"場地掛牌屬極端軟爛地（{pred.get('going')}）")

    # 按模型綜合實力排序（顯示用：即使棄戰亦提供純實力排序）
    ranked = sorted(pred["runners"], key=lambda r: (-r["p_win"], -r["p_place"]))
    picks: list[dict[str, Any]] = []

    if not skip_reasons:
        # 1. 獨贏（Win）候選：只在模型前兩選且符合勝率底線＋正 EV
        for r in ranked[:2]:
            no = r["horse_no"]
            if no is None or r["n_prior_runs"] < cfg.min_pick_prior_runs:
                continue
            if r["features"]["vet_flag_recent"] >= 1.0:
                continue
            wo = win_odds.get(int(no))
            if wo and wo <= cfg.win_max_odds and r["p_win"] >= cfg.win_min_prob:
                ev = r["p_win"] * wo - 1.0
                if ev >= cfg.win_min_ev:
                    picks.append(
                        {
                            "bet_type": "WIN",
                            "selection": str(no),
                            "horse_no": int(no),
                            "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                            "model_prob": r["p_win"],
                            "fair_odds": r["fair_win_odds"],
                            "market_odds": round(wo, 2),
                            "ev": round(ev, 4),
                            "reasons": _build_reasons(r, pred),
                        }
                    )
                    break

        # 2. 位置（Place）候選：著重高可防守入圍率
        ranked_p = sorted(pred["runners"], key=lambda r: (-r["p_place"], -r["p_win"]))
        for r in ranked_p[:2]:
            no = r["horse_no"]
            if no is None or r["n_prior_runs"] < cfg.min_pick_prior_runs:
                continue
            if r["features"]["vet_flag_recent"] >= 1.0:
                continue
            po = place_odds.get(int(no))
            if po and po <= cfg.place_max_odds and r["p_place"] >= cfg.place_min_prob:
                ev = r["p_place"] * po - 1.0
                if ev >= cfg.place_min_ev:
                    picks.append(
                        {
                            "bet_type": "PLACE",
                            "selection": str(no),
                            "horse_no": int(no),
                            "horse_name": r.get("horse_name_ch") or r.get("horse_name"),
                            "model_prob": r["p_place"],
                            "fair_odds": r["fair_place_odds"],
                            "market_odds": round(po, 2),
                            "ev": round(ev, 4),
                            "reasons": _build_reasons(r, pred),
                        }
                    )
                    break

        # 3. 位置Q（QPL）候選：模型前 3 匹之間組合
        top3 = [r for r in ranked_p[:3] if r.get("horse_no") is not None and r["n_prior_runs"] >= cfg.min_pick_prior_runs and r["features"]["vet_flag_recent"] < 1.0]
        best_qpl = None
        for i in range(len(top3)):
            for j in range(i + 1, len(top3)):
                a, b = int(top3[i]["horse_no"]), int(top3[j]["horse_no"])
                key = f"{min(a, b)},{max(a, b)}"
                pr = pred["qpl_probs"].get(key, 0.0)
                qo = qpl_odds.get(key)
                if qo and qo <= cfg.qpl_max_odds and pr >= cfg.qpl_min_prob:
                    ev = pr * qo - 1.0
                    if ev >= cfg.qpl_min_ev and (best_qpl is None or ev > best_qpl["ev"]):
                        n_a = top3[i].get("horse_name_ch") or top3[i].get("horse_name")
                        n_b = top3[j].get("horse_name_ch") or top3[j].get("horse_name")
                        best_qpl = {
                            "bet_type": "QPL",
                            "selection": key,
                            "horse_no": [min(a, b), max(a, b)],
                            "horse_name": f"{n_a} + {n_b}",
                            "model_prob": pr,
                            "fair_odds": round(1.0 / max(1e-4, pr), 2),
                            "market_odds": round(qo, 2),
                            "ev": round(ev, 4),
                            "reasons": [f"模型前二／三實力組合，位置Q 機率 {pr:.1%}"],
                        }
        if best_qpl:
            picks.append(best_qpl)

    # 實戰每場最多鎖定 1 個主選（寧缺勿濫：按 PLACE > WIN > QPL 或最高可防守 EV）
    primary_pick = None
    if picks:
        picks.sort(key=lambda p: (p["ev"], p["model_prob"]), reverse=True)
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
                "fair_win_odds": r["fair_win_odds"],
                "fair_place_odds": r["fair_place_odds"],
                "market_win_odds": win_odds.get(int(r["horse_no"])) if r.get("horse_no") is not None else None,
                "market_place_odds": place_odds.get(int(r["horse_no"])) if r.get("horse_no") is not None else None,
            }
            for r in ranked[:4]
        ],
        "picks": picks,
        "primary_pick": primary_pick,
        "favourite_traps": traps,
    }


def _build_reasons(r: dict[str, Any], pred: dict[str, Any]) -> list[str]:
    f = r["features"]
    rs: list[str] = []
    if f["ewm_lbw_score"] >= 0.55:
        rs.append("近績輸馬位指標突出")
    if f["last400_z"] >= 0.45:
        rs.append(f"末段 400m 標準化速度強（+{f['last400_z']:.2f}σ）")
    if f["pace_fit"] >= 0.30:
        rs.append(f"步速配合（{r['run_style']}／{pred['pace_map']['label']}）")
    if f["draw_bias_top3"] >= 0.025:
        rs.append(f"{r['draw']} 檔具歷史偏差優勢")
    if f["class_delta"] <= -0.8:
        rs.append("降班角逐")
    if f["jockey_top3"] >= 0.04:
        rs.append(f"騎師（{r['jockey']}）入圍率高於均值")
    if not rs:
        rs.append("綜合純實力評分居同場前列")
    return rs[:4]


def check_red_lines(
    locked_record: dict[str, Any],
    current_pred: dict[str, Any],
    current_changes: list[dict[str, Any]],
    current_odds: dict[str, Any],
    cfg: StrategyConfig = StrategyConfig(),
) -> list[str]:
    """臨場硬紅線安檢（任一觸發即轉 CANCEL，但仍留存原鎖定紀錄作賽後核銷避雷價值）。"""
    reasons: list[str] = []
    pick = locked_record.get("primary_pick")
    if not pick:
        return reasons

    # 1. 場地掛牌突轉軟／爛地
    cur_going = str(current_pred.get("going") or "").upper()
    orig_going = str(locked_record.get("going") or "").upper()
    if cur_going != orig_going and any(g in cur_going for g in cfg.bad_goings):
        reasons.append(f"場地掛牌突變：{orig_going} → {cur_going}")

    # 2. 所選馬匹退出／易配／獸醫異動
    pick_nos = pick["horse_no"] if isinstance(pick["horse_no"], list) else [pick["horse_no"]]
    cur_by_no = {int(r["horse_no"]): r for r in current_pred["runners"] if r.get("horse_no") is not None}
    for pno in pick_nos:
        if pno not in cur_by_no:
            reasons.append(f"心水 {pno} 號馬已退出")
        else:
            r = cur_by_no[pno]
            if r["features"]["vet_flag_recent"] >= 1.0:
                reasons.append(f"心水 {pno} 號馬出現最新獸醫紅旗")

    # 檢查馬會官方異動列表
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
            reasons.append(f"心水 {cno} 號臨時易配（{ch.get('details', '')[:40]}）")

    # 3. 同場 ≥2 匹馬退出，或關鍵領放馬退出導致步速重排
    if scratched_count >= 2:
        reasons.append(f"同場 {scratched_count} 匹馬退出，步速形勢改變")
    elif locked_record.get("pace_map", {}).get("leaders", 0) != current_pred["pace_map"]["leaders"]:
        if abs(locked_record["pace_map"]["leaders"] - current_pred["pace_map"]["leaders"]) >= 2:
            reasons.append("領放馬結構出現重大變動")

    # 4. 臨場賠率大幅逆向走水（飛數散水）
    orig_odds = float(pick.get("market_odds") or 0.0)
    cur_m_odds = None
    bt = pick["bet_type"]
    if bt == "WIN" and len(pick_nos) == 1:
        cur_m_odds = (current_odds.get("WIN") or {}).get(pick_nos[0])
    elif bt == "PLACE" and len(pick_nos) == 1:
        cur_m_odds = (current_odds.get("PLA") or {}).get(pick_nos[0])
    elif bt == "QPL":
        cur_m_odds = (current_odds.get("QPL") or {}).get(pick["selection"])

    if orig_odds > 1.0 and cur_m_odds and cur_m_odds > orig_odds * (1.0 + cfg.max_adverse_drift_pct):
        pct = (cur_m_odds / orig_odds - 1.0) * 100.0
        reasons.append(f"臨場逆向大幅走水（{orig_odds:.1f} → {cur_m_odds:.1f}，+{pct:.0f}%）")

    return reasons
