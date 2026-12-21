"""P1.5 晨操（Trackwork）純特徵抽取與科學 A/B Walk-Forward 驗收模組（嚴格 Zero Lookahead）。

抽出 5 項純部署特徵（全部嚴格 < race_date，絕不涉賠率）：
  1. tw_jockey_ridden_14d  : 賽前 14 日內是否由「今場正選騎師」親自快跳／拍跳（排除 (R.B.) 助手）
  2. tw_gallop_cnt_14d     : 賽前 14 日快跳課數（log1p 標準化）
  3. tw_best_last400_14d   : 賽前 14 日快跳最快末段 400m 締速（按沙田／從化×草／泥基準標準化，越快越正）
  4. tw_partner_or_turf_14d: 賽前 14 日是否有拍跳（Partner Horse）或草地快跳
  5. tw_stop_work_flag     : 賽前 10 日內異常零快跳（但 30 日內有其他晨操／游水踱步紀錄 → 停操紅旗）
"""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any

TW_FEATURE_NAMES: tuple[str, ...] = (
    "tw_jockey_ridden_14d",
    "tw_gallop_cnt_14d",
    "tw_best_last400_14d",
    "tw_partner_or_turf_14d",
    "tw_stop_work_flag",
)

# 沙田／從化 泥草快跳末段 400m 經驗基準（秒）與標準差（越快 → (par - time)/std 為正）
_TW_PAR: dict[tuple[bool, bool], tuple[float, float]] = {
    # (is_conghua, is_turf): (mean_sec, std_sec)
    (False, False): (25.6, 1.5),  # 沙田 AWT
    (False, True): (24.4, 1.5),   # 沙田 Turf
    (True, False): (25.4, 1.5),   # 從化 AWT
    (True, True): (24.3, 1.5),    # 從化 Turf
}


def _d(s: str | date) -> date:
    return s if isinstance(s, date) else date.fromisoformat(str(s)[:10])


def _jockey_surname(name: str | None) -> str:
    """從 'Z Purton' / 'A Atzeni' / 'C Y Ho' 抽姓氏作騎師配對。"""
    toks = re.findall(r"[A-Za-z]+", str(name or ""))
    return toks[-1].upper() if toks else ""


def _rider_matches_jockey(rider: str | None, jockey_name: str | None) -> bool:
    if not rider or not jockey_name:
        return False
    r_up = rider.strip().upper()
    if r_up in ("R.B.", "RB", "TR", "A.T.", ""):
        return False
    js = _jockey_surname(jockey_name)
    rs = _jockey_surname(rider)
    return bool(js and rs and js == rs)


def extract_trackwork_features(
    records: list[dict[str, Any]],
    race_date: str | date,
    jockey_name: str | None = None,
) -> tuple[dict[str, float], str | None]:
    """對單匹馬嚴格以 work_date < race_date 抽出 5 項晨操特徵＋客觀人類可讀摘要。"""
    rd = _d(race_date)
    rd_iso = rd.isoformat()

    g14: list[dict[str, Any]] = []
    g10_cnt = 0
    any30_cnt = 0
    swim_trot_10 = 0

    for rec in records:
        wd_s = str(rec.get("work_date") or "")[:10]
        if not wd_s or wd_s >= rd_iso:
            continue
        days = (rd - _d(wd_s)).days
        if days < 1 or days > 30:
            continue
        any30_cnt += 1
        wtype = rec.get("type")
        if wtype == "Gallop":
            if days <= 14:
                g14.append(rec)
            if days <= 10:
                g10_cnt += 1
        elif days <= 10 and wtype in ("Trotting", "Swimming", "Aqua Walker", "Equine Treadmill"):
            swim_trot_10 += 1

    if any30_cnt == 0:
        return ({k: 0.0 for k in TW_FEATURE_NAMES}, None)

    jockey_ridden = 1.0 if any(_rider_matches_jockey(g.get("rider"), jockey_name) for g in g14) else 0.0
    gallop_cnt = math.log1p(len(g14))
    partner_or_turf = 1.0 if any(g.get("has_partner") or g.get("is_turf") for g in g14) else 0.0

    z_vals: list[float] = []
    best_raw_l400: float | None = None
    for g in g14:
        l4 = g.get("last400")
        if l4 is not None and 20.0 <= float(l4) <= 34.0:
            l4f = float(l4)
            if best_raw_l400 is None or l4f < best_raw_l400:
                best_raw_l400 = l4f
            par_m, par_s = _TW_PAR[(bool(g.get("is_conghua")), bool(g.get("is_turf")))]
            z_vals.append(max(-3.0, min(3.0, (par_m - l4f) / par_s)))
    best_l400_z = max(z_vals) if z_vals else 0.0

    # 停操紅旗：30 日內有操練紀錄，但賽前 10 日內零快跳（僅踱步／游水或完全無快跳）
    stop_work = 1.0 if (g10_cnt == 0 and (swim_trot_10 > 0 or any30_cnt >= 3)) else 0.0

    feats = {
        "tw_jockey_ridden_14d": jockey_ridden,
        "tw_gallop_cnt_14d": round(gallop_cnt, 4),
        "tw_best_last400_14d": round(best_l400_z, 4),
        "tw_partner_or_turf_14d": partner_or_turf,
        "tw_stop_work_flag": stop_work,
    }

    # 100% 客觀摘要（供 daily_raw_packet.md 用，無任何模型詞彙）
    tags = [f"快跳{len(g14)}課"]
    if best_raw_l400 is not None:
        tags.append(f"最速{best_raw_l400:.1f}s")
    if jockey_ridden >= 1.0:
        tags.append("正選騎師親試")
    if partner_or_turf >= 1.0:
        tags.append("拍跳/草閘")
    if stop_work >= 1.0:
        tags.append("近10日零快跳")
    return feats, "、".join(tags)


def records_from_local_trackwork_entry(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """把 parse_local_trackwork 單馬條目轉為 extract_trackwork_features 統一格式。"""
    rows = list(entry.get("gallops") or [])
    hid = entry.get("horse_id")
    for d in entry.get("trotting_dates") or []:
        rows.append({"horse_id": hid, "work_date": d, "type": "Trotting"})
    for d in entry.get("swimming_dates") or []:
        rows.append({"horse_id": hid, "work_date": d, "type": "Swimming"})
    return rows


def evaluate_trackwork_ab(
    min_runner_coverage: float = 0.25,
    l2: float = 35.0,
) -> dict[str, Any]:
    """P1.5 科學 A/B 盲測：於相同樣本外賽事嚴格對比「冇晨操 (A) vs 加 5 項晨操特徵 (B)」嘅 LogLoss。"""
    from collections import defaultdict
    from hkjc_racing.backtest import _build_benter_val_items, _iter_gz, build_chronological_features, load_history_dataset
    from hkjc_racing.features import FEATURE_NAMES
    from hkjc_racing.history import HIST_DIR
    from hkjc_racing.model import PlackettLuceModel, apply_benter_blend_to_pred, fit_benter_blend
    from hkjc_racing.strategy import market_implied_probs

    tw_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _iter_gz(HIST_DIR / "trackwork.jsonl.gz"):
        hid = row.get("horse_id")
        if hid:
            tw_by_horse[hid].append(row)
    if not tw_by_horse:
        return {"error": "尚未採集任何歷史晨操資料（trackwork.jsonl.gz 為空）"}

    ds = load_history_dataset(HIST_DIR)
    samples, _ = build_chronological_features(ds)

    # 為所有賽事掛載 5 項嚴格 < race_date 晨操特徵（形成 B 版特徵向量）
    covered_idxs: list[int] = []
    samples_b: list[dict[str, Any]] = []
    for idx_s, rc in enumerate(samples):
        rd = rc["race_date"]
        tw_vecs: list[list[float]] = []
        hit_cnt = 0
        for rn in rc["runners"]:
            hid = rn.get("horse_id")
            recs = tw_by_horse.get(hid or "", [])
            tw_f, note = extract_trackwork_features(recs, rd, rn.get("jockey"))
            if note is not None:
                hit_cnt += 1
            tw_vecs.append([tw_f[k] for k in TW_FEATURE_NAMES])
        cov = hit_cnt / max(1, len(rc["runners"]))
        if cov >= min_runner_coverage:
            covered_idxs.append(idx_s)
        # 置中 5 項晨操特徵再拼到原 x_centered 後面
        m_tw = [sum(v[j] for v in tw_vecs) / max(1, len(tw_vecs)) for j in range(len(TW_FEATURE_NAMES))]
        rns_b = []
        for rn, v in zip(rc["runners"], tw_vecs):
            rn2 = dict(rn)
            rn2["x_centered"] = list(rn["x_centered"]) + [v[j] - m_tw[j] for j in range(len(TW_FEATURE_NAMES))]
            rns_b.append(rn2)
        rc_b = dict(rc, runners=rns_b)
        samples_b.append(rc_b)

    if len(covered_idxs) < 60:
        return {
            "horses_with_tw": len(tw_by_horse),
            "covered_races": len(covered_idxs),
            "error": "具晨操覆蓋嘅歷史賽事少於 60 場，未足夠做統計顯著 A/B 盲測",
        }

    # 只喺有晨操覆蓋嘅時間段做嚴格 Walk-Forward（前 55% 訓練＋15% 校準，後 30% OOS 測試，保證零未來洩漏）
    cov_a = [samples[i] for i in covered_idxs]
    cov_b = [samples_b[i] for i in covered_idxs]
    n_c = len(cov_a)
    split_val = int(n_c * 0.55)
    split_oos = int(n_c * 0.72)

    def _run_one(all_r: list[dict[str, Any]], fnames: tuple[str, ...]) -> dict[str, Any]:
        m = PlackettLuceModel(feature_names=fnames, l2=l2)
        m.fit(all_r[:split_val])
        m.calibrate(all_r[split_val:split_oos])
        bp = fit_benter_blend(_build_benter_val_items(m, all_r[split_val:split_oos]))
        wll = bll = mll = 0.0
        wn = mn = 0
        for rc in all_r[split_oos:]:
            pred = m.predict_race(rc)
            wo = {
                int(r["horse_no"]): float(r["_eval_final_win_odds"])
                for r in rc["runners"]
                if r.get("horse_no") is not None and r.get("_eval_final_win_odds") and float(r["_eval_final_win_odds"]) > 1.0
            }
            mkt = market_implied_probs(wo)
            bl = apply_benter_blend_to_pred(pred, mkt, bp["alpha"], bp["beta"], bp["blend_place_gammas"], bp["blend_place_cal"])
            orig_by_no = {int(r["horse_no"]): r for r in rc["runners"] if r.get("horse_no") is not None}
            for pr in pred["runners"]:
                no = int(pr["horse_no"])
                if orig_by_no[no].get("place") == 1:
                    wll -= math.log(max(1e-6, pr["p_win"]))
                    wn += 1
                    if mkt.get(no) and bl["has_blend"]:
                        mll -= math.log(max(1e-6, mkt[no]))
                        bll -= math.log(max(1e-6, bl["runners"][no]["p_blend_win"]))
                        mn += 1
        tw_w = {k: round(m.weights[fnames.index(k)], 4) for k in TW_FEATURE_NAMES if k in fnames}
        return {
            "oos_races": n_c - split_oos,
            "win_logloss": round(wll / max(1, wn), 4),
            "blend_logloss": round(bll / max(1, mn), 4) if mn else None,
            "market_logloss": round(mll / max(1, mn), 4) if mn else None,
            "alpha": bp["alpha"],
            "beta": bp["beta"],
            "tw_weights": tw_w,
        }

    res_a = _run_one(cov_a, FEATURE_NAMES)
    res_b = _run_one(cov_b, FEATURE_NAMES + TW_FEATURE_NAMES)
    dw = round(res_b["win_logloss"] - res_a["win_logloss"], 4)
    db = round(res_b["blend_logloss"] - res_a["blend_logloss"], 4) if (res_a["blend_logloss"] and res_b["blend_logloss"]) else None
    should_enable = bool(dw < -0.002 and db is not None and db < -0.0005)
    return {
        "horses_with_tw": len(tw_by_horse),
        "covered_races": n_c,
        "oos_from": cov_a[split_oos]["race_date"],
        "oos_to": cov_a[-1]["race_date"],
        "baseline_no_tw": res_a,
        "with_tw_5feat": res_b,
        "delta_win_logloss": dw,
        "delta_blend_logloss": db,
        "recommend_enable_in_model": should_enable,
    }
