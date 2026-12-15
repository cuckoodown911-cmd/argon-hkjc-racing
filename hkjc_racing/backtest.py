"""嚴格時間滾動盲測（Walk-Forward Out-of-Sample）與模型訓練入口。

嚴格紀律：
1. 特徵由 HistoryIndex 按 race_date 由舊至新逐日推進，當日賽事只用 < race_date 歷史。
2. 每個滾動測試區塊（block）嘅模型權重、溫度 τ、位置冪次 γ 只用該區塊之前嘅歷史賽事訓練與校準。
3. 誠實報告：Win/Place LogLoss、Brier、均勻基準 vs 純實力模型 vs 市場最終賠率基準、
   信心度分層命中率校準、官方派彩平注 ROI（扣 17.5% 抽水）、熱門排雷命中率。
4. 歷史賽果只存最終獨贏賠率與勝出組別嘅官方派彩（冇歷史未開跑前嘅位置／位置Q 賠率），
   所以 Place / QPL 回測以「純模型機率門檻」平注檢驗，絕不偷睇派彩過濾。
"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hkjc_racing import DATA_DIR, ROOT_DIR
from hkjc_racing.features import HistoryIndex
from hkjc_racing.history import HIST_DIR
from hkjc_racing.model import PlackettLuceModel
from hkjc_racing.strategy import StrategyConfig, detect_favourite_traps, market_implied_probs

HKT = timezone(timedelta(hours=8))
MODEL_PATH = DATA_DIR / "model_latest.json"
REPORT_PATH = ROOT_DIR / "reports" / "walkforward_report.md"


def _iter_gz(path: Path):
    if not path.exists():
        return
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
    except (EOFError, OSError):
        return


def load_history_dataset(hist_dir: Path = HIST_DIR) -> dict[str, Any]:
    """載入並按 (race_date, race_no) 去重排序所有已回填歷史賽果及輔助資料。"""
    races_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for p in sorted(hist_dir.glob("races_*.jsonl.gz")):
        for r in _iter_gz(p):
            if r.get("race_date") and r.get("race_no"):
                races_by_key[(str(r["race_date"])[:10], int(r["race_no"]))] = r

    runners_by_key: dict[tuple[str, int], dict[int, dict[str, Any]]] = defaultdict(dict)
    for p in sorted(hist_dir.glob("runners_*.jsonl.gz")):
        for rn in _iter_gz(p):
            if rn.get("race_date") and rn.get("race_no") and rn.get("horse_no") is not None:
                runners_by_key[(str(rn["race_date"])[:10], int(rn["race_no"]))][int(rn["horse_no"])] = rn

    by_date: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    for (rd, rno), race in sorted(races_by_key.items()):
        rns = [v for _, v in sorted(runners_by_key.get((rd, rno), {}).items())]
        if len(rns) >= 4:
            by_date[rd].append((race, rns))

    profiles = list(_iter_gz(hist_dir / "horse_profiles.jsonl.gz"))
    horse_runs_aux = list(_iter_gz(hist_dir / "horse_runs.jsonl.gz"))
    vet_records = list(_iter_gz(hist_dir / "vet_records.jsonl.gz"))
    barrier_trials = list(_iter_gz(hist_dir / "barrier_trials.jsonl.gz"))
    return {
        "by_date": dict(sorted(by_date.items())),
        "profiles": profiles,
        "horse_runs_aux": horse_runs_aux,
        "vet_records": vet_records,
        "barrier_trials": barrier_trials,
    }


def build_chronological_features(dataset: dict[str, Any]) -> tuple[list[dict[str, Any]], HistoryIndex]:
    """按日期順序逐日抽純實力特徵（嚴格 < race_date），回傳賽事樣本清單與最終 HistoryIndex。"""
    idx = HistoryIndex()
    idx.load_auxiliary(
        profiles=dataset["profiles"],
        horse_runs_aux=dataset["horse_runs_aux"],
        vet_records=dataset["vet_records"],
        barrier_trials=dataset["barrier_trials"],
    )
    samples: list[dict[str, Any]] = []
    for rd, items in dataset["by_date"].items():
        day_races: list[dict[str, Any]] = []
        day_runners: dict[int, list[dict[str, Any]]] = {}
        for race, rns in items:
            # 抽特徵（絕不傳入賠率／名次）
            clean_rns = [
                {k: v for k, v in rn.items() if not k.startswith("market_") and k not in ("place", "place_raw", "lbw", "lbw_raw", "finish_time", "running_pos", "sec_pos", "sec_margin", "sec_time", "sec_200", "dead_heat")}
                for rn in rns
            ]
            feat = idx.build_race_features(race, clean_rns)
            # 額外掛上事後結算所需欄位（與 features 完全分開）
            rn_by_no = {int(rn["horse_no"]): rn for rn in rns}
            for fr in feat["runners"]:
                orig = rn_by_no[int(fr["horse_no"])]
                fr["place"] = orig.get("place")
                fr["dead_heat"] = bool(orig.get("dead_heat"))
                fr["_eval_final_win_odds"] = orig.get("market_final_win_odds")
            feat["_eval_dividends"] = race.get("dividends") or {}
            samples.append(feat)
            day_races.append(race)
            day_runners[int(race["race_no"])] = rns
        idx.ingest_day(day_races, day_runners)
    return samples, idx


def _div_map(divs: dict[str, list[dict[str, Any]]], pool: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in divs.get(pool) or []:
        c = str(row.get("comb") or "").strip()
        d = row.get("div")
        if c and d is not None:
            # 組合號統一排序
            if "," in c:
                nums = sorted(int(x) for x in c.split(",") if x.strip().isdigit())
                c = ",".join(str(x) for x in nums)
            out[c] = float(d) / 10.0  # 轉成每 $1 注回報倍數（原派彩係每 $10）
    return out


def run_walkforward(
    hist_dir: Path = HIST_DIR,
    l2: float = 30.0,
    block_size: int = 45,
    save_model: bool = True,
    write_report: bool = True,
) -> dict[str, Any]:
    ds = load_history_dataset(hist_dir)
    samples, _ = build_chronological_features(ds)
    n_total = len(samples)
    if n_total < 80:
        raise ValueError(f"歷史賽事數量過少（{n_total} 場），最少需要 80 場先可以做 Walk-Forward 盲測")

    # 前 ~22% 場次作 HistoryIndex 冷啟動熱身，其後先開始訓練；再保留後段做嚴格滾動盲測
    warmup = max(30, min(200, int(n_total * 0.20)))
    first_test = max(warmup + 60, int(n_total * 0.45))

    oos_records: list[dict[str, Any]] = []
    block_logs: list[dict[str, Any]] = []

    pos = first_test
    while pos < n_total:
        end = min(n_total, pos + block_size)
        train_pool = samples[warmup:pos]
        val_n = max(20, int(len(train_pool) * 0.20))
        tr_fit = train_pool[:-val_n] if len(train_pool) > val_n + 25 else train_pool
        tr_val = train_pool[-val_n:] if len(train_pool) > val_n + 25 else []

        model = PlackettLuceModel(l2=l2)
        model.fit(tr_fit)
        if tr_val:
            model.calibrate(tr_val)

        test_block = samples[pos:end]
        block_wll = 0.0
        block_cnt = 0
        for rc in test_block:
            pred = model.predict_race(rc)
            win_odds = {
                int(r["horse_no"]): float(r["_eval_final_win_odds"])
                for r in rc["runners"]
                if r.get("horse_no") is not None and r.get("_eval_final_win_odds")
            }
            mkt = market_implied_probs(win_odds)
            divs = rc["_eval_dividends"]
            win_div = _div_map(divs, "WIN")
            pla_div = _div_map(divs, "PLACE")
            qpl_div = _div_map(divs, "QUINELLA_PLACE")

            traps = detect_favourite_traps(pred, win_odds, StrategyConfig())
            trap_nos = {t["horse_no"] for t in traps}

            # 找出出賽馬實況
            orig_by_no = {int(r["horse_no"]): r for r in rc["runners"] if r.get("horse_no") is not None}
            winners = [int(r["horse_no"]) for r in rc["runners"] if r.get("place") == 1 and r.get("horse_no") is not None]
            if not winners:
                continue

            for pr in pred["runners"]:
                no = int(pr["horse_no"])
                orig = orig_by_no[no]
                plc = orig.get("place")
                y_win = 1 if plc == 1 else 0
                y_pla = 1 if (plc is not None and int(plc) <= pred["place_spots"]) else 0
                if y_win:
                    block_wll -= math.log(max(1e-6, pr["p_win"]))
                    block_cnt += 1

            oos_records.append(
                {
                    "race_date": rc["race_date"],
                    "venue": rc["venue"],
                    "race_no": rc["race_no"],
                    "n_starters": pred["n_starters"],
                    "place_spots": pred["place_spots"],
                    "low_exp_ratio": pred["low_exp_ratio"],
                    "race_class": pred["race_class"],
                    "runners": [
                        {
                            "horse_no": int(pr["horse_no"]),
                            "n_prior_runs": pr["n_prior_runs"],
                            "p_win": pr["p_win"],
                            "p_place": pr["p_place"],
                            "market_p": mkt.get(int(pr["horse_no"])),
                            "final_win_odds": win_odds.get(int(pr["horse_no"])),
                            "place": orig_by_no[int(pr["horse_no"])].get("place"),
                            "y_win": 1 if orig_by_no[int(pr["horse_no"])].get("place") == 1 else 0,
                            "y_pla": 1 if (orig_by_no[int(pr["horse_no"])].get("place") is not None and int(orig_by_no[int(pr["horse_no"])]["place"]) <= pred["place_spots"]) else 0,
                            "win_ret": win_div.get(str(pr["horse_no"]), 0.0),
                            "pla_ret": pla_div.get(str(pr["horse_no"]), 0.0),
                            "is_trap": int(pr["horse_no"]) in trap_nos,
                            "vet_recent": pr["features"]["vet_flag_recent"],
                        }
                        for pr in pred["runners"]
                    ],
                    "qpl_probs": pred["qpl_probs"],
                    "qpl_div": qpl_div,
                }
            )

        block_logs.append(
            {
                "from": test_block[0]["race_date"],
                "to": test_block[-1]["race_date"],
                "races": len(test_block),
                "train_n": len(tr_fit),
                "tau": model.temperature,
                "gamma": model.place_gamma,
                "win_logloss": round(block_wll / max(1, block_cnt), 4),
            }
        )
        pos = end

    summary = _summarize_oos(oos_records, n_total, warmup, first_test, samples[0]["race_date"], samples[-1]["race_date"], block_logs)

    # 訓練最終生產模型（使用全部已收集歷史，最新 18% 作 τ/γ 校準）
    prod_pool = samples[warmup:]
    val_n = max(25, int(len(prod_pool) * 0.18))
    prod_model = PlackettLuceModel(l2=l2)
    prod_model.fit(prod_pool[:-val_n] if len(prod_pool) > val_n + 30 else prod_pool)
    if len(prod_pool) > val_n + 30:
        prod_model.calibrate(prod_pool[-val_n:])
    summary["production_model"] = {
        "train_races": prod_model.train_races,
        "temperature": prod_model.temperature,
        "place_gamma": prod_model.place_gamma,
        "top_weights": prod_model.top_feature_weights(12),
    }
    if save_model:
        prod_model.save(MODEL_PATH)
    if write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(render_walkforward_markdown(summary), encoding="utf-8")
    return summary


def _summarize_oos(
    oos: list[dict[str, Any]],
    n_total: int,
    warmup: int,
    first_test: int,
    first_date: str,
    last_date: str,
    block_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    win_ll_model = win_ll_unif = win_ll_mkt = 0.0
    win_n = mkt_n = 0
    pla_ll_model = pla_brier = win_brier = 0.0
    runner_n = 0

    # 信心度分層校準（獨贏 & 位置）
    win_bins = [(0.0, 0.06), (0.06, 0.12), (0.12, 0.18), (0.18, 0.25), (0.25, 1.0)]
    pla_bins = [(0.0, 0.18), (0.18, 0.30), (0.30, 0.42), (0.42, 0.55), (0.55, 1.0)]
    win_cal = [[0, 0.0, 0] for _ in win_bins]  # [n, sum_p, hits]
    pla_cal = [[0, 0.0, 0] for _ in pla_bins]

    # 策略平注回測（全部以官方派彩結算，1 注 = 1 單位）
    strats: dict[str, dict[str, float]] = {
        "win_top1_all": {"bets": 0, "hits": 0, "ret": 0.0},
        "win_defensive_p18": {"bets": 0, "hits": 0, "ret": 0.0},
        "win_ev_filtered": {"bets": 0, "hits": 0, "ret": 0.0},
        "place_top1_all": {"bets": 0, "hits": 0, "ret": 0.0},
        "place_defensive_p45": {"bets": 0, "hits": 0, "ret": 0.0},
        "qpl_top2_all": {"bets": 0, "hits": 0, "ret": 0.0},
        "qpl_defensive_p25": {"bets": 0, "hits": 0, "ret": 0.0},
    }
    fav_stats = {
        "flagged_trap": {"bets": 0, "wins": 0, "places": 0, "win_ret": 0.0},
        "unflagged_fav": {"bets": 0, "wins": 0, "places": 0, "win_ret": 0.0},
    }

    for rc in oos:
        rns = rc["runners"]
        n_s = rc["n_starters"]
        for r in rns:
            runner_n += 1
            pw = max(1e-6, min(1.0 - 1e-6, r["p_win"]))
            pp = max(1e-6, min(1.0 - 1e-6, r["p_place"]))
            win_brier += (pw - r["y_win"]) ** 2
            pla_brier += (pp - r["y_pla"]) ** 2
            pla_ll_model -= r["y_pla"] * math.log(pp) + (1 - r["y_pla"]) * math.log(1 - pp)
            if r["y_win"]:
                win_ll_model -= math.log(pw)
                win_ll_unif -= math.log(1.0 / max(1, n_s))
                win_n += 1
                if r.get("market_p"):
                    win_ll_mkt -= math.log(max(1e-6, r["market_p"]))
                    mkt_n += 1
            for idx_b, (lo, hi) in enumerate(win_bins):
                if lo <= pw < hi:
                    win_cal[idx_b][0] += 1
                    win_cal[idx_b][1] += pw
                    win_cal[idx_b][2] += r["y_win"]
                    break
            for idx_b, (lo, hi) in enumerate(pla_bins):
                if lo <= pp < hi:
                    pla_cal[idx_b][0] += 1
                    pla_cal[idx_b][1] += pp
                    pla_cal[idx_b][2] += r["y_pla"]
                    break

        # 排雷檢驗：市場頭兩熱門（賠率 ≤ 4.5）
        favs = sorted([r for r in rns if r.get("final_win_odds") and r["final_win_odds"] <= 4.5], key=lambda x: x["final_win_odds"])[:2]
        for fv in favs:
            grp = fav_stats["flagged_trap"] if fv["is_trap"] else fav_stats["unflagged_fav"]
            grp["bets"] += 1
            grp["wins"] += fv["y_win"]
            grp["places"] += fv["y_pla"]
            grp["win_ret"] += fv["win_ret"]

        # 跳過極高冷啟動／新馬賽場次（零無謂風險過濾）
        clean_race = rc["low_exp_ratio"] <= 0.45 and "GRIFFIN" not in str(rc.get("race_class") or "").upper()

        top_w = max(rns, key=lambda r: r["p_win"])
        strats["win_top1_all"]["bets"] += 1
        strats["win_top1_all"]["hits"] += top_w["y_win"]
        strats["win_top1_all"]["ret"] += top_w["win_ret"]

        if clean_race and top_w["n_prior_runs"] >= 2 and top_w["p_win"] >= 0.18 and top_w["vet_recent"] < 1.0:
            strats["win_defensive_p18"]["bets"] += 1
            strats["win_defensive_p18"]["hits"] += top_w["y_win"]
            strats["win_defensive_p18"]["ret"] += top_w["win_ret"]

        # 獨贏 EV 過濾（使用歷史最終獨贏賠率；門檻同 StrategyConfig）
        if clean_race:
            for cand in sorted(rns, key=lambda r: -r["p_win"])[:2]:
                fo = cand.get("final_win_odds")
                if cand["n_prior_runs"] >= 2 and cand["vet_recent"] < 1.0 and fo and fo <= 12.0 and cand["p_win"] >= 0.19:
                    if cand["p_win"] * fo - 1.0 >= 0.08:
                        strats["win_ev_filtered"]["bets"] += 1
                        strats["win_ev_filtered"]["hits"] += cand["y_win"]
                        strats["win_ev_filtered"]["ret"] += cand["win_ret"]
                        break

        top_p = max(rns, key=lambda r: r["p_place"])
        strats["place_top1_all"]["bets"] += 1
        strats["place_top1_all"]["hits"] += top_p["y_pla"]
        strats["place_top1_all"]["ret"] += top_p["pla_ret"]

        if clean_race and top_p["n_prior_runs"] >= 2 and top_p["p_place"] >= 0.45 and top_p["vet_recent"] < 1.0:
            strats["place_defensive_p45"]["bets"] += 1
            strats["place_defensive_p45"]["hits"] += top_p["y_pla"]
            strats["place_defensive_p45"]["ret"] += top_p["pla_ret"]

        # 位置Q（純模型前兩匹組合）
        top2 = sorted(rns, key=lambda r: -r["p_place"])[:2]
        if len(top2) == 2:
            a, b = sorted([top2[0]["horse_no"], top2[1]["horse_no"]])
            qkey = f"{a},{b}"
            qp = rc["qpl_probs"].get(qkey, 0.0)
            qret = rc["qpl_div"].get(qkey, 0.0)
            qhit = 1 if qret > 0 else 0
            strats["qpl_top2_all"]["bets"] += 1
            strats["qpl_top2_all"]["hits"] += qhit
            strats["qpl_top2_all"]["ret"] += qret
            if clean_race and qp >= 0.25 and top2[0]["n_prior_runs"] >= 2 and top2[1]["n_prior_runs"] >= 2:
                strats["qpl_defensive_p25"]["bets"] += 1
                strats["qpl_defensive_p25"]["hits"] += qhit
                strats["qpl_defensive_p25"]["ret"] += qret

    def _fmt_strat(s: dict[str, float]) -> dict[str, Any]:
        b = int(s["bets"])
        h = int(s["hits"])
        net = round(s["ret"] - b, 2)
        return {
            "bets": b,
            "hits": h,
            "hit_rate": round(h / b, 4) if b else 0.0,
            "net_u": net,
            "roi": round(net / b, 4) if b else 0.0,
        }

    return {
        "generated_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
        "dataset": {
            "total_races": n_total,
            "date_from": first_date,
            "date_to": last_date,
            "warmup_races": warmup,
            "oos_races": len(oos),
            "oos_from": oos[0]["race_date"] if oos else None,
            "oos_to": oos[-1]["race_date"] if oos else None,
        },
        "metrics": {
            "win_logloss_model": round(win_ll_model / max(1, win_n), 4),
            "win_logloss_uniform": round(win_ll_unif / max(1, win_n), 4),
            "win_logloss_market": round(win_ll_mkt / max(1, mkt_n), 4) if mkt_n else None,
            "win_brier": round(win_brier / max(1, runner_n), 5),
            "place_logloss": round(pla_ll_model / max(1, runner_n), 4),
            "place_brier": round(pla_brier / max(1, runner_n), 5),
        },
        "win_calibration": [
            {
                "bin": f"{lo:.0%}-{hi:.0%}",
                "n": win_cal[i][0],
                "pred_mean": round(win_cal[i][1] / win_cal[i][0], 4) if win_cal[i][0] else 0.0,
                "actual_rate": round(win_cal[i][2] / win_cal[i][0], 4) if win_cal[i][0] else 0.0,
            }
            for i, (lo, hi) in enumerate(win_bins)
        ],
        "place_calibration": [
            {
                "bin": f"{lo:.0%}-{hi:.0%}",
                "n": pla_cal[i][0],
                "pred_mean": round(pla_cal[i][1] / pla_cal[i][0], 4) if pla_cal[i][0] else 0.0,
                "actual_rate": round(pla_cal[i][2] / pla_cal[i][0], 4) if pla_cal[i][0] else 0.0,
            }
            for i, (lo, hi) in enumerate(pla_bins)
        ],
        "strategies": {k: _fmt_strat(v) for k, v in strats.items()},
        "favourite_trap_check": {
            k: {
                "n": int(v["bets"]),
                "win_rate": round(v["wins"] / v["bets"], 4) if v["bets"] else 0.0,
                "place_rate": round(v["places"] / v["bets"], 4) if v["bets"] else 0.0,
                "win_roi": round((v["win_ret"] - v["bets"]) / v["bets"], 4) if v["bets"] else 0.0,
            }
            for k, v in fav_stats.items()
        },
        "blocks": block_logs,
    }


def render_walkforward_markdown(s: dict[str, Any]) -> str:
    ds = s["dataset"]
    m = s["metrics"]
    pm = s["production_model"]
    lines = [
        "# HKJC 純實力模型 Walk-Forward 嚴格盲測報告",
        "",
        f"> 生成時間：{s['generated_hkt']}｜純賽馬實力特徵（**零賠率輸入**）＋ 嚴格 `race_date` 前置過濾（**Zero Lookahead**）",
        "",
        "## 1. 樣本範圍與重要披露（如實交代）",
        f"- **已入庫總賽事**：`{ds['total_races']}` 場（`{ds['date_from']}` 至 `{ds['date_to']}`）",
        f"- **冷啟動熱身**：前 `{ds['warmup_races']}` 場只用於建立 HistoryIndex（騎練／檔位／馬匹往績）",
        f"- **嚴格滾動樣本外盲測（OOS）**：`{ds['oos_races']}` 場（`{ds['oos_from']}` 至 `{ds['oos_to']}`），每區塊只用過去數據重新訓練與校準",
        "- **歷史資料限制**：香港馬會歷史頁面只存最終獨贏賠率與勝出馬匹嘅官方派彩（已扣除 **17.5%** 抽水），冇歷史開跑前早盤／位置／位置Q 即時賠率快照；故位置與位置Q 盲測以**純模型機率門檻**平注結算，絕無偷睇派彩過濾。隨 GitHub Actions 持續自動回填至 2018/19 全量 8.5 季後，重新執行 `python -m hkjc_racing.cli backtest` 即可更新更長週期盲測。",
        "",
        "## 2. 機率準確度（Out-of-Sample）",
        "| 指標 | 均勻隨機基準 | 純實力模型（零賠率） | 市場最終賠率基準（參考） |",
        "|---|---:|---:|---:|",
        f"| 獨贏 Win LogLoss（越低越好） | `{m['win_logloss_uniform']:.4f}` | **`{m['win_logloss_model']:.4f}`** | `{m['win_logloss_market'] if m['win_logloss_market'] is not None else 'N/A'}` |",
        f"| 獨贏 Win Brier Score | — | `{m['win_brier']:.5f}` | — |",
        f"| 位置 Place LogLoss | — | `{m['place_logloss']:.4f}` | — |",
        f"| 位置 Place Brier Score | — | `{m['place_brier']:.5f}` | — |",
        "",
        "## 3. 信心度分層校準表（實際命中率 vs 模型預測機率）",
        "### 獨贏（Win）分層",
        "| 預測勝率區間 | 樣本匹次 | 模型平均勝率 | 實際勝出率 |",
        "|---|---:|---:|---:|",
    ]
    for row in s["win_calibration"]:
        lines.append(f"| {row['bin']} | {row['n']} | {row['pred_mean']:.1%} | {row['actual_rate']:.1%} |")
    lines += [
        "",
        "### 位置（Place，含 ≤7 匹只派頭二規則）分層",
        "| 預測入圍率區間 | 樣本匹次 | 模型平均入圍率 | 實際入圍率 |",
        "|---|---:|---:|---:|",
    ]
    for row in s["place_calibration"]:
        lines.append(f"| {row['bin']} | {row['n']} | {row['pred_mean']:.1%} | {row['actual_rate']:.1%} |")

    lines += [
        "",
        "## 4. 平注實戰策略回測（全部以官方最終派彩結算，1 注 = 1u，扣 17.5% 抽水）",
        "| 策略 | 注數 | 命中 | 命中率 | 淨盈虧 (u) | 平注 ROI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "win_top1_all": "獨贏：每場模型首選（無過濾基準）",
        "win_defensive_p18": "獨贏：可防守高勝率（p≥18%＋避新馬場）",
        "win_ev_filtered": "獨贏：純實力＋正EV（p≥19%, EV≥8%, ≤12倍）",
        "place_top1_all": "位置：每場模型首選（無過濾基準）",
        "place_defensive_p45": "位置：可防守高入圍率（p≥45%＋避新馬場）",
        "qpl_top2_all": "位置Q：每場模型前二組合（無過濾基準）",
        "qpl_defensive_p25": "位置Q：可防守組合（p≥25%＋避新馬場）",
    }
    for k, label in labels.items():
        st = s["strategies"][k]
        lines.append(f"| {label} | {st['bets']} | {st['hits']} | {st['hit_rate']:.1%} | `{st['net_u']:+.2f}u` | `{st['roi']:+.1%}` |")

    ft = s["favourite_trap_check"]
    lines += [
        "",
        "## 5. 「焦點熱門排雷區」盲測檢驗（市場頭兩熱門 ≤4.5 倍）",
        "| 分組 | 匹次 | 實際勝出率 | 實際入圍率 | 盲追獨贏平注 ROI |",
        "|---|---:|---:|---:|---:|",
        f"| 被標記排雷熱門（結構風險／過熱） | {ft['flagged_trap']['n']} | {ft['flagged_trap']['win_rate']:.1%} | {ft['flagged_trap']['place_rate']:.1%} | `{ft['flagged_trap']['win_roi']:+.1%}` |",
        f"| 未觸發排雷熱門（正常熱門） | {ft['unflagged_fav']['n']} | {ft['unflagged_fav']['win_rate']:.1%} | {ft['unflagged_fav']['place_rate']:.1%} | `{ft['unflagged_fav']['win_roi']:+.1%}` |",
        "",
        "## 6. 生產模型參數摘要（全樣本擬合＋末端校準）",
        f"- 訓練場數：`{pm['train_races']}`｜溫度 `τ = {pm['temperature']}`｜位置折扣冪次 `γ = {pm['place_gamma']}`",
        "- 權重絕對值前 10 純實力特徵：" + "、".join(f"`{k}` ({v:+.3f})" for k, v in pm["top_weights"][:10]),
        "",
    ]
    return "\n".join(lines)
