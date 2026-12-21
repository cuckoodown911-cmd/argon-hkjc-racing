"""嚴格時間滾動盲測 v2.0（Walk-Forward Out-of-Sample）＋ Bill Benter 兩階段融合驗證。

核心驗收指標（全部 100% 嚴格時序樣本外計算，0 回扣口徑）：
1. 純實力模型（零賠率訓練）Win LogLoss vs 均勻基準 vs 市場最終賠率基準。
2. Bill Benter 後置融合 Combined Win LogLoss（能否嚴格打低市場基準？）＋ 平均 (α, β)。
3. 分場容 γ ＋ Platt 校準後位置校準誤差（重點檢查 55%+ 上尾是否壓至 ±2% 內）。
4. `p_blend` ＋ EV 上限帽策略於 WIN / PLACE / QPL 之命中率與 0 回扣平注 ROI。
5. 純結構焦點熱門排雷區按市場賠率分層（1.5–2.8 倍 vs 2.8–4.5 倍）之 ROI 區分度。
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
from hkjc_racing.model import PlackettLuceModel, apply_benter_blend_to_pred, fit_benter_blend
from hkjc_racing.strategy import StrategyConfig, detect_favourite_traps, market_implied_probs, odds_tier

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
            clean_rns = [
                {
                    k: v
                    for k, v in rn.items()
                    if not k.startswith("market_")
                    and k
                    not in (
                        "place",
                        "place_raw",
                        "lbw",
                        "lbw_raw",
                        "finish_time",
                        "running_pos",
                        "sec_pos",
                        "sec_margin",
                        "sec_time",
                        "sec_200",
                        "dead_heat",
                    )
                }
                for rn in rns
            ]
            feat = idx.build_race_features(race, clean_rns)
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
            if "," in c:
                nums = sorted(int(x) for x in c.split(",") if x.strip().isdigit())
                c = ",".join(str(x) for x in nums)
            out[c] = float(d) / 10.0
    return out


def _build_benter_val_items(model: PlackettLuceModel, val_races: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rc in val_races:
        rns = rc["runners"]
        win_odds = {
            int(r["horse_no"]): float(r["_eval_final_win_odds"])
            for r in rns
            if r.get("horse_no") is not None and r.get("_eval_final_win_odds") and float(r["_eval_final_win_odds"]) > 1.0
        }
        if len(win_odds) < len(rns):
            continue
        mkt = market_implied_probs(win_odds)
        pred = model.predict_race(rc)
        m_probs = [float(pr["p_win"]) for pr in pred["runners"]]
        mk_probs = [float(mkt[int(pr["horse_no"])]) for pr in pred["runners"]]
        win_idxs = [i for i, r in enumerate(rns) if r.get("place") == 1]
        if not win_idxs:
            continue
        items.append(
            {
                "model_probs": m_probs,
                "market_probs": mk_probs,
                "win_idxs": win_idxs,
                "places": [r.get("place") for r in rns],
                "n_starters": len(rns),
            }
        )
    return items


def run_walkforward(
    hist_dir: Path = HIST_DIR,
    l2: float = 35.0,
    block_size: int = 150,
    save_model: bool = True,
    write_report: bool = True,
) -> dict[str, Any]:
    ds = load_history_dataset(hist_dir)
    samples, _ = build_chronological_features(ds)
    n_total = len(samples)
    if n_total < 80:
        raise ValueError(f"歷史賽事數量過少（{n_total} 場），最少需要 80 場先可以做 Walk-Forward 盲測")

    warmup = max(30, min(200, int(n_total * 0.20)))
    first_test = max(warmup + 60, int(n_total * 0.45))

    oos_records: list[dict[str, Any]] = []
    block_logs: list[dict[str, Any]] = []
    cfg = StrategyConfig()

    pos = first_test
    prev_weights: list[float] | None = None
    while pos < n_total:
        end = min(n_total, pos + block_size)
        train_pool = samples[warmup:pos]
        val_n = max(60, min(900, int(len(train_pool) * 0.25)))
        tr_fit = train_pool[:-val_n] if len(train_pool) > val_n + 40 else train_pool
        tr_val = train_pool[-val_n:] if len(train_pool) > val_n + 40 else []

        model = PlackettLuceModel(l2=l2)
        model.fit(tr_fit, init_weights=prev_weights)
        prev_weights = list(model.weights)
        if tr_val:
            model.calibrate(tr_val)
            bparams = fit_benter_blend(_build_benter_val_items(model, tr_val))
        else:
            bparams = {
                "alpha": 0.25,
                "beta": 0.90,
                "blend_place_gammas": dict(model.place_gammas),
                "blend_place_cal": model.place_cal,
            }

        test_block = samples[pos:end]
        block_wll = block_bll = block_mll = 0.0
        block_cnt = block_mcnt = 0

        for rc in test_block:
            pred = model.predict_race(rc)
            win_odds = {
                int(r["horse_no"]): float(r["_eval_final_win_odds"])
                for r in rc["runners"]
                if r.get("horse_no") is not None and r.get("_eval_final_win_odds") and float(r["_eval_final_win_odds"]) > 1.0
            }
            mkt = market_implied_probs(win_odds)
            blend = apply_benter_blend_to_pred(
                pred,
                mkt,
                alpha=bparams["alpha"],
                beta=bparams["beta"],
                blend_place_gammas=bparams["blend_place_gammas"],
                blend_place_cal=bparams["blend_place_cal"],
            )
            divs = rc["_eval_dividends"]
            win_div = _div_map(divs, "WIN")
            pla_div = _div_map(divs, "PLACE")
            qpl_div = _div_map(divs, "QUINELLA_PLACE")

            traps = detect_favourite_traps(pred, win_odds, cfg)
            trap_nos = {t["horse_no"] for t in traps}

            orig_by_no = {int(r["horse_no"]): r for r in rc["runners"] if r.get("horse_no") is not None}
            winners = [int(r["horse_no"]) for r in rc["runners"] if r.get("place") == 1 and r.get("horse_no") is not None]
            if not winners:
                continue

            r_list: list[dict[str, Any]] = []
            for pr in pred["runners"]:
                no = int(pr["horse_no"])
                orig = orig_by_no[no]
                plc = orig.get("place")
                y_win = 1 if plc == 1 else 0
                y_pla = 1 if (plc is not None and int(plc) <= pred["place_spots"]) else 0
                br = blend["runners"].get(no) if blend["has_blend"] else None
                pw_b = br["p_blend_win"] if br else None
                pp_b = br["p_blend_place"] if br else None
                if y_win:
                    block_wll -= math.log(max(1e-6, pr["p_win"]))
                    block_cnt += 1
                    if mkt.get(no) and pw_b:
                        block_mll -= math.log(max(1e-6, mkt[no]))
                        block_bll -= math.log(max(1e-6, pw_b))
                        block_mcnt += 1
                r_list.append(
                    {
                        "horse_no": no,
                        "n_prior_runs": pr["n_prior_runs"],
                        "p_win": pr["p_win"],
                        "p_place": pr["p_place"],
                        "p_blend_win": pw_b,
                        "p_blend_place": pp_b,
                        "market_p": mkt.get(no),
                        "final_win_odds": win_odds.get(no),
                        "place": plc,
                        "y_win": y_win,
                        "y_pla": y_pla,
                        "win_ret": win_div.get(str(no), 0.0),
                        "pla_ret": pla_div.get(str(no), 0.0),
                        "is_trap": no in trap_nos,
                        "vet_recent": pr["features"].get("vet_flag_recent", 0.0),
                        "vet_30d": pr.get("vet_30d", 0.0),
                    }
                )

            oos_records.append(
                {
                    "race_date": rc["race_date"],
                    "venue": rc["venue"],
                    "race_no": rc["race_no"],
                    "n_starters": pred["n_starters"],
                    "place_spots": pred["place_spots"],
                    "low_exp_ratio": pred["low_exp_ratio"],
                    "race_class": pred["race_class"],
                    "runners": r_list,
                    "qpl_probs": pred["qpl_probs"],
                    "blend_qpl_probs": blend["qpl_probs"] if blend["has_blend"] else {},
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
                "gammas": model.place_gammas,
                "place_cal": model.place_cal,
                "alpha": bparams["alpha"],
                "beta": bparams["beta"],
                "win_logloss": round(block_wll / max(1, block_cnt), 4),
                "blend_logloss": round(block_bll / max(1, block_mcnt), 4) if block_mcnt else None,
                "market_logloss": round(block_mll / max(1, block_mcnt), 4) if block_mcnt else None,
            }
        )
        print(
            f"  WF fold {len(block_logs):02d} [{test_block[0]['race_date']}..{test_block[-1]['race_date']}] "
            f"winLL={block_logs[-1]['win_logloss']:.4f} blendLL={block_logs[-1]['blend_logloss']} "
            f"mktLL={block_logs[-1]['market_logloss']} α={bparams['alpha']:.3f} β={bparams['beta']:.3f}",
            flush=True,
        )
        pos = end

    summary = _summarize_oos(oos_records, n_total, warmup, first_test, samples[0]["race_date"], samples[-1]["race_date"], block_logs, cfg)

    # 訓練最終生產模型（使用全部已收集歷史，末端 22% 作等序校準＋Benter 融合擬合）
    prod_pool = samples[warmup:]
    val_n = max(60, min(900, int(len(prod_pool) * 0.22)))
    prod_model = PlackettLuceModel(l2=l2)
    prod_model.fit(prod_pool[:-val_n] if len(prod_pool) > val_n + 40 else prod_pool, init_weights=prev_weights)
    if len(prod_pool) > val_n + 40:
        tr_val_p = prod_pool[-val_n:]
        prod_model.calibrate(tr_val_p)
        pb = fit_benter_blend(_build_benter_val_items(prod_model, tr_val_p))
        prod_model.benter_alpha = pb["alpha"]
        prod_model.benter_beta = pb["beta"]
        prod_model.blend_place_gammas = pb["blend_place_gammas"]
        prod_model.blend_place_cal = pb["blend_place_cal"]

    # 嚴格本金保護閘口：只有 Combined LogLoss < Market LogLoss 且至少一項 0 回扣融合策略 ROI > 0 才算通過！
    m = summary["metrics"]
    b_strats = [summary["strategies"][k]["roi"] for k in ("blend_win_ev_cap", "blend_place_p45", "blend_qpl_p24")]
    gate_passed = bool(
        m["win_logloss_blend"] is not None
        and m["win_logloss_market"] is not None
        and m["win_logloss_blend"] < m["win_logloss_market"]
        and any(roi > 0.0 for roi in b_strats)
    )
    prod_model.validation_gate_passed = gate_passed
    prod_model.validation_summary = {
        "oos_races": summary["dataset"]["oos_races"],
        "win_logloss_model": m["win_logloss_model"],
        "win_logloss_blend": m["win_logloss_blend"],
        "win_logloss_market": m["win_logloss_market"],
        "best_blend_roi": max(b_strats),
    }

    summary["validation_gate_passed"] = gate_passed
    summary["production_model"] = {
        "train_races": prod_model.train_races,
        "temperature": prod_model.temperature,
        "place_gammas": prod_model.place_gammas,
        "place_cal": prod_model.place_cal,
        "benter_alpha": prod_model.benter_alpha,
        "benter_beta": prod_model.benter_beta,
        "blend_place_gammas": prod_model.blend_place_gammas,
        "blend_place_cal": prod_model.blend_place_cal,
        "top_weights": prod_model.top_feature_weights(14),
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
    cfg: StrategyConfig,
) -> dict[str, Any]:
    win_ll_model = win_ll_unif = win_ll_mkt = win_ll_blend = 0.0
    win_n = mkt_n = blend_n = 0
    pla_ll_model = pla_brier = win_brier = 0.0
    pla_ll_blend = pla_brier_blend = 0.0
    runner_n = blend_runner_n = 0

    win_bins = [(0.0, 0.06), (0.06, 0.12), (0.12, 0.18), (0.18, 0.25), (0.25, 1.0)]
    pla_bins = [(0.0, 0.18), (0.18, 0.30), (0.30, 0.42), (0.42, 0.55), (0.55, 1.0)]
    win_cal = [[0, 0.0, 0] for _ in win_bins]
    pla_cal = [[0, 0.0, 0] for _ in pla_bins]
    bpla_cal = [[0, 0.0, 0] for _ in pla_bins]

    strats: dict[str, dict[str, float]] = {
        "pure_win_top1": {"bets": 0, "hits": 0, "ret": 0.0},
        "pure_place_p45": {"bets": 0, "hits": 0, "ret": 0.0},
        "pure_qpl_p24": {"bets": 0, "hits": 0, "ret": 0.0},
        "blend_win_ev_cap": {"bets": 0, "hits": 0, "ret": 0.0},
        "blend_win_ev_cap_strict": {"bets": 0, "hits": 0, "ret": 0.0},
        "blend_place_p45": {"bets": 0, "hits": 0, "ret": 0.0},
        "blend_qpl_p24": {"bets": 0, "hits": 0, "ret": 0.0},
    }

    # 分層熱門排雷統計（按賠率層 1.5-2.8 vs 2.8-4.5 獨立比較！）
    trap_tiers: dict[str, dict[str, dict[str, float]]] = {
        "1.5-2.8": {
            "flagged": {"n": 0, "wins": 0, "places": 0, "win_ret": 0.0},
            "unflagged": {"n": 0, "wins": 0, "places": 0, "win_ret": 0.0},
        },
        "2.8-4.5": {
            "flagged": {"n": 0, "wins": 0, "places": 0, "win_ret": 0.0},
            "unflagged": {"n": 0, "wins": 0, "places": 0, "win_ret": 0.0},
        },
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
                # 嚴格同場配對比較市場基準 vs Benter 融合（杜絕因缺單匹賠率造成樣本偏差！）
                if r.get("market_p") and r.get("p_blend_win"):
                    win_ll_mkt -= math.log(max(1e-6, r["market_p"]))
                    win_ll_blend -= math.log(max(1e-6, r["p_blend_win"]))
                    mkt_n += 1
                    blend_n += 1
            if r.get("p_blend_place") is not None:
                blend_runner_n += 1
                ppb = max(1e-6, min(1.0 - 1e-6, r["p_blend_place"]))
                pla_brier_blend += (ppb - r["y_pla"]) ** 2
                pla_ll_blend -= r["y_pla"] * math.log(ppb) + (1 - r["y_pla"]) * math.log(1 - ppb)
                for idx_b, (lo, hi) in enumerate(pla_bins):
                    if lo <= ppb < hi:
                        bpla_cal[idx_b][0] += 1
                        bpla_cal[idx_b][1] += ppb
                        bpla_cal[idx_b][2] += r["y_pla"]
                        break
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

        # P3 分層排雷檢驗（1.5–2.8 vs 2.8–4.5，同賠率層對比！）
        favs = sorted(
            [r for r in rns if r.get("final_win_odds") and cfg.fav_min_odds <= r["final_win_odds"] <= cfg.fav_max_odds],
            key=lambda x: x["final_win_odds"],
        )[:2]
        for fv in favs:
            tier = odds_tier(fv["final_win_odds"])
            grp = trap_tiers[tier]["flagged" if fv["is_trap"] else "unflagged"]
            grp["n"] += 1
            grp["wins"] += fv["y_win"]
            grp["places"] += fv["y_pla"]
            grp["win_ret"] += fv["win_ret"]

        clean_race = rc["low_exp_ratio"] <= cfg.max_low_exp_ratio and "GRIFFIN" not in str(rc.get("race_class") or "").upper()

        # 純模型基準
        top_w = max(rns, key=lambda r: r["p_win"])
        strats["pure_win_top1"]["bets"] += 1
        strats["pure_win_top1"]["hits"] += top_w["y_win"]
        strats["pure_win_top1"]["ret"] += top_w["win_ret"]

        top_p = max(rns, key=lambda r: r["p_place"])
        if clean_race and top_p["n_prior_runs"] >= 2 and top_p["p_place"] >= cfg.place_min_prob and top_p["vet_recent"] < 1.0:
            strats["pure_place_p45"]["bets"] += 1
            strats["pure_place_p45"]["hits"] += top_p["y_pla"]
            strats["pure_place_p45"]["ret"] += top_p["pla_ret"]

        top2_p = sorted(rns, key=lambda r: -r["p_place"])[:2]
        if clean_race and len(top2_p) == 2:
            a, b = sorted([top2_p[0]["horse_no"], top2_p[1]["horse_no"]])
            qkey = f"{a},{b}"
            if rc["qpl_probs"].get(qkey, 0.0) >= cfg.qpl_min_prob and top2_p[0]["n_prior_runs"] >= 2 and top2_p[1]["n_prior_runs"] >= 2:
                qret = rc["qpl_div"].get(qkey, 0.0)
                strats["pure_qpl_p24"]["bets"] += 1
                strats["pure_qpl_p24"]["hits"] += 1 if qret > 0 else 0
                strats["pure_qpl_p24"]["ret"] += qret

        # P2 Bill Benter 融合決策策略（0 回扣，含 EV 上限帽）
        if clean_race and all(r.get("p_blend_win") is not None for r in rns):
            # 獨贏：高勝率 + EV 上限帽 (0.03 <= EV_blend <= 0.22)
            for cand in sorted(rns, key=lambda r: -r["p_blend_win"])[:2]:
                fo = cand.get("final_win_odds")
                if cand["n_prior_runs"] >= 2 and cand["vet_recent"] < 1.0 and cand["vet_30d"] < 1.0 and fo and fo <= cfg.win_max_odds and cand["p_blend_win"] >= cfg.win_min_prob:
                    ev_b = cand["p_blend_win"] * fo - 1.0
                    if cfg.win_min_ev <= ev_b <= cfg.win_max_ev:
                        strats["blend_win_ev_cap"]["bets"] += 1
                        strats["blend_win_ev_cap"]["hits"] += cand["y_win"]
                        strats["blend_win_ev_cap"]["ret"] += cand["win_ret"]
                        break

            # 獨贏嚴格版：模型亦認同（p_model > p_market）且 EV_blend in [0.05, 0.20]
            for cand in sorted(rns, key=lambda r: -r["p_blend_win"])[:2]:
                fo = cand.get("final_win_odds")
                if cand["n_prior_runs"] >= 2 and cand["vet_recent"] < 1.0 and cand["vet_30d"] < 1.0 and fo and fo <= 8.0 and cand["p_blend_win"] >= 0.20:
                    ev_b = cand["p_blend_win"] * fo - 1.0
                    if 0.05 <= ev_b <= 0.20 and cand["p_win"] > (cand.get("market_p") or 0.0):
                        strats["blend_win_ev_cap_strict"]["bets"] += 1
                        strats["blend_win_ev_cap_strict"]["hits"] += cand["y_win"]
                        strats["blend_win_ev_cap_strict"]["ret"] += cand["win_ret"]
                        break

            # 位置：融合機率首選 p_blend_place >= 45%（歷史無開跑前位置賠率，以純融合門檻＋模型正向支持測試）
            top_bp = max(rns, key=lambda r: r["p_blend_place"])
            if top_bp["n_prior_runs"] >= 2 and top_bp["vet_recent"] < 1.0 and top_bp["vet_30d"] < 1.0 and top_bp["p_blend_place"] >= cfg.place_min_prob:
                if top_bp["p_win"] >= (top_bp.get("market_p") or 0.0):  # 模型相對市場有正增量
                    strats["blend_place_p45"]["bets"] += 1
                    strats["blend_place_p45"]["hits"] += top_bp["y_pla"]
                    strats["blend_place_p45"]["ret"] += top_bp["pla_ret"]

            # 位置Q：融合前列兩匹組合 p_blend_qpl >= 24% 且至少一匹有純實力正向增量
            top2_bp = sorted(rns, key=lambda r: -r["p_blend_place"])[:2]
            if len(top2_bp) == 2:
                a, b = sorted([top2_bp[0]["horse_no"], top2_bp[1]["horse_no"]])
                qkey = f"{a},{b}"
                bqp = rc["blend_qpl_probs"].get(qkey, 0.0)
                if (
                    bqp >= cfg.qpl_min_prob
                    and top2_bp[0]["n_prior_runs"] >= 2
                    and top2_bp[1]["n_prior_runs"] >= 2
                    and top2_bp[0]["vet_recent"] < 1.0
                    and top2_bp[1]["vet_recent"] < 1.0
                    and (top2_bp[0]["p_win"] >= (top2_bp[0].get("market_p") or 0.0) or top2_bp[1]["p_win"] >= (top2_bp[1].get("market_p") or 0.0))
                ):
                    qret = rc["qpl_div"].get(qkey, 0.0)
                    strats["blend_qpl_p24"]["bets"] += 1
                    strats["blend_qpl_p24"]["hits"] += 1 if qret > 0 else 0
                    strats["blend_qpl_p24"]["ret"] += qret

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

    def _fmt_cal(bins, cal):
        return [
            {
                "bin": f"{lo:.0%}-{hi:.0%}",
                "n": cal[i][0],
                "pred_mean": round(cal[i][1] / cal[i][0], 4) if cal[i][0] else 0.0,
                "actual_rate": round(cal[i][2] / cal[i][0], 4) if cal[i][0] else 0.0,
                "err": round((cal[i][1] - cal[i][2]) / cal[i][0], 4) if cal[i][0] else 0.0,
            }
            for i, (lo, hi) in enumerate(bins)
        ]

    avg_alpha = round(sum(b["alpha"] for b in block_logs) / max(1, len(block_logs)), 4)
    avg_beta = round(sum(b["beta"] for b in block_logs) / max(1, len(block_logs)), 4)
    wll_m = round(win_ll_model / max(1, win_n), 4)
    wll_mk = round(win_ll_mkt / max(1, mkt_n), 4) if mkt_n else None
    wll_b = round(win_ll_blend / max(1, blend_n), 4) if blend_n else None

    trap_out: dict[str, Any] = {}
    for tier, sub in trap_tiers.items():
        trap_out[tier] = {}
        for k, v in sub.items():
            n = int(v["n"])
            trap_out[tier][k] = {
                "n": n,
                "win_rate": round(v["wins"] / n, 4) if n else 0.0,
                "place_rate": round(v["places"] / n, 4) if n else 0.0,
                "win_roi": round((v["win_ret"] - n) / n, 4) if n else 0.0,
            }
        trap_out[tier]["roi_diff_flagged_minus_unflagged"] = round(
            trap_out[tier]["flagged"]["win_roi"] - trap_out[tier]["unflagged"]["win_roi"], 4
        )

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
            "win_logloss_uniform": round(win_ll_unif / max(1, win_n), 4),
            "win_logloss_model": wll_m,
            "win_logloss_market": wll_mk,
            "win_logloss_blend": wll_b,
            "blend_vs_market_delta": round(wll_b - wll_mk, 4) if (wll_b is not None and wll_mk is not None) else None,
            "avg_benter_alpha": avg_alpha,
            "avg_benter_beta": avg_beta,
            "win_brier": round(win_brier / max(1, runner_n), 5),
            "place_logloss": round(pla_ll_model / max(1, runner_n), 4),
            "place_brier": round(pla_brier / max(1, runner_n), 5),
            "blend_place_logloss": round(pla_ll_blend / max(1, blend_runner_n), 4) if blend_runner_n else None,
            "blend_place_brier": round(pla_brier_blend / max(1, blend_runner_n), 5) if blend_runner_n else None,
        },
        "win_calibration": _fmt_cal(win_bins, win_cal),
        "place_calibration": _fmt_cal(pla_bins, pla_cal),
        "blend_place_calibration": _fmt_cal(pla_bins, bpla_cal),
        "strategies": {k: _fmt_strat(v) for k, v in strats.items()},
        "favourite_trap_stratified": trap_out,
        "blocks": block_logs,
    }


def render_walkforward_markdown(s: dict[str, Any]) -> str:
    ds = s["dataset"]
    m = s["metrics"]
    pm = s["production_model"]
    gate = "✅ 通過實戰門檻" if s.get("validation_gate_passed") else "🧪 模擬進化驗證中・勿落真錢（未同時達成 Combined LogLoss < 市場 且 0 回扣 ROI > 0%）"
    delta_s = f"{m['blend_vs_market_delta']:+.4f}" if m["blend_vs_market_delta"] is not None else "N/A"
    lines = [
        "# HKJC 純實力模型 v2.0 Walk-Forward 嚴格盲測報告",
        "",
        f"> 生成時間：{s['generated_hkt']}｜狀態：**{gate}**",
        "> 紀律：第一階段純實力訓練 **100% 零賠率輸入＋Zero Lookahead**；第二階段 Bill Benter 後置融合 `(α, β)` 嚴格於過去驗證集滾動擬合，絕無偷睇未來。",
        "",
        "## 1. 樣本範圍與資料披露",
        f"- **已入庫總賽事**：`{ds['total_races']}` 場（`{ds['date_from']}` 至 `{ds['date_to']}`）",
        f"- **冷啟動熱身**：前 `{ds['warmup_races']}` 場僅用於初始化 HistoryIndex",
        f"- **嚴格樣本外盲測（OOS）**：`{ds['oos_races']}` 場（`{ds['oos_from']}` 至 `{ds['oos_to']}`），每區塊只用過去數據重訓與校準",
        "- **歷史賠率限制**：官方歷史賽果只存最終獨贏賠率與勝出組別派彩（0 回扣口徑，已扣 17.5% 抽水），故 Place / QPL 策略以融合機率＋純實力正向增量門檻檢驗，絕不偷睇開跑後派彩。",
        "",
        "## 2. 黃金指標：純實力 vs 市場 vs Bill Benter 兩階段融合（OOS）",
        "| 指標 | 均勻隨機 | 純實力模型 (v2.0 零賠率) | 市場最終賠率基準 | **Benter 兩階段融合** | 融合 vs 市場 Δ |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 獨贏 Win LogLoss（越低越好） | `{m['win_logloss_uniform']:.4f}` | **`{m['win_logloss_model']:.4f}`** | `{m['win_logloss_market']}` | **`{m['win_logloss_blend']}`** | **`{delta_s}`** |",
        f"| 位置 Place LogLoss / Brier | — | `{m['place_logloss']:.4f}` / `{m['place_brier']:.5f}` | — | `{m['blend_place_logloss']}` / `{m['blend_place_brier']}` | — |",
        f"- 滾動平均 Benter 融合權重：`α (純實力) = {m['avg_benter_alpha']}`、`β (市場) = {m['avg_benter_beta']}`",
        "",
        "## 3. 信心度分層校準表（檢查 55%+ 上尾誤差）",
        "### 純實力模型 位置（Place，分場容 γ ＋ 單調等序 PAVA 校準後）",
        "| 預測入圍率區間 | 樣本匹次 | 模型平均入圍率 | 實際入圍率 | 校準誤差 (預−實) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in s["place_calibration"]:
        lines.append(f"| {row['bin']} | {row['n']} | {row['pred_mean']:.1%} | {row['actual_rate']:.1%} | `{row['err']:+.1%}` |")

    lines += [
        "",
        "### Benter 融合 位置（Place，分場容 γ ＋ 單調等序 PAVA 校準後）",
        "| 預測入圍率區間 | 樣本匹次 | 融合平均入圍率 | 實際入圍率 | 校準誤差 (預−實) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in s["blend_place_calibration"]:
        lines.append(f"| {row['bin']} | {row['n']} | {row['pred_mean']:.1%} | {row['actual_rate']:.1%} | `{row['err']:+.1%}` |")

    lines += [
        "",
        "## 4. 平注策略盲測（0 回扣口徑，全以官方派彩結算，1 注 = 1u）",
        "| 策略 | 注數 | 命中 | 命中率 | 淨盈虧 (u) | 平注 ROI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "pure_win_top1": "【純模型基準】獨贏每場首選",
        "pure_place_p45": "【純模型基準】位置可防守 (p≥45%)",
        "pure_qpl_p24": "【純模型基準】位置Q可防守 (p≥24%)",
        "blend_win_ev_cap": "【Benter 融合】獨贏 EV 上限帽 (p≥18%, EV 3–22%, ≤10倍)",
        "blend_win_ev_cap_strict": "【Benter 融合】獨贏嚴格正增量 (p≥20%, EV 5–20%, 模型>市場)",
        "blend_place_p45": "【Benter 融合】位置可防守＋模型正增量 (p≥45%)",
        "blend_qpl_p24": "【Benter 融合】位置Q可防守＋模型正增量 (p≥24%)",
    }
    for k, label in labels.items():
        st = s["strategies"][k]
        lines.append(f"| {label} | {st['bets']} | {st['hits']} | {st['hit_rate']:.1%} | `{st['net_u']:+.2f}u` | `{st['roi']:+.1%}` |")

    lines += [
        "",
        "## 5. 「純結構焦點熱門排雷區」按賠率分層盲測（驗證同層內 ROI 差值 ≥ -5%）",
        "| 賠率分層 | 分組 | 匹次 | 實際勝出率 | 實際入圍率 | 盲追獨贏平注 ROI | 標記−未標記 ROI 差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tier, td in s["favourite_trap_stratified"].items():
        f = td["flagged"]
        u = td["unflagged"]
        diff = td["roi_diff_flagged_minus_unflagged"]
        lines.append(f"| `{tier}` 倍 | 被標記純結構排雷 | {f['n']} | {f['win_rate']:.1%} | {f['place_rate']:.1%} | `{f['win_roi']:+.1%}` | **`{diff:+.1%}`** |")
        lines.append(f"| `{tier}` 倍 | 未觸發排雷 | {u['n']} | {u['win_rate']:.1%} | {u['place_rate']:.1%} | `{u['win_roi']:+.1%}` | — |")

    lines += [
        "",
        "## 6. 生產模型參數摘要（全樣本擬合＋末端校準）",
        f"- 訓練場數：`{pm['train_races']}`｜溫度 `τ = {pm['temperature']}`｜分場容 `γ = {pm['place_gammas']}`｜位置 Platt `{pm['place_cal']}`",
        f"- Benter 後置融合：`α = {pm['benter_alpha']}`、`β = {pm['benter_beta']}`｜融合位置 `γ = {pm['blend_place_gammas']}`｜Platt `{pm['blend_place_cal']}`",
        "- 權重絕對值前 12 純實力特徵：" + "、".join(f"`{k}` ({v:+.3f})" for k, v in pm["top_weights"][:12]),
        "",
    ]
    return "\n".join(lines)
