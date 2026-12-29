"""Argon HKJC Racing — 24/7 四階段自動化巡邏、永久鎖定、臨場紅線與完場全階段核銷引擎。

四個時間段（按每場開跑倒數 HKT）：
  1. DECLARATION  (>18h)      ：排位一出即鎖定純實力初選、模型機率與開盤賠率
  2. MORNING      (4.5h–18h)  ：賽日早上覆核掛牌、退出馬與早盤賠率
  3. PRE_RACE     (1.25h–4.5h)：賽前 ~2 小時二次覆核水位走勢與條件變化
  4. FINAL_GUARD  (0.15h–1.25h)：臨場最後安檢，觸發硬紅線即轉 CANCEL，否則發出 GO

紀律：
- 每個階段首次鎖定嘅推介、水位、模型機率**永不被後續巡邏覆蓋**。
- 賽後自動抓取香港賽馬會官方最終賽果與派彩，對全部 4 個時間段獨立結算（包括後期 CANCEL 場次），
  並計算「後期 CANCEL 避雷淨價值」寫入 JSONL 帳本。
- 同步生成公開看板 `docs/autopilot_latest.md`、100% 雙盲原始資料包 `docs/daily_raw_packet.md`、
  以及戰績看板與兩張深色 SVG 圖表。
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hkjc_racing import DATA_DIR, ROOT_DIR
from hkjc_racing import history as H
from hkjc_racing import live
from hkjc_racing import parsers as P
from hkjc_racing.backtest import MODEL_PATH, build_chronological_features, load_history_dataset, run_walkforward
from hkjc_racing.charts import LEDGER_PATH, STAGE_LEDGER_PATH, regenerate_charts_and_results
from hkjc_racing.features import HistoryIndex
from hkjc_racing.http import Fetcher
from hkjc_racing.model import PlackettLuceModel
from hkjc_racing.notify import notify_all
from hkjc_racing.raw_packet import RAW_PACKET_PATH, write_daily_raw_packet
from hkjc_racing.strategy import StrategyConfig, check_red_lines, evaluate_race_picks
from hkjc_racing.trackwork import extract_trackwork_features, records_from_local_trackwork_entry

SIM_TAG = "[🧪 模擬進化驗證中・勿落真錢]"
LOCAL_VENUES = ("ST", "HV")

HKT = timezone(timedelta(hours=8))
STATE_PATH = DATA_DIR / "autopilot_state.json"
LATEST_MD_PATH = ROOT_DIR / "docs" / "autopilot_latest.md"


def _now_hkt() -> datetime:
    return datetime.now(HKT)


def is_racing_day_for_notify(
    now: datetime,
    active_meeting: dict[str, Any] | None,
    settled: list[dict[str, Any]] | None = None,
) -> bool:
    """只喺香港本地賽日（ST / HV 當日，或夜馬尾場後 00:00–02:59 HKT 即晚核銷）先推送 Telegram 與電郵。

    非賽日（例如排位日、賽前一日晚間早盤、海外越洋轉播 S1/S2）仍會 24/7 自動巡邏、鎖定並更新 GitHub 看板，
    但完全靜音，唔會打擾用戶。
    """
    today_hkt = now.strftime("%Y-%m-%d")
    yesterday_hkt = (now - timedelta(days=1)).strftime("%Y-%m-%d")

    if active_meeting:
        rd = str(active_meeting.get("date") or "")[:10]
        venue = str(active_meeting.get("venueCode") or "").upper()
        if venue in LOCAL_VENUES and rd == today_hkt:
            return True

    for item in settled or []:
        mkey = str(item.get("meeting") or "")
        parts = mkey.split("_")
        if len(parts) >= 2 and parts[1].upper() in LOCAL_VENUES:
            s_date = parts[0][:10]
            if s_date == today_hkt:
                return True
            if now.hour < 3 and s_date == yesterday_hkt:
                return True

    return False


def _load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"meetings": {}, "updated_hkt": None}


def _save_state(state: dict[str, Any], path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    now = _now_hkt()
    state["updated_hkt"] = now.strftime("%Y-%m-%d %H:%M HKT")
    state["last_scan_utc"] = now.astimezone(timezone.utc).isoformat()
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def classify_stage(hours_to_post: float) -> str | None:
    if hours_to_post > 18.0:
        return "DECLARATION"
    if hours_to_post > 4.5:
        return "MORNING"
    if hours_to_post > 1.25:
        return "PRE_RACE"
    if hours_to_post > 0.10:
        return "FINAL_GUARD"
    return None


def adaptive_interval_minutes(now: datetime, state: dict[str, Any]) -> tuple[int, str]:
    """按距離開跑時間動態調整巡邏頻率（愈接近開跑愈密；非賽日極速跳過唔浪費資源）。

    回傳 (最小執行間隔分鐘, 當前節奏標籤)：
      - 開跑前 ≤75 分鐘至尾場結束：每 5 分鐘（GitHub Actions 最高頻率）
      - 開跑前 1.25–4.5 小時：每 15 分鐘
      - 賽日早上（開跑前 4.5–18 小時）：每 30 分鐘
      - 尾場完場等待官方派彩核銷：每 10 分鐘
      - 非賽日／開跑前 >18 小時：每 120 分鐘
    """
    best_min = 120
    best_tag = "OFF_DAY_2H"
    for mkey, mdata in (state.get("meetings") or {}).items():
        if mdata.get("settled"):
            continue
        venue = str(mdata.get("venue") or (mkey.split("_")[1] if "_" in mkey else "")).upper()
        if venue and venue not in LOCAL_VENUES:
            continue
        fp_s = mdata.get("first_post_time")
        lp_s = mdata.get("last_post_time")
        if not fp_s and not lp_s:
            return 30, "UNKNOWN_POST_30M"
        try:
            fp = datetime.fromisoformat(fp_s) if fp_s else datetime.fromisoformat(lp_s)
            lp = datetime.fromisoformat(lp_s) if lp_s else fp
        except ValueError:
            continue
        hrs_to_first = (fp - now).total_seconds() / 3600.0
        hrs_after_last = (now - lp).total_seconds() / 3600.0
        if hrs_after_last >= 0.5:
            # 尾場已跑完，密啲檢查官方派彩一出即核銷
            if 10 < best_min:
                best_min, best_tag = 10, "SETTLE_WATCH_10M"
        elif hrs_to_first <= 1.25:
            # 臨場 75 分鐘黃金窗至全晚賽程進行中：每 5 分鐘全速監控！
            return 4, "RACE_LIVE_5M"
        elif hrs_to_first <= 4.5:
            if 15 < best_min:
                best_min, best_tag = 15, "PRE_RACE_15M"
        elif hrs_to_first <= 18.0:
            if 30 < best_min:
                best_min, best_tag = 30, "RACE_MORNING_30M"
    return best_min, best_tag


def _parse_pool_odds(pool_resp: dict[str, Any]) -> dict[str, Any]:
    """從 live.fetch_pool_odds 抽出 WIN / PLA / QPL 賠率對照表。"""
    out: dict[str, Any] = {"WIN": {}, "PLA": {}, "QPL": {}}
    pools = (pool_resp or {}).get("pools") or {}
    for ptype, pdata in pools.items():
        if ptype not in ("WIN", "PLA", "QPL"):
            continue
        nodes = pdata.get("nodes") or pdata.get("oddsNodes") or []
        for node in nodes:
            comb = str(node.get("comb") or node.get("combString") or "").strip()
            val_raw = node.get("odds") if node.get("odds") is not None else node.get("oddsValue")
            if not comb or val_raw is None or str(val_raw).strip() == "":
                continue
            try:
                val = float(val_raw)
            except ValueError:
                continue
            if ptype in ("WIN", "PLA"):
                if comb.isdigit():
                    out[ptype][int(comb)] = val
            else:
                nums = sorted(int(x) for x in re.findall(r"\d+", comb))
                if len(nums) == 2:
                    out["QPL"][f"{nums[0]},{nums[1]}"] = val
    return out


def _normalize_live_race(race_block: dict[str, Any], runners_block: dict[str, Any], race_date: str, venue: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    track_en = ((race_block.get("raceTrack") or {}).get("description_en") or "TURF").upper()
    track = "AWT" if "ALL WEATHER" in track_en else "TURF"
    course_code = (race_block.get("raceCourse") or {}).get("displayCode") or "A"
    post_raw = str(race_block.get("postTime") or "")
    race_meta = {
        "race_date": race_date,
        "venue": venue,
        "race_no": int(race_block["no"]),
        "race_name_en": race_block.get("raceName_en") or "",
        "race_name_ch": race_block.get("raceName_ch") or "",
        "post_time": post_raw,
        "post_time_hkt": post_raw[11:16] if len(post_raw) >= 16 else post_raw,
        "distance": int(race_block.get("distance") or 1200),
        "going": str(race_block.get("go_en") or "GOOD").upper(),
        "going_ch": race_block.get("go_ch") or "",
        "track": track,
        "course": str(course_code).upper(),
        "race_class": race_block.get("raceClass_en") or f"Class {race_block.get('claCode') or ''}".strip(),
    }
    runners: list[dict[str, Any]] = []
    for rn in (runners_block.get("runners") or []):
        status = str(rn.get("status") or "").lower()
        if status in ("standby", "scratched", "withdrawn") or not str(rn.get("no") or "").isdigit():
            continue
        horse = rn.get("horse") or {}
        jock = rn.get("jockey") or {}
        trn = rn.get("trainer") or {}
        rtg_s = str(rn.get("currentRating") or "").strip()
        wt_s = str(rn.get("handicapWeight") or "").strip()
        dr_s = str(rn.get("barrierDrawNumber") or "").strip()
        runners.append(
            {
                "horse_no": int(rn["no"]),
                "horse_id": horse.get("id"),
                "brand": horse.get("code"),
                "horse_name": rn.get("name_en"),
                "horse_name_ch": rn.get("name_ch"),
                "draw": int(dr_s) if dr_s.isdigit() else None,
                "actual_wt": int(wt_s) if wt_s.isdigit() else None,
                "allowance": str(rn.get("allowance") or "").strip(),
                "rating": int(rtg_s) if rtg_s.isdigit() else None,
                "gear": rn.get("gearInfo") or None,
                "last6": rn.get("last6run") or None,
                "jockey_id": jock.get("code"),
                "jockey": jock.get("name_en"),
                "jockey_ch": jock.get("name_ch"),
                "trainer_id": trn.get("code"),
                "trainer": trn.get("name_en"),
                "trainer_ch": trn.get("name_ch"),
            }
        )
    runners.sort(key=lambda r: r["horse_no"])
    return race_meta, runners


def _settle_pick(pick: dict[str, Any], dividends: dict[str, list[dict[str, Any]]]) -> tuple[str, float, float]:
    """用馬會官方派彩結算單注（1u = HK$10）。回傳 (outcome, official_mult, pnl_u)。"""
    bt = pick["bet_type"]
    sel = str(pick["selection"]).strip()
    pool_map = {"WIN": "WIN", "PLACE": "PLACE", "QPL": "QUINELLA_PLACE"}
    rows = dividends.get(pool_map[bt]) or []
    mult = 0.0
    for row in rows:
        comb = str(row.get("comb") or "").strip()
        if "," in comb:
            comb = ",".join(str(x) for x in sorted(int(z) for z in comb.split(",") if z.strip().isdigit()))
        if comb == sel and row.get("div") is not None:
            mult = round(float(row["div"]) / 10.0, 3)
            break
    if mult > 0:
        return "HIT", mult, round(mult - 1.0, 2)
    return "MISS", 0.0, -1.0


def settle_completed_meetings(
    fetcher: Fetcher,
    state: dict[str, Any],
    ledger_path: Path = LEDGER_PATH,
    stage_ledger_path: Path = STAGE_LEDGER_PATH,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """對所有已完賽但未核銷嘅賽日抓官方賽果與派彩，獨立結算全部 4 個時間段＋CANCEL 避雷價值。"""
    now = _now_hkt()
    settled_summaries: list[dict[str, Any]] = []

    for mkey, mdata in list((state.get("meetings") or {}).items()):
        if mdata.get("settled"):
            continue
        rd = mdata.get("race_date")
        venue = str(mdata.get("venue") or "").upper()
        if not rd or venue not in LOCAL_VENUES:
            continue
        # 判斷是否已過尾場開跑時間 ≥ 75 分鐘，或已過賽日
        last_post = mdata.get("last_post_time")
        ready = False
        if last_post:
            try:
                lp = datetime.fromisoformat(last_post)
                ready = now >= lp + timedelta(minutes=75)
            except ValueError:
                ready = rd < now.strftime("%Y-%m-%d")
        else:
            ready = rd < now.strftime("%Y-%m-%d")
        if not ready:
            continue

        try:
            official = H.fetch_meeting(fetcher, rd, venue)
        except Exception:  # noqa: BLE001
            continue
        if not official.get("races"):
            continue

        # 同時把完場賽果追加進歷史庫，保持歷史庫永遠最新
        if not dry_run:
            store = H.Store()
            if not store.is_done(f"meeting:{rd}"):
                H.save_meeting(store, official)

        race_divs = {int(r["race_no"]): (r.get("dividends") or {}) for r in official["races"]}
        stage_rows_new: list[dict[str, Any]] = []
        go_rows_new: list[dict[str, Any]] = []

        for rno_s, rstate in sorted((mdata.get("races") or {}).items(), key=lambda kv: int(kv[0])):
            rno = int(rno_s)
            divs = race_divs.get(rno)
            if divs is None:
                continue
            stages = rstate.get("stages") or {}
            fg = stages.get("FINAL_GUARD") or {}
            fg_decision = fg.get("decision")

            # 獨立核銷全部 4 個已鎖定階段
            for st_name in ("DECLARATION", "MORNING", "PRE_RACE", "FINAL_GUARD"):
                lock = stages.get(st_name)
                if not lock or not lock.get("primary_pick"):
                    continue
                pick = lock["primary_pick"]
                decision = lock.get("decision", "GO")
                outcome, mult, pnl = _settle_pick(pick, divs)
                row = {
                    "race_date": rd,
                    "venue": venue,
                    "race_no": rno,
                    "stage": st_name,
                    "decision": decision,
                    "bet_type": pick["bet_type"],
                    "selection": pick["selection"],
                    "horse_name": pick.get("horse_name"),
                    "model_prob": pick["model_prob"],
                    "locked_odds": pick.get("market_odds"),
                    "official_mult": mult,
                    "outcome": outcome,
                    "pnl_u": pnl,
                    "settled_hkt": now.strftime("%Y-%m-%d %H:%M HKT"),
                }
                stage_rows_new.append(row)
                if st_name == "FINAL_GUARD" and decision == "GO":
                    go_rows_new.append(row)

            # 若後期於 FINAL_GUARD 被 CANCEL，尋找最後一個曾經有鎖定推介嘅前期階段作「避雷價值」檢驗
            if fg_decision == "CANCEL":
                prev_pick = None
                prev_stage = None
                for st_name in ("PRE_RACE", "MORNING", "DECLARATION"):
                    lk = stages.get(st_name)
                    if lk and lk.get("primary_pick"):
                        prev_pick = lk["primary_pick"]
                        prev_stage = st_name
                        break
                if prev_pick:
                    outcome, mult, hyp_pnl = _settle_pick(prev_pick, divs)
                    stage_rows_new.append(
                        {
                            "race_date": rd,
                            "venue": venue,
                            "race_no": rno,
                            "stage": "CANCEL_AUDIT",
                            "from_stage": prev_stage,
                            "decision": "CANCEL",
                            "cancel_reasons": fg.get("cancel_reasons") or [],
                            "bet_type": prev_pick["bet_type"],
                            "selection": prev_pick["selection"],
                            "horse_name": prev_pick.get("horse_name"),
                            "model_prob": prev_pick["model_prob"],
                            "locked_odds": prev_pick.get("market_odds"),
                            "official_mult": mult,
                            "outcome": outcome,
                            "hypothetical_pnl_u": hyp_pnl,
                            "cancel_avoidance_u": round(-hyp_pnl, 2),
                            "settled_hkt": now.strftime("%Y-%m-%d %H:%M HKT"),
                        }
                    )

        if not dry_run:
            _append_jsonl(stage_ledger_path, stage_rows_new)
            _append_jsonl(ledger_path, go_rows_new)
            mdata["settled"] = True
            mdata["settled_hkt"] = now.strftime("%Y-%m-%d %H:%M HKT")
        settled_summaries.append(
            {
                "meeting": mkey,
                "go_settled": len(go_rows_new),
                "go_net_u": round(sum(r["pnl_u"] for r in go_rows_new), 2),
                "stage_rows": len(stage_rows_new),
            }
        )
    return settled_summaries


def _ensure_model_and_index(cutoff_date: str) -> tuple[PlackettLuceModel, HistoryIndex]:
    ds = load_history_dataset()
    # 只載入嚴格早於 cutoff_date 嘅賽日，杜絕任何未來或同日資料洩漏
    filtered_by_date = {d: v for d, v in ds["by_date"].items() if d < cutoff_date}
    ds_cut = dict(ds, by_date=filtered_by_date)
    _, idx = build_chronological_features(ds_cut)
    if MODEL_PATH.exists():
        model = PlackettLuceModel.load(MODEL_PATH)
    else:
        run_walkforward(save_model=True, write_report=True)
        model = PlackettLuceModel.load(MODEL_PATH)
    return model, idx


def render_autopilot_latest_md(
    meeting_meta: dict[str, Any],
    evaluations: list[dict[str, Any]],
    mstate: dict[str, Any],
    model: PlackettLuceModel,
    changes: list[dict[str, Any]],
) -> str:
    now_hkt = _now_hkt().strftime("%Y-%m-%d %H:%M HKT")
    rd = meeting_meta["race_date"]
    venue = meeting_meta["venue"]
    venue_zh = "沙田 (ST)" if venue == "ST" else ("快活谷 (HV)" if venue == "HV" else venue)
    prefix = "" if model.validation_gate_passed else f"{SIM_TAG} "
    lines = [
        f"# {prefix}Argon HKJC Racing — 賽日純實力分析與四時段監控看板",
        "",
        f"> 賽日：**{rd} {venue_zh}**｜更新：{now_hkt}｜模型：v2.0 Plackett-Luce（零賠率 `train={model.train_races}` 場）＋ Benter 融合（`α={model.benter_alpha}`，`β={model.benter_beta}`）",
        "> 紀律聲明：本看板所有數據誠實公開，絕不保證盈利；`FINAL_GUARD` 永久禁止臨場換馬，只作 `GO / CANCEL` 紅線安檢。賽前原始雙盲資料見 [daily_raw_packet.md](daily_raw_packet.md)，歷史核銷戰績見 [results.md](results.md)。",
        "",
    ]

    # 今期鎖定總覽
    lines += [
        "## 1. 今期賽事進度與四階段鎖定總覽",
        "| 場次 | 開跑 (HKT) | 路程／草泥／掛牌 | 步速形勢 | 排位日 | 早盤 | 賽前 2h | 臨場 GO/CANCEL | 熱門排雷 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    races_st = mstate.get("races") or {}
    for ev in evaluations:
        rno = int(ev["race_no"])
        rs = races_st.get(str(rno)) or {}
        stgs = rs.get("stages") or {}

        def _fmt_stg(name: str) -> str:
            lk = stgs.get(name)
            if not lk:
                return "—"
            if lk.get("decision") == "CANCEL":
                return "CANCEL"
            pk = lk.get("primary_pick")
            if not pk:
                return "觀望"
            return f"{pk['bet_type']} #{pk['selection']} ({pk['market_odds']:.1f})"

        trap_s = "、".join(f"#{t['horse_no']}{t['horse_name']}" for t in ev["favourite_traps"]) or "無"
        lines.append(
            f"| R{rno} | {ev.get('post_time_hkt','')} | {ev['distance']}m {ev['track']}({ev['course']}) {ev['going']} | {ev['pace_map']['label']} | {_fmt_stg('DECLARATION')} | {_fmt_stg('MORNING')} | {_fmt_stg('PRE_RACE')} | **{_fmt_stg('FINAL_GUARD')}** | {trap_s} |"
        )
    lines.append("")

    # 焦點熱門排雷區
    all_traps = [(ev["race_no"], t) for ev in evaluations for t in ev["favourite_traps"]]
    lines.append("## 2. 焦點熱門排雷區（過熱／結構風險提示，提醒勿盲追）")
    if not all_traps:
        lines.append("_今期暫未發現觸發多項結構紅旗嘅過熱大熱門。_")
    else:
        for rno, t in all_traps:
            lines.append(
                f"- **R{rno} #{t['horse_no']} {t['horse_name']}**（獨贏 `{t['market_win_odds']:.1f}` 倍，市場隱含 `{t['market_implied_prob']:.1%}` vs 模型 `{t['model_win_prob']:.1%}`）："
                + "；".join(t["flags"])
            )
    lines.append("")

    # 逐場詳情
    lines.append("## 3. 逐場純實力排序、步速與候選評估")
    for ev in evaluations:
        rno = int(ev["race_no"])
        rs = races_st.get(str(rno)) or {}
        fg = (rs.get("stages") or {}).get("FINAL_GUARD") or {}
        lines += [
            f"### R{rno}｜{ev['race_class']}｜{ev['distance']}m｜{ev['track']} ({ev['course']})｜{ev['going']}（{ev['n_starters']} 匹，位置派頭 {ev['place_spots']}）",
            f"- **步速形勢**：{ev['pace_map']['label']}（領放 `{ev['pace_map']['leaders']}`、跟前 `{ev['pace_map']['on_pace']}`、後上 `{ev['pace_map']['closers']}`）",
        ]
        if ev["skip_reasons"]:
            lines.append(f"- **風險過濾（觀望）**：{'；'.join(ev['skip_reasons'])}")
        elif ev["primary_pick"]:
            pk = ev["primary_pick"]
            lines.append(
                f"- **當前符合門檻主選**：`{pk['bet_type']}` **#{pk['selection']} {pk['horse_name']}**｜模型率 `{pk['model_prob']:.1%}`（公平 `{pk['fair_odds']:.2f}`）vs 即時 `{pk['market_odds']:.2f}`（EV `{pk['ev']:+.1%}`）｜理由：{'、'.join(pk['reasons'])}"
            )
        else:
            lines.append("- **當前評估**：未有同時滿足可防守機率底線與正 EV 門檻嘅注項（寧缺勿濫，觀望）。")

        if fg.get("decision") == "CANCEL":
            lines.append(f"- **臨場紅線觸發 CANCEL**：{'；'.join(fg.get('cancel_reasons') or [])}")

        lines += [
            "",
            "| 純實力排名 | 馬號／馬名 | 檔 | 騎師 | 跑法 | 模型勝率 (公平) | 模型入圍率 (公平) | 即時 W / P |",
            "|---:|---|---:|---|---|---:|---:|---:|",
        ]
        for rk_i, r in enumerate(ev["top_ranked"], start=1):
            mw = f"{r['market_win_odds']:.1f}" if r.get("market_win_odds") else "-"
            mp = f"{r['market_place_odds']:.1f}" if r.get("market_place_odds") else "-"
            lines.append(
                f"| #{rk_i} | #{r['horse_no']} {r['horse_name']} | {r['draw'] or '-'} | {r['jockey'] or '-'} | {r['run_style']} | {r['p_win']:.1%} ({r['fair_win_odds']:.1f}) | {r['p_place']:.1%} ({r['fair_place_odds']:.1f}) | {mw} / {mp} |"
            )
        lines.append("")

    if changes:
        lines += ["## 4. 馬會最新官方異動", ""]
        for ch in changes[:20]:
            lines.append(f"- R{ch.get('raceNo') or '?'} #{ch.get('runnerNo') or '-'} `{ch.get('changeType') or ''}`：{ch.get('details') or ''}")
        lines.append("")

    return "\n".join(lines)


def resolve_final_guard(
    stages: dict[str, Any],
    pred: dict[str, Any],
    meeting_changes: list[dict[str, Any]],
    live_odds: dict[str, Any],
    cfg: StrategyConfig = StrategyConfig(),
) -> tuple[str, dict[str, Any] | None, list[str]]:
    """P0 鐵律：FINAL_GUARD 永久禁止臨場換馬，只對前期已鎖定心水執行 GO / CANCEL 紅線安檢。"""
    prev_lock = None
    for prev_s in ("PRE_RACE", "MORNING", "DECLARATION"):
        if prev_s in stages and stages[prev_s].get("primary_pick"):
            prev_lock = stages[prev_s]
            break
    if prev_lock is None:
        return ("PASS", None, [])

    locked_pick = dict(prev_lock["primary_pick"])
    cancel_reasons = check_red_lines(prev_lock, pred, meeting_changes, live_odds, cfg)
    if cancel_reasons:
        return ("CANCEL", locked_pick, cancel_reasons)

    # 保留原鎖定馬匹與玩法，僅更新臨場參考水位
    bt = locked_pick["bet_type"]
    pno = locked_pick["horse_no"]
    cur_o = None
    if bt == "WIN" and isinstance(pno, int):
        cur_o = (live_odds.get("WIN") or {}).get(pno)
    elif bt == "PLACE" and isinstance(pno, int):
        cur_o = (live_odds.get("PLA") or {}).get(pno)
    elif bt == "QPL":
        cur_o = (live_odds.get("QPL") or {}).get(locked_pick["selection"])
    if cur_o:
        locked_pick["market_odds"] = round(float(cur_o), 2)
        mp = float(locked_pick.get("model_prob") or 0.0)
        if mp > 0.0:
            locked_pick["ev"] = round(mp * float(cur_o) - 1.0, 4)
    return ("GO", locked_pick, [])


def run_autopilot(
    mode: str = "auto",
    dry_run: bool = False,
    force_notify: bool = False,
    force_scan: bool = False,
    cfg: StrategyConfig = StrategyConfig(),
) -> dict[str, Any]:
    """主入口：動態頻率節流 → 完場核銷 → 抓取最新開盤賽日 → 四階段永久鎖定 → 生成看板／原始包／圖表 → 推送通知。"""
    now = _now_hkt()
    state = _load_state()

    # 動態頻率節流：非賽日／遠離賽時極速跳過（不打請求、不寫檔、不產生多餘 commit）
    if mode == "auto" and not dry_run and not force_notify and not force_scan:
        min_mins, cadence_tag = adaptive_interval_minutes(now, state)
        last_utc_s = state.get("last_scan_utc")
        if last_utc_s:
            try:
                last_dt = datetime.fromisoformat(last_utc_s)
                elapsed_mins = (now.astimezone(timezone.utc) - last_dt).total_seconds() / 60.0
                if elapsed_mins < min_mins:
                    return {
                        "skipped": True,
                        "cadence": cadence_tag,
                        "min_interval_min": min_mins,
                        "elapsed_min": round(elapsed_mins, 1),
                    }
            except ValueError:
                pass

    fetcher = Fetcher(min_interval=0.5)
    settled: list[dict[str, Any]] = []
    if mode in ("auto", "settle"):
        settled = settle_completed_meetings(fetcher, state, dry_run=dry_run)

    blocks = live.fetch_racing_block(fetcher)
    changes_all = live.fetch_changes(fetcher)
    new_locks: list[str] = []
    cancel_alerts: list[str] = []
    go_alerts: list[str] = []

    local_blocks = [b for b in (blocks or []) if str(b.get("venueCode") or "").upper() in LOCAL_VENUES]
    active_meeting = local_blocks[0] if local_blocks else None
    evaluations: list[dict[str, Any]] = []

    if active_meeting and mode in ("auto", "scan", "precheck"):
        rd = str(active_meeting["date"])[:10]
        venue = str(active_meeting["venueCode"]).upper()
        mkey = f"{rd}_{venue}"
        model, idx = _ensure_model_and_index(rd)

        runners_blocks = live.fetch_runners(fetcher, rd, venue)
        rb_by_no = {int(r["no"]): r for r in runners_blocks}
        meeting_changes = []
        for chm in changes_all:
            if str(chm.get("date") or "")[:10] == rd:
                meeting_changes.extend(chm.get("changes") or [])

        mstate = state.setdefault("meetings", {}).setdefault(
            mkey,
            {"race_date": rd, "venue": venue, "settled": False, "races": {}, "opening_odds": {}},
        )

        races_raw_packet: list[dict[str, Any]] = []
        first_post = ""
        last_post = ""

        for rblock in active_meeting.get("races") or []:
            rno = int(rblock["no"])
            if rno not in rb_by_no:
                continue
            race_meta, runners = _normalize_live_race(rblock, rb_by_no[rno], rd, venue)
            if not runners:
                continue
            pt = race_meta["post_time"]
            if pt and (not first_post or pt < first_post):
                first_post = pt
            if pt and pt > last_post:
                last_post = pt

            # 抓即時彩池賠率（只作後置 Benter 融合、EV、排雷與原始包用，絕不入純實力特徵！）
            try:
                pool_resp = live.fetch_pool_odds(fetcher, rd, venue, rno)
                live_odds = _parse_pool_odds(pool_resp)
            except Exception:  # noqa: BLE001
                live_odds = {"WIN": {}, "PLA": {}, "QPL": {}}

            # P1.5：抓該場賽日實時晨操（localtrackwork），供雙盲原始包＋停操紅旗參考
            tw_by_no: dict[int, dict[str, Any]] = {}
            try:
                tw_url = f"{H.BASE}/localtrackwork?racedate={rd.replace('-', '/')}&Racecourse={venue}&RaceNo={rno}"
                tw_by_no = P.parse_local_trackwork(fetcher.get(tw_url, use_cache=False), rd)
            except Exception:  # noqa: BLE001
                tw_by_no = {}

            # 首次見到該場有獨贏賠率即記錄開盤水位（永不覆蓋）
            if live_odds["WIN"] and str(rno) not in mstate.setdefault("opening_odds", {}):
                mstate["opening_odds"][str(rno)] = {"WIN": live_odds["WIN"], "PLA": live_odds["PLA"]}

            # 1) 100% 純實力特徵＋模型預測
            feat = idx.build_race_features(race_meta, runners)
            pred = model.predict_race(feat)

            # 掛載客觀晨操停操旗標與 14 日摘要（僅供排雷／紅線／原始包用，唔改純實力機率）
            tw_notes_by_no: dict[int, str | None] = {}
            for pr in pred["runners"]:
                hno = int(pr["horse_no"])
                entry = tw_by_no.get(hno)
                if entry:
                    tw_recs = records_from_local_trackwork_entry(entry)
                    tw_f, tw_note = extract_trackwork_features(tw_recs, rd, pr.get("jockey"))
                    pr["tw_stop_work_flag"] = tw_f["tw_stop_work_flag"]
                    tw_notes_by_no[hno] = tw_note
                else:
                    pr["tw_stop_work_flag"] = 0.0
                    tw_notes_by_no[hno] = None

            # 2) 第二階段後置 Benter 融合＋EV 上限帽選馬＋純結構排雷
            blend_params = {
                "alpha": model.benter_alpha,
                "beta": model.benter_beta,
                "blend_place_gammas": model.blend_place_gammas,
                "blend_place_cal": model.blend_place_cal,
            }
            ev = evaluate_race_picks(
                pred,
                win_odds_by_no=live_odds["WIN"],
                place_odds_by_no=live_odds["PLA"],
                qpl_odds_by_pair=live_odds["QPL"],
                cfg=cfg,
                blend_params=blend_params,
            )
            ev["post_time"] = race_meta["post_time"]
            ev["post_time_hkt"] = race_meta["post_time_hkt"]
            evaluations.append(ev)

            # 3) 建構雙盲原始資料包條目（零模型機率／零結論，新增晨操近 14 日客觀摘要）
            raw_runners: list[dict[str, Any]] = []
            feat_by_no = {int(fr["horse_no"]): fr for fr in feat["runners"]}
            for rn in runners:
                hid = rn.get("horse_id")
                prior = idx.horse_runs.get(hid or "", ())
                fr = feat_by_no.get(rn["horse_no"]) or {}
                l4_vals = [x["last400_z"] for x in prior[-5:] if x.get("last400_z") is not None]
                raw_runners.append(
                    {
                        **rn,
                        "hist_runs": len(prior),
                        "hist_wins": sum(1 for x in prior if x["is_win"]),
                        "hist_top3": sum(1 for x in prior if x["is_top3"]),
                        "last400_z": (sum(l4_vals) / len(l4_vals)) if l4_vals else None,
                        "layoff_days": fr.get("layoff_days"),
                        "vet_notes": fr.get("vet_notes") or [],
                        "trackwork_note": tw_notes_by_no.get(int(rn["horse_no"])),
                        "recent_trial_note": "有近期試閘" if (fr.get("features") or {}).get("recent_trial_score", 0.0) != 0.0 else None,
                    }
                )
            races_raw_packet.append({**race_meta, "runners": raw_runners, "live_odds": live_odds})

            # 4) 四時間段永久鎖定邏輯（P0 鐵律：FINAL_GUARD 永久禁止臨場換馬！）
            stage = None
            if race_meta["post_time"]:
                try:
                    post_dt = datetime.fromisoformat(race_meta["post_time"])
                    hrs = (post_dt - now).total_seconds() / 3600.0
                    stage = classify_stage(hrs)
                except ValueError:
                    stage = "DECLARATION"
            else:
                stage = "DECLARATION"

            if stage:
                rstate = mstate["races"].setdefault(str(rno), {"stages": {}})
                stages = rstate["stages"]
                if stage not in stages:
                    decision = "GO" if ev["primary_pick"] else "PASS"
                    locked_pick = ev["primary_pick"]
                    cancel_reasons: list[str] = []
                    if stage == "FINAL_GUARD":
                        decision, locked_pick, cancel_reasons = resolve_final_guard(
                            stages, pred, meeting_changes, live_odds, cfg
                        )
                        if decision == "CANCEL" and locked_pick:
                            cancel_alerts.append(
                                f"R{rno} CANCEL {locked_pick['bet_type']} #{locked_pick['selection']} {locked_pick['horse_name']}：{'；'.join(cancel_reasons)}"
                            )
                        elif decision == "GO" and locked_pick:
                            go_alerts.append(
                                f"R{rno} GO {locked_pick['bet_type']} #{locked_pick['selection']} {locked_pick['horse_name']} @ {locked_pick['market_odds']:.2f}"
                            )
                    stages[stage] = {
                        "locked_hkt": now.strftime("%Y-%m-%d %H:%M HKT"),
                        "going": ev["going"],
                        "pace_map": ev["pace_map"],
                        "decision": decision,
                        "cancel_reasons": cancel_reasons,
                        "primary_pick": locked_pick,
                        "favourite_traps": ev["favourite_traps"],
                    }
                    new_locks.append(f"R{rno}[{stage}]={decision}")

        if first_post:
            mstate["first_post_time"] = first_post
        if last_post:
            mstate["last_post_time"] = last_post

        # 輸出公開看板與 100% 雙盲原始資料包
        LATEST_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
        LATEST_MD_PATH.write_text(
            render_autopilot_latest_md({"race_date": rd, "venue": venue}, evaluations, mstate, model, meeting_changes),
            encoding="utf-8",
        )
        opening_int_map = {
            int(k): {
                "WIN": {int(h): float(v) for h, v in (ov.get("WIN") or {}).items()},
                "PLA": {int(h): float(v) for h, v in (ov.get("PLA") or {}).items()},
            }
            for k, ov in (mstate.get("opening_odds") or {}).items()
            if str(k).isdigit()
        }
        write_daily_raw_packet({"race_date": rd, "venue": venue}, races_raw_packet, meeting_changes, opening_int_map, RAW_PACKET_PATH)

    if not dry_run:
        _save_state(state)

    chart_info = regenerate_charts_and_results()

    # 讀取本金保護閘口狀態
    gate_passed = False
    if MODEL_PATH.exists():
        try:
            gate_passed = bool(json.loads(MODEL_PATH.read_text(encoding="utf-8")).get("validation_gate_passed", False))
        except Exception:
            gate_passed = False

    # 推送通知：24/7 照常巡邏並更新 GitHub 看板，但 Telegram／電郵只在「香港本地賽日」發送（手動 force_notify 除外）
    notify_res = None
    has_events = bool(new_locks or cancel_alerts or go_alerts or settled)
    racing_day_ok = is_racing_day_for_notify(now, active_meeting, settled)
    if force_notify or (has_events and racing_day_ok):
        subj, tg_html = build_notification_message(
            now=now,
            active_meeting=active_meeting,
            evaluations=evaluations,
            mstate=state.get("meetings", {}).get(f"{str(active_meeting['date'])[:10]}_{str(active_meeting['venueCode']).upper()}") if active_meeting else None,
            new_locks=new_locks,
            go_alerts=go_alerts,
            cancel_alerts=cancel_alerts,
            settled=settled,
            validation_gate_passed=gate_passed,
        )
        notify_res = notify_all(subj, tg_html, dry_run=dry_run)
    elif has_events and not racing_day_ok:
        notify_res = {"suppressed": "non_racing_day"}

    return {
        "meeting": f"{active_meeting['date']} {active_meeting['venueCode']}" if active_meeting else None,
        "races_evaluated": len(evaluations),
        "new_locks": len(new_locks),
        "go_alerts": go_alerts,
        "cancel_alerts": cancel_alerts,
        "settled": settled,
        "racing_day_notify": racing_day_ok,
        "validation_gate_passed": gate_passed,
        "charts": chart_info,
        "notify": notify_res,
        "dry_run": dry_run,
    }


def build_notification_message(
    now: datetime,
    active_meeting: dict[str, Any] | None,
    evaluations: list[dict[str, Any]],
    mstate: dict[str, Any] | None,
    new_locks: list[str],
    go_alerts: list[str],
    cancel_alerts: list[str],
    settled: list[dict[str, Any]],
    validation_gate_passed: bool = False,
) -> tuple[str, str]:
    """組裝完整 Telegram HTML ＋ Muse AI 賽日分析快報（未通過驗證閘口自動掛上本金保護標籤）。"""
    esc = html.escape
    repo_base = "https://github.com/cuckoodown911-cmd/argon-hkjc-racing/blob/main"
    sim_prefix = "" if validation_gate_passed else f"{SIM_TAG} "
    if active_meeting:
        rd = str(active_meeting["date"])[:10]
        v = str(active_meeting["venueCode"]).upper()
        v_zh = "沙田 ST" if v == "ST" else ("快活谷 HV" if v == "HV" else v)
        subj = f"{sim_prefix}[Argon HKJC] {rd} {v_zh} 純實力分析與巡邏快報"
        header = f"<b>{esc(sim_prefix)}Argon HKJC 賽日分析快報</b>｜{esc(rd)} {esc(v_zh)}（共 {len(evaluations)} 場）\n<i>更新：{now.strftime('%Y-%m-%d %H:%M HKT')}</i>"
    else:
        subj = f"{sim_prefix}[Argon HKJC] {now.strftime('%Y-%m-%d')} 巡邏更新"
        header = f"<b>{esc(sim_prefix)}Argon HKJC 自動巡邏報告</b>（{now.strftime('%Y-%m-%d %H:%M HKT')}）"

    lines: list[str] = [header]

    if go_alerts:
        lines.append("\n<b>【臨場 GO 通過】</b>\n" + "\n".join(f"• {esc(x)}" for x in go_alerts))
    if cancel_alerts:
        lines.append("\n<b>【臨場紅線 CANCEL 避雷】</b>\n" + "\n".join(f"• {esc(x)}" for x in cancel_alerts))
    if settled:
        lines.append("\n<b>【完場官方派彩核銷】</b>\n" + "\n".join(f"• {esc(s['meeting'])}: GO {s['go_settled']} 注 ({s['go_net_u']:+.2f}u)" for s in settled))

    if evaluations:
        # 1) 單一真相主選清單：與 docs/results.md 100% 一致（已鎖定 FINAL_GUARD 絕不被重算覆蓋！）
        pick_lines: list[str] = []
        races_st = (mstate or {}).get("races") or {}
        for ev in evaluations:
            rno = int(ev["race_no"])
            stgs = (races_st.get(str(rno)) or {}).get("stages") or {}
            started = False
            pt_s = ev.get("post_time")
            if pt_s:
                try:
                    started = now >= datetime.fromisoformat(pt_s)
                except ValueError:
                    started = False

            if "FINAL_GUARD" in stgs:
                fg = stgs["FINAL_GUARD"]
                fg_dec = fg.get("decision")
                lpk = fg.get("primary_pick")
                if fg_dec == "GO" and lpk:
                    lbl = "已開跑・鎖定留證" if started else "FINAL_GUARD ✅ GO"
                    ev_val = float(lpk.get("ev") or 0.0)
                    fair_o = float(lpk.get("fair_odds") or (1.0 / max(1e-4, float(lpk.get("model_prob") or 0.5))))
                    pick_lines.append(
                        f"• <b>R{rno}</b> [{lbl}] {esc(lpk['bet_type'])} <b>#{esc(lpk['selection'])} {esc(lpk['horse_name'])}</b>"
                        f"｜模型 {float(lpk['model_prob']):.1%}(底線 {fair_o:.2f})｜鎖定 <b>{float(lpk['market_odds']):.2f}</b>（EV {ev_val:+.1%}）"
                    )
                elif fg_dec == "CANCEL" and lpk:
                    rs_s = "；".join(fg.get("cancel_reasons") or [])
                    pick_lines.append(
                        f"• <b>R{rno}</b> [FINAL_GUARD 🚫 CANCEL] {esc(lpk['bet_type'])} #{esc(lpk['selection'])} {esc(lpk['horse_name'])}"
                        + (f"\n  └ {esc(rs_s)}" if rs_s else "")
                    )
                # FINAL_GUARD 已判 PASS 嘅場次唔再顯示臨場重算候選，杜絕前後矛盾
                continue

            # 尚未到 FINAL_GUARD：優先展示最新已鎖定前期階段（PRE_RACE / MORNING / DECLARATION）
            latest_locked = next(
                ((s, stgs[s]) for s in ("PRE_RACE", "MORNING", "DECLARATION") if s in stgs and stgs[s].get("primary_pick")),
                None,
            )
            if latest_locked:
                sname, lk = latest_locked
                lpk = lk["primary_pick"]
                fair_o = float(lpk.get("fair_odds") or (1.0 / max(1e-4, float(lpk.get("model_prob") or 0.5))))
                ev_val = float(lpk.get("ev") or 0.0)
                pick_lines.append(
                    f"• <b>R{rno}</b> [{sname}已鎖定] {esc(lpk['bet_type'])} <b>#{esc(lpk['selection'])} {esc(lpk['horse_name'])}</b>"
                    f"｜模型 {float(lpk['model_prob']):.1%}(底線 {fair_o:.2f})｜鎖定 <b>{float(lpk['market_odds']):.2f}</b>（EV {ev_val:+.1%}）"
                )
            elif not started and ev.get("primary_pick"):
                pk = ev["primary_pick"]
                reasons = "、".join(pk.get("reasons") or [])
                pick_lines.append(
                    f"• <b>R{rno}</b> [即時監控] {esc(pk['bet_type'])} <b>#{esc(pk['selection'])} {esc(pk['horse_name'])}</b>"
                    f"｜模型 {pk['model_prob']:.1%}(底線 {pk['fair_odds']:.2f}) vs 即時 <b>{pk['market_odds']:.2f}</b>（EV {pk['ev']:+.1%}）"
                    + (f"\n  └ {esc(reasons)}" if reasons else "")
                )
        if pick_lines:
            lines.append("\n<b>【今期已鎖定主選（與戰績圖 100% 同步）】</b>\n" + "\n".join(pick_lines))
        else:
            lines.append("\n<b>【今期主選】</b>\n• 暫無同時滿足可防守機率底線與正 EV 門檻嘅場次（寧缺勿濫，觀望）。")

        # 2) 焦點熱門排雷區
        trap_lines: list[str] = []
        for ev in evaluations:
            rno = int(ev["race_no"])
            for t in ev.get("favourite_traps") or []:
                trap_lines.append(
                    f"• <b>R{rno} #{t['horse_no']} {esc(t['horse_name'])}</b>（W {t['market_win_odds']:.1f}，市場 {t['market_implied_prob']:.0%} vs 模型 {t['model_win_prob']:.1%}）\n"
                    f"  └ {esc('；'.join(t['flags']))}"
                )
        if trap_lines:
            lines.append("\n<b>【焦點熱門排雷區（勿盲追）】</b>\n" + "\n".join(trap_lines))

        # 3) 逐場純實力 Top 2 ＋ 步速速覽
        quick_lines: list[str] = []
        for ev in evaluations:
            rno = int(ev["race_no"])
            pace_short = str(ev["pace_map"]["label"]).split("（")[0]
            top2 = ev.get("top_ranked") or []
            t_strs = []
            for r in top2[:2]:
                mw = f"W{r['market_win_odds']:.1f}" if r.get("market_win_odds") else "W-"
                t_strs.append(f"#{r['horse_no']}{esc(r['horse_name'])}({r['p_win']:.0%}/{r['p_place']:.0%} {mw})")
            quick_lines.append(f"• R{rno} {ev['distance']}m [{esc(pace_short)}]：" + "｜".join(t_strs))
        lines.append("\n<b>【逐場純實力 Top 2（勝率/入圍率 即時W）】</b>\n" + "\n".join(quick_lines))

    if new_locks and not go_alerts and not cancel_alerts:
        lines.append(f"\n<i>本輪新鎖定：{esc(', '.join(new_locks[:12]))}</i>")

    lines.append(
        "\n<b>【公開看板】</b>\n"
        f"• 完整分析：{repo_base}/docs/autopilot_latest.md\n"
        f"• 雙盲原始包：{repo_base}/docs/daily_raw_packet.md\n"
        f"• 核銷戰績圖：{repo_base}/docs/results.md"
    )
    return subj, "\n".join(lines)
