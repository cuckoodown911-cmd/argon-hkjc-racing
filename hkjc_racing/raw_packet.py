"""100% 雙盲原始資料包生成器（docs/daily_raw_packet.md）。

嚴格紀律：
- 零模型結論、零模型勝率／位置率、零心水推介、零排雷標籤！
- 只列出客觀原始資料：排位、檔位、負磅、讓磅、評分、配備、騎練、近績、過往出賽次數與末段段速、
  出賽間隔、獸醫紀錄（嚴格 < 賽日）、近期試閘、以及早盤 vs 即時賠率，
  專供用戶直接貼畀 Gemini App 做獨立雙盲分析再同本系統對牌。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hkjc_racing import ROOT_DIR

HKT = timezone(timedelta(hours=8))
RAW_PACKET_PATH = ROOT_DIR / "docs" / "daily_raw_packet.md"


def render_daily_raw_packet(
    meeting_meta: dict[str, Any],
    races_raw: list[dict[str, Any]],
    changes: list[dict[str, Any]],
    opening_odds_by_race: dict[int, dict[str, Any]] | None = None,
) -> str:
    """輸出純客觀、零劇透嘅全場原始資料包 Markdown。"""
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    rd = meeting_meta.get("race_date") or ""
    venue = meeting_meta.get("venue") or ""
    venue_zh = "沙田 (ST)" if venue == "ST" else ("快活谷 (HV)" if venue == "HV" else venue)
    opening_map = opening_odds_by_race or {}

    lines = [
        f"# HKJC 賽日雙盲原始資料包 — {rd} {venue_zh}",
        "",
        f"> 更新時間：{now_hkt}｜本檔案只載列客觀排位、往績、段速、獸醫／試閘及市場賠率數據，供雙盲獨立覆核用。",
        "",
    ]

    if changes:
        lines += ["## 官方賽日異動（退出／易配／配備）", ""]
        for ch in changes:
            rno = ch.get("raceNo") or "?"
            cno = ch.get("runnerNo") or "-"
            ctype = ch.get("changeType") or ""
            det = ch.get("details") or ""
            lines.append(f"- R{rno} #{cno} `{ctype}`：{det}")
        lines.append("")

    for rc in races_raw:
        rno = int(rc["race_no"])
        post = rc.get("post_time_hkt") or ""
        cls = rc.get("race_class") or ""
        dist = rc.get("distance") or ""
        track = rc.get("track") or ""
        course = rc.get("course") or ""
        going = rc.get("going") or ""
        name = rc.get("race_name_ch") or rc.get("race_name_en") or ""
        n_st = len(rc["runners"])
        place_note = "派頭2名" if n_st <= 7 else "派頭3名"

        lines += [
            f"## R{rno} {name}｜{cls}｜{dist}m｜{track} ({course})｜掛牌：{going}｜開跑：{post}（{n_st} 匹／位置{place_note}）",
            "",
            "| 馬號 | 馬名 | 檔 | 負磅(讓) | 評分 | 騎師 | 練馬師 | 配備 | 近6仗 | 在港往績(冠-位/仗) | 末段400m均速(σ) | 距上仗(日) | 早盤W → 即時W | 即時P | 晨操(14日) / 獸醫 / 試閘 |",
            "|---:|---|---:|---|---:|---|---|---|---|---|---:|---:|---|---:|---|",
        ]
        op_r = opening_map.get(rno, {})
        op_win = op_r.get("WIN") or {}
        cur_win = (rc.get("live_odds") or {}).get("WIN") or {}
        cur_pla = (rc.get("live_odds") or {}).get("PLA") or {}

        for rn in rc["runners"]:
            no = rn["horse_no"]
            nm = f"{rn.get('horse_name_ch') or ''} {rn.get('horse_name') or ''}".strip()
            wt = f"{rn.get('actual_wt') or '-'}"
            if rn.get("allowance"):
                wt += f"(-{rn['allowance']})"
            rtg = rn.get("rating") if rn.get("rating") is not None else "-"
            jock = rn.get("jockey_ch") or rn.get("jockey") or "-"
            trn = rn.get("trainer_ch") or rn.get("trainer") or "-"
            gear = rn.get("gear") or "-"
            last6 = rn.get("last6") or "-"
            hist_s = f"{rn.get('hist_wins', 0)}-{rn.get('hist_top3', 0)}/{rn.get('hist_runs', 0)}"
            l400 = f"{rn['last400_z']:+.2f}" if rn.get("last400_z") is not None else "-"
            layoff = str(rn["layoff_days"]) if rn.get("layoff_days") is not None else "初出"

            ow = op_win.get(no)
            cw = cur_win.get(no)
            cp = cur_pla.get(no)
            if ow and cw:
                w_str = f"{ow:.1f} → {cw:.1f}"
            elif cw:
                w_str = f"- → {cw:.1f}"
            elif ow:
                w_str = f"{ow:.1f} → -"
            else:
                w_str = "-"
            p_str = f"{cp:.1f}" if cp else "-"

            notes: list[str] = []
            if rn.get("trackwork_note"):
                notes.append("晨操:" + rn["trackwork_note"])
            if rn.get("vet_notes"):
                notes.append("獸醫:" + "; ".join(rn["vet_notes"][:1]))
            if rn.get("recent_trial_note"):
                notes.append("試閘:" + rn["recent_trial_note"])
            note_str = " / ".join(notes) if notes else "-"

            lines.append(
                f"| {no} | {nm} | {rn.get('draw') or '-'} | {wt} | {rtg} | {jock} | {trn} | {gear} | {last6} | {hist_s} | {l400} | {layoff} | {w_str} | {p_str} | {note_str} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_daily_raw_packet(
    meeting_meta: dict[str, Any],
    races_raw: list[dict[str, Any]],
    changes: list[dict[str, Any]],
    opening_odds_by_race: dict[int, dict[str, Any]] | None = None,
    path: Path = RAW_PACKET_PATH,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_daily_raw_packet(meeting_meta, races_raw, changes, opening_odds_by_race), encoding="utf-8")
    return path
