"""深色向量戰績圖表（純 Python 標準庫 SVG）與公開實戰戰績看板（docs/results.md）。

沿用 argon-football-v2 深色設計語言：
1. docs/stage_chart.svg：四時間段多線累積盈虧對比（排位日 vs 賽日早盤 vs 賽前 2h vs 臨場 GO）
   ＋ 實際命中率 vs 鎖定模型均率對比 ＋ 後期 CANCEL 避雷淨價值檢驗。
2. docs/results_chart.svg：全歷史實戰（臨場 GO）累積淨盈虧曲線、每賽日盈虧柱狀圖、分玩法／階段勝率統計。
3. docs/results.md：內嵌兩張 SVG 與完整公開核銷帳本（100% 誠實，絕不隱瞞任何輸單）。
"""

from __future__ import annotations

import html
import json
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hkjc_racing import DATA_DIR, ROOT_DIR

HKT = timezone(timedelta(hours=8))
LEDGER_PATH = DATA_DIR / "autopilot_ledger.jsonl"
STAGE_LEDGER_PATH = DATA_DIR / "stage_ledger.jsonl"
RESULTS_SVG_PATH = ROOT_DIR / "docs" / "results_chart.svg"
STAGE_SVG_PATH = ROOT_DIR / "docs" / "stage_chart.svg"
RESULTS_MD_PATH = ROOT_DIR / "docs" / "results.md"

FONT = "'Noto Sans CJK TC','PingFang HK','Microsoft JhengHei',system-ui,-apple-system,sans-serif"

STAGE_SPECS: list[tuple[str, str, str, str, str]] = [
    # (key, label_long, label_short, desc, color)
    ("DECLARATION", "排位日 >18h", "排位日", "排位一出鎖定", "#a855f7"),
    ("MORNING", "賽日早盤", "早盤", "開跑前 ~6–10h", "#f59e0b"),
    ("PRE_RACE", "賽前 2h", "賽前2h", "開跑前 ~1.5–3h", "#38bdf8"),
    ("FINAL_GUARD", "臨場 GO", "臨場GO", "最後安檢通過", "#22c55e"),
]


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def compute_basic_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if float(r.get("pnl_u", 0.0)) > 0)
    losses = sum(1 for r in rows if float(r.get("pnl_u", 0.0)) < 0)
    net_u = round(sum(float(r.get("pnl_u", 0.0)) for r in rows), 2)
    roi = round(net_u / n * 100.0, 1) if n else 0.0
    hit_rate = round(wins / n * 100.0, 1) if n else 0.0
    avg_prob = round(sum(float(r.get("model_prob", 0.0)) for r in rows) / n * 100.0, 1) if n else 0.0
    return {
        "total": n,
        "wins": wins,
        "losses": losses,
        "hit_rate": hit_rate,
        "avg_model_prob": avg_prob,
        "net_u": net_u,
        "roi": roi,
    }


def compute_cancel_avoidance(stage_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """計算後期被 CANCEL 場次嘅避雷淨價值（正數＝避開輸單，負數＝錯失贏單）。"""
    cancelled = [r for r in stage_rows if r.get("stage") == "CANCEL_AUDIT"]
    avoided_losses = sum(1 for r in cancelled if float(r.get("hypothetical_pnl_u", 0.0)) < 0)
    missed_wins = sum(1 for r in cancelled if float(r.get("hypothetical_pnl_u", 0.0)) > 0)
    net_avoid_u = round(sum(float(r.get("cancel_avoidance_u", 0.0)) for r in cancelled), 2)
    return {
        "count": len(cancelled),
        "avoided_losses": avoided_losses,
        "missed_wins": missed_wins,
        "net_avoid_u": net_avoid_u,
    }


# --------------------------------------------------------------------------
# 圖表 1：docs/stage_chart.svg（四時間段多線累積盈虧 ＋ 校準對比 ＋ CANCEL 避雷價值）
# --------------------------------------------------------------------------
def render_stage_svg(stage_rows: list[dict[str, Any]]) -> str:
    W, H = 1140, 760
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    by_stage: dict[str, list[dict[str, Any]]] = {k: [] for k, *_ in STAGE_SPECS}
    for r in stage_rows:
        st = r.get("stage")
        if st in by_stage and r.get("decision", "GO") == "GO":
            by_stage[st].append(r)

    stats = {k: compute_basic_stats(v) for k, v in by_stage.items()}
    ca = compute_cancel_avoidance(stage_rows)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0b1120"/><stop offset="100%" stop-color="#0f172a"/></linearGradient>',
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="url(#bgGrad)" rx="14"/>',
        # 標題區
        f'<text x="32" y="42" fill="#f8fafc" font-size="22" font-weight="700" font-family="{FONT}">HKJC 四時間段累積盈虧與 CANCEL 避雷檢驗</text>',
        f'<text x="32" y="66" fill="#94a3b8" font-size="13" font-family="{FONT}">排位日 (&gt;18h) vs 賽日早盤 (~6-10h) vs 賽前 2h vs 臨場 GO｜官方最終派彩結算（含 17.5% 抽水）｜更新：{now_hkt}</text>',
    ]

    # 頂部 5 張 KPI 卡（4 時段 + CANCEL 避雷卡），每張寬 204，間距 14
    card_y, card_h, card_w, gap = 86, 108, 204, 14
    for i, (key, lbl, _, desc, col) in enumerate(STAGE_SPECS):
        cx = 32 + i * (card_w + gap)
        st = stats[key]
        net_col = "#4ade80" if st["net_u"] > 0 else ("#f87171" if st["net_u"] < 0 else "#cbd5e1")
        parts += [
            f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
            f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="4" rx="2" fill="{col}"/>',
            f'<text x="{cx + 14}" y="{card_y + 26}" fill="#e2e8f0" font-size="14" font-weight="700" font-family="{FONT}">{_esc(lbl)}</text>',
            f'<text x="{cx + 14}" y="{card_y + 44}" fill="#64748b" font-size="11" font-family="{FONT}">{_esc(desc)}</text>',
            f'<text x="{cx + 14}" y="{card_y + 74}" fill="{net_col}" font-size="22" font-weight="700" font-family="{FONT}">{st["net_u"]:+.2f}u</text>',
            f'<text x="{cx + 14}" y="{card_y + 95}" fill="#94a3b8" font-size="11.5" font-family="{FONT}">{st["wins"]}/{st["total"]} 中 ({st["hit_rate"]:.1f}%)｜ROI {st["roi"]:+.1f}%</text>',
        ]

    # 第 5 張：CANCEL 避雷淨價值卡
    cx = 32 + 4 * (card_w + gap)
    ca_col = "#4ade80" if ca["net_avoid_u"] > 0 else ("#f87171" if ca["net_avoid_u"] < 0 else "#cbd5e1")
    parts += [
        f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" fill="#17192d" stroke="#334155" stroke-width="1.2"/>',
        f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="4" rx="2" fill="#ef4444"/>',
        f'<text x="{cx + 14}" y="{card_y + 26}" fill="#fca5a5" font-size="14" font-weight="700" font-family="{FONT}">CANCEL 避雷淨價值</text>',
        f'<text x="{cx + 14}" y="{card_y + 44}" fill="#94a3b8" font-size="11" font-family="{FONT}">正＝避輸單｜負＝錯失贏單</text>',
        f'<text x="{cx + 14}" y="{card_y + 74}" fill="{ca_col}" font-size="22" font-weight="700" font-family="{FONT}">{ca["net_avoid_u"]:+.2f}u</text>',
        f'<text x="{cx + 14}" y="{card_y + 95}" fill="#94a3b8" font-size="11.5" font-family="{FONT}">共 {ca["count"]} 場｜避輸 {ca["avoided_losses"]}／錯贏 {ca["missed_wins"]}</text>',
    ]

    # 中層 Panel A：四線累積盈虧走勢圖 (x=32..1108, y=214..478)
    px, py, pw, ph = 32, 214, 1076, 264
    parts += [
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{px + 18}" y="{py + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">四時間段累積淨盈虧對比（單位 u，官方最終派彩核銷）</text>',
    ]
    # 圖例（靠右上，唔會同標題撞位）
    leg_x = px + pw - 430
    for idx_s, (_, _, short_lbl, _, col) in enumerate(STAGE_SPECS):
        lx = leg_x + idx_s * 104
        parts += [
            f'<line x1="{lx}" y1="{py + 23}" x2="{lx + 18}" y2="{py + 23}" stroke="{col}" stroke-width="3"/>',
            f'<text x="{lx + 24}" y="{py + 27}" fill="#cbd5e1" font-size="12" font-family="{FONT}">{_esc(short_lbl)}</text>',
        ]

    # 計算四條累積曲線
    gx, gy, gw, gh = px + 66, py + 48, pw - 96, ph - 82
    series: dict[str, list[float]] = {}
    max_len = 0
    all_vals = [0.0]
    for key, *_ in STAGE_SPECS:
        cum = [0.0]
        acc = 0.0
        for r in by_stage[key]:
            acc = round(acc + float(r.get("pnl_u", 0.0)), 3)
            cum.append(acc)
        series[key] = cum
        max_len = max(max_len, len(cum) - 1)
        all_vals.extend(cum)

    if max_len == 0:
        parts += [
            f'<line x1="{gx}" y1="{gy + gh/2:.1f}" x2="{gx + gw}" y2="{gy + gh/2:.1f}" stroke="#334155" stroke-dasharray="5,5"/>',
            f'<text x="{gx + gw/2:.1f}" y="{gy + gh/2 - 8:.1f}" text-anchor="middle" fill="#94a3b8" font-size="15" font-family="{FONT}">尚未有實戰完場核銷紀錄（首個賽日完場後自動繪製四線走勢）</text>',
            f'<text x="{gx + gw/2:.1f}" y="{gy + gh/2 + 18:.1f}" text-anchor="middle" fill="#64748b" font-size="12" font-family="{FONT}">排位日／早盤／賽前2h／臨場GO 一經鎖定永不覆蓋，賽後全部獨立結算</text>',
        ]
    else:
        lo = min(all_vals)
        hi = max(all_vals)
        span = max(2.0, hi - lo)
        lo -= span * 0.12
        hi += span * 0.12

        def _yx(val: float) -> float:
            return gy + gh - (val - lo) / (hi - lo) * gh

        # 水平網格線
        for k in range(5):
            v = lo + (hi - lo) * k / 4.0
            yy = _yx(v)
            parts += [
                f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>',
                f'<text x="{gx - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11" font-family="{FONT}">{v:+.1f}u</text>',
            ]
        # 零線
        y0 = _yx(0.0)
        parts.append(f'<line x1="{gx}" y1="{y0:.1f}" x2="{gx + gw}" y2="{y0:.1f}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1.2"/>')

        for key, _, _, _, col in STAGE_SPECS:
            cum = series[key]
            if len(cum) < 2:
                continue
            pts = []
            for idx_p, val in enumerate(cum):
                xx = gx + (idx_p / max(1, max_len)) * gw
                yy = _yx(val)
                pts.append(f"{xx:.1f},{yy:.1f}")
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round" points="{" ".join(pts)}"/>')
            lx, ly = pts[-1].split(",")
            parts.append(f'<circle cx="{lx}" cy="{ly}" r="3.8" fill="{col}"/>')

        parts.append(f'<text x="{gx}" y="{gy + gh + 20}" fill="#64748b" font-size="11" font-family="{FONT}">第 0 注</text>')
        parts.append(f'<text x="{gx + gw}" y="{gy + gh + 20}" text-anchor="end" fill="#64748b" font-size="11" font-family="{FONT}">第 {max_len} 注</text>')

    # 下層左 Panel B：實際命中率 vs 鎖定模型均率對比 (x=32..670, y=496..732)
    bx, by, bw, bh = 32, 496, 638, 236
    parts += [
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{bx + 18}" y="{by + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">校準檢驗：實際命中率 vs 鎖定模型均率</text>',
        f'<rect x="{bx + bw - 220}" y="{by + 16}" width="12" height="12" rx="2" fill="#38bdf8"/>',
        f'<text x="{bx + bw - 202}" y="{by + 26}" fill="#cbd5e1" font-size="11.5" font-family="{FONT}">實際命中</text>',
        f'<rect x="{bx + bw - 120}" y="{by + 16}" width="12" height="12" rx="2" fill="#64748b"/>',
        f'<text x="{bx + bw - 102}" y="{by + 26}" fill="#cbd5e1" font-size="11.5" font-family="{FONT}">模型鎖定均率</text>',
    ]
    bar_base_y = by + bh - 44
    bar_max_h = 128.0
    col_w = (bw - 64) / 4.0
    for i, (key, _, short_lbl, _, col) in enumerate(STAGE_SPECS):
        st = stats[key]
        cx0 = bx + 36 + i * col_w
        h_act = min(100.0, st["hit_rate"]) / 100.0 * bar_max_h
        h_mod = min(100.0, st["avg_model_prob"]) / 100.0 * bar_max_h
        parts += [
            f'<rect x="{cx0 + 18:.1f}" y="{bar_base_y - h_act:.1f}" width="34" height="{max(2.0, h_act):.1f}" rx="4" fill="{col}"/>',
            f'<text x="{cx0 + 35:.1f}" y="{bar_base_y - h_act - 6:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-family="{FONT}">{st["hit_rate"]:.1f}%</text>',
            f'<rect x="{cx0 + 60:.1f}" y="{bar_base_y - h_mod:.1f}" width="34" height="{max(2.0, h_mod):.1f}" rx="4" fill="#475569"/>',
            f'<text x="{cx0 + 77:.1f}" y="{bar_base_y - h_mod - 6:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="{FONT}">{st["avg_model_prob"]:.1f}%</text>',
            f'<text x="{cx0 + 56:.1f}" y="{bar_base_y + 20}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" font-family="{FONT}">{_esc(short_lbl)}</text>',
            f'<text x="{cx0 + 56:.1f}" y="{bar_base_y + 36}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="{FONT}">n={st["total"]}</text>',
        ]

    # 下層右 Panel C：CANCEL 避雷明細 (x=686..1108, y=496..732)
    rx, ry, rw, rh = 686, 496, 422, 236
    parts += [
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{rx + 18}" y="{ry + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">臨場紅線 CANCEL 避雷成效檢驗</text>',
        f'<text x="{rx + 18}" y="{ry + 54}" fill="#94a3b8" font-size="12" font-family="{FONT}">每場後期被紅線攔截嘅推介，賽後一樣會按官方派彩模擬核銷：</text>',
        f'<rect x="{rx + 18}" y="{ry + 72}" width="184" height="68" rx="8" fill="#0f172a" stroke="#1e293b"/>',
        f'<text x="{rx + 32}" y="{ry + 96}" fill="#94a3b8" font-size="11.5" font-family="{FONT}">成功避開輸單</text>',
        f'<text x="{rx + 32}" y="{ry + 126}" fill="#4ade80" font-size="24" font-weight="700" font-family="{FONT}">{ca["avoided_losses"]} 場</text>',
        f'<rect x="{rx + 216}" y="{ry + 72}" width="188" height="68" rx="8" fill="#0f172a" stroke="#1e293b"/>',
        f'<text x="{rx + 230}" y="{ry + 96}" fill="#94a3b8" font-size="11.5" font-family="{FONT}">錯失本可贏單</text>',
        f'<text x="{rx + 230}" y="{ry + 126}" fill="#f87171" font-size="24" font-weight="700" font-family="{FONT}">{ca["missed_wins"]} 場</text>',
        f'<rect x="{rx + 18}" y="{ry + 154}" width="386" height="62" rx="8" fill="#0f172a" stroke="#334155"/>',
        f'<text x="{rx + 32}" y="{ry + 179}" fill="#cbd5e1" font-size="12.5" font-family="{FONT}">累計避雷淨價值（= −被攔截注項之模擬盈虧）</text>',
        f'<text x="{rx + 32}" y="{ry + 205}" fill="{ca_col}" font-size="20" font-weight="700" font-family="{FONT}">{ca["net_avoid_u"]:+.2f}u（共核銷 {ca["count"]} 場 CANCEL）</text>',
    ]

    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# 圖表 2：docs/results_chart.svg（全歷史實戰累積淨盈虧、每賽日柱狀圖、玩法勝率）
# --------------------------------------------------------------------------
def render_results_svg(ledger_rows: list[dict[str, Any]], stage_rows: list[dict[str, Any]]) -> str:
    W, H = 1140, 720
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    st = compute_basic_stats(ledger_rows)
    ca = compute_cancel_avoidance(stage_rows)
    recent5 = compute_basic_stats(ledger_rows[-5:]) if ledger_rows else compute_basic_stats([])

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<linearGradient id="bg2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0b1120"/><stop offset="100%" stop-color="#0f172a"/></linearGradient>',
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="url(#bg2)" rx="14"/>',
        f'<text x="32" y="42" fill="#f8fafc" font-size="22" font-weight="700" font-family="{FONT}">Argon HKJC Racing — 實戰累積戰績看板（100% 公開核銷）</text>',
        f'<text x="32" y="66" fill="#94a3b8" font-size="13" font-family="{FONT}">僅計臨場 FINAL_GUARD 通過 GO 之實戰注項｜官方最終派彩結算（含 17.5% 抽水）｜絕不隱瞞輸單｜更新：{now_hkt}</text>',
    ]

    # 4 張 KPI 卡
    kpis = [
        ("實戰累積淨盈虧", f"{st['net_u']:+.2f}u", f"ROI {st['roi']:+.1f}%｜共 {st['total']} 注", "#4ade80" if st["net_u"] > 0 else ("#f87171" if st["net_u"] < 0 else "#e2e8f0"), "#22c55e"),
        ("實戰總命中率", f"{st['hit_rate']:.1f}%", f"勝 {st['wins']}／負 {st['losses']}（鎖定模型均率 {st['avg_model_prob']:.1f}%）", "#38bdf8", "#38bdf8"),
        ("近 5 注走勢", f"{recent5['net_u']:+.2f}u", f"{recent5['wins']}/{recent5['total']} 中（{recent5['hit_rate']:.1f}%）", "#f59e0b", "#f59e0b"),
        ("CANCEL 避雷淨價值", f"{ca['net_avoid_u']:+.2f}u", f"避輸 {ca['avoided_losses']} 場／錯贏 {ca['missed_wins']} 場", "#4ade80" if ca["net_avoid_u"] >= 0 else "#f87171", "#ef4444"),
    ]
    cw, ch, cy, gap = 256, 102, 86, 17
    for i, (title, val, sub, vcol, barcol) in enumerate(kpis):
        cx = 32 + i * (cw + gap)
        parts += [
            f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
            f'<rect x="{cx}" y="{cy}" width="{cw}" height="4" rx="2" fill="{barcol}"/>',
            f'<text x="{cx + 16}" y="{cy + 28}" fill="#94a3b8" font-size="12.5" font-weight="600" font-family="{FONT}">{_esc(title)}</text>',
            f'<text x="{cx + 16}" y="{cy + 64}" fill="{vcol}" font-size="26" font-weight="700" font-family="{FONT}">{_esc(val)}</text>',
            f'<text x="{cx + 16}" y="{cy + 88}" fill="#94a3b8" font-size="11.5" font-family="{FONT}">{_esc(sub)}</text>',
        ]

    # 中層：全歷史累積淨盈虧曲線 (y=208..452)
    px, py, pw, ph = 32, 208, 1076, 244
    parts += [
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{px + 18}" y="{py + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">全歷史實戰累積淨盈虧曲線（平注 1u／場）</text>',
    ]
    gx, gy, gw, gh = px + 66, py + 46, pw - 96, ph - 78
    if not ledger_rows:
        parts += [
            f'<line x1="{gx}" y1="{gy + gh/2:.1f}" x2="{gx + gw}" y2="{gy + gh/2:.1f}" stroke="#334155" stroke-dasharray="5,5"/>',
            f'<text x="{gx + gw/2:.1f}" y="{gy + gh/2 - 6:.1f}" text-anchor="middle" fill="#94a3b8" font-size="15" font-family="{FONT}">實戰帳本已就緒（0 筆已完場紀錄）</text>',
            f'<text x="{gx + gw/2:.1f}" y="{gy + gh/2 + 18:.1f}" text-anchor="middle" fill="#64748b" font-size="12" font-family="{FONT}">每個賽日完場後系統將自動抓官方派彩核銷並重繪此曲線</text>',
        ]
    else:
        cum = [0.0]
        acc = 0.0
        for r in ledger_rows:
            acc = round(acc + float(r.get("pnl_u", 0.0)), 3)
            cum.append(acc)
        lo, hi = min(cum), max(cum)
        span = max(2.0, hi - lo)
        lo -= span * 0.14
        hi += span * 0.14

        def _yy(v: float) -> float:
            return gy + gh - (v - lo) / (hi - lo) * gh

        for k in range(5):
            v = lo + (hi - lo) * k / 4.0
            y = _yy(v)
            parts += [
                f'<line x1="{gx}" y1="{y:.1f}" x2="{gx + gw}" y2="{y:.1f}" stroke="#1e293b"/>',
                f'<text x="{gx - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11" font-family="{FONT}">{v:+.1f}u</text>',
            ]
        y0 = _yy(0.0)
        parts.append(f'<line x1="{gx}" y1="{y0:.1f}" x2="{gx + gw}" y2="{y0:.1f}" stroke="#475569" stroke-dasharray="4,4"/>')
        pts = [f"{gx + i / max(1, len(cum) - 1) * gw:.1f},{_yy(v):.1f}" for i, v in enumerate(cum)]
        line_col = "#22c55e" if cum[-1] >= 0 else "#f87171"
        parts.append(f'<polyline fill="none" stroke="{line_col}" stroke-width="2.8" stroke-linejoin="round" points="{" ".join(pts)}"/>')
        for i, v in enumerate(cum[1:], start=1):
            xx = gx + i / max(1, len(cum) - 1) * gw
            yy = _yy(v)
            dcol = "#4ade80" if float(ledger_rows[i - 1].get("pnl_u", 0.0)) > 0 else "#f87171"
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.5" fill="{dcol}"/>')

    # 下層左：每賽日淨盈虧柱狀圖 (x=32..670, y=472..694)
    bx, by, bw, bh = 32, 472, 638, 222
    parts += [
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{bx + 18}" y="{by + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">每賽日淨盈虧（最近 12 個賽日）</text>',
    ]
    by_day: OrderedDict[str, float] = OrderedDict()
    for r in ledger_rows:
        d = str(r.get("race_date") or "")[:10]
        by_day[d] = round(by_day.get(d, 0.0) + float(r.get("pnl_u", 0.0)), 2)
    day_items = list(by_day.items())[-12:]
    if not day_items:
        parts.append(f'<text x="{bx + bw/2:.1f}" y="{by + bh/2 + 8:.1f}" text-anchor="middle" fill="#64748b" font-size="13" font-family="{FONT}">待首個實戰賽日完場核銷後顯示</text>')
    else:
        max_abs = max(1.5, max(abs(v) for _, v in day_items))
        mid_y = by + 118.0
        half_h = 64.0
        parts.append(f'<line x1="{bx + 24}" y1="{mid_y:.1f}" x2="{bx + bw - 24}" y2="{mid_y:.1f}" stroke="#334155"/>')
        step = (bw - 60) / max(1, len(day_items))
        bar_w = min(32.0, step * 0.58)
        for i, (d, v) in enumerate(day_items):
            cx = bx + 30 + (i + 0.5) * step
            h = abs(v) / max_abs * half_h
            y = mid_y - h if v >= 0 else mid_y
            col = "#22c55e" if v >= 0 else "#ef4444"
            lbl_y = y - 6 if v >= 0 else y + h + 13
            parts += [
                f'<rect x="{cx - bar_w/2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(2.0, h):.1f}" rx="3" fill="{col}"/>',
                f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="{FONT}">{v:+.1f}</text>',
                f'<text x="{cx:.1f}" y="{by + bh - 12}" text-anchor="middle" fill="#64748b" font-size="10" font-family="{FONT}">{d[5:]}</text>',
            ]

    # 下層右：分玩法勝率統計 (WIN / PLACE / QPL) (x=686..1108, y=472..694)
    rx, ry, rw, rh = 686, 472, 422, 222
    parts += [
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#111c33" stroke="#1e293b" stroke-width="1.2"/>',
        f'<text x="{rx + 18}" y="{ry + 28}" fill="#f1f5f9" font-size="15" font-weight="700" font-family="{FONT}">分玩法實戰命中率與盈虧</text>',
    ]
    bet_specs = [
        ("WIN", "獨贏 Win", "#f59e0b"),
        ("PLACE", "位置 Place", "#22c55e"),
        ("QPL", "位置Q QPL", "#38bdf8"),
    ]
    for i, (bt, label, col) in enumerate(bet_specs):
        sub = [r for r in ledger_rows if r.get("bet_type") == bt]
        bst = compute_basic_stats(sub)
        row_y = ry + 64 + i * 52
        bar_x, bar_full = rx + 18, rw - 36
        fill_w = bar_full * min(100.0, bst["hit_rate"]) / 100.0
        parts += [
            f'<text x="{bar_x}" y="{row_y}" fill="#e2e8f0" font-size="12.5" font-weight="600" font-family="{FONT}">{_esc(label)}</text>',
            f'<text x="{bar_x + bar_full}" y="{row_y}" text-anchor="end" fill="#94a3b8" font-size="12" font-family="{FONT}">{bst["wins"]}/{bst["total"]} 中 ({bst["hit_rate"]:.1f}%)｜{bst["net_u"]:+.2f}u</text>',
            f'<rect x="{bar_x}" y="{row_y + 8}" width="{bar_full}" height="12" rx="6" fill="#1e293b"/>',
            f'<rect x="{bar_x}" y="{row_y + 8}" width="{max(0.0, fill_w):.1f}" height="12" rx="6" fill="{col}"/>',
        ]

    parts.append("</svg>")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# 公開看板：docs/results.md
# --------------------------------------------------------------------------
def _load_active_locks(state_path: Path = DATA_DIR / "autopilot_state.json") -> list[dict[str, Any]]:
    if not state_path.exists():
        return []
    try:
        st = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for mdata in (st.get("meetings") or {}).values():
        if mdata.get("settled"):
            continue
        rd = mdata.get("race_date") or ""
        venue = mdata.get("venue") or ""
        for rno_s, rstate in sorted((mdata.get("races") or {}).items(), key=lambda kv: int(kv[0])):
            stgs = rstate.get("stages") or {}
            # 依最新階段優先顯示，同時列齊該場所有曾鎖定推介嘅階段
            for sn in ("FINAL_GUARD", "PRE_RACE", "MORNING", "DECLARATION"):
                lk = stgs.get(sn)
                if not lk:
                    continue
                pk = lk.get("primary_pick")
                if pk or lk.get("decision") == "CANCEL":
                    out.append(
                        {
                            "race_date": rd,
                            "venue": venue,
                            "race_no": int(rno_s),
                            "stage": sn,
                            "decision": lk.get("decision", "GO"),
                            "locked_hkt": lk.get("locked_hkt", ""),
                            "bet_type": pk["bet_type"] if pk else "-",
                            "selection": pk["selection"] if pk else "-",
                            "horse_name": pk.get("horse_name", "") if pk else "",
                            "model_prob": pk.get("model_prob") if pk else None,
                            "market_odds": pk.get("market_odds") if pk else None,
                            "ev": pk.get("ev") if pk else None,
                            "cancel_reasons": lk.get("cancel_reasons") or [],
                        }
                    )
                    break
    return out


def _validation_gate_passed(model_path: Path = DATA_DIR / "model_latest.json") -> bool:
    if not model_path.exists():
        return False
    try:
        return bool(json.loads(model_path.read_text(encoding="utf-8")).get("validation_gate_passed", False))
    except Exception:
        return False


def render_results_md(
    ledger_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    active_locks: list[dict[str, Any]] | None = None,
    validation_gate_passed: bool = False,
) -> str:
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT")
    ca = compute_cancel_avoidance(stage_rows)
    active = active_locks or []
    prefix = "" if validation_gate_passed else "[🧪 模擬進化驗證中・勿落真錢] "
    lines = [
        f"# {prefix}Argon HKJC Racing — 實戰戰績與四時段核銷看板",
        "",
        f"> 更新時間：{now_hkt}｜所有實戰與前期鎖定注項均以**香港賽馬會官方最終派彩**自動核銷（含 17.5% 抽水），絕不刪除或隱瞞輸單。",
        "> 快速導覽：[今期完整純實力預測與熱門排雷 (`autopilot_latest.md`)](autopilot_latest.md) ｜ [100% 雙盲原始資料包 (`daily_raw_packet.md`)](daily_raw_packet.md)",
        "",
        "## 0. 今期進行中已鎖定預測（待完場核銷，賽前永久鎖定留證）",
    ]
    if not active:
        lines.append("_目前無進行中嘅已鎖定待核銷注項（全部場次觀望或尚未開盤）。_")
    else:
        lines += [
            "| 賽日 | 場次 | 最新階段 | 狀態 | 玩法 | 選擇 | 模型率 | 鎖定水位 | EV | 鎖定時間 (HKT) |",
            "|---|---|---|---|---|---|---:|---:|---:|---|",
        ]
        for a in active:
            mp = f"{float(a['model_prob'])*100:.1f}%" if a.get("model_prob") is not None else "-"
            mo = f"{float(a['market_odds']):.2f}" if a.get("market_odds") is not None else "-"
            ev_s = f"`{float(a['ev'])*100:+.1f}%`" if a.get("ev") is not None else "-"
            sel = f"#{a['selection']} {a['horse_name']}".strip() if a["selection"] != "-" else "-"
            dec = f"**{a['decision']}**" + (f" ({'；'.join(a['cancel_reasons'][:1])})" if a["cancel_reasons"] else "")
            lines.append(
                f"| {a['race_date']} | {a['venue']} R{a['race_no']} | `{a['stage']}` | {dec} | {a['bet_type']} | {sel} | {mp} | {mo} | {ev_s} | {a['locked_hkt']} |"
            )

    lines += [
        "",
        "## 1. 全歷史實戰累積走勢（臨場 GO）",
        "",
        "![實戰累積戰績圖](results_chart.svg)",
        "",
        "## 2. 四時間段對比與 CANCEL 避雷淨價值",
        "",
        "![四時間段累積盈虧與避雷檢驗圖](stage_chart.svg)",
        "",
        "## 3. 四時間段匯總表",
        "| 階段 | 說明 | 核銷注數 | 命中 | 實際命中率 | 鎖定模型均率 | 累積淨盈虧 (u) | 平注 ROI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, lbl, _, desc, _ in STAGE_SPECS:
        rows = [r for r in stage_rows if r.get("stage") == key and r.get("decision", "GO") == "GO"]
        s = compute_basic_stats(rows)
        lines.append(
            f"| {lbl} | {desc} | {s['total']} | {s['wins']} | {s['hit_rate']:.1f}% | {s['avg_model_prob']:.1f}% | `{s['net_u']:+.2f}u` | `{s['roi']:+.1f}%` |"
        )
    lines += [
        "",
        f"- **後期 CANCEL 避雷淨價值**：`{ca['net_avoid_u']:+.2f}u`（共 `{ca['count']}` 場被紅線攔截：成功避開輸單 `{ca['avoided_losses']}` 場、錯失贏單 `{ca['missed_wins']}` 場）。",
        "",
        "## 4. 臨場 GO 實戰逐場核銷明細（最新 50 筆）",
    ]
    if not ledger_rows:
        lines.append("_尚未有完場實戰核銷紀錄，待首個實戰賽日完場後自動寫入。_")
    else:
        lines += [
            "| 賽日 | 場次 | 玩法 | 選擇 | 鎖定模型率 | 鎖定水位 | 官方最終派彩倍數 | 賽果 | 淨盈虧 (u) |",
            "|---|---|---|---|---:|---:|---:|---|---:|",
        ]
        for r in reversed(ledger_rows[-50:]):
            lines.append(
                f"| {r['race_date']} | {r['venue']} R{r['race_no']} | {r['bet_type']} | #{r['selection']} {r.get('horse_name','')} | {float(r.get('model_prob',0))*100:.1f}% | {float(r.get('locked_odds',0)):.2f} | {float(r.get('official_mult',0)):.2f} | {r.get('outcome','')} | `{float(r.get('pnl_u',0)):+.2f}u` |"
            )
    lines.append("")
    return "\n".join(lines)


def regenerate_charts_and_results(
    ledger_path: Path = LEDGER_PATH,
    stage_ledger_path: Path = STAGE_LEDGER_PATH,
    results_svg_path: Path = RESULTS_SVG_PATH,
    stage_svg_path: Path = STAGE_SVG_PATH,
    results_md_path: Path = RESULTS_MD_PATH,
    state_path: Path = DATA_DIR / "autopilot_state.json",
) -> dict[str, Any]:
    ledger_rows = load_jsonl(ledger_path)
    stage_rows = load_jsonl(stage_ledger_path)
    active_locks = _load_active_locks(state_path)
    results_svg_path.parent.mkdir(parents=True, exist_ok=True)
    results_svg_path.write_text(render_results_svg(ledger_rows, stage_rows), encoding="utf-8")
    stage_svg_path.write_text(render_stage_svg(stage_rows), encoding="utf-8")
    gate = _validation_gate_passed()
    results_md_path.write_text(render_results_md(ledger_rows, stage_rows, active_locks, gate), encoding="utf-8")
    return {
        "ledger_count": len(ledger_rows),
        "stage_count": len(stage_rows),
        "active_locks": len(active_locks),
        "results_svg": str(results_svg_path),
        "stage_svg": str(stage_svg_path),
        "results_md": str(results_md_path),
    }
