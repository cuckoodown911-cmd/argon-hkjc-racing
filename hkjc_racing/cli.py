"""命令列入口：python -m hkjc_racing.cli <子命令>"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta

from hkjc_racing import DATA_DIR, history as H, live
from hkjc_racing.http import Fetcher


def _fetcher(args) -> Fetcher:
    return Fetcher(min_interval=args.interval, cache_dir=None if args.no_cache else DATA_DIR / "cache")


def cmd_smoke(args) -> int:
    """連通性冒煙測試：逐項報告 OK／FAIL，任何一項失敗即非零退出（供 GitHub Actions 用）。"""
    f = Fetcher(min_interval=args.interval)
    results: list[tuple[str, bool, str]] = []

    def check(name, fn):
        try:
            detail = fn()
            results.append((name, True, str(detail)))
        except Exception as e:  # noqa: BLE001
            results.append((name, False, f"{type(e).__name__}: {e}"))

    check("GraphQL racingBlock（賽日／掛牌）", lambda: f"{len(live.fetch_racing_block(f))} 個已開盤賽日")

    def runners():
        ms = live.fetch_racing_block(f)
        if not ms:
            return "目前冇開盤賽日（非賽期）— 略過"
        m = ms[0]
        rs = live.fetch_runners(f, m["date"], m["venueCode"])
        odds = live.fetch_pool_odds(f, m["date"], m["venueCode"], 1)
        ch = live.fetch_changes(f)
        return f"{m['date']} {m['venueCode']}：{len(rs)} 場排位；R1 彩池 {sorted(odds['pools'])}；異動 meeting {len(ch)}"

    check("GraphQL 排位／賠率／異動", runners)
    last = date.today() - timedelta(days=1)
    probe = date(2025, 9, 7)
    check("racing.hkjc.com fixture 月曆", lambda: f"{len(H.P.parse_fixture(f.get(f'{H.BASE}/fixture?CalYear=2025&CalMonth=09'), 2025, 9))} 個賽日")
    check(
        "racing.hkjc.com 賽果＋派彩",
        lambda: (lambda r: f"{len(r['runners'])} 匹；派彩池 {sorted(r['race']['dividends'])}")(
            H.P.parse_results(f.get(H._results_url("2025-09-07", "ST", 1)), "2025-09-07", "ST", 1)
        ),
    )
    check("racing.hkjc.com 分段時間", lambda: f"{len(H.P.parse_sectional(f.get(H._sectional_url('2025-09-07', 1))))} 匹")
    check(
        "racing.hkjc.com 馬匹往績＋獸醫",
        lambda: (lambda d: f"往績 {len(d['runs'])} 場；獸醫 {len(d['vet'])} 筆")(H.fetch_horse(f, "HK_2022_H439")),
    )
    check(
        "racing.hkjc.com 事件報告",
        lambda: (lambda r: f"{len(r['going_by_race'])} 場掛牌；{len(r['incidents'])} 場事件")(
            H.P.parse_race_report(f.get(f"{H.BASE}/racereportfull?Date=2025/09/07"), "2025-09-07")
        ),
    )
    bad = 0
    for name, ok, detail in results:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}: {detail}")
        bad += 0 if ok else 1
    print(f"網絡請求 {f.stats['network']}，重試 {f.stats['retries']}")
    return 1 if bad else 0


def cmd_backfill(args) -> int:
    f, s = _fetcher(args), H.Store()
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else H.today_hkt() - timedelta(days=1)
    r = H.backfill_meetings(f, s, start, end, workers=args.workers, limit=args.limit)
    print(json.dumps(r, ensure_ascii=False), f.stats)
    return 0


def cmd_horses(args) -> int:
    f, s = _fetcher(args), H.Store()
    r = H.backfill_horses(f, s, workers=args.workers, limit=args.limit)
    print(json.dumps(r, ensure_ascii=False), f.stats)
    return 0


def cmd_trials(args) -> int:
    f, s = _fetcher(args), H.Store()
    print(json.dumps(H.backfill_trials(f, s, workers=args.workers, limit=args.limit), ensure_ascii=False), f.stats)
    return 0


def cmd_trackwork(args) -> int:
    f, s = _fetcher(args), H.Store()
    seasons = tuple(x.strip() for x in args.seasons.split(",") if x.strip())
    r = H.backfill_trackwork(f, s, seasons=seasons, workers=args.workers, limit=args.limit)
    print(json.dumps(r, ensure_ascii=False), f.stats)
    return 0


def cmd_backtest(args) -> int:
    from hkjc_racing.backtest import run_walkforward

    s = run_walkforward(l2=args.l2, block_size=args.block_size, save_model=not args.no_save, write_report=True)
    print(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "dataset",
                    "metrics",
                    "place_calibration",
                    "blend_place_calibration",
                    "strategies",
                    "favourite_trap_stratified",
                    "validation_gate_passed",
                    "production_model",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_autopilot(args) -> int:
    from hkjc_racing.autopilot import run_autopilot

    r = run_autopilot(mode=args.mode, dry_run=args.dry_run, force_notify=args.force_notify, force_scan=args.force_scan)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


def cmd_charts(args) -> int:
    from hkjc_racing.charts import regenerate_charts_and_results

    print(json.dumps(regenerate_charts_and_results(), indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hkjc_racing")
    ap.add_argument("--interval", type=float, default=0.6, help="全域最小請求間隔（秒）")
    ap.add_argument("--no-cache", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)
    b = sub.add_parser("backfill")
    b.add_argument("--start", default="2018-09-01")
    b.add_argument("--end", default=None)
    b.add_argument("--workers", type=int, default=2)
    b.add_argument("--limit", type=int, default=None)
    b.set_defaults(fn=cmd_backfill)
    h = sub.add_parser("horses")
    h.add_argument("--workers", type=int, default=2)
    h.add_argument("--limit", type=int, default=None)
    h.set_defaults(fn=cmd_horses)
    t = sub.add_parser("trials")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--limit", type=int, default=None)
    t.set_defaults(fn=cmd_trials)
    tw = sub.add_parser("trackwork")
    tw.add_argument("--seasons", default="2025-26,2026-27")
    tw.add_argument("--workers", type=int, default=3)
    tw.add_argument("--limit", type=int, default=None)
    tw.set_defaults(fn=cmd_trackwork)
    bt = sub.add_parser("backtest")
    bt.add_argument("--l2", type=float, default=35.0)
    bt.add_argument("--block-size", type=int, default=150)
    bt.add_argument("--no-save", action="store_true")
    bt.set_defaults(fn=cmd_backtest)
    au = sub.add_parser("autopilot")
    au.add_argument("--mode", default="auto", choices=["auto", "scan", "precheck", "settle"])
    au.add_argument("--dry-run", action="store_true")
    au.add_argument("--force-notify", action="store_true")
    au.add_argument("--force-scan", action="store_true")
    au.set_defaults(fn=cmd_autopilot)
    sub.add_parser("charts").set_defaults(fn=cmd_charts)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
