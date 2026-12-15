"""零洩漏（Zero Lookahead）＋賠率隔離守衛。

所有純實力特徵工程必須通過呢兩個閘口：
1. `strictly_before` — 只可使用目標賽事 race_date「之前」嘅歷史紀錄（嚴格小於，同日唔計）。
2. `assert_pure_features` — 特徵字典中不得含任何市場／賠率／彩池／派彩欄位。
"""

from __future__ import annotations

from datetime import date
from typing import Any, Iterable

MARKET_PREFIX = "market_"
BANNED_SUBSTRINGS = ("odds", "dividend", "payout", "pool", "hotfav", "favourite", "favorite", "investment", "overbet")


class LeakageError(AssertionError):
    pass


def _d(v: Any) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


def strictly_before(rows: Iterable[dict[str, Any]], cutoff: date | str, key: str = "race_date") -> list[dict[str, Any]]:
    """回傳 `key` 日期嚴格早於 cutoff 嘅紀錄。"""
    c = _d(cutoff)
    return [r for r in rows if _d(r[key]) < c]


def assert_no_future(rows: Iterable[dict[str, Any]], cutoff: date | str, key: str = "race_date") -> None:
    c = _d(cutoff)
    for r in rows:
        if _d(r[key]) >= c:
            raise LeakageError(f"未來資料洩漏：{key}={r[key]} >= 目標賽日 {c}")


def is_market_field(name: str) -> bool:
    low = name.lower()
    return low.startswith(MARKET_PREFIX) or any(b in low for b in BANNED_SUBSTRINGS)


def strip_market_fields(row: dict[str, Any]) -> dict[str, Any]:
    """移除所有市場／賠率／派彩欄位，確保傳入純實力特徵管線嘅資料零污染。"""
    return {k: v for k, v in row.items() if not is_market_field(k)}


def assert_pure_features(features: dict[str, Any]) -> None:
    """特徵名稱不得為市場欄位。"""
    for name in features:
        if is_market_field(name):
            raise LeakageError(f"純實力特徵出現賠率／市場欄位：{name}")
