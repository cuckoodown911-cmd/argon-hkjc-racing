"""馬會公開 GraphQL（賽事／排位／賠率／異動）只讀抓取層。

- 所有 query 文字存於 config/graphql/*.graphql（馬會網頁前端本身使用嘅白名單 query，
  非白名單 query 會被拒絕 `WHITELIST_ERROR`；若日後前端更新導致失敗，會明確拋 GraphQLError 並警報，
  唔會靜默回傳空資料）。
- 賠率只供「最後一步」EV／走勢／排雷使用；落盤時全部放喺 `market_` 命名空間，
  與純實力特徵嚴格分開。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from hkjc_racing import CONFIG_DIR
from hkjc_racing.http import Fetcher

GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"
GQL_DIR = CONFIG_DIR / "graphql"
HEADERS = {"Origin": "https://bet.hkjc.com", "Referer": "https://bet.hkjc.com/"}


class GraphQLError(RuntimeError):
    pass


def _q(name: str, *fragments: str) -> str:
    parts = [(GQL_DIR / f"{f}.graphql").read_text(encoding="utf-8").strip() for f in fragments]
    parts.append((GQL_DIR / f"{name}.graphql").read_text(encoding="utf-8").strip())
    return "\n\n".join(parts)


def _run(fetcher: Fetcher, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    res = fetcher.post_json(GRAPHQL_URL, payload, HEADERS)
    if res.get("errors"):
        raise GraphQLError(str(res["errors"])[:400])
    return res.get("data") or {}


def fetch_racing_block(fetcher: Fetcher) -> list[dict[str, Any]]:
    """當前所有已開盤賽日（含每場時間／距離／掛牌／跑道／移欄／班次／退出馬異動）。"""
    q = _q("racing_block", "fragment_race", "fragment_racing_block")
    return _run(fetcher, q, {}).get("raceMeetings") or []


def fetch_runners(fetcher: Fetcher, date: str, venue: str) -> list[dict[str, Any]]:
    """全日排位：馬號、檔位、負磅、評分、體重、配備、騎練、6 次近績。

    注意：回傳內含 `winOdds`（市場欄位），呼叫方必須將之改名放入 market 命名空間。
    """
    data = _run(fetcher, (GQL_DIR / "racing_runners.graphql").read_text(encoding="utf-8"), {"date": date, "venueCode": venue})
    meetings = data.get("raceMeetings") or []
    return meetings[0].get("races", []) if meetings else []


def fetch_pool_odds(
    fetcher: Fetcher, date: str, venue: str, race_no: int, odds_types: tuple[str, ...] = ("WIN", "PLA", "QPL")
) -> dict[str, Any]:
    """單場 WIN／PLA／QPL 即時賠率快照（含 hotFavourite、oddsDropValue）。"""
    data = _run(
        fetcher,
        (GQL_DIR / "pool_odds.graphql").read_text(encoding="utf-8"),
        {"date": date, "venueCode": venue, "oddsTypes": list(odds_types), "raceNo": race_no},
    )
    meetings = data.get("raceMeetings") or []
    pools = meetings[0].get("pmPools", []) if meetings else []
    return {
        "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date": date,
        "venue": venue,
        "race_no": race_no,
        "pools": {
            p["oddsType"]: {
                "status": p.get("status"),
                "sell_status": p.get("sellStatus"),
                "last_update": p.get("oddsLastUpdateTime") or p.get("lastUpdateTime"),
                "nodes": [
                    {"comb": n["combString"], "odds": _num(n.get("oddsValue")), "hot": n.get("hotFavourite"), "drop": n.get("oddsDropValue")}
                    for n in (p.get("oddsNodes") or [])
                ],
            }
            for p in pools
        },
    }


def fetch_pool_investment(fetcher: Fetcher, date: str, venue: str, race_no: int, odds_types: tuple[str, ...] = ("WIN", "PLA", "QPL")) -> dict[str, Any]:
    data = _run(
        fetcher,
        (GQL_DIR / "pool_investment.graphql").read_text(encoding="utf-8"),
        {"date": date, "venueCode": venue, "oddsTypes": list(odds_types), "raceNo": race_no},
    )
    meetings = data.get("raceMeetings") or []
    return meetings[0] if meetings else {}


def fetch_changes(fetcher: Fetcher) -> list[dict[str, Any]]:
    """退出馬／後備補上／易配騎師／負磅變動（結構化，網頁版 /info/changes 係純 JS，唔可靠）。"""
    data = _run(fetcher, (GQL_DIR / "racing_changes.graphql").read_text(encoding="utf-8"), {})
    return data.get("raceMeetings") or []


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
