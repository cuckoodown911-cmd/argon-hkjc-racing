"""歷史資料採集器（可斷點續傳、全域限速、禮貌退避）。

儲存格式（皆為 append-only 的 gzip JSONL，gzip 串接成員仍可正常讀取）：
  data/history/races_<季>.jsonl.gz        每場一行（賽事條件、分段、官方派彩）
  data/history/runners_<季>.jsonl.gz      每匹出賽一行（賽果＋分段走位＋事件註記；賠率欄位以 market_ 為前綴）
  data/history/day_reports.jsonl.gz       全日競賽事件報告（掛牌、泥漿計、逐馬事件）
  data/history/horse_profiles.jsonl.gz    馬匹靜態資料（血統、進口類別…）
  data/history/horse_runs.jsonl.gz        馬匹逐場往績（當場評分、配備…，供交叉核對）
  data/history/vet_records.jsonl.gz       獸醫紀錄（含發生日期／通過日期）
  data/history/barrier_trials.jsonl.gz    試閘結果
  data/history/done.jsonl                 已完成任務鍵（斷點續傳）

Zero Lookahead：所有紀錄都帶明確日期；馬匹頁面雖然抓取時包含「抓取日之前」全部往績，
特徵工程階段必須以目標賽事 race_date 嚴格過濾（見 tests/test_no_leakage.py）。
"""

from __future__ import annotations

import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from hkjc_racing import DATA_DIR
from hkjc_racing import parsers as P
from hkjc_racing.http import BlockedError, FetchError, Fetcher

HKT = timezone(timedelta(hours=8))
BASE = "https://racing.hkjc.com/en-us/local/information"
HIST_DIR = DATA_DIR / "history"
MAX_RACES_PER_MEETING = 14


def season_of(d: date | str) -> str:
    if isinstance(d, str):
        d = date.fromisoformat(d)
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def today_hkt() -> date:
    return datetime.now(HKT).date()


# --------------------------------------------------------------------------
# 儲存
# --------------------------------------------------------------------------
class Store:
    def __init__(self, root: Path = HIST_DIR) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._done: set[str] = set()
        p = self.root / "done.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._done.add(json.loads(line)["k"])

    def is_done(self, key: str) -> bool:
        return key in self._done

    def mark_done(self, key: str, info: dict[str, Any] | None = None) -> None:
        with self._lock:
            if key in self._done:
                return
            self._done.add(key)
            with (self.root / "done.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, **(info or {})}, ensure_ascii=False) + "\n")

    def append(self, name: str, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        with self._lock:
            with gzip.open(self.root / name, "at", encoding="utf-8", compresslevel=6) as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        return len(rows)

    def read(self, name: str) -> Iterator[dict[str, Any]]:
        p = self.root / name
        if not p.exists():
            return
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


# --------------------------------------------------------------------------
# 賽日枚舉
# --------------------------------------------------------------------------
def enumerate_meetings(fetcher: Fetcher, start: date, end: date) -> list[dict[str, Any]]:
    """由 fixture 月曆枚舉 [start, end] 內所有本地賽日（ST／HV）。"""
    out: list[dict[str, Any]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        html = fetcher.get(f"{BASE}/fixture?CalYear={y}&CalMonth={m:02d}", use_cache=(date(y, m, 1) < today_hkt().replace(day=1)))
        for mt in P.parse_fixture(html, y, m):
            if start.isoformat() <= mt["race_date"] <= end.isoformat():
                out.append(mt)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return sorted(out, key=lambda x: x["race_date"])


# --------------------------------------------------------------------------
# 單一賽日採集
# --------------------------------------------------------------------------
def _results_url(race_date: str, venue: str, race_no: int) -> str:
    return f"{BASE}/localresults?racedate={race_date.replace('-', '/')}&Racecourse={venue}&RaceNo={race_no}"


def _sectional_url(race_date: str, race_no: int) -> str:
    y, m, d = race_date.split("-")
    return f"{BASE}/displaysectionaltime?racedate={d}/{m}/{y}&RaceNo={race_no}"


def fetch_meeting(fetcher: Fetcher, race_date: str, venue: str) -> dict[str, Any]:
    """抓取並解析單一賽日全部賽果＋分段＋事件報告。若所列場地冇賽果，會試另一個場地。"""
    venues = [venue, "HV" if venue == "ST" else "ST"]
    races: list[dict[str, Any]] = []
    runners: list[dict[str, Any]] = []
    used_venue = venue
    for v in venues:
        first = P.parse_results(fetcher.get(_results_url(race_date, v, 1)), race_date, v, 1)
        if first is None or first["race"]["race_no_page"] != 1:
            continue
        used_venue = v
        pages = [first]
        for n in range(2, MAX_RACES_PER_MEETING + 1):
            res = P.parse_results(fetcher.get(_results_url(race_date, v, n)), race_date, v, n)
            if res is None or res["race"]["race_no_page"] != n:
                break
            pages.append(res)
        for pg in pages:
            rno = pg["race"]["race_no"]
            sec_html = fetcher.get(_sectional_url(race_date, rno))
            P.verify_page_meeting(sec_html, race_date, v, f"sectional R{rno}")
            sec = P.parse_sectional(sec_html)
            for rn in pg["runners"]:
                s = sec.get(rn["horse_no"])
                if s:
                    if s.get("horse_id") and rn["horse_id"] and s["horse_id"] != rn["horse_id"]:
                        raise FetchError(f"horse mismatch {race_date} R{rno} #{rn['horse_no']}")
                    rn.update({k: s[k] for k in ("sec_pos", "sec_margin", "sec_time", "sec_200")})
            races.append(pg["race"])
            runners.extend(pg["runners"])
        break
    report = None
    if races:
        rep_html = fetcher.get(f"{BASE}/racereportfull?Date={race_date.replace('-', '/')}")
        report = P.parse_race_report(rep_html, race_date)
        report["venue"] = used_venue
        # 將事件報告嘅場地掛牌回填（賽果頁 going 已有；此處作交叉核對用）
        for r in races:
            r["going_report"] = report["going_by_race"].get(r["race_no"])
    return {"race_date": race_date, "venue": used_venue, "races": races, "runners": runners, "report": report}


def save_meeting(store: Store, data: dict[str, Any]) -> None:
    season = season_of(data["race_date"])
    if data["races"]:
        store.append(f"races_{season}.jsonl.gz", data["races"])
        store.append(f"runners_{season}.jsonl.gz", data["runners"])
        if data["report"]:
            store.append("day_reports.jsonl.gz", [data["report"]])
    store.mark_done(
        f"meeting:{data['race_date']}",
        {"venue": data["venue"], "races": len(data["races"]), "runners": len(data["runners"])},
    )


def backfill_meetings(
    fetcher: Fetcher,
    store: Store,
    start: date,
    end: date,
    workers: int = 2,
    limit: int | None = None,
    log=print,
) -> dict[str, int]:
    meetings = [m for m in enumerate_meetings(fetcher, start, end) if not store.is_done(f"meeting:{m['race_date']}")]
    meetings.sort(key=lambda m: m["race_date"], reverse=True)  # 最新賽季優先
    if limit:
        meetings = meetings[:limit]
    log(f"待採集賽日：{len(meetings)}")
    done = empty = fail = 0

    def job(m: dict[str, Any]) -> dict[str, Any]:
        return fetch_meeting(fetcher, m["race_date"], m["venue"])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, m): m for m in meetings}
        for fu in as_completed(futs):
            m = futs[fu]
            try:
                data = fu.result()
            except BlockedError:
                raise
            except Exception as e:  # noqa: BLE001 — 記錄後續跑，唔令單一賽日拖垮整個回填
                fail += 1
                log(f"✗ {m['race_date']} {m['venue']}: {type(e).__name__}: {e}")
                continue
            save_meeting(store, data)
            if data["races"]:
                done += 1
            else:
                empty += 1
            if (done + empty) % 10 == 0:
                log(f"  進度 完成 {done}｜無賽果 {empty}｜失敗 {fail}｜網絡請求 {fetcher.stats['network']}")
    return {"done": done, "empty": empty, "fail": fail}


# --------------------------------------------------------------------------
# 馬匹往績／獸醫紀錄
# --------------------------------------------------------------------------
def known_horse_ids(store: Store) -> list[str]:
    ids: set[str] = set()
    for p in sorted(store.root.glob("runners_*.jsonl.gz")):
        for r in store.read(p.name):
            if r.get("horse_id"):
                ids.add(r["horse_id"])
    return sorted(ids)


def fetch_horse(fetcher: Fetcher, horse_id: str) -> dict[str, Any]:
    form = P.parse_horse(fetcher.get(f"{BASE}/horse?horseid={horse_id}&Option=1"), horse_id)
    vet = P.parse_vet_horse(fetcher.get(f"{BASE}/ovehorse?horseid={horse_id}"), horse_id)
    return {"profile": form["profile"], "runs": form["runs"], "vet": vet}


def backfill_horses(fetcher: Fetcher, store: Store, workers: int = 2, limit: int | None = None, log=print) -> dict[str, int]:
    todo = [h for h in known_horse_ids(store) if not store.is_done(f"horse:{h}")]
    if limit:
        todo = todo[:limit]
    log(f"待採集馬匹：{len(todo)}")
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_horse, fetcher, h): h for h in todo}
        for fu in as_completed(futs):
            h = futs[fu]
            try:
                d = fu.result()
            except BlockedError:
                raise
            except Exception as e:  # noqa: BLE001
                fail += 1
                log(f"✗ {h}: {type(e).__name__}: {e}")
                continue
            store.append("horse_profiles.jsonl.gz", [d["profile"]])
            store.append("horse_runs.jsonl.gz", d["runs"])
            store.append("vet_records.jsonl.gz", d["vet"])
            store.mark_done(f"horse:{h}", {"runs": len(d["runs"]), "vet": len(d["vet"])})
            ok += 1
            if ok % 50 == 0:
                log(f"  馬匹進度 {ok}/{len(todo)}｜失敗 {fail}｜網絡請求 {fetcher.stats['network']}")
    return {"ok": ok, "fail": fail}


# --------------------------------------------------------------------------
# 試閘（馬會只公開最近約 1 年嘅試閘日期清單）
# --------------------------------------------------------------------------
def backfill_trials(
    fetcher: Fetcher,
    store: Store,
    workers: int = 2,
    limit: int | None = None,
    log=print,
) -> dict[str, int]:
    raw = fetcher.get("https://racing.hkjc.com/racing/information/json/DateList/BTResult.aspx?lang=en-us", use_cache=False)
    dates = json.loads(raw).get("TrackworkDateList", [])
    todo = [iso for iso in dates if not store.is_done(f"trial:{iso}")]
    if limit:
        todo = todo[:limit]
    ok = fail = 0

    def job(iso: str) -> list[dict[str, Any]]:
        y, m, d = iso.split("-")
        return P.parse_barrier_trials(fetcher.get(f"{BASE}/btresult?Date={d}/{m}/{y}"), iso)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, iso): iso for iso in todo}
        for fu in as_completed(futs):
            iso = futs[fu]
            try:
                rows = fu.result()
            except BlockedError:
                raise
            except Exception as e:  # noqa: BLE001
                fail += 1
                log(f"✗ trial {iso}: {type(e).__name__}: {e}")
                continue
            store.append("barrier_trials.jsonl.gz", rows)
            store.mark_done(f"trial:{iso}", {"rows": len(rows)})
            ok += 1
            if ok % 25 == 0:
                log(f"  試閘進度 {ok}/{len(todo)}｜失敗 {fail}｜網絡請求 {fetcher.stats['network']}")
    log(f"試閘日完成 {ok}／待採 {len(todo)}（清單共 {len(dates)}）｜失敗 {fail}")
    return {"ok": ok, "fail": fail, "listed": len(dates)}


# --------------------------------------------------------------------------
# 晨操紀錄（P1.5：預設先針對最近 1–2 季出賽馬採集作 A/B 科學驗證）
# --------------------------------------------------------------------------
def recent_horse_ids(store: Store, seasons: tuple[str, ...] = ("2025-26", "2026-27")) -> list[str]:
    ids: set[str] = set()
    for s in seasons:
        for r in store.read(f"runners_{s}.jsonl.gz"):
            if r.get("horse_id"):
                ids.add(r["horse_id"])
    return sorted(ids)


def backfill_trackwork(
    fetcher: Fetcher,
    store: Store,
    seasons: tuple[str, ...] = ("2025-26", "2026-27"),
    workers: int = 3,
    limit: int | None = None,
    log=print,
) -> dict[str, int]:
    todo = [h for h in recent_horse_ids(store, seasons) if not store.is_done(f"tw:{h}")]
    if limit:
        todo = todo[:limit]
    log(f"待採集晨操馬匹（季 {','.join(seasons)}）：{len(todo)}")
    ok = fail = 0

    def job(hid: str) -> list[dict[str, Any]]:
        html = fetcher.get(f"{BASE}/trackworkresult?horseid={hid}")
        return P.parse_trackwork_horse(html, hid)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, h): h for h in todo}
        for fu in as_completed(futs):
            h = futs[fu]
            try:
                rows = fu.result()
            except BlockedError:
                raise
            except Exception as e:  # noqa: BLE001
                fail += 1
                log(f"✗ tw {h}: {type(e).__name__}: {e}")
                continue
            store.append("trackwork.jsonl.gz", rows)
            store.mark_done(f"tw:{h}", {"rows": len(rows)})
            ok += 1
            if ok % 50 == 0:
                log(f"  晨操進度 {ok}/{len(todo)}｜失敗 {fail}｜網絡請求 {fetcher.stats['network']}")
    return {"ok": ok, "fail": fail, "todo": len(todo)}
