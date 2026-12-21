"""HKJC 公開頁面解析器（純標準庫，只負責「資料抽取」，唔做任何建模）。

資料隔離約定（重要）：
- 凡係市場／賠率類欄位，一律以 `market_` 為前綴（例如 `market_final_win_odds`），
  方便後續特徵工程以前綴白名單／黑名單機械式攔截，確保純實力模型零賠率污染。
- 派彩（dividends）屬賽後官方結果，只供結算同賠率校準，不得入純實力特徵。
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from hkjc_racing.htmltable import Table, parse_tables, visible_text

HORSE_ID_RE = re.compile(r"horseid=(HK_\d{4}_[A-Z0-9]+)", re.I)
BRAND_RE = re.compile(r"\(([A-Z]\d{3})\)")
FLOAT_RE = re.compile(r"^\d+\.\d+$")

LBW_WORDS = {"---": 0.0, "-": 0.0, "": None, "--": None, "N": 0.25, "NS": 0.25, "SH": 0.1, "HD": 0.2, "NO": 0.05, "DH": 0.0}


# --------------------------------------------------------------------------
# 基本轉換
# --------------------------------------------------------------------------
def parse_lbw(text: str) -> float | None:
    """Length behind winner → 馬位（浮點）。無法解析則 None。"""
    t = (text or "").strip().upper().rstrip("L")
    if t in LBW_WORDS:
        return LBW_WORDS[t]
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)/(\d+)", t)
    if m:
        return float(m.group(1) or 0) + int(m.group(2)) / int(m.group(3))
    m = re.fullmatch(r"(\d+)(?:-(\d+)/(\d+))?", t)
    if m:
        return float(m.group(1)) + (int(m.group(2)) / int(m.group(3)) if m.group(2) else 0.0)
    return None


def parse_time_secs(text: str) -> float | None:
    """'1:09.94' / '1.09.94' / '0.57.38' / '57.38' → 秒。"""
    t = (text or "").strip().strip("()")
    if not t or t in ("--", "---"):
        return None
    m = re.fullmatch(r"(\d+)[:.](\d{2})\.(\d{2})", t)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 100
    if FLOAT_RE.match(t):
        return float(t)
    return None


def to_float(text: str) -> float | None:
    t = (text or "").replace(",", "").replace("HK$", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def to_int(text: str) -> int | None:
    m = re.search(r"-?\d+", (text or "").replace(",", ""))
    return int(m.group(0)) if m else None


def dmy_to_iso(text: str) -> str | None:
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", (text or "").strip())
    if not m:
        return None
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 100:
        y += 2000
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def horse_id_from_links(links: list[str]) -> str | None:
    for link in links:
        m = HORSE_ID_RE.search(link)
        if m:
            return m.group(1).upper().replace("HK_", "HK_", 1)
    return None


def _qs_id(links: list[str], key: str) -> str | None:
    for link in links:
        m = re.search(rf"{key}=([A-Za-z0-9]+)", link, re.I)
        if m:
            return m.group(1).upper()
    return None


def _find(tables: list[Table], pred) -> Table | None:
    for t in tables:
        if t.rows and pred(t):
            return t
    return None


def _header_map(row_texts: list[str]) -> dict[str, int]:
    return {h.strip().lower(): i for i, h in enumerate(row_texts)}


VENUE_NAMES = {"sha tin": "ST", "happy valley": "HV"}


def page_meeting(html: str) -> tuple[str, str] | None:
    """由賽果／分段頁讀出「頁面實際顯示」嘅賽日同場地，用嚟核對請求參數有冇被馬會靜默忽略。"""
    m = re.search(
        r"(?:Race Meeting:|Meeting Date:)(?:&nbsp;|\s)*(\d{2}/\d{2}/\d{4})[,\s]*(?:&nbsp;|\s)*([A-Za-z ]+?)\s*</span>",
        html,
    )
    if not m:
        return None
    iso = dmy_to_iso(m.group(1))
    venue = VENUE_NAMES.get(m.group(2).strip().lower())
    return (iso, venue) if iso and venue else None


class PageMismatch(ValueError):
    """頁面顯示嘅賽日／場地同請求唔一致（馬會有時會靜默回傳預設賽日）。"""


def verify_page_meeting(html: str, race_date: str, venue: str | None, what: str) -> None:
    got = page_meeting(html)
    if got is None:
        raise PageMismatch(f"{what}: 頁面冇賽日標記，無法驗證日期")
    if got[0] != race_date or (venue and got[1] != venue):
        raise PageMismatch(f"{what}: 請求 {race_date} {venue}，頁面實際係 {got[0]} {got[1]}")


# --------------------------------------------------------------------------
# 賽期日曆
# --------------------------------------------------------------------------
def parse_fixture(html: str, year: int, month: int) -> list[dict[str, Any]]:
    """由 fixture 月曆抽取賽日：日期、場地（ST/HV）、日／夜、草／泥。"""
    txt = visible_text(html)
    m_tok = re.search(r"(?<!\d)(\d{1,2})/(20\d\d)(?!\d)", txt)
    if not m_tok:
        raise PageMismatch(f"fixture: 頁面冇月份標記，無法驗證 {month}/{year}")
    if (int(m_tok.group(2)), int(m_tok.group(1))) != (year, month):
        return []  # 抖暑／無賽事月份（例如 8 月）馬會會自動跳去下一個有賽期嘅月份
    out: list[dict[str, Any]] = []
    for cell in html.split('<td class="calendar"')[1:]:
        cell = cell.split("</td>")[0]
        day = re.search(r'f_fs14">\s*(\d{1,2})\s*<', cell)
        alts = re.findall(r'alt="([^"]*)"', cell)
        venue = next((a for a in alts if a in ("ST", "HV")), None)
        if not day or not venue:
            continue
        surface = "AWT" if any(a.lower() in ("awt", "all weather", "allweather") for a in alts) else (
            "TURF" if any(a.lower() == "turf" for a in alts) else None
        )
        night = "N" in alts
        out.append(
            {
                "race_date": date(year, month, int(day.group(1))).isoformat(),
                "venue": venue,
                "session": "N" if night else "D",
                "surface_hint": surface,
            }
        )
    return out


# --------------------------------------------------------------------------
# 賽果頁（localresults）
# --------------------------------------------------------------------------
def _parse_dividends(table: Table) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    pool: str | None = None
    for row in table.texts():
        if len(row) == 3 and row[0] and row[0] not in ("Pool",):
            pool = row[0].upper().replace(" ", "_")
            out.setdefault(pool, []).append({"comb": row[1], "div": to_float(row[2])})
        elif len(row) == 2 and pool:
            out[pool].append({"comb": row[0], "div": to_float(row[1])})
    return out


def parse_results(html: str, race_date: str, venue: str, race_no: int) -> dict[str, Any] | None:
    """解析單場賽果。若頁面冇該場（例如 RaceNo 超出）回傳 None。"""
    tables = parse_tables(html)
    head = _find(tables, lambda t: re.match(r"RACE\s+\d+\s*\(\d+\)", t.rows[0][0].text or ""))
    if head is not None:
        got = page_meeting(html)
        if got is None:
            raise PageMismatch(f"results {race_date} {venue} R{race_no}: 頁面冇賽日標記，無法驗證日期")
        if got != (race_date, venue):
            return None  # 頁面係另一個賽日／場地 → 視為「該場地當日冇賽事」
    runner_t = _find(tables, lambda t: "Finish Time" in t.texts()[0] and "Horse No." in t.texts()[0])
    if head is None or runner_t is None:
        return None
    hm = re.match(r"RACE\s+(\d+)\s*\((\d+)\)", head.rows[0][0].text)
    race_no_page = int(hm.group(1))
    race_idx = int(hm.group(2))

    meta: dict[str, Any] = {}
    rows = head.texts()
    for r in rows:
        if not r:
            continue
        if " - " in r[0] and re.search(r"(?:^|\s-\s)\d{3,4}M(?:\s|$)", r[0], re.I):
            parts = [p.strip() for p in r[0].split(" - ")]
            meta["race_class"] = parts[0]
            for p in parts[1:]:
                if re.fullmatch(r"\d{3,4}M", p.upper()):
                    meta["distance"] = int(p[:-1])
                elif re.fullmatch(r"\(\d+-\d+\)", p):
                    meta["rating_band"] = p.strip("()")
        for i, c in enumerate(r):
            if c.startswith("Going") and i + 1 < len(r):
                meta["going"] = r[i + 1]
            elif c.startswith("Course") and i + 1 < len(r):
                meta["course_raw"] = r[i + 1]
            elif c.startswith("Time") and "Sectional" not in c:
                meta["cum_times"] = [parse_time_secs(x) for x in r[i + 1 :] if x]
            elif c.startswith("Sectional Time"):
                meta["sectionals"] = [[float(x) for x in cell.split() if FLOAT_RE.match(x)] for cell in r[i + 1 :] if cell]
        if r[0].startswith("HK$"):
            meta["prize_hkd"] = to_int(r[0])
        elif len(r) >= 3 and r[1].startswith("Course") and not r[0].startswith(("Class", "RACE")):
            meta["race_name"] = r[0]
    if "race_name" not in meta:
        for r in rows:
            if r and r[0] and not r[0].startswith(("RACE", "Class", "HK$", "Group")) and len(r) > 1 and r[1].startswith("Course"):
                meta["race_name"] = r[0]
    course_raw = meta.get("course_raw", "")
    track = course_raw.split(" - ")[0].strip().upper() if course_raw else None
    cm = re.search(r'"([^"]+)"', course_raw)
    meta["track"] = "AWT" if track and "ALL WEATHER" in track else ("TURF" if track and "TURF" in track else track)
    meta["course"] = cm.group(1) if cm else None

    hdr = runner_t.texts()[0]
    col = _header_map(hdr)

    def g(row: list[str], name: str) -> str:
        i = col.get(name.lower())
        return row[i] if i is not None and i < len(row) else ""

    incident_t = _find(tables, lambda t: t.texts()[0][:4] == ["Pla.", "Horse No.", "Horse", "Incident"])
    incidents: dict[int, str] = {}
    if incident_t:
        for r in incident_t.texts()[1:]:
            if len(r) >= 4 and to_int(r[1]) is not None:
                incidents[int(r[1])] = r[3]

    runners: list[dict[str, Any]] = []
    for row in runner_t.rows[1:]:
        t = [c.text for c in row]
        if len(t) < 8 or to_int(g(t, "Horse No.")) is None:
            continue
        links = [l for c in row for l in c.links]
        horse_cell = g(t, "Horse")
        bm = BRAND_RE.search(horse_cell)
        place_raw = g(t, "Pla.")
        pm = re.match(r"(\d+)", place_raw)
        hn = int(g(t, "Horse No."))
        runners.append(
            {
                "race_date": race_date,
                "venue": venue,
                "race_no": race_no,
                "horse_no": hn,
                "place_raw": place_raw,
                "place": int(pm.group(1)) if pm else None,
                "dead_heat": "DH" in place_raw.upper(),
                "horse_id": horse_id_from_links(links),
                "horse_name": BRAND_RE.sub("", horse_cell).strip(),
                "brand": bm.group(1) if bm else None,
                "jockey": g(t, "Jockey"),
                "jockey_id": _qs_id(links, "jockeyid"),
                "trainer": g(t, "Trainer"),
                "trainer_id": _qs_id(links, "trainerid"),
                "actual_wt": to_int(g(t, "Act. Wt.")),
                "declared_horse_wt": to_int(g(t, "Declar. Horse Wt.")),
                "draw": to_int(g(t, "Dr.")),
                "lbw": parse_lbw(g(t, "LBW")),
                "lbw_raw": g(t, "LBW"),
                "running_pos": [int(x) for x in g(t, "Running Position").split() if x.isdigit()],
                "finish_time": parse_time_secs(g(t, "Finish Time")),
                "market_final_win_odds": to_float(g(t, "Win Odds")),
                "incident": incidents.get(hn),
            }
        )

    div_t = _find(tables, lambda t: t.texts()[0] == ["Dividend"])
    race = {
        "race_date": race_date,
        "venue": venue,
        "race_no": race_no,
        "race_no_page": race_no_page,
        "season_race_index": race_idx,
        "n_finishers_listed": len(runners),
        **{k: v for k, v in meta.items() if k != "course_raw"},
        "course_raw": meta.get("course_raw"),
        "dividends": _parse_dividends(div_t) if div_t else {},
    }
    return {"race": race, "runners": runners}


# --------------------------------------------------------------------------
# 分段時間頁
# --------------------------------------------------------------------------
MARGIN_RE = re.compile(r"^(?:\d+(?:-\d+/\d+|/\d+)?|N|NS|SH|HD|NO|---|-)$")


def parse_sectional(html: str) -> dict[int, dict[str, Any]]:
    """回傳 {horse_no: {sec_pos, sec_margin, sec_time, sec_200, finish_time}}。"""
    tables = parse_tables(html)
    t = _find(tables, lambda tb: tb.texts()[0][:2] == ["Finishing Order", "Horse No."])
    out: dict[int, dict[str, Any]] = {}
    if t is None:
        return out
    for row in t.rows[1:]:
        texts = [c.text for c in row]
        if len(texts) < 6 or not texts[1].strip().isdigit() or not texts[0]:
            continue
        pos, margin, sec_t, sec_200 = [], [], [], []
        for cell in texts[3:-1]:
            tokens = cell.split()
            if not tokens:
                continue
            floats = [x for x in tokens if FLOAT_RE.match(x)]
            rest = [x for x in tokens if not FLOAT_RE.match(x)]
            pos.append(int(rest[0]) if rest and rest[0].isdigit() else None)
            margin.append(parse_lbw(rest[1]) if len(rest) > 1 and MARGIN_RE.match(rest[1]) else None)
            sec_t.append(float(floats[0]) if floats else None)
            sec_200.append([float(x) for x in floats[1:]])
        out[int(texts[1])] = {
            "horse_id": horse_id_from_links([l for c in row for l in c.links]),
            "sec_pos": pos,
            "sec_margin": margin,
            "sec_time": sec_t,
            "sec_200": sec_200,
            "finish_time_sec_page": parse_time_secs(texts[-1]),
        }
    return out


# --------------------------------------------------------------------------
# 馬匹往績頁（含每場當時評分／配備）
# --------------------------------------------------------------------------
def _kv_tables(tables: list[Table]) -> dict[str, str]:
    kv: dict[str, str] = {}
    for t in tables:
        for r in t.texts():
            if len(r) == 3 and r[1] == ":" and r[0]:
                kv[r[0]] = r[2]
    return kv


def _verify_brand(tables: list[Table], horse_id: str, what: str) -> None:
    brand = horse_id.rsplit("_", 1)[-1]
    for t in tables[:4]:
        for r in t.texts()[:2]:
            m = BRAND_RE.search(r[0]) if r else None
            if m:
                if m.group(1) != brand:
                    raise PageMismatch(f"{what}: 請求 {horse_id}，頁面實際係 {m.group(1)}")
                return
    raise PageMismatch(f"{what}: 頁面冇馬匹烙號標記，無法驗證 {horse_id}")


def parse_horse(html: str, horse_id: str) -> dict[str, Any]:
    tables = parse_tables(html)
    _verify_brand(tables, horse_id, "horse")
    kv = _kv_tables(tables)
    country_age = kv.get("Country of Origin / Age", "")
    colour_sex = kv.get("Colour / Sex", "")
    profile = {
        "horse_id": horse_id,
        "country": country_age.split("/")[0].strip() or None,
        "colour": colour_sex.split("/")[0].strip() or None,
        "sex": colour_sex.split("/")[-1].strip() or None,
        "import_type": kv.get("Import Type") or None,
        "import_date": dmy_to_iso(kv.get("Import Date", "")),
        "sire": kv.get("Sire") or None,
        "dam": kv.get("Dam") or None,
        "dam_sire": kv.get("Dam's Sire") or None,
    }
    runs: list[dict[str, Any]] = []
    t = _find(tables, lambda tb: tb.texts()[0][:2] == ["Race Index", "Pla."])
    if t:
        col = _header_map(t.texts()[0])

        def g(row: list[str], name: str) -> str:
            i = col.get(name.lower())
            return row[i] if i is not None and i < len(row) else ""

        for row in t.texts()[1:]:
            if len(row) < 15:
                continue
            iso = dmy_to_iso(g(row, "Date"))
            if not iso:
                continue
            rc = [x.strip() for x in g(row, "RC /Track/ Course").split("/")]
            place_raw = g(row, "Pla.")
            pm = re.match(r"(\d+)", place_raw)
            runs.append(
                {
                    "horse_id": horse_id,
                    "race_date": iso,
                    "season_race_index": to_int(g(row, "Race Index")),
                    "place_raw": place_raw,
                    "place": int(pm.group(1)) if pm else None,
                    "venue": rc[0] if rc else None,
                    "track": rc[1].upper() if len(rc) > 1 else None,
                    "course": rc[2].strip('"') if len(rc) > 2 else None,
                    "distance": to_int(g(row, "Dist.")),
                    "going_code": g(row, "G") or None,
                    "race_class": g(row, "Race Class") or None,
                    "draw": to_int(g(row, "Dr.")) if g(row, "Dr.") not in ("--", "") else None,
                    "rating": to_int(g(row, "Rtg.")) if g(row, "Rtg.") not in ("--", "") else None,
                    "trainer": g(row, "Trainer"),
                    "jockey": g(row, "Jockey"),
                    "lbw": parse_lbw(g(row, "LBW")),
                    "market_final_win_odds": to_float(g(row, "Win Odds")),
                    "actual_wt": to_int(g(row, "Act. Wt.")),
                    "running_pos": [int(x) for x in g(row, "Running Position").split() if x.isdigit()],
                    "finish_time": parse_time_secs(g(row, "Finish Time")),
                    "declared_horse_wt": to_int(g(row, "Declar. Horse Wt.")) if g(row, "Declar. Horse Wt.") not in ("--", "") else None,
                    "gear": g(row, "Gear") if g(row, "Gear") not in ("--", "") else None,
                }
            )
    return {"profile": profile, "runs": runs}


# --------------------------------------------------------------------------
# 獸醫紀錄（單匹馬生涯）
# --------------------------------------------------------------------------
def parse_vet_horse(html: str, horse_id: str) -> list[dict[str, Any]]:
    tables = parse_tables(html)
    _verify_brand(tables, horse_id, "vet")
    t = _find(tables, lambda tb: tb.texts()[0] == ["Date", "Details", "Passed Date"])
    out: list[dict[str, Any]] = []
    if not t:
        return out
    for r in t.texts()[1:]:
        if len(r) >= 3 and dmy_to_iso(r[0]):
            out.append(
                {
                    "horse_id": horse_id,
                    "vet_date": dmy_to_iso(r[0]),
                    "details": r[1],
                    "passed_date": dmy_to_iso(r[2]),
                }
            )
    return out


# --------------------------------------------------------------------------
# 全日競賽事件報告（含場地掛牌、泥漿計讀數、逐馬事件）
# --------------------------------------------------------------------------
def parse_race_report(html: str, race_date: str) -> dict[str, Any]:
    m_sel = re.search(r'\$\("#selects"\)\.val\("(\d{4}/\d{2}/\d{2})"\)', html)
    page_date = m_sel.group(1).replace("/", "-") if m_sel else None
    if page_date != race_date:
        raise PageMismatch(f"race report: 請求 {race_date}，頁面實際係 {page_date}")
    tables = parse_tables(html)
    going_by_race: dict[int, str] = {}
    for t in tables[:3]:
        for row in t.texts():
            for cell in row:
                for m in re.finditer(r"([A-Z][A-Z ]+?)\s*\(Race\s+([\d,\s]+)\)", cell):
                    for n in re.findall(r"\d+", m.group(2)):
                        going_by_race[int(n)] = m.group(1).strip()
    pen = None
    course = None
    for t in tables[:4]:
        for row in t.texts():
            joined = " ".join(row)
            if joined.startswith("Penetrometer"):
                pen = [float(x) for x in re.findall(r"(\d+\.\d+)\s*\(as of", joined)]
            if re.search(r"(Turf|All Weather).*Course", joined) and course is None:
                course = joined.strip()
    incidents: dict[int, dict[int, dict[str, Any]]] = {}
    n = 0
    for t in tables:
        hdr = t.texts()[0] if t.rows else []
        if hdr[:7] == ["Pla.", "Horse No", "Colour", "Horse", "Dr.", "Jockey", "Incident"]:
            n += 1
            d: dict[int, dict[str, Any]] = {}
            for r in t.texts()[1:]:
                if len(r) >= 7 and to_int(r[1]) is not None:
                    d[int(r[1])] = {"place_raw": r[0], "incident": r[6]}
            incidents[n] = d
    if not going_by_race or pen is None:
        txt = visible_text(html)
        m_blk = re.search(r"Going:\s*(.+?)(?:Penetrometer Reading:|Racing Stewards|$)", txt)
        if m_blk and not going_by_race:
            blk = m_blk.group(1)
            for m in re.finditer(
                r"Races?\s+([\d,\s&and]+):\s*(?:Turf|All Weather Track|AWT)\s*-\s*([A-Za-z ]+?)(?=\s+Races?\s+\d|$)",
                blk,
            ):
                g = re.sub(r"\s+", " ", m.group(2)).strip().upper()
                for n in re.findall(r"\d+", m.group(1)):
                    going_by_race[int(n)] = g
        if pen is None:
            m_pen = re.search(r"Penetrometer Reading:\s*([0-9.\s]+?)(?:Racing Stewards|$)", txt)
            if m_pen:
                vals = [float(x) for x in re.findall(r"\d+\.\d+", m_pen.group(1))]
                if vals:
                    pen = vals
    return {
        "race_date": race_date,
        "going_by_race": going_by_race,
        "penetrometer": pen,
        "course_line": course,
        "incidents": incidents,
    }


# --------------------------------------------------------------------------
# 試閘結果
# --------------------------------------------------------------------------
def parse_barrier_trials(html: str, trial_date: str) -> list[dict[str, Any]]:
    tables = parse_tables(html)
    out: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}  # 累積「待用」批次資訊；每批馬匹表格處理完即清空
    for t in tables:
        if not t.rows:
            continue
        hdr = t.texts()[0]
        if hdr[:3] == ["Horse", "Jockey", "Trainer"]:
            batch_info = dict(cur)
            cur = {}
            col = _header_map(hdr)
            for row in t.rows[1:]:
                r = [c.text for c in row]
                if len(r) < 8 or not r[0]:
                    continue
                bm = BRAND_RE.search(r[0])
                out.append(
                    {
                        "trial_date": trial_date,
                        "batch": batch_info.get("batch"),
                        "trial_track": batch_info.get("trial_track"),
                        "distance": batch_info.get("distance"),
                        "going": batch_info.get("going"),
                        "batch_time": batch_info.get("time"),
                        "batch_sectionals": batch_info.get("sectionals"),
                        "horse_id": horse_id_from_links([l for c in row for l in c.links]),
                        "brand": bm.group(1) if bm else None,
                        "horse_name": BRAND_RE.sub("", r[0]).strip(),
                        "jockey": r[col["jockey"]],
                        "trainer": r[col["trainer"]],
                        "draw": to_int(r[col["draw"]]),
                        "gear": r[col["gear"]] or None,
                        "lbw": parse_lbw(r[col["lbw"]]),
                        "running_pos": [int(x) for x in r[col["running position"]].split() if x.isdigit()],
                        "time": parse_time_secs(r[col["time"]]),
                        "result": r[col["result"]] or None,
                        "comment": r[col["comment"]] if "comment" in col else None,
                    }
                )
            continue
        text = " ".join(x for row in t.texts() for x in row)
        m = re.search(r"Batch\s+(\d+)\s*-\s*(.+?)\s*-\s*(\d{3,4})m", text)
        if m:
            cur.update({"batch": int(m.group(1)), "trial_track": m.group(2).strip(), "distance": int(m.group(3))})
        m = re.search(r"Going:\s*([A-Z ]+?)\s*(?:Time:|$)", text)
        if m:
            cur["going"] = m.group(1).strip()
        m = re.search(r"Time:\s*([\d.:]+)", text)
        if m:
            cur["time"] = parse_time_secs(m.group(1))
        m = re.search(r"Sectional Time:\s*([\d. ]+)", text)
        if m:
            cur["sectionals"] = [float(x) for x in m.group(1).split() if FLOAT_RE.match(x)]
    return out


# --------------------------------------------------------------------------
# 中文排位表（賽前）
# --------------------------------------------------------------------------
def parse_racecard_zh(html: str) -> list[dict[str, Any]]:
    tables = parse_tables(html)
    t = _find(tables, lambda tb: "馬名" in tb.texts()[0] and "負磅" in tb.texts()[0])
    if not t:
        return []
    col = _header_map(t.texts()[0])
    out: list[dict[str, Any]] = []

    def g(row: list[str], name: str) -> str:
        i = col.get(name.lower())
        return row[i] if i is not None and i < len(row) else ""

    for row in t.rows[1:]:
        r = [c.text for c in row]
        if to_int(g(r, "馬匹編號")) is None:
            continue
        links = [l for c in row for l in c.links]
        out.append(
            {
                "horse_no": to_int(g(r, "馬匹編號")),
                "last6": g(r, "6次近績"),
                "horse_name_zh": g(r, "馬名"),
                "brand": g(r, "烙號") or None,
                "horse_id": horse_id_from_links(links),
                "handicap_wt": to_int(g(r, "負磅")),
                "jockey_zh": g(r, "騎師"),
                "draw": to_int(g(r, "檔位")),
                "trainer_zh": g(r, "練馬師"),
                "rating": to_int(g(r, "評分")),
                "rating_delta": to_int(g(r, "評分+/-")),
                "declared_horse_wt": to_int(g(r, "排位體重")),
                "declared_horse_wt_delta": to_int(g(r, "排位體重+/-")),
                "age": to_int(g(r, "馬齡")),
                "sex": g(r, "性別") or None,
                "days_since_last": to_int(g(r, "上賽距今日數")),
                "gear": g(r, "配備") or None,
                "import_type": g(r, "進口類別") or None,
                "sire": g(r, "父系") or None,
                "dam": g(r, "母系") or None,
                "priority": g(r, "優先參賽次序") or None,
            }
        )
    return out


# --------------------------------------------------------------------------
# 晨操紀錄（P1.5：馬匹歷史 trackworkresult ＋ 賽日實時 localtrackwork）
# --------------------------------------------------------------------------
def _parse_gallop_workout(text: str, venue_track: str) -> dict[str, Any]:
    """解析單次快跳文字，例如 '29.9 25.1 (55.0) (R.B.) Speed Baby'。"""
    s = re.sub(r"\s+", " ", text or "").strip()
    vt = venue_track.upper()
    is_conghua = "CONGHUA" in vt
    is_turf = "TURF" in vt
    # 抽出總時間括號之前嘅各段時間，最後一段即末段 400m
    m_tot = re.search(r"\((\d+(?:\.\d+){1,2})\)", s)
    last400 = None
    rider = None
    has_partner = False
    if m_tot:
        before = s[: m_tot.start()]
        secs = [float(x) for x in re.findall(r"\b(\d{2}\.\d)\b", before)]
        if secs and 20.0 <= secs[-1] <= 36.0:
            last400 = secs[-1]
        after = s[m_tot.end() :].strip()
        m_rid = re.match(r"\(([^)]+)\)\s*(.*)", after)
        if m_rid:
            rider = m_rid.group(1).strip()
            tail = m_rid.group(2).strip()
            has_partner = bool(tail and re.search(r"[A-Za-z]", tail))
    is_rb = (rider or "").upper() in ("R.B.", "RB", "TR", "A.T.", "")
    return {
        "venue_track": venue_track,
        "is_conghua": is_conghua,
        "is_turf": is_turf,
        "last400": last400,
        "rider": rider,
        "is_rb": is_rb,
        "has_partner": has_partner,
    }


def parse_trackwork_horse(html: str, horse_id: str) -> list[dict[str, Any]]:
    """解析馬匹完整歷史晨操紀錄（trackworkresult?horseid=...），保留快跳＋近期其他操練日期。"""
    tables = parse_tables(html)
    _verify_brand(tables, horse_id, "trackwork")
    t = _find(tables, lambda tb: tb.texts()[0][:4] == ["Date", "Type", "Racecourse/Track", "Workouts"])
    if not t:
        return []
    out: list[dict[str, Any]] = []
    for row in t.texts()[1:]:
        if len(row) < 4:
            continue
        iso = dmy_to_iso(row[0])
        if not iso:
            continue
        wtype = row[1].strip()
        vt = row[2].strip()
        wrk = row[3].strip()
        if wtype == "Gallop":
            info = _parse_gallop_workout(wrk, vt)
            out.append({"horse_id": horse_id, "work_date": iso, "type": "Gallop", **info})
        elif wtype in ("Trotting", "Swimming", "Equine Treadmill", "Aqua Walker", "Barrier Trial"):
            # 非快跳只記輕量標記，用來偵測「停操／僅踱步游水」
            out.append(
                {
                    "horse_id": horse_id,
                    "work_date": iso,
                    "type": wtype,
                    "venue_track": vt,
                    "is_conghua": "CONGHUA" in vt.upper(),
                }
            )
    return out


def parse_local_trackwork(html: str, race_date: str) -> dict[int, dict[str, Any]]:
    """解析賽日實時 localtrackwork?racedate=YYYY/MM/DD&Racecourse=ST|HV&RaceNo=N。

    回傳 {horse_no: {horse_id, gallops: [...], trotting_cnt, swimming_cnt, summary_text}}。
    """
    tables = parse_tables(html)
    t = _find(tables, lambda tb: len(tb.texts()[0]) >= 6 and tb.texts()[0][0] == "Horse No." and "Gallop" in tb.texts()[0])
    if not t:
        return {}
    col = _header_map(t.texts()[0])
    rd_year = int(race_date[:4])
    rd_month = int(race_date[5:7])
    out: dict[int, dict[str, Any]] = {}

    def _ddmm_to_iso(ddmm: str) -> str | None:
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})", ddmm)
        if not m:
            return None
        d, mo = int(m.group(1)), int(m.group(2))
        yr = rd_year - 1 if (rd_month <= 2 and mo >= 11) else rd_year
        return f"{yr:04d}-{mo:02d}-{d:02d}"

    for row in t.rows[1:]:
        r = [c.text for c in row]
        hno = to_int(r[0]) if r else None
        if hno is None:
            continue
        links = [l for c in row for l in c.links]
        hid = horse_id_from_links(links)
        gallop_txt = r[col["gallop"]] if "gallop" in col and col["gallop"] < len(r) else ""
        trot_txt = r[col["trotting"]] if "trotting" in col and col["trotting"] < len(r) else ""
        swim_txt = r[col["swimming"]] if "swimming" in col and col["swimming"] < len(r) else ""
        trial_txt = r[col["barrier trial"]] if "barrier trial" in col and col["barrier trial"] < len(r) else ""

        # 拆出每次快跳條目（以 DD/MM: 分隔）
        gallops: list[dict[str, Any]] = []
        parts = re.split(r"(?=\b\d{2}/\d{2}:)", gallop_txt)
        for seg in parts:
            m_seg = re.match(r"(\d{2}/\d{2}):\s*(.+)", seg.strip())
            if not m_seg:
                continue
            iso = _ddmm_to_iso(m_seg.group(1))
            if not iso or iso >= race_date:
                continue
            body = m_seg.group(2).strip()
            m_vt = re.match(r"((?:SHA TIN|CONGHUA)\s+(?:AWT|TURF|TurG|RGal|RG|SmT|TroR|BaSt)?)\s*(.*)", body, re.I)
            vt = m_vt.group(1).strip() if m_vt else ""
            wrk = m_vt.group(2).strip() if m_vt else body
            info = _parse_gallop_workout(wrk, vt)
            gallops.append({"horse_id": hid, "work_date": iso, "type": "Gallop", **info})

        trot_dates = [x for x in (_ddmm_to_iso(d) for d in re.findall(r"\b(\d{2}/\d{2}):", trot_txt)) if x and x < race_date]
        swim_dates = [x for x in (_ddmm_to_iso(d) for d in re.findall(r"\b(\d{2}/\d{2}):", swim_txt)) if x and x < race_date]
        out[hno] = {
            "horse_no": hno,
            "horse_id": hid,
            "gallops": gallops,
            "trotting_dates": trot_dates,
            "swimming_dates": swim_dates,
            "has_trial_text": bool(trial_txt.strip()),
        }
    return out
