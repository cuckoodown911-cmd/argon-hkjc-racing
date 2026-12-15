"""純標準庫 HTML 表格抽取器（只讀、無第三方依賴）。

把頁面內每個 <table> 轉成「列 → 儲存格」結構；每格保留純文字及該格內全部連結，
方便之後由 href 抽取 horseid 等識別碼。巢狀表格會被攤平為獨立表格。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser


@dataclass
class Cell:
    text: str = ""
    links: list[str] = field(default_factory=list)


@dataclass
class Table:
    rows: list[list[Cell]] = field(default_factory=list)

    def texts(self) -> list[list[str]]:
        return [[c.text for c in r] for r in self.rows]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(text).replace("\xa0", " ")).strip()


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[Table] = []
        self._stack: list[Table] = []
        self._row: list[list[Cell] | None] = []
        self._cell: list[Cell | None] = []
        self._skip = 0

    _SEP_TAGS = frozenset({"p", "div", "span", "i", "b", "li", "br", "img"})

    def _sep(self, tag):
        if tag in self._SEP_TAGS and self._cell and self._cell[-1] is not None:
            self._cell[-1].text += " "

    def handle_starttag(self, tag, attrs):
        self._sep(tag)
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "table":
            self._stack.append(Table())
            self._row.append(None)
            self._cell.append(None)
        elif not self._stack:
            return
        elif tag == "tr":
            self._row[-1] = []
        elif tag in ("td", "th"):
            if self._row[-1] is None:
                self._row[-1] = []
            self._cell[-1] = Cell()
        elif tag == "a" and self._cell[-1] is not None:
            href = dict(attrs).get("href")
            if href:
                self._cell[-1].links.append(href)

    def handle_endtag(self, tag):
        self._sep(tag)
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif not self._stack:
            return
        elif tag in ("td", "th"):
            cell = self._cell[-1]
            if cell is not None and self._row[-1] is not None:
                cell.text = clean(cell.text)
                self._row[-1].append(cell)
            self._cell[-1] = None
        elif tag == "tr":
            row = self._row[-1]
            if row:
                self._stack[-1].rows.append(row)
            self._row[-1] = None
        elif tag == "table":
            self.tables.append(self._stack.pop())
            self._row.pop()
            self._cell.pop()

    def handle_data(self, data):
        if self._skip or not self._stack:
            return
        cell = self._cell[-1]
        if cell is not None:
            cell.text += data


def parse_tables(html: str) -> list[Table]:
    p = _TableParser()
    p.feed(html)
    p.close()
    return p.tables


def visible_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    return clean(html)
