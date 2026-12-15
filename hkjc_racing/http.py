"""禮貌型只讀 HTTP 抓取器（純標準庫）。

設計原則：
- 只做公開頁面 GET／馬會網頁自身使用嘅公開 GraphQL POST；不做任何反爬蟲／驗證碼繞過。
- 全域限速（min_interval）＋指數退避重試；遇 429／5xx／逾時一律退避，唔會硬撞。
- 可選磁碟快取（gzip），令歷史回填可斷點續傳、重跑唔使重新請求。
- 若伺服器回傳明顯驗證／攔截頁面（HTTP 403／含 captcha 字樣），直接拋出 BlockedError 並停止，
  唔會嘗試繞過，由人手決定下一步。
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = os.environ.get("POLITE_HTTP_USER_AGENT") or (
    "argon-hkjc-racing/0.1 (personal non-commercial research; "
    "+https://github.com/cuckoodown911-cmd/argon-hkjc-racing)"
)


class FetchError(RuntimeError):
    pass


class BlockedError(FetchError):
    """被伺服器明確拒絕／出現驗證挑戰：停止，唔繞過。"""


class Fetcher:
    def __init__(
        self,
        min_interval: float = 0.8,
        retries: int = 5,
        timeout: float = 30.0,
        cache_dir: Path | None = None,
        user_agent: str = USER_AGENT,
    ) -> None:
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.user_agent = user_agent
        self._last = 0.0
        self._lock = threading.Lock()
        self.stats = {"network": 0, "cache_hits": 0, "retries": 0}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- cache -------------------------------------------------------
    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.gz"

    def _cache_read(self, key: str) -> str | None:
        p = self._cache_path(key)
        if p and p.exists():
            try:
                return gzip.decompress(p.read_bytes()).decode("utf-8")
            except (OSError, EOFError):
                return None
        return None

    def _cache_write(self, key: str, text: str) -> None:
        p = self._cache_path(key)
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(text.encode("utf-8"), 6))
            tmp.replace(p)

    # ---- network -----------------------------------------------------
    def _throttle(self) -> None:
        """全域（跨執行緒）限速：任何時刻全部 worker 合計請求間隔 ≥ min_interval。"""
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait + random.uniform(0, 0.1))
            self._last = time.monotonic()

    def _request(self, req: urllib.request.Request) -> str:
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read()
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    self.stats["network"] += 1
                    return raw.decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise BlockedError(f"HTTP {e.code} for {req.full_url}") from e
                if e.code == 404:
                    raise FetchError(f"HTTP 404 for {req.full_url}") from e
                last_err = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
                last_err = e
            self.stats["retries"] += 1
            time.sleep(min(60.0, 2.0 * (2**attempt)) + random.uniform(0, 1.0))
        raise FetchError(f"giving up after {self.retries + 1} attempts: {req.full_url}: {last_err}")

    def get(self, url: str, use_cache: bool = True) -> str:
        if use_cache:
            hit = self._cache_read(url)
            if hit is not None:
                self.stats["cache_hits"] += 1
                return hit
        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept-Language": "en-US,en;q=0.8,zh-HK;q=0.6"},
        )
        text = self._request(req)
        low = text[:4000].lower()
        if "captcha" in low or "access denied" in low:
            raise BlockedError(f"challenge/denied page for {url}")
        if use_cache:
            self._cache_write(url, text)
        return text

    def post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        h = {
            "User-Agent": self.user_agent,
            "Content-Type": "application/json",
            "Accept-Encoding": "gzip",
        }
        h.update(headers or {})
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=h, method="POST")
        return json.loads(self._request(req))
