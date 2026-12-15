"""雙通道通知模組：Telegram Bot ＋ Muse AI 電郵（Gmail SMTP），100% Python 標準庫。

所有憑證一律從環境變數（GitHub Encrypted Secrets）讀取，絕不硬編碼於公開倉庫：
- Telegram: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
- Muse Email: SMTP_USER, SMTP_APP_PASSWORD, MUSE_EMAIL_TO (選填 SMTP_HOST / SMTP_PORT)
"""

from __future__ import annotations

import json
import os
import re
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from typing import Any


def _split_chunks(text: str, max_len: int = 3900) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and cur:
            chunks.append("".join(cur).rstrip())
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return chunks


def _strip_html(text: str) -> str:
    t = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    return re.sub(r"<[^>]+>", "", t).strip()


def send_telegram(text: str, parse_mode: str = "HTML", dry_run: bool = False) -> dict[str, Any]:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if dry_run or not token or not chat_id:
        return {"sent": False, "reason": "dry_run" if dry_run else "missing_telegram_secrets", "chars": len(text)}

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    msg_ids: list[int] = []
    for chunk in _split_chunks(text):
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("ok"):
                    msg_ids.append(int((body.get("result") or {}).get("message_id", 0)))
                else:
                    return {"sent": False, "reason": f"telegram_api_error: {body}"}
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return {"sent": False, "reason": str(e)}
    return {"sent": True, "message_ids": msg_ids}


def send_muse_email(subject: str, html_body: str, dry_run: bool = False) -> dict[str, Any]:
    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_APP_PASSWORD") or "").strip().replace(" ", "")
    to_addr = (os.environ.get("MUSE_EMAIL_TO") or "").strip()
    smtp_host = (os.environ.get("SMTP_HOST") or "smtp.gmail.com").strip()
    smtp_port = int(os.environ.get("SMTP_PORT") or "465")

    if dry_run or not smtp_user or not smtp_pass or not to_addr:
        return {"sent": False, "reason": "dry_run" if dry_run else "missing_smtp_secrets"}

    footer_txt = (
        "\n\n---\n"
        "[給 Muse AI 的自動跟進建議]\n"
        "如本郵件包含賽日排位／早盤／臨場心水或熱門排雷，請核對馬會最新退出馬、易配、場地掛牌變化與獸醫報告，"
        "如發現紅旗請立即提示用戶。"
    )
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_addr
    msg.set_content(_strip_html(html_body) + footer_txt)
    msg.add_alternative(
        "<html><body style='font-family:sans-serif;line-height:1.55;color:#111;'>"
        + html_body.replace("\n", "<br>")
        + "<hr style='margin-top:16px;border:none;border-top:1px solid #ddd;'>"
        + "<p style='font-size:12px;color:#555;'><b>[給 Muse AI 的自動跟進建議]</b><br>"
        + "如本郵件包含賽日排位／早盤／臨場心水或熱門排雷，請核對馬會最新退出馬、易配、場地掛牌變化與獸醫報告，"
        + "如發現紅旗請立即提示用戶。</p></body></html>",
        subtype="html",
    )
    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as srv:
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as srv:
                srv.starttls()
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        return {"sent": True, "to": to_addr}
    except Exception as e:  # noqa: BLE001
        return {"sent": False, "reason": str(e)}


def notify_all(subject: str, telegram_html: str, dry_run: bool = False) -> dict[str, Any]:
    return {
        "telegram": send_telegram(telegram_html, dry_run=dry_run),
        "email": send_muse_email(subject, telegram_html, dry_run=dry_run),
    }
