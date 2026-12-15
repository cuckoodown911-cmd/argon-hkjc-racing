# argon-hkjc-racing

香港賽馬會（HKJC）**純實力自動化預測、四階段鎖定、臨場紅線避雷與實戰核銷系統**（100% Python 標準庫，免費 GitHub Actions 24/7 運行）。

## 核心紀律（不可妥協）
1. **100% 純賽馬實力模型（零賠率污染）**：特徵管線（`hkjc_racing/features.py`）同 Plackett-Luce 模型（`hkjc_racing/model.py`）嚴禁輸入任何賠率、熱門度、彩池或派彩資料，並由 `hkjc_racing/leakage.py` 守衛攔截。馬會賠率只會於模型輸出後嘅最後一步（`hkjc_racing/strategy.py`）用作計算 EV、追蹤走勢及「焦點熱門排雷」。
2. **嚴格 Zero Lookahead**：`HistoryIndex` 按賽日順序遞增累積，任何特徵只用 `race_date` 之前嘅歷史賽事、試閘及獸醫紀錄（同日亦剔除）。
3. **誠實公開、絕不隱瞞輸單**：所有 Walk-Forward 盲測（`reports/walkforward_report.md`）與實戰四時段核銷（`docs/results.md`）均以馬會官方最終派彩（含 17.5% 抽水）結算。

## 公開看板（免登入可直接瀏覽／分享）
- **今期賽日純實力分析與排雷**：[`docs/autopilot_latest.md`](docs/autopilot_latest.md)
- **100% 雙盲原始資料包（零模型劇透，供貼畀 Gemini App 獨立覆核）**：[`docs/daily_raw_packet.md`](docs/daily_raw_packet.md)
- **實戰累積戰績與四時段核銷圖表**：[`docs/results.md`](docs/results.md)（內嵌 `docs/results_chart.svg` 與 `docs/stage_chart.svg`）
- **Walk-Forward 盲測報告**：[`reports/walkforward_report.md`](reports/walkforward_report.md)

## 自動化 GitHub Actions 工作流（零 AI Token）
1. **`.github/workflows/backfill_history.yml`**：每 2 小時自動分批回填 2018/19 至今歷史賽果、分段、試閘、馬匹往績及獸醫紀錄（可斷點續傳），並自動重跑 `backtest` 刷新模型與盲測報告。
2. **`.github/workflows/autopilot_247.yml`**：每 20 分鐘巡邏一次，按每場開跑倒數執行四階段永久鎖定（`DECLARATION` >18h → `MORNING` 4.5–18h → `PRE_RACE` 1.25–4.5h → `FINAL_GUARD` 0.1–1.25h `GO/CANCEL`），完場自動抓官方派彩核銷全部四個階段並計算「後期 CANCEL 避雷淨價值」。
3. **`.github/workflows/smoke.yml`**：每 6 小時測試 HKJC GraphQL 與網頁連通性。

## 雙通道通知設定（GitHub Repository Secrets，絕不寫死密碼）
喺 GitHub Repo → **Settings → Secrets and variables → Actions** 加入以下 Secrets 即可啟用推送：
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `SMTP_USER`（寄件 Gmail）
- `SMTP_APP_PASSWORD`（Gmail 應用程式密碼）
- `MUSE_EMAIL_TO`（例如 `ar4ai@muse.ai`）

## 本地常用指令
```bash
python -m unittest discover -s tests -t . -v   # 單元與零洩漏測試
python -m hkjc_racing.cli smoke                # HKJC 資料源連通冒煙測試
python -m hkjc_racing.cli backfill --start 2018-09-01 --workers 4
python -m hkjc_racing.cli backtest             # 嚴格 Walk-Forward 盲測並刷新模型
python -m hkjc_racing.cli autopilot --dry-run  # 實戰乾跑（不寫狀態、不推通知）
python -m hkjc_racing.cli charts               # 重繪深色 SVG 圖表與戰績頁
```
