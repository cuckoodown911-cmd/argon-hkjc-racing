# argon-hkjc-racing

香港賽馬（HKJC）純實力預測與實戰追蹤系統（開發中，Phase 1：資料基建）。

## 原則
- 模型只用賽馬實力特徵；馬會賠率／彩池／派彩只可喺最後一步用作 EV、走勢及熱門排雷。所有市場欄位以 `market_` 前綴標記，`hkjc_racing/leakage.py` 會攔截。
- 所有特徵只可用 `race_date` 之前嘅數據（Zero Lookahead）。
- 只讀公開頁面，遇到 403／驗證碼即停止，唔繞過。
- 所有回測同實戰結果如實公開，包括輸單。

## 指令
```
python -m unittest discover -s tests -t . -v   # 單元測試
python -m hkjc_racing.cli smoke                # 資料源連線測試
python -m hkjc_racing.cli backfill --start 2018-09-01 --workers 3
python -m hkjc_racing.cli horses
python -m hkjc_racing.cli trials
```
資料存於 `data/history/`（gzip JSONL，可續跑）。
