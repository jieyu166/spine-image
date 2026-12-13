# llm_eval：Claude 脊椎角點評估

用 Claude 標註腰椎側位 X 光的椎體角點，與醫師標註（GT）比對計分。

## 檔案

- `score_corners.py`：角點計分器（含 CLI）。
- `grid.py`：CLAHE 加原圖座標格線，供人工檢視。
- `imaging.py`：遮罩、API 縮圖尺寸、第二階段裁切範圍（與 spine-ai-report.html 的 pipeline-core 逐值相同）、格線繪製。
- `run_two_stage.py`：做法 B 兩階段評估（CLI）。`--dry-run` 只組請求、印出每張圖尺寸與預估 token，不呼叫 API；`--save-images DIR` 另存所有要送出的圖供遮罩檢查。API 金鑰讀環境變數或 repo 根目錄 `.env`（已列入 `.gitignore`），不印出。
- `requirements.txt`：相依套件。
- `baseline_c/`、`runs/`：含病歷號的評估輸出，已列入 `.gitignore`，不進版控。

## 使用

```
python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir llm_eval/baseline_c \
    --aliases Images/case_aliases.json --exclude case04,case06
```

預測檔與輸出一律用 caseNN；計分器只在開啟 GT 時才透過對照表換成原檔名。

## 計分規則

- 角點代號 AS、PS、PI、AI；T12 只計 AI、PI，S1 只計 AS、PS，L1-L5 計四點。
- shift：預測第 i 節對應 GT 第 i+shift 節。候選 shift（-2..2）須配對到該張 GT 角點總數的 50% 以上，候選中取中位數誤差最小者（平手取 shift 0，再依 0、-1、1、-2、2 的順序）；沒有任何 shift 達 50% 時取配對數最多者（R11）。
- 若預測資料夾有 `summary.json`（run_two_stage.py 產生）：失敗的案例算節數錯誤、coverage 計 0；fallback 模型服務的案例排除並列出（R9）。
- `level correct: k/n` 為最佳 shift 為 0 的影像數。
- `@best` 為最佳 shift 下的誤差（像素，原圖座標）。

## 基準（做法 C，盲標，排除 case04、case06）

- level correct: 8/9
- @best 角點誤差：中位數 17.4 px、P90 49.6 px（coverage 不適用，三點格式無 bodies）

測試：`python -m pytest tests/test_score_corners.py -v`
