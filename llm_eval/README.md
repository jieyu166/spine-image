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

兩階段評估（API 金鑰讀環境變數或 repo 根目錄 `.env`；每張約 54 秒、約 0.19 美元，11 張約 2 美元）：

```
pip install -r llm_eval/requirements.txt
python llm_eval/run_two_stage.py --images Images/202611 --out llm_eval/runs/<name> --dry-run   # 只組請求，不呼叫 API
python llm_eval/run_two_stage.py --images Images/202611 --out llm_eval/runs/<name>
python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir llm_eval/runs/<name> \
    --aliases Images/case_aliases.json --exclude case04,case06
python -m pytest tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py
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

## 做法 B（兩階段）評估紀錄

關卡：排除 case04、case06 後節數 ≥ 8/9、@best 中位數 ≤ 25 px、@best coverage ≥ 95%。prompt 只改 `spine-ai-report.html` 的 `pipeline-prompts`，最多調兩輪。同一批 11 張既是調整集也是關卡，結果偏樂觀，宣稱可用前要在沒用來調整的影像上再驗證。

| 輪次 | 執行 | prompt 變更 | 節數 | @best 中位數 / P90 | coverage | 費用 | 每張延遲 |
|---|---|---|---|---|---|---|---|
| v1 | `runs/2026-12-13_opus55_high` | Task 2 原版；effort 兩階段都是 high | 4/9 | 19.2 / 74.7 px | 182/216（84.3%） | 2.24 美元 | 70.3 s |
| r1（無效，不算一輪） | `runs/2026-12-13_opus55_r1` | R12：第一階段每節加 `discBelow`、`ribAttached`、`shapeNote`。S1 定為由上往下第一節「下方椎間盤 fused_or_absent 且位於薦椎弧度」者；下方椎間盤為 normal 或 narrow 者不可能是 S1；第一個融合節上方的短或楔形椎體是 L5。第一階段 effort 改為 xhigh | 4/9（5 張失敗） | 19.0 / 55.2 px（只算 4 張成功的） | 86/216（39.8%） | 3.92 美元 | 157.2 s |
| 第 1 輪（r1b） | `runs/2026-12-13_opus55_r1b` | R12 的欄位與規則；第一階段 effort 改回 high、max_tokens 32000（第二階段 16000）（R13）；第二階段 crop 的 x 外推由 20% 加大到 40%（R14） | 5/9 | 19.5 / 76.5 px | 170/216（78.7%） | 2.05 美元 | 54.0 s |
| 第 2 輪（r2，最後一輪） | `runs/2026-12-13_opus55_r2` | R15：第二階段每個交界 crop 回報 `junctions[].junction`（disc_space / fused_or_absent / unclear）。S1 改由 `deriveS1FromJunctions` 決定：由上往下第一個 fused_or_absent 交界的上節；unclear 略過；有明確判讀但沒有融合交界時取最後一節；完全沒有明確判讀時沿用第一階段。與第一階段不同時以第二階段為準，頁面會標示命名低信心。第一階段須在 S1 下方至少再列兩節（validateStage1：S1 index ≤ 節數 − 3）。其餘同第 1 輪 | 0/9 | 22.1 / 81.8 px | 170/216（78.7%） | 2.55 美元 | 78.9 s |

第 1 輪（r1b）：11/11 成功。case05 由 −1 改正為 0；case03、07、08 仍是 −1，case10 變成 −1（v1 是 +1），case06（排除）仍是 −1。錯一節的案例都把真正的 L5/S1 椎間盤判成 fused_or_absent：模型有照規則選 S1，但對椎間盤的觀察是錯的。關卡未通過（節數、coverage）。

第 2 輪（r2）：第二階段在 7/11 張推翻第一階段，7 次全錯，第一階段原本在這 7 張都是對的。錯誤來源：薦椎交界常被判成 unclear，結果「沒有融合交界就取最後一節」把 S1 推到最下面（case05、08、10、11）；S1–S2 判成 unclear，S1 下移一節（case01）；真正的 L5/S1 椎間盤判成 fused_or_absent，S1 上移一節（case03、09）。診斷性重算（不是正式結果，同一批影像事後分析）：改用第一階段的 S1，排除 case04、06 後節數 7/9、@best 中位數 22.1、coverage 78.7%，仍未過關。兩輪調整後關卡都沒有通過。

## 最終決定（2026-12-13）

- 關卡未通過，但醫師於 2026-12-13 接受做法 B（R16）。採用 r1b 的 prompt 與數字作為最終基準：排除 case04、case06 後節數 5/9、@best 中位數 19.5 px、coverage 78.7%（170/216）；約 48% 的角點誤差 ≤ 25 px。
- r2 的做法（R15）已還原：第二階段推翻第一階段的 S1 共 7 次，全部錯誤。現在 S1 仍只取第一階段的 `suggestedS1Index`；`deriveS1FromJunctions`、第二階段的 `junctions` 欄位與相關 prompt 文字都已移除，`run_two_stage.py` 只存第一階段的 S1。保留 R12 的逐節欄位（`discBelow`、`ribAttached`、`shapeNote`）與規則，以及「S1 下方至少再列兩節」（validateStage1：S1 index ≤ 節數 − 3）。
- r2 之後加寬第二階段 crop（R17）：交界 crop 的 y 外推由 35% 加到 50%（各取上、下節自己的高度，min/max 規則不變），x 外推由 40% 加到 50%（兩節 bbox 聯集寬的左右各 50%），頂端 crop 同為 50%。原因是 S1 前角在 7/11 張落在 crop 之外。加寬後沒有重跑付費評估，所以 r1b 的數字不含此改動，實際效果未量測。
- 介面必須一律要求醫師檢查節段命名：第一階段的 numberingConfidence 無法分辨命名錯誤的案例，不能用信心高低決定是否略過檢查。

r1：第一階段在 xhigh 下有 5/11（case03、05、07、10、11）用完 `max_tokens=16000`，這幾張無效，所以 r1 不能當成對 prompt 的判定，也不算一輪調整（R13）；這次嘗試花了 3.92 美元。成功的 6 張中：case08 由 shift −1 改正為 0，case06（排除）仍是 −1，case01、02、04、09 維持 0。

v1 失敗型態：5/11 把 L5 當成 S1（shift −1），1/11 反方向錯一節。case03 的第一階段 bbox 偏前約 200 px，裁切圖沒有涵蓋後壁，所有後角都是 null。

## Claude Opus 5.6 試跑與 Opus 5.5 同條件重跑（2026-12-22）

同一批 11 張調整集、目前的提示詞與裁切設定（含 r2 之後加寬的第二階段 crop）、effort 維持 high，醫師核准費用後各跑一次：先把模型換成 `claude-opus-5-6`，再用完全相同的設定重跑 `claude-opus-5-5` 當對照。兩個模型都是 11/11 成功，兩階段都以 `end_turn` 結束，沒有拒答、沒有 `schema_enforcement_failed`、沒有轉到備援模型。

```
python llm_eval/run_two_stage.py --images Images/202611 --out llm_eval/runs/<日期>_opus56 --model claude-opus-5-6
python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir llm_eval/runs/<run> --aliases Images/case_aliases.json --exclude case04,case06
```

| 排除 case04、case06 後的 9 張 | Opus 5.6（2026-12-22） | Opus 5.5 同條件（2026-12-22） | Opus 5.5 舊基準（r1b，2026-12-13） | 關卡 |
|---|---|---|---|---|
| 節段命名正確 | 8/9 | 7/9 | 5/9 | ≥ 8/9 |
| @best 角點誤差中位數／P90（px） | 15.1／39.0 | 26.1／292.1 | 19.5／76.5 | 中位數 ≤ 25 |
| coverage | 210/216（97.2%） | 159/216（73.6%） | 170/216（78.7%） | ≥ 95% |

| 全部 11 張 | Opus 5.6 | Opus 5.5 同條件 | Opus 5.5 舊基準（r1b） |
|---|---|---|---|
| 節段命名正確 | 10/11 | 8/11 | 6/11 |
| coverage | 258/264 | 203/264 | 214/264 |
| 實際費用／平均每張時間 | 約 2.33 美元／約 50 秒 | 約 2.48 美元／約 70 秒 | 約 2.05 美元／約 54 秒 |

- Opus 5.6 唯一命名錯的是 case10（S1 往下錯一節）。Opus 5.5 同條件錯的是 case03、case04、case10（都是 S1 往上錯一節）；另外 case07 命名正確但角點整體偏離約 300 px，case08 沒有任何可計分的角點。
- 同條件下 5.5 的 coverage（73.6%）沒有比舊基準（78.7%）高，所以 5.6 的 coverage 提升不是加寬 crop 造成的。
- Opus 5.6 以這一次的數字通過關卡三項條件；Opus 5.5 兩次都沒有通過。

解讀時的限制：

- 每個設定只跑一次，模型輸出不是每次相同。5.5 的節段命名在兩次之間就從 5/9 變成 7/9（兩次的 crop 設定也不同），所以 8/9 對 7/9 的差距在單次波動範圍內；角點誤差與 coverage 的差距比較大。
- 同一批 11 張既是調整集也是關卡，結果偏樂觀，宣稱可用前要在沒用來調整的影像上再驗證。
- 這是離線腳本（Python SDK）的結果；網頁走瀏覽器端的 TypeScript SDK，頁面上的實際呼叫尚未實測。
- 提示詞與 effort 沒有為 5.6 調整。官方建議 5.6 從 effort medium 開始比較，尚未嘗試。

## 頸椎（region C）離線評估

`run_two_stage.py --region C` 與 `score_corners.py --region C` 使用 `PROMPTS.cervical`：第 1 階段送全景加 craniocervical、cervicothoracic 兩張錨點圖，錨點為 `suggestedC2Index`；第 2 階段在最後多一張 `bottom` crop（最下一節的下終板）。第 2 階段 schema 與腰椎共用。計分只取 C2 下終板（AI／PI）、C3–C7 四角、T1 上終板（AS／PS）；`--group hospital|nhanes` 依對照表的 `groups` 篩選。

```
# 免費：錨點 crop 是否涵蓋 GT（不呼叫 API）
python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --check-anchor-crops
# 免費：估計 token 與費用，並存下實際會送出的影像
python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --dry-run --save-images llm_eval/runs/dry_c
# 付費（需醫師核准）
python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --out llm_eval/runs/<日期>_c_opus
python llm_eval/score_corners.py --region C --gt-dir Images --pred-dir llm_eval/runs/<run> --aliases Images/cspine_aliases.json --group hospital
```

免費檢查結果（20 張，院內 11、NHANES 9）：錨點覆蓋 craniocervical 20/20、cervicothoracic 20/20；dry-run 估計每張約 19,580 input tokens，20 張 input 約 1.57 美元（不含 output，以 claude-opus-5-5 定價；output 另計）。

頸椎離線評估（2026-12-14，claude-opus-5-5，提示詞第一版，醫師核准費用後執行；實際費用約 2.95 美元，平均每張約 37 秒）：

| 組別 | 節段命名正確 | 角點誤差中位數／P90（px） | 有預測的必要角點 |
|---|---|---|---|
| 院內 11 張 | 9/11（1 張錯一節；1 張第 1 階段 bbox 超出影像，算錯） | 28.0／208.7 | 173/210 |
| NHANES 9 張 | 8/9（1 張錯一節） | 114.2／184.2 | 109/174 |

- 三張（院內 1、NHANES 2）模型回報「低對比、角點無法辨識」，所有角點都是 null；網頁上這種情況會整串標紅要醫師補點。誤差只算有預測的角點，所以要和覆蓋率一起看。
- NHANES 有 4 張的標註是由 mask 轉換而來，不是醫師逐點標註，誤差偏大的部分可能來自標註本身。
- caseC04、caseC05 依醫師決定照送（caseC05 的紅色編號標記離終板有距離）；caseC05 剛好是 NHANES 那張錯一節的案例。
- 評估工具限制：Python 端的 `needsManual` 在頸椎沒有比照網頁的頸椎規則，輸出一律為空，不代表網頁行為。
- 不自動調提示詞；命名與角點結果已回報醫師。
