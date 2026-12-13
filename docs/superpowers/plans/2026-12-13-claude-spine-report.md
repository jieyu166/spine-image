# Claude 標註＋自動報告網頁 — 實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 做一個單檔網頁 `spine-ai-report.html`：醫師上傳 1–2 張腰椎側照，用自己的 API Key 讓 Claude 用兩階段流程標出各椎體四個角點；醫師核對節數、必要時拖點後，網頁依規則產生電報式英文報告，並可匯出 v2.3 JSON。

**Architecture：** 沿用 repo 慣例，整個工具是一個 HTML 檔，邏輯分在數個 `<script id="...">` 區塊。純函式區塊寫 `module.exports`，Node 測試用 `tests/html_script_harness.js` 的 `extractScriptById` 載入。prompt 和 JSON schema 放在 `<script id="pipeline-prompts" type="application/json">`，網頁和 Python 評估腳本共用同一份。Anthropic JS SDK 在執行時從 jsdelivr 動態 `import()`，與 onnxruntime 走 CDN 的慣例一致。先用 Python 評估腳本在 11 張醫師標註圖上驗證兩階段流程，過關才做介面。

**Tech Stack：** HTML＋classic script（file:// 可開）、Canvas 2D、`@anthropic-ai/sdk`（jsdelivr `+esm`，固定版本，`dangerouslyAllowBrowser: true`）、Node 22 `node:test`、Python 3＋`anthropic`＋Pillow＋OpenCV＋pytest、Chrome headless＋CDP smoke test。

**Spec：** `docs/superpowers/specs/2026-12-13-claude-spine-report-design.md`

## Global Constraints

- 模型預設 `claude-opus-5-5`，可切換 `claude-sonnet-5-5`。不送 `thinking` 參數（Opus 5.5 永遠開啟），明確設定 `output_config.effort`。JSON 一律用 `output_config.format`（type `json_schema`），不用 forced `tool_choice`，也不用 prefill。
- 每次呼叫都檢查 `stop_reason`：`refusal` 要顯示 `stop_details`；`max_tokens` 視為失敗。請求加 beta `server-side-fallback-2026-07-01` 與 `fallbacks: "default"`。
- 送出的影像必須先在 client 縮到 Opus 5.5 上限內的已知尺寸（長邊 ≤ 2576，`ceil(w/28)*ceil(h/28)` ≤ 4784），影像區塊設 `transformations: {oversized_image: "error"}`。
- 所有座標一律用**原圖像素**（原點左上，y 向下）。回傳的點必須落在該張圖的原圖範圍內。
- 只標四個角點，不標中點，不做 biconcave。
- 送出前一定要塗黑病歷號與日期區域。**每一張送出的圖**（全景、兩張錨點圖、所有第二階段放大圖）都從塗黑後的畫布裁切；胸腰交界錨點圖正好涵蓋左上角病歷號區域。pixel hash（`r-channel-v1`）在塗黑**前**對原圖計算。
- 影像 ID 一律用 `caseNN` 代號（對照表在 gitignore 的 `Images/case_aliases.json`）；prompt、文件、測試、commit 都不得出現病歷號或檔名。repo 是 public。
- API Key 只存在記憶體，不提供「記住」（file:// 頁面的 localStorage 由所有本機 HTML 共用，醫院共用電腦會外洩）。不寫進程式碼、log、錯誤訊息。
- 影像檔名就是病歷號：任何含影像 ID 的輸出（評估預測、疊圖、報告）都不能進 git。`llm_eval/runs/` 和 `llm_eval/baseline_c/` 一律 gitignore。
- 介面文字、README 用繁體中文台灣用語；報告句型用英文，逐字照 spec §6、§7。
- 不新增 npm 相依（repo 沒有 package.json）。Python 新相依只有 `anthropic`，加進 `requirements-test.txt` 以外的新檔 `llm_eval/requirements.txt`。

## Review Focus

1. **節數錯一節之後醫師改節數**：預期所有點保持不動，只有名稱改變，報告立即重算；T12 只用下終板、S1 只用上終板，改名後重新套用。→ Task 2 `assignLabels`／`toLevels` 測試，Task 7 smoke 測試。
2. **Claude 回傳的點是 `null`、超出範圍或前後顛倒**：預期該節標成「需人工標點」，報告不判該節的骨折與相關節段，且不輸出 `No definite compression fracture.`。→ Task 2 `validateStage2` 測試，Task 4／5 null 測試。
3. **影像傾斜或旋轉**：listhesis、角度、高度用軸向投影，不受整體傾斜影響。→ Task 4 旋轉不變性測試（整組點旋轉 15°，結果不變）。
4. **API 失敗**（401、429、網路中斷、refusal、max_tokens）：預期顯示可讀的錯誤並可重試，不卡住、不洩漏 key。→ Task 6 `callClaude` 錯誤分類測試（以假 client 注入）。
5. **兩張模式的節數不一致**（例如只有 flexion 看得到 T12）：預期只比較兩張都有的節段，缺的節段不報 hypermobility，也不輸出 `No obvious hypermobility.`。→ Task 5 `dynamicFindings` 測試。

---

### Task 0：瀏覽器呼叫 API 的可行性探針（最先做，失敗就停）

**Files:**
- Create: `ai-report-probe.html`, `tests/chrome_ai_report_cors_probe.mjs`

**Interfaces:**
- Produces: `SDK_URL = 'https://cdn.jsdelivr.net/npm/@anthropic-ai/sdk@<版本>/+esm'`，版本用 `npm view @anthropic-ai/sdk version` 查最新版寫死。jsdelivr 是醫院電腦已經連得到的 CDN（onnxruntime 就走它）。Task 6 沿用這個常數。

- [ ] **Step 1：** `ai-report-probe.html`：classic script 內 `await import(SDK_URL)`，建立 `new Anthropic({apiKey:'sk-ant-invalid-probe', dangerouslyAllowBrowser:true})`，送一個最小 messages 請求，把結果分類顯示在頁面上：`SDK 載入失敗`／`CORS 或網路錯誤`／`401（預期，代表可行）`。
- [ ] **Step 2：** `tests/chrome_ai_report_cors_probe.mjs`（照 `tests/chrome_identity_smoke.mjs` 的 CDP 寫法）以 file:// 開探針頁並讀結果，預期 `401`。
- [ ] **Step 3：** 結果不是 401 → **停止並回報醫師**，不要改用 proxy 或其他 CDN。是 401 → 在交接中請醫師之後在醫院電腦開一次 `ai-report-probe.html`，確認同樣是 401。
- [ ] **Step 4：** Commit `chore(ai-report): browser API access probe`。

### Task 1：評估基準與角點計分器

**Files:**
- Create: `llm_eval/score_corners.py`, `llm_eval/grid.py`, `llm_eval/requirements.txt`, `llm_eval/README.md`
- Create: `tests/test_score_corners.py`
- Modify: `.gitignore`（加 `llm_eval/runs/`、`llm_eval/baseline_c/`，註解寫「含病歷號的 AI 評估輸出」）

**Interfaces:**
- Produces: `load_gt_corners(gt_json_path) -> dict[str, dict[str, tuple[float,float]]]`，回傳 `{ "L1": {"AS":(x,y),"PS":..,"PI":..,"AI":..}, "T12": {"AI":..,"PI":..}, "S1": {"AS":..,"PS":..} }`。
- Produces: `load_pred_corners(pred_json_path) -> 同上格式`。預測檔格式見 Task 3；為了相容做法 C 的盲標結果，也接受 `{"levels":{name:{"S":[[x,y]x3],"I":[[x,y]x3]}}}`，取第 0 和第 2 點為前角、後角。
- Produces: `score_image(gt, pred) -> {"shift":int, "corner_errors":list[float], "corner_errors_at_best":list[float]}`，shift 取 −2..2 中使中位數最小者。
- Produces: `score_relabel(gt, bodies, labels) -> {...同上, "coverage": (matched:int, total:int)}`：B 流程的預測存的是完整 bodies，計分時以 Claude 建議的 labels 為 shift 0，再對 −2..2 每個偏移用 `assignLabels`＋`toLevels` 的等價邏輯重新命名後比對；coverage 是 GT 角點中有對應預測點的比例。
- Produces: CLI `python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir <dir> --aliases Images/case_aliases.json [--exclude case04,case06]`（預測檔與輸出都用 caseNN；讀 GT 時經對照表換成原檔名），輸出每張一列，最後印 `level correct: k/n`、`corners med=.. P90=..`、`@best med=.. P90=..`。

- [ ] **Step 1：寫失敗測試** `tests/test_score_corners.py`
  - `test_score_image_identical_points_zero_error`：GT 等於 pred 時，`shift == 0`，所有誤差為 0。
  - `test_score_image_detects_one_level_shift`：pred 的名稱整體往上錯一節（pred 的 L1 是 GT 的 T12……）時，`shift == -1`，且 `corner_errors_at_best` 全為 0。
  - `test_load_pred_corners_accepts_three_point_format`：三點格式取第 0、2 點。
  - `test_score_relabel_recovers_truncated_bottom`：bodies 有 9 節、Claude 把倒數第二節標成 S1（實為 L5）時，最佳偏移下 coverage 為 24/24 且誤差為 0。
  - GT 與 pred 的 dict 直接在測試內建構（不讀 Images/）。
- [ ] **Step 2：** `pytest tests/test_score_corners.py -v`，預期 FAIL（模組不存在）。
- [ ] **Step 3：實作** `llm_eval/score_corners.py`。shift 的意義與現有 scratchpad `score_all.py` 相同：pred 的第 i 節對應 GT 的第 i+shift 節。`llm_eval/grid.py` 從 scratchpad 版本搬來（CLAHE＋原圖座標格線），供人工檢視用。`llm_eval/requirements.txt`：`anthropic`、`Pillow>=9.0`、`opencv-python`、`numpy`。
- [ ] **Step 4：** `pytest tests/test_score_corners.py -v`，預期 PASS。
- [ ] **Step 5：** 把做法 C 的 11 個盲標結果從 `C:/Users/jai16/AppData/Local/Temp/claude/s/204403165040/scratchpad/blind/preds/` 複製到 `llm_eval/baseline_c/`（檔名依對照表改成 caseNN），執行 `python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir llm_eval/baseline_c --exclude case04,case06`。預期：`level correct: 8/9`，@best 角點中位數約 17 px。把這兩個數字寫進 `llm_eval/README.md` 當作基準。
- [ ] **Step 6：** `git check-ignore llm_eval/baseline_c/x.json` 要有輸出（代表會被忽略）。Commit `feat(llm_eval): corner scorer and approach-C baseline`。

### Task 2：網頁骨架、prompts 與 pipeline-core

**Files:**
- Create: `spine-ai-report.html`（本 task 只放 `<script id="pipeline-prompts" type="application/json">` 和 `<script id="pipeline-core">`，加最小頁面骨架）
- Create: `tests/spine_ai_pipeline_core.test.js`
- Create: `llm_eval/html_blocks.py`（`read_json_block(html_path, block_id) -> dict`）

**Interfaces:**
- Produces（`pipeline-prompts` JSON）：`{ "version": "1", "stage1": {"system": str, "user": str, "schema": {...}}, "stage2": {"system": str, "user": str, "schema": {...}}, "maskDefaults": [{"x0":0,"y0":0,"x1":0.30,"y1":0.06}, {"x0":0,"y0":0.95,"x1":0.30,"y1":1}], "anchorCrops": {"lumbosacral": {"y0":0.55,"y1":1.0}, "thoracolumbar": {"y0":0.0,"y1":0.45}}, "effort": {"stage1":"high","stage2":"high"} }`。mask 與裁切是相對比例（0–1）。
- Stage 1 schema 回傳：`{ "bodies": [{"index":int, "bbox":[x0,y0,x1,y1]}], "suggestedS1Index": int, "numberingConfidence": "high"|"medium"|"low", "numberingEvidence": str, "alternativeHypothesis": str, "anteriorDirection": "left"|"right", "qualitative": { "spondylosis": bool, "facetArthrosis": "none"|"lumbar"|"lowerLumbar", "baastrup": bool, "boneDensity": "normal"|"diminished"|"osteopenic"|"osteoporotic", "degenerativeEndplateChange": bool, "hardware": [{"description": str, "bodyIndices": [int]}], "vertebroplastyBodyIndices": [int], "aorticCalcification": bool, "otherIncidental": [str] } }`。bodies 由上到下，從 T12 上一節一路到薦椎，而且**至少要列到 `suggestedS1Index` 再往下一節**（即使是融合的薦椎節段），讓醫師把最下面一節改成 L5 時，真正的 S1 仍有上終板可標。
- Stage 2 schema 回傳：`{ "bodies": [{"index":int, "superior":{"anterior":Pt|null,"posterior":Pt|null}, "inferior":{"anterior":Pt|null,"posterior":Pt|null}, "uncertain":[str]}] }`，`Pt = {"x":number,"y":number}`（null 用 `anyOf`）。
- Stage 1 prompt 必須包含：先找薦椎（S1 以下沒有正常椎間盤，薦椎往後下彎）再往上數；短小楔形的最下一節要考慮是否為 L5；要給替代假設；座標用圖上格線的原圖像素讀；薦椎本身也要列入 bodies。
- Stage 2 prompt 必須包含：只標四個角點；角點是終板與前壁、後壁的皮質交會處，不取骨刺尖；看不清楚回 `null`；每張放大圖的格線刻度是原圖像素。
- Produces（`pipeline-core`，`module.exports`）：
  - `apiResizedSize(w, h, maxEdge=2576, maxTokens=4784) -> [w2, h2]`：照 skill `resized_size` 演算法移植，round 用 banker's rounding（同 Python `round`）。
  - `stage2CropBoxes(bodies, imgW, imgH) -> [{key:string, upperIndex:int|null, lowerIndex:int|null, box:[x0,y0,x1,y1]}]`：第一個 box 是最上面那節的上終板（upperIndex null），之後每對相鄰椎體一個（覆蓋上節下終板與下節上終板）。x 範圍取兩節 bbox 聯集左右各外推 20%；y 範圍由上節 bbox 下緣往上 35% 上節高度，到下節 bbox 上緣往下 35% 下節高度；裁在影像內。
  - `cropZoom(box, maxLongEdge=1400) -> number`：放大倍率 `min(2, maxLongEdge / max(boxW, boxH))`。
  - `validateStage1(result, imgW, imgH) -> {ok:bool, errors:[str]}`：bodies ≥ 7、index 連續、bbox 在圖內且 y 遞增、`suggestedS1Index ≤ bodies.length − 2`（下方還有一節）。
  - `validateStage2(result, cropBoxes) -> {bodies: Body[], needsManual: int[]}`：點落在對應 crop box 外、前角後角顛倒（依 anteriorDirection）、上終板在下終板之下者，該點設為 null，該節列入 needsManual。
  - `Body = {index:int, bbox:[..], sup:{a:Pt|null,p:Pt|null}, inf:{a:Pt|null,p:Pt|null}, uncertain:[str]}`。
  - `LABEL_ORDER = ['T9','T10','T11','T12','L1','L2','L3','L4','L5','S1','S2']`
  - `assignLabels(bodyCount, anchorIndex, anchorLabel) -> (string|null)[]`：依位置平移命名，超出 LABEL_ORDER 的給 null。
  - `toLevels(bodies, labels) -> {T12?:{inf}, L1..L5?:{sup,inf}, S1?:{sup}}`：只取 T12 的下終板、S1 的上終板；其他節段不輸出。
  - `toV23Export(levels, imageInfo, review) -> object`：照 `spinal-annotation-web.html:3923 buildExportData` 的鍵名，`version:"2.3"`、`spineType:"L"`、`hasMiddlePoints:false`、`boundaryType` T12 為 `"lower"`、S1 為 `"upper"`；`annotationReview.method = "Claude two-stage (" + model + ")"`，`physicianReviewed` 由 review 傳入。

- [ ] **Step 1：寫失敗測試** `tests/spine_ai_pipeline_core.test.js`（`node:test`＋`extractScriptById(path,'pipeline-core')`）
  - `apiResizedSize(1528,3408)` 等於 `[1155,2576]`；`apiResizedSize(1240,3408)` 等於 `[937,2576]`；`apiResizedSize(800,600)` 不變。
  - `assignLabels(9, 8, 'S1')` 等於 `['T10','T11','T12','L1','L2','L3','L4','L5','S1']`。`assignLabels(9, 7, 'S1')` 等於 `['T11','T12','L1','L2','L3','L4','L5','S1','S2']`，也就是同一組 bodies 的名稱整體往上移一節。
  - `toLevels`：T12 只有 `inf`，S1 只有 `sup`；改錨點之後，原本是 L5 的那節變成 S1 時，只保留它的上終板。
  - `validateStage1`：`suggestedS1Index` 是最後一節時回 `ok:false`。
  - `stage2CropBoxes`：3 節 bodies 回傳 3 個 box（頂端一個＋2 個交界），每個都在影像範圍內，交界 box 同時涵蓋上節 bbox 下緣和下節 bbox 上緣。
  - `validateStage2`：點落在 box 外時被設為 null 且該節進 needsManual；前後角顛倒同樣處理。
  - `toV23Export`：輸出的 `vertebrae` 中 L3 有 `anteriorSuperior/posteriorSuperior/posteriorInferior/anteriorInferior` 四鍵、`hasMiddlePoints === false`；T12 `boundaryType === 'lower'`。
  - `pipeline-prompts` JSON 可被 `JSON.parse`，兩個 schema 的每個 object 都有 `additionalProperties: false`。
- [ ] **Step 2：** `node --test tests/spine_ai_pipeline_core.test.js`，預期 FAIL。
- [ ] **Step 3：** 建立 `spine-ai-report.html` 骨架並實作上述函式與 prompts。
- [ ] **Step 4：** 再跑一次，預期 PASS。另寫 `tests/test_html_blocks.py::test_read_json_block_returns_prompts`，確認 Python 讀得到同一份 prompts，`pytest` PASS。
- [ ] **Step 5：** Commit `feat(ai-report): pipeline core, shared prompts and schemas`。

### Task 3：兩階段評估腳本與過關關卡

**Files:**
- Create: `llm_eval/run_two_stage.py`, `llm_eval/imaging.py`
- Create: `tests/test_llm_eval_imaging.py`, `tests/fixtures/stage2_crop_cases.json`, `tests/make_stage2_crop_fixtures.py`
- Modify: `tests/spine_ai_pipeline_core.test.js`（加 parity 測試）

**Interfaces:**
- Consumes: Task 2 的 prompts JSON（`read_json_block`）與 `stage2CropBoxes` 演算法。
- Produces（`imaging.py`）：`api_resized_size(w,h)`、`stage2_crop_boxes(bodies, img_w, img_h)`（與 JS 版逐值相同）、`apply_masks(img, mask_defaults) -> PIL.Image`、`render_grid(img, box, zoom, step) -> PIL.Image`（刻度標原圖座標）、`to_png_b64(img) -> str`。
- Produces（`run_two_stage.py` CLI）：`python llm_eval/run_two_stage.py --images Images/202611 --out llm_eval/runs/<日期>_<model>_<effort> [--model claude-opus-5-5] [--only case01,case02]`。每張輸出 `<caseNN>.json`：`{"id", "model", "labels":[...], "bodies":[Body...], "stage1": <原始回傳>, "usage": {...兩次呼叫的 input/output tokens}, "served_model": [兩次呼叫的 response.model], "latency_s": [t1, t2]}`，另寫 `summary.json`（總 tokens、預估費用、平均延遲）。
- 認證：用 `anthropic.Anthropic()` 零參數建構，靠 `ant auth login` 或環境變數。不讀、不印 key。
- `load_pred_corners`（Task 1）要能讀這個格式：依 `labels` 套用 `toLevels` 等價邏輯。

- [ ] **Step 1：寫失敗測試**
  - `test_api_resized_size_matches_known_values`：同 Task 2 的三組值。
  - `test_stage2_crop_boxes_match_js_fixture`：讀 `tests/fixtures/stage2_crop_cases.json`（3 組 bodies 輸入與預期 box），Python 結果逐值相等。JS 端在 `spine_ai_pipeline_core.test.js` 讀同一個 fixture 做同樣斷言。
  - `test_apply_masks_blackens_relative_regions`：200×400 白圖，左上 30%×6% 區域變全黑，其他不變。
- [ ] **Step 2：** `pytest tests/test_llm_eval_imaging.py -v` 與 `node --test tests/spine_ai_pipeline_core.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作 `imaging.py`、fixture 產生器、`run_two_stage.py`。第一階段送：遮罩後全景（縮到 `api_resized_size`、格線 step 200）＋兩張錨點圖（各自縮到上限內、格線 step 100）。第二階段送：每個 crop（`render_grid`，step 25）並在文字中說明每張圖的 `key` 與原圖範圍。用 `client.messages.stream(...)` 的 `get_final_message()`，`max_tokens=16000`。
- [ ] **Step 4：** 測試 PASS。
- [ ] **Step 5：** 先用 `imaging.py` 把 11 張的塗黑結果與所有要送出的圖（全景、錨點圖、crop）存到 `llm_eval/runs/mask_check/`，逐張目視確認病歷號與日期都被遮住；沒遮住就調整 `maskDefaults` 再檢查。接著 `ant auth status` 確認有可用憑證；沒有就停下來請醫師執行 `ant auth login`（或設 `ANTHROPIC_API_KEY`），不要在對話中索取 key。先跑 `--only case01` 冒煙，確認輸出格式與費用。
- [ ] **Step 6：** 跑全部 11 張，再執行 `python llm_eval/score_corners.py --gt-dir Images/202611 --pred-dir llm_eval/runs/<run> --exclude case04,case06`。
- [ ] **Step 7：過關關卡。** 節數 ≥ 9/11 正確（排除後為 9 張時，看 ≥ 8/9），@best 角點中位數 ≤ 25 px，且 @best coverage ≥ 95% → 繼續 Task 4。任何一次呼叫的 `served_model` 不是指定模型時，該張不計，並在 README 註明。沒過：調 prompt（只改 `pipeline-prompts`），最多兩輪，每輪重跑全部並記錄在 `llm_eval/README.md`；兩輪後仍未過，**停止並回報醫師**，附三輪數字與失敗型態。
  - 注意：若有調過 prompt，同一批 11 張既是調整集又是關卡，結果會偏樂觀。宣稱「B 可用」之前，要在沒用來調整的影像上再驗證一次；外部測試集 holdout 是候選，但使用前**先問醫師**。
- [ ] **Step 8：** 把最終數字、每張平均延遲與費用寫進 `llm_eval/README.md`。Commit `feat(llm_eval): two-stage pipeline evaluation`（只 commit 程式與 README，不含 runs/）。

### Task 4：判讀規則引擎 rules-core

**Files:**
- Modify: `spine-ai-report.html`（新增 `<script id="rules-core">`）
- Create: `tests/spine_ai_rules_core.test.js`

**Interfaces:**
- Consumes: Task 2 的 `toLevels` 輸出格式。
- Produces（`module.exports`）：
  - `RULES = { fracture: {possible: 0.8, definite: 0.75}, listhesisMinPercent: 5, meyerding: [25,50,75,100], retroWording: [[25,'Mild'],[50,'Moderate'],[Infinity,'Severe']], narrowing: {neighborRatio: 0.6, tolerance: 0.10}, wedgeAngle: {'L1/2':8,'L2/3':14,'L3/4':18, default:20}, hypermobilityDeg: 12, lordosis: {loss: 20, hyper: 45} }`
  - `vertebraHeights(v) -> {Ha:number, Hp:number}|null`：spine.md 第 71 行的軸向公式，只用四角點；任一點 null 回傳 null。
  - `fractureFinding(level, v) -> null | {level, kind:'possible'|'definite', ratio}`：Ha/Hp < 0.75 為 definite，0.75 ≤ ratio < 0.8 為 possible。
  - `segmentGeometry(upper, lower) -> {slipPercent, angleDeg, discA, discP, discMean}|null`：slip 用 spine.md 第 72 行（以 U.PI、L.PS 和 eL＝unit(L.AS−L.PS)）；角度用第 73 行（前開為正）；disc 高度用第 74 行 HA、HP，discMean ＝ (HA+HP)/2。
  - `listhesisFinding(segName, geom) -> null | {segName, direction:'antero'|'retro', percent, grade}`：|percent| ≤ 5 回 null；前滑 grade 為 1–5（Meyerding），後滑為 Mild/Moderate/Severe。
  - `narrowingFindings(segs: {[segName]: geom}) -> string[]`：回傳被判 narrowing 的節段名，依序套用：
    ① HA ≤ 0 或 HP ≤ 0（終板重疊）；或 discMean < 0.6 × 相鄰節段 discMean 平均（L5/S1 不判，也不當鄰居；需 ≥ 3 個節段）。
    ② L1/2→L2/3→L3/4→L4/5：下方 < 上方 × 0.9 時判下方；永遠用上方實測值比較。
    ③ L4/5 < max(L1/2..L3/4) × 0.9 時判 L4/5。
    結果去重，依由上到下排序。
  - `wedgeAngleFinding(segName, geom) -> null | {segName, deg}`：`geom.angleDeg > (RULES.wedgeAngle[segName] ?? default)`，deg 四捨五入成整數。
  - `lordosisFinding(levels) -> null | 'loss' | 'hyper'`：T12 下終板與 L5 下終板的 Cobb 角。
  - `segmentName(upper, lower) -> 'L4/5'`（`T12/L1`、`L5/S1` 照此寫法）。

- [ ] **Step 1：寫失敗測試**（點位全部在測試內合成）
  - 長方形椎體（Ha=Hp）不判骨折；Ha/Hp=0.78 判 possible；0.70 判 definite；任一角點 null 回 null。
  - L3 相對 L4 後緣往前 10% 終板長度 → antero、grade 1、percent≈10；往前 4% → null；往後 30% → retro、Moderate。
  - **旋轉不變性**：整組點繞影像中心旋轉 15° 後，slipPercent、angleDeg、Ha/Hp 與旋轉前差 < 0.01。
  - narrowing：L1/2..L5/S1 高度 [40,45,50,55,30] → 空陣列（L5/S1 可較小）；[40,45,38,55,30] → `['L3/4']`（規則②，38 < 45×0.9）；[40,45,50,44,30] → `['L4/5']`（②與③）；[40,45,50,47,30] → `[]`（47 ≥ 50×0.9）；終板重疊（HA = −2）→ 該節。
  - wedge angle：L4/5 前開 21° → `{deg:21}`；19° → null；L2/3 15° → `{deg:15}`；後開 −10° → null。
  - lordosis：T12 下終板到 L5 下終板 15° → 'loss'；30° → null；50° → 'hyper'。
- [ ] **Step 2：** `node --test tests/spine_ai_rules_core.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作。所有向量正規化與除法都要防零長度，退化時回 null。
- [ ] **Step 4：** 預期 PASS。
- [ ] **Step 5：** Commit `feat(ai-report): rules engine for corners-only measurements`。

### Task 5：報告產生 report-core

**Files:**
- Modify: `spine-ai-report.html`（新增 `<script id="report-core">`）
- Create: `tests/spine_ai_report_core.test.js`

**Interfaces:**
- Consumes: Task 4 全部函式；Task 2 的 stage1 `qualitative` 格式（bodyIndices 已由呼叫端換成節段名）。
- Produces：
  - `analyzeImage(levels, {mode:'neutral'|'flexion'|'extension', instrumentedLevels:string[], needsManual:string[]}) -> {fractures, listheses, narrowing, wedgeAngles, lordosis, segments}`。固定節段（instrumentedLevels 中的上下兩節所構成的段）不列 listhesis。
  - `dynamicFindings(flexA, extA) -> {listheses:[{segName, text}], hypermobility:[{segName, deg}], allMeasurable:bool}`：只比較兩張都有 geometry 的節段。
  - `buildReport({mode:'single'|'dynamic', analyses:[...], qualitative, dyn?}) -> string`。

- [ ] **Step 1：寫失敗測試**（句子逐字比對）
  - 單張、L2 ratio 0.78、L3 on L4 前滑 10%、L4/5 narrowing、L4/5 wedge 23°、qualitative 有 spondylosis 與 aortic calcification，輸出必須**完全等於**：
    ```
    L-S Spine (Lat.):
    L2 compression fracture cannot be excluded.
    Grade 1 spondylolisthesis of L3 on L4.
    L4/5 disc space narrowing.
    Increased L4/5 wedge angle, 23 degree.
    Spondylosis of spine.

    Intimal calcification of aorta.
    ```
  - 同上但 `degenerativeEndplateChange: true` → narrowing 那行變成 `Degenerative disc disease with L4/5 disc space narrowing.`；兩節時寫 `... with L3/4 and L4/5 disc space narrowing.`。
  - 沒有任何骨折且沒有 needsManual → 第二行是 `No definite compression fracture.`；有 needsManual 時不輸出這句。
  - 動態：L3 on L4 只有 flexion 有 → `Grade 1 spondylolisthesis of L3 on L4, during flexion.`；兩張都有 → 不加後綴；L4/5 角度 −2° 與 +12°（差 14°）→ `L4/5 hypermobility, with approximately 14-degree angular change.`；所有節段都量得到且都 ≤ 12° → `No obvious hypermobility.`；有節段缺 geometry 時不輸出這句。第一行為 `L-S Spine (Flex.+Ext.):`。
  - 動態模式不輸出 wedge angle 與 lordosis。
  - 後滑 30% → `Moderate retrolisthesis of L2 on L3.`。
- [ ] **Step 2：** `node --test tests/spine_ai_report_core.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作。順序照 spec §7（spine.md 的 lateral／flexion-extension 清單）；wedge angle 放在 narrowing 之後、spondylosis 之前；lordosis 放在 Baastrup 之後、bone density 之前。qualitative 措辭照 spine.md：`Spondylosis of spine.`、`Facet joint arthrosis of lumbar spine.`／`... of lower lumbar spine.`、`Baastrup disease/kissing spinous processes of lower lumbar spine.`、`Generalized diminished bone density.`／`Osteopenic change of visible bony structures.`／`Osteoporotic change of visible bony structures.`、`Intimal calcification of aorta.`、vertebroplasty `Status post L3 vertebroplasty.`。
- [ ] **Step 4：** 預期 PASS。
- [ ] **Step 5：** Commit `feat(ai-report): telegraphic report builder`。

### Task 6：網頁介面與 API 呼叫

**Files:**
- Modify: `spine-ai-report.html`（新增 `<script id="api-client">` 與主介面 `<script>`、樣式）
- Create: `tests/spine_ai_api_client.test.js`

**Interfaces:**
- Consumes: Tasks 2、4、5。
- Produces（`api-client`，`module.exports`）：
  - `SDK_URL`：沿用 Task 0 的常數。
  - `async createClient(apiKey, importFn = (u)=>import(u)) -> client`：`new Anthropic({apiKey, dangerouslyAllowBrowser: true})`。
  - `async callStage(client, {model, effort, system, content, schema}) -> {json, usage, latencyMs}`：用 `client.beta.messages.stream({... betas:['server-side-fallback-2026-07-01'], fallbacks:'default', output_config:{effort, format:{type:'json_schema', schema}}, max_tokens:16000}).finalMessage()`。
  - `classifyError(err|message) -> {kind:'auth'|'rate'|'network'|'refusal'|'truncated'|'invalid_json'|'other', userMessage:string}`：userMessage 為繁中，不含 key。
- 介面元素（排版留給實作者）：模式選擇（單張／flexion+extension）、檔案選擇、API Key 欄位（type=password，不提供記住）、模型下拉、塗黑編輯（預設區域可拖曳增減）、「開始標註」、進度（第 1／2 階段、每張）、節數信心與替代假設提示、Canvas 核對（縮放、平移、點選一節後選節數名稱、拖點、補 null 點、needsManual 節段以紅框標示）、報告文字框（可編輯）＋「複製報告」、「匯出 v2.3 JSON」。
- pixel hash：把 `spinal-annotation-web.html:1041-1080` 的 `PIXEL_HASH_METHOD` 與 `calculatePixelSha256` 原樣移植，在塗黑前計算。
- 兩張模式：每張各跑兩階段；兩張各自核對節數；報告需兩張都核對完成才產生。

- [ ] **Step 1：寫失敗測試** `tests/spine_ai_api_client.test.js`
  - `createClient` 用假 `importFn` 時，建構參數含 `dangerouslyAllowBrowser: true`。
  - `callStage` 用假 client：`stop_reason:'refusal'` → 拋出可被 `classifyError` 判為 `refusal` 的錯誤；`max_tokens` → `truncated`；文字不是合法 JSON → `invalid_json`；正常 → 回傳解析後的 json。
  - `classifyError`：status 401 → `auth`；429 → `rate`；`TypeError: Failed to fetch` → `network`；userMessage 不含傳入的 key 字串。
- [ ] **Step 2：** `node --test tests/spine_ai_api_client.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作 api-client 與介面。
- [ ] **Step 4：** 預期 PASS。
- [ ] **Step 5：** Commit `feat(ai-report): page UI and Anthropic browser client`。

### Task 7：端到端 smoke test（mock Claude）

**Files:**
- Create: `tests/chrome_ai_report_smoke.mjs`, `tests/fixtures/ai_report_mock.json`
- Modify: `spine-ai-report.html`（若 `window.__SPINE_AI_MOCK__` 存在，`callStage` 依序回傳其中的 stage1／stage2 回應，不呼叫網路）

**Interfaces:**
- Consumes: 全部前面的 task。
- fixture：合成影像在頁面內用 canvas 產生（灰底＋7 個白色梯形椎體，避免把 PNG 加進 git），mock 回應的點位與合成椎體一致，共 8 節：mock 的 `suggestedS1Index` 指向第 7 節（實際是短小的 L5），第 8 節才是真正的 S1（融合薦椎），重現節數錯一節的情境。

- [ ] **Step 1：寫 smoke test**：用 CDP 開頁面 → 注入 mock 與合成影像 → 按「開始標註」→ 等報告出現 → 斷言報告第一行為 `L-S Spine (Lat.):` → 在核對介面把 mock 標成 S1 的那一節（第 7 節）改名為 `L5` → 斷言所有點座標不變、名稱整體下移一節、第 8 節成為 S1 且有上終板兩個角點、報告重新產生且內容改變 → 拖動一個角點後報告再次更新 → 匯出 JSON，斷言 `version === "2.3"`、`hasMiddlePoints === false`，且 `imageInfo.pixelSha256` 等於塗黑前的 hash。結果寫成 JSON 到 work-dir。
- [ ] **Step 2：** `node tests/chrome_ai_report_smoke.mjs "<chrome.exe>" <暫存資料夾>`，預期全部斷言通過。
- [ ] **Step 3：** 跑全部單元測試：`node --test tests/spine_ai_*.test.js` 與 `pytest tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py`，全部 PASS。
- [ ] **Step 4：** Commit `test(ai-report): end-to-end smoke with mocked Claude`。

### Task 8：文件

**Files:**
- Modify: `README.md`（`## 快速開始` 加步驟 `1e`：開 `spine-ai-report.html`、輸入 API Key、核對節數；`## 專案結構` 加新檔案；`## 版本歷史` 加一行）
- Modify: `llm_eval/README.md`（評估方法、過關數字、費用）

- [ ] **Step 1：** 更新文件，驗證指令寫在註解（照 README.md:219、222 的格式）。README 的範例與數字不得含任何影像 ID。
- [ ] **Step 2：** 用 `Images/case_aliases.json` 裡的病歷號清單，對 `git ls-files` 與暫存區的所有檔案（含 `docs/`）做完整字串比對，預期零命中。
- [ ] **Step 3：** Commit `docs: AI report page usage and evaluation results`。

## 實作者交接備註

- 實際用醫師真實 key 在網頁上跑一次，必須由醫師本人操作（不得由 agent 把真實 key 輸入頁面）；Task 7 的 mock smoke test 涵蓋其餘流程。
- Task 3 會花醫師的 API 費用（預估 11 張合計數美元）；冒煙那一張跑完先回報費用，再跑全部。
