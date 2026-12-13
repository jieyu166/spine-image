# AI 報告頁頸椎側照支援 實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 在 `spine-ai-report.html` 加入「部位：腰椎／頸椎」選擇。頸椎有自己的 Claude 提示詞、角點規則與報告句型，所有操作（遮罩、貼上、右鍵補點、新增整節、節數確認、匯出 v2.3）沿用腰椎；腰椎輸出完全不變。

**Architecture：** 部位設定物件 `REGIONS` 放在 `pipeline-core`，所有既有函式只加「預設為腰椎」的尾端參數。頸椎規則與報告各自放在新的 classic script 區塊 `cspine-rules`、`cspine-report`，位置在 `report-core` 之後、`api-client` 之前。`ui-core` 只在頸椎分支裡才引用 `CervicalRules`／`CervicalReport` 這兩個全域物件，因為現有 `spine_ai_ui_core.test.js` 沒有載入這兩個區塊。頸椎提示詞放在 `pipeline-prompts` JSON 新增的 `cervical` 鍵，腰椎的鍵一字不改。頸椎的單元測試、smoke、fixture、pytest 一律另開新檔。

**Tech Stack：** 單檔 HTML＋classic script（file:// 可開）、Canvas 2D、Node 22 `node:test`＋`tests/html_script_harness.js` 的 `extractScriptById`、Chrome headless＋CDP、Python 3＋pytest（`llm_eval/`）。

**Spec：** `docs/superpowers/specs/2026-12-13-cspine-support-design.md`（另參考 `docs/research/2026-12-13-cspine-report-style.md`、`docs/research/2026-12-13-cervical-thresholds.md`）

## Global Constraints

- **反目標：腰椎輸出不得改變。** 現有測試檔（`tests/spine_ai_{pipeline_core,rules_core,report_core,ui_core,api_client}.test.js`、`tests/chrome_ai_report_smoke.mjs`、`tests/fixtures/ai_report_mock.json`、`tests/fixtures/stage2_crop_cases.json`、`tests/test_{score_corners,html_blocks,llm_eval_imaging}.py`）一行都不改（GPT 合併後 main 上的版本為準）。`rules-core` 與 `report-core` 兩個區塊不改。
- 回歸指令 **R**（每個動到共用區塊的 task 都要跑，全部通過才 commit）：
  ```bash
  for f in tests/spine_ai_*.test.js; do node --test "$f" || exit 1; done   # 逐檔跑；node --test tests/ 會失敗
  python -m pytest tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py -q
  git diff --quiet main -- tests/spine_ai_pipeline_core.test.js tests/spine_ai_rules_core.test.js tests/spine_ai_report_core.test.js tests/spine_ai_ui_core.test.js tests/spine_ai_api_client.test.js tests/chrome_ai_report_smoke.mjs tests/fixtures/ai_report_mock.json tests/fixtures/stage2_crop_cases.json tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py && echo LUMBAR-TESTS-UNCHANGED
  ```
- 既有函式的簽章只能加尾端參數，預設值是腰椎（`region = 'L'`、`opts = {}`）。`validateStage1` 的回傳不得加欄位（現有測試用 `deepEqual` 比對 `{ok, errors}`）。
- 頸椎報告句型逐字照 spec §5.4、§6.2、§6.3，不寫表頭。數字只有 hypermobility 的整數角度，不輸出 mm 或 %。樣本中沒有、醫師也沒核定的寫法一律不輸出句子，改列「未涵蓋」清單。
- 頸椎門檻（spec §8 醫師核定）：曲度 `< 10°` → loss、`≤ −10°` → reversal；滑脫 `≥ 10%`；狹窄 `< 0.75 ×`（C2/3–C4/5 中最高節）；collapse `< 0.8` suspect、`< 0.75` mild；hypermobility 與相鄰節段變化量差 `> 11°`。比較門檻前先四捨五入到 1e-6（同 `dynamicFindings`）。
- 頸椎 schema 必須能被 `ApiClient.toStrictSchema` 轉換（GPT-6.3 Astra 已於 2026-12-13 合併進 main，本分支已 rebase 到其上）。Task 2 要加一個測試：頸椎 stage1／stage2 schema 經 `ApiClient.toStrictSchema` 轉換不拋錯。允許的關鍵字：`type`、`properties`、`required`、`additionalProperties`、`items`、`enum`、`anyOf`、`$ref`、`$defs`、`description`。每個 object 都要有 `additionalProperties: false`，而且 `required` 列出全部 properties。禁止 `allOf`、`oneOf`、`not`、`if`／`then`／`else`、`minItems`、`maxItems`、`minimum`、`maximum`、`pattern`、`format`。
- 不動 `MODELS` 與 `api-client` 區塊的既有行為（GPT 選項已合併）。部位設定要讓 Claude 與 GPT 兩條路徑都能用頸椎的提示詞與 schema；api_client 測試一行都不改。
- 送出的每一張影像都從塗黑後的畫布裁切，包括頸椎的兩張錨點圖與 bottom crop。座標一律用原圖像素。
- 個資：影像代號用 `caseCNN`，對照表放在 gitignore 的 `Images/cspine_aliases.json`。程式、測試、文件、commit 不得出現檔名或病歷號。`llm_eval/runs/` 已經 gitignore。
- 付費 API 呼叫只在醫師於對話中明確核准費用後才執行（Task 8）。agent 不得把真實 API Key 輸入網頁。
- 介面文字、README 用繁體中文台灣用語。commit 只 add 該 task 列出的檔案，不要 add `docs/ANNOTATION_CORRECTION_NOTES.md`。分支維持 `feat/cspine-support`。
- **刻意重複（R6、R7，審查時不得當缺陷）：** (a) `rules-core`、`report-core` 凍結且未匯出 `unit`／`sub`／`dot`／`mid`／`perpToward`，所以 `cobbDeg`、`analyzeCervical` 的節段迴圈、`cervicalDynamic` 的滑脫合併必須在 `cspine-rules`／`cspine-report` 重寫一份。(b) `chrome_ai_report_cspine_smoke.mjs` 的樣板（含 `pageHelpers`、`snap`）複製自凍結的 `chrome_ai_report_smoke.mjs`，不抽共用模組。可避免的重複不在此列：bbox 驗證與定性合併必須用共用 helper（見 Task 1、Task 6、Task 8）。
- Smoke 執行方式：`CDP_PORT=9242 node tests/<smoke>.mjs "C:/Program Files/Google/Chrome/Application/chrome.exe" "$TEMP/<dir>"`。

## Review Focus

1. **最下一節只看得到上終板（被肩膀擋住）**：例如 C7 的下終板兩角是 null，也沒有 T1。預期 C7 不列「需人工補點」；報告寫 `*Below C6 couldn't be evaluated at lateral view.`；C6/7 椎間盤仍用 C7 上終板量；曲度用 C2–C6；C7 不判 collapse。→ Task 1 `lowestCompleteLevel`、Task 4 `analyzeCervical`、Task 5 `computeNeedsManual`、Task 7 smoke C2。
2. **術後或 ankylosis 的融合節段**（hardware／ankylosis 涵蓋相鄰兩節）：預期該節段不判狹窄、不判滑脫、不判 hypermobility，也不當狹窄基準或 hypermobility 的比較基準。→ Task 3 `cervicalNarrowing`／`cervicalHypermobility`、Task 4 `analyzeCervical` 測試。
3. **兩張模式下兩張可見的最下節不同**（flexion 到 C7、extension 只到 C6）：預期 `*Below` 取較高的 C6；C6/7 不判 hypermobility，也不輸出 `No obvious hypermobility.`，並列入未涵蓋清單。→ Task 4 `cervicalDynamic`／`buildCervicalReport`、Task 6 `uncheckedLinesCervical` 測試。
4. **醫師改名一節後再用「新增整節」在最上面補 C2**：預期定性所見的椎體索引（hardware、OPLL、ankylosis）、`lowestVisibleLevel`、`suggestedC2Index` 都跟著位移，OPLL 的節段名稱前後一致。→ Task 5 `shiftStage1`＋`insertLevel` 測試。
5. **`Unremarkable bony structure.` 被誤用**：沒有任何陽性所見，但有需人工補點、角點對調、C2/3–C4/5 都量不到，或有節段量不到。預期這時不輸出這句（輸出錯的正常報告是最嚴重的失誤）。→ Task 4 `buildCervicalReport` 測試。

---

### Task 1：部位設定物件與 pipeline-core 頸椎支援

**Files:**
- Modify: `spine-ai-report.html`（`<script id="pipeline-core">`，約 465–707 行）
- Create: `tests/spine_ai_cspine_pipeline.test.js`、`tests/fixtures/stage2_crop_cases_cspine.json`

**Interfaces:**
- Produces（加進 `PipelineCore` 的 return）：
  - `REGIONS`；`regionConfig(spineType = 'L') -> RegionConfig`，未知值拋錯。`RegionConfig = { spineType, labelOrder, anchorLabel, anchorField, corners: {[name]: ('sup'|'inf')[]}, reportLevels, requiredLevels, anchorCropNames, stage2Bottom }`
    - `L`：`labelOrder = LABEL_ORDER`（原陣列）、`'S1'`、`'suggestedS1Index'`、corners `T12:['inf']`、`L1..L5:['sup','inf']`、`S1:['sup']`、`reportLevels ['T12','L1','L2','L3','L4','L5','S1']`、`requiredLevels ['L1','L2','L3','L4','L5','S1']`、`['lumbosacral','thoracolumbar']`、`false`
    - `C`：`['C2','C3','C4','C5','C6','C7','T1','T2']`、`'C2'`、`'suggestedC2Index'`、corners `C2:['inf']`、`C3..C7:['sup','inf']`、`T1:['sup']`、`reportLevels ['C2','C3','C4','C5','C6','C7','T1']`、`requiredLevels ['C2','C3','C4']`、`['craniocervical','cervicothoracic']`、`true`
  - `assignLabels(bodyCount, anchorIndex, anchorLabel, region = 'L')`：改用 `regionConfig(region).labelOrder`。
  - `toLevels(bodies, labels, region = 'L')`：依 `corners` 只輸出該節需要的終板；`T2` 與 null 不輸出。
  - `lowestCompleteLevel(levels) -> string|null`：C2–C7 中，`corners` 要求的角點全部有值的最下面一節。
  - `stage2CropBoxes(bodies, imgW, imgH, opts = {})`：`opts.bottom === true` 時在最後加 `{key:'bottom', upperIndex: last.index, lowerIndex: null, box}`。box 與 top 對稱：`clipBox(x0−0.5w, y1−0.5h, x1+0.5w, y1+0.5h)`，取最後一節的 bbox。
  - `validateStage1Cervical(result, imgW, imgH) -> {ok, errors}`：bodies ≥ 3；index 連續；bbox 規則與 `validateStage1` 共用同一個內部 helper（從 `validateStage1` 抽出，`validateStage1` 回傳形狀不變，不複製迴圈）；`suggestedC2Index` 為整數，且 `0 ≤ i ≤ min(1, bodies.length − 3)`（C2 上方最多一節，下方至少要有 C3、C4）；`lowestVisibleLevel` 為整數，且 `suggestedC2Index + 2 ≤ v ≤ bodies.length − 1`；`anteriorDirection` 為 left／right；`regionCheck` 屬於 enum。errors 寫中文。
  - `toV23Export(levels, imageInfo, review = {}, region = 'L')`：C 依 `reportLevels` 排序；C2 `boundaryType:'lower'`，points 為 `anteriorInferior/posteriorInferior`；T1 `'upper'`，points 為 `anteriorSuperior/posteriorSuperior`；`spineType:'C'`。C 只匯出到 `lowestCompleteLevel` 為止的 C2–C7，T1 則要上終板兩角都有才匯出；更下面的部分可見節不匯出（標註工具匯入時會跳過有 null 點的椎體）。`annotationComplete` 為「C2–T1 全部匯出且沒有 null 點」。`truncatedReason`：完整時 `null`；匯出的節中有 null 點時 `'other'`；其餘（只缺下段節）`'obscured'`，同標註工具。腰椎分支不變。

- [ ] **Step 1：寫失敗測試** `tests/spine_ai_cspine_pipeline.test.js`（只載入 `pipeline-core`）
  - `regionConfig('L')` 的 `labelOrder` 與 `LABEL_ORDER` 相等，`anchorField === 'suggestedS1Index'`；`regionConfig('X')` 拋錯。
  - `assignLabels(6, 0, 'C2', 'C')` 等於 `['C2','C3','C4','C5','C6','C7']`；`assignLabels(9, 1, 'C2', 'C')` 等於 `[null,'C2','C3','C4','C5','C6','C7','T1','T2']`；`assignLabels(3, 0, 'C2')` 仍然拋錯（腰椎預設不認得 C2）。
  - `toLevels(...,'C')`：C2 的鍵只有 `['inf']`、T1 只有 `['sup']`、C5 有 `['inf','sup']`，不含 T2。
  - `lowestCompleteLevel`：C2–C6 完整、C7 只有上終板 → `'C6'`；只有 C2 下終板 → `'C2'`；C2 缺一角、C3 完整 → `'C3'`。
  - `stage2CropBoxes` 讀 fixture：bodies `[{index:0,bbox:[100,100,200,180]},{index:1,bbox:[100,200,200,280]}]`，影像 1000×1000，`{bottom:true}` → `top [50,60,250,140]`、`0-1 [50,140,250,240]`、`bottom [50,240,250,320]`（upperIndex 1、lowerIndex null）；最後一節 bbox 為 `[100,950,200,1000]` 時，bottom 為 `[50,975,250,1000]`（裁在影像內）。不傳 opts 時沒有 bottom。
  - `validateStage2` 搭配 bottom box：最後一節的下終板點在 box 內時保留，不進 needsManual。
  - `validateStage1Cervical`：6 節、C2 index 0、lowest 4 → ok；`suggestedC2Index` 2 → false；只有 2 節 → false；3 節且 lowest 1 → false；lowest 6（6 節）→ false；`regionCheck:'x'` → false。
  - `toV23Export(..., 'C')`：C2–C6 完整且 C7 只有上終板 → vertebrae 只有 C2–C6，`spineType 'C'`、C2 points 的鍵為 `['anteriorInferior','posteriorInferior']`、`annotationComplete false`、`truncatedReason 'obscured'`；C2–T1 完整 → `true`／`null`；C4 有一個 null 點 → `'other'`。
- [ ] **Step 2：** `node --test tests/spine_ai_cspine_pipeline.test.js`，預期 FAIL（`regionConfig is not a function`）。
- [ ] **Step 3：** 實作上述函式，並把 fixture 寫成 `[{imgW, imgH, bodies, opts, expected:[{key, upperIndex, lowerIndex, box}]}]`，數值用 Step 1 的手算值。
- [ ] **Step 4：** 新測試 PASS；跑 **R**，全部 PASS 並印出 `LUMBAR-TESTS-UNCHANGED`。
- [ ] **Step 5：** Commit `feat(ai-report): region config and cervical pipeline-core support`。

### Task 2：頸椎提示詞、schema 與遮罩安全檢查

**Files:**
- Modify: `spine-ai-report.html`（`pipeline-prompts` JSON 加 `cervical` 鍵）
- Modify: `tests/spine_ai_cspine_pipeline.test.js`
- Create（gitignore，不 commit）：`Images/cspine_aliases.json`、`llm_eval/runs/mask_check_c/`

**Interfaces:**
- Produces：`PROMPTS.cervical = { stage1: {system, user, schema}, stage2: {system, user}, anchorCrops: { craniocervical: {y0: 0, y1: 0.70}, cervicothoracic: {y0: 0.35, y1: 1.0} } }`。stage 2 沿用腰椎的 `stage2.schema`，由 Task 5 的 `promptsFor` 組合。錨點比例來自 20 張頸椎標註的統計（不含檔名）：C2 頂端 y／H 介於 0.002–0.607，C3 底端 ≤ 0.693，C6–T1 頂端 ≥ 0.350，最下節底端 ≤ 0.964。固定比例只能放大不到 1.5 倍，Task 8 會再用 `--check-anchor-crops` 驗證。
- 頸椎 stage 1 schema（名稱 → 型別）：`regionCheck` enum `cervical|lumbar|other`；`bodies[]` `{index:int, bbox:number[], discBelow: enum normal|narrow|fused_or_absent|unclear, shapeNote:string}`；`suggestedC2Index:int`；`lowestVisibleLevel:int`（**椎體索引**，不是名稱，改名後仍有效）；`numberingConfidence` enum `high|medium|low`；`numberingEvidence:string`；`alternativeHypothesis:string`；`anteriorDirection` enum `left|right`；`qualitative`：`boneDensity` enum `normal|diminished|osteoporotic`，`spondylosis`、`uncovertebral`、`facetArthrosis`、`aorticCalcification`、`dish` 為 bool，`opll` 與 `ankylosis` 為 `{present:bool, levels:int[]}`（`levels` 是**椎體索引**，同 hardware），`hardware` 為 `[{bodyIndices:int[], description:string}]`，`atlantoaxialNormal` 與 `retropharyngealWidened` 為 `anyOf [{type:boolean}, {type:string, enum:['unclear']}]`，`otherIncidental` 為 `string[]`。
- stage 1 system prompt 必須包含：頸椎側照；先判斷 `regionCheck`；由 C2 往下數（C2 椎體高、上接齒突 dens，C1 沒有椎體不列）；從 C2 列到最下面可見的那節，部分可見的也要列；`lowestVisibleLevel` 是最下面一節「上下終板都看得到」的椎體；頸胸交界常被肩膀擋住，這不算錯；每節的 `discBelow`／`shapeNote`；定性欄位只能用列舉值，hardware 的 description 只寫通用類型、不寫廠牌；看不清楚的 atlantoaxial 或軟組織回 `"unclear"`；座標用格線上的原圖像素。user 文字描述三張圖：全景、顱頸交界、頸胸交界。
- stage 2 system prompt 必須包含：只標四個角點；C2 沒有上終板（齒突），C2 的 superior 回 null；最後一張 crop（key `bottom`）是最下面那節的下終板；被肩膀擋住時回 null；其餘角點定義同腰椎。不得提到 iliac、rib、sacrum。

- [ ] **Step 1：寫失敗測試**（加在 `spine_ai_cspine_pipeline.test.js`）
  - `cervical schema 只用允許的關鍵字`：遞迴走 `PROMPTS.cervical.stage1.schema` 與 `PROMPTS.stage2.schema`，每個鍵都在 Global Constraints 的允許清單內；每個 object 都有 `additionalProperties === false`，而且 `required` 排序後等於 properties 的鍵。
  - `cervical stage1 欄位對得上介面`：properties 的鍵排序後等於上表；`qualitative.boneDensity.enum` 等於 `['normal','diminished','osteoporotic']`；`opll.properties.levels.items.type === 'integer'`。
  - `cervical prompt 內容`：stage1 system 符合 `/C2/`、`/dens|odontoid/i`、`/regionCheck/`、`/lowestVisibleLevel/`、`/shoulder/i`；stage2 system 符合 `/bottom/`，且不符合 `/iliac|sacrum|rib/i`。
  - `cervical anchorCrops`：兩個鍵都有，`0 ≤ y0 < y1 ≤ 1`。
  - `cervical schema 可被 toStrictSchema 轉換`（R4）：本測試要另外載入 `pipeline-prompts` JSON 與 `api-client` 區塊；`api-client` 會覆寫 `module.exports`，所以載入前先把 `PipelineCore` 存進區域變數。`ApiClient.toStrictSchema(PROMPTS.cervical.stage1.schema)` 與 `ApiClient.toStrictSchema(PROMPTS.stage2.schema)` 都不拋錯。
- [ ] **Step 2：** 跑該檔，預期 FAIL（`PROMPTS.cervical` undefined）。
- [ ] **Step 3：** 撰寫 `cervical` 的提示詞與 schema。
- [ ] **Step 4：** 新測試 PASS。腰椎 prompts 不變的檢查：
  ```bash
  node -e "const f=s=>{const m=s.match(/<script id=\"pipeline-prompts\"[^>]*>([\s\S]*?)<\/script>/);const j=JSON.parse(m[1]);delete j.cervical;return JSON.stringify(j)};const cp=require('child_process'),fs=require('fs');process.exit(f(cp.execSync('git show main:spine-ai-report.html').toString())===f(fs.readFileSync('spine-ai-report.html','utf8'))?0:1)" && echo LUMBAR-PROMPTS-UNCHANGED
  ```
  接著跑 **R**。
- [ ] **Step 5：建立頸椎對照表（不印檔名）。** 用 Python 掃 `Images/` 下 `spineType == "C"` 且有同名 PNG 的 JSON，依相對路徑排序，編號 `caseC01..caseC20`，寫入 `Images/cspine_aliases.json`：`{"note", "folder": "Images", "aliases": {id: "<相對於 Images 的路徑，不含副檔名>"}, "groups": {"hospital": [...], "nhanes": [...]}}`（路徑含 `20260218NHANES/` 的歸 nhanes）。只印 `20 cases (hospital 11, nhanes 9)`。`git check-ignore Images/cspine_aliases.json` 要有輸出。
- [ ] **Step 6：遮罩目視檢查（不呼叫 API）。** 用 `llm_eval/imaging.apply_masks` 搭配 `maskDefaults`，把 20 張塗黑後存成 `llm_eval/runs/mask_check_c/caseCNN.png`，逐張用 Read 看。預期病歷號、日期、姓名都在黑框內。只要有一張沒遮住，就**停下來回報醫師**（附 caseCNN 與位置描述）。不要改腰椎的 `maskDefaults`，頸椎是否需要另一組遮罩由醫師決定。
- [ ] **Step 7：** Commit `feat(ai-report): cervical stage-1/2 prompts and strict-compatible schema`（只含 html 與測試檔）。

### Task 3：頸椎判讀規則 cspine-rules

**Files:**
- Modify: `spine-ai-report.html`（新增 `<script id="cspine-rules">`，放在 `report-core` 之後）
- Create: `tests/spine_ai_cspine_rules.test.js`（載入 `rules-core`、`cspine-rules`）

**Interfaces:**
- Consumes: `RulesCore.vertebraHeights`、`segmentGeometry`、`axesOpposed`（不修改）。
- Produces（全域 `CervicalRules`＋`module.exports`）：
  - `C_RULES = { lordosis:{loss:10, reversal:-10}, listhesisPercent:10, gradeIMaxPercent:25, narrowing:{ratio:0.75, baseline:['C2/3','C3/4','C4/5']}, collapse:{suspect:0.8, mild:0.75}, collapseLevels:['C3','C4','C5','C6','C7'], hypermobilityDiffDeg:11, segOrder:['C2/3','C3/4','C4/5','C5/6','C6/7','C7/T1'] }`
  - `cervicalSegmentName(upper, lower) -> string`：`('C3','C4') → 'C3/4'`、`('C7','T1') → 'C7/T1'`。
  - `cobbDeg(upperEnd, lowerEnd) -> number|null`：同 `lordosisFinding` 的算法，前開為正；兩軸反向（> 90°）或退化時回 null。
  - `cervicalLordosis(levels, lowerLabel) -> {deg, finding: null|'loss'|'reversal', to: lowerLabel} | null`：C2 下終板對 `lowerLabel` 下終板。
  - `cervicalListhesis(segName, geom) -> null | {segName, direction:'antero'|'retro', percent, wording:'gradeI'|'mild'|null}`：|p| < 10 → null；前滑 ≤ 25 → `'gradeI'`、後滑 |p| ≤ 25 → `'mild'`；超過 25 時 wording 為 null（沒有核定句型）。
  - `cervicalNarrowing(segs: {[seg]: geom}, excluded: string[] = []) -> {narrowed: string[], baseline: string|null}`：baseline 是 C2/3–C4/5 中 `discMean` 最大且 > 0、不在 excluded 的節段；`discMean < 0.75 × baseline` 判為狹窄；baseline 本身與 excluded 不判；沒有 baseline 時回 `{narrowed: [], baseline: null}`。結果依 segOrder 排序。
  - `cervicalCollapse(level, v) -> null | {level, kind:'suspect'|'mild', ratio}`：只判 collapseLevels；`Ha/Hp < 0.75` 為 mild，`< 0.8` 為 suspect。
  - `cervicalHypermobility(changes: {[seg]: number|null|'fused'}) -> {positives: [{segName, deg}], judged: string[], unjudged: string[]}`：比較對象是 segOrder 上緊鄰、而且是數字的節段（不跨過 fused 或 null）。**單向**：`change_i − change_j > 11`（j 為任一側比較對象）才算陽性，只標活動度大的那節。`deg = Math.round(change_i)`。數字但沒有任何比較對象者列入 unjudged；null 也列入 unjudged；fused 不出現在任何清單。

- [ ] **Step 1：寫失敗測試**（點位在測試內合成；終板角度用 helper 產生）
  - `cervicalSegmentName` 兩例如上。
  - 精確邊界與浮點雜訊（R10，每項都要有）：曲度剛好 10° → finding null（不算 loss），剛好 −10° → `'reversal'`；滑脫剛好 10% → 回報（antero、`'gradeI'`），剛好 −10% → retro、`'mild'`；狹窄 `discMean` 剛好 0.75 × baseline → 不判狹窄；collapse ratio 剛好 0.8 → null、剛好 0.75 → suspect（不是 mild）；浮點雜訊輸入（例如 9.9999999996°、10.0000000004%）經 1e-6 四捨五入後視為剛好 10。
  - 曲度：C2 下終板對 C7 下終板 +15° → finding null；+9.5° → `'loss'`；−9.5° → `'loss'`；−10.5° → `'reversal'`；`lowerLabel 'C6'` 時 `to === 'C6'`；C2 下終板缺點 → null。
  - 滑脫：+9.5% → null；+10.5% → antero、`'gradeI'`；−10.5% → retro、`'mild'`；+30% → antero、`wording === null`。
  - 狹窄：`{C2/3:40, C3/4:48, C4/5:50, C5/6:37, C6/7:36}` → `{narrowed:['C5/6','C6/7'], baseline:'C4/5'}`；C5/6 為 37.6 → 不判（≥ 37.5）；C2/3–C4/5 都沒有 → `{narrowed:[], baseline:null}`；`excluded:['C5/6']` 且 C5/6 為 10 → C5/6 不在 narrowed；`excluded:['C4/5']` → baseline 變 `'C3/4'`（Review Focus 2）。
  - Collapse：C5 ratio 0.79 → suspect；0.80 → null；0.75 → suspect；0.74 → mild；C2 任何比值 → null。
  - Hypermobility：`{C2/3:8, C3/4:10, C4/5:22, C5/6:9}` → positives `[{segName:'C4/5', deg:22}]`；`{C3/4:10, C4/5:21, C5/6:9}` → C4/5 陽性（與 C5/6 差 12，任一側）；`{C3/4:10, C4/5:21, C5/6:10}` → 無陽性（差 11 不算）；端點 `{C2/3:20, C3/4:8}` → C2/3 陽性、deg 20；`{C3/4:9, C4/5:'fused', C5/6:21, C6/7:8}` → positives 只有 C5/6，unjudged `['C3/4']`，judged 不含 C4/5（Review Focus 2）；`{C3/4:null, C4/5:22, C5/6:10}` → C4/5 陽性，unjudged `['C3/4']`。
- [ ] **Step 2：** `node --test tests/spine_ai_cspine_rules.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作。向量運算都要防零長度，退化時回 null。
- [ ] **Step 4：** PASS；跑 **R**。
- [ ] **Step 5：** Commit `feat(ai-report): cervical corner rules`。

### Task 4：頸椎報告組裝 cspine-report

**Files:**
- Modify: `spine-ai-report.html`（新增 `<script id="cspine-report">`，接在 `cspine-rules` 之後）
- Create: `tests/spine_ai_cspine_report.test.js`（載入 `pipeline-core`、`rules-core`、`cspine-rules`、`cspine-report`）

**Interfaces:**
- Consumes: Task 3 全部；Task 1 `lowestCompleteLevel`、`regionConfig('C')`。
- Produces（全域 `CervicalReport`）：
  - `bodyChain(names) -> string`：依 C labelOrder 分連續段，段內寫成 `C4/5/6`，跨字母保留字母（`C6/7/T1`），段之間用 `, ` 分隔。`segmentChain(segNames) -> string`：只合併有共用椎體的相鄰節段成一組，再對每組呼叫 `bodyChain`，組間用 `, ` 分隔（不是先取全部椎體聯集；`['C5/6','C6/7'] → 'C5/6/7'`、`['C3/4','C5/6'] → 'C3/4, C5/6'`、`['C6/7','C7/T1'] → 'C6/7/T1'`）。
  - `analyzeCervical(levels, {mode, fixedLevels = [], needsManual = []}) -> CAnalysis`，`CAnalysis = { mode, collapses[], listheses[], largeSlips[], segments{}, existingSegments[], fixedSegments[], narrowing[], narrowingBaseline, lordosis, belowNote, reviewLevels[], reviewSegments[], needsManual[] }`
    - 節段：`reportLevels` 中相鄰兩節都存在 → existingSegments；但 `lowestCompleteLevel` 以下、椎體四個角點全為 null 的節段（只被模型列出、看不到終板）排除於 existingSegments 之外，不算「未評估」（R11）；兩節都在 fixedLevels → fixedSegments；任一節在 needsManual → 不量；幾何為 null 但四角都在 → reviewSegments。椎體同理產生 reviewLevels。
    - fixedSegments 不判滑脫，也傳給 `cervicalNarrowing` 當 excluded。wording 為 null 的滑脫進 `largeSlips`，不進 `listheses`。
    - `lordosis`：只在 `mode === 'neutral'` 或 `mode === 'extension'` 時計算；`flexion` 永遠為 null（R3，spec §5.4）。`lowerLabel` 取 C3–C7 中下終板兩角都有、且不在 needsManual 的最下面一節；找不到時為 null。
    - `belowNote`：T1 上終板兩角都有 → null；否則為 `lowestCompleteLevel(levels)`。T1 上終板兩角都有時 C7 為必要節：C7 不完整就列入 needsManual（R12，見 Task 5 `computeNeedsManual`），此時 belowNote 仍為 null。`belowNote` 由醫師核對後的角點推得，**不用** Claude 的 `lowestVisibleLevel`；這偏離 spec §5.3，`lowestVisibleLevel` 只用於驗證與橫幅（R9）。
  - `cervicalDynamic(flexA, extA) -> CDyn = { listheses:[{segName, direction, wording, suffix:''|'flexion'|'extension'}], largeSlips[], hypermobility:[{segName, deg}], allMeasurable, unjudged[], singleViewSlips:[{segName, measuredIn, unmeasuredIn}] }`
    - 滑脫：兩張同方向 → suffix `''`，wording 取 |percent| 較大者；方向相反 → 各一筆、各帶 suffix；只有一張有 → 該張的 suffix；只有一張量得到幾何且有滑脫 → 該張 suffix，並記入 singleViewSlips。
    - Hypermobility：存在於任一張的節段，只要在**任一張**的 fixedSegments（兩張的聯集，同腰椎 `dynamicFindings`）→ `'fused'`（R13）；兩張都有幾何 → `|flex.angleDeg − ext.angleDeg|`；其餘 → null。交給 `cervicalHypermobility`。`allMeasurable = unjudged.length === 0 && judged.length > 0`。
  - `buildCervicalReport({mode:'single'|'dynamic', analyses, qualitative, dyn}) -> string`：`qualitative` 為 Task 6 換成節段名後的格式（`hardware[].levels`、`opll.levels`、`ankylosis.levels` 都是名稱）。一行一句，順序照 spec §6.1。
    1. 動態：每個陽性 `Mild {seg} hypermobility, angle change about {deg} degree.`；沒有陽性而且 `allMeasurable` → `No obvious hypermobility.`
    2. 滑脫：依 `(direction, suffix)` 分組，每組一行，組間依最上面那節排序。前滑 `Grade I spondylolisthesis of {segmentChain}{ during flexion|extension}.`，後滑 `Mild retrolisthesis of {segmentChain}{…}.`（沒有逗號）。接著依序：collapse 每節一行 `Suspect mild {Cn} collapse.`／`Mild {Cn} collapse.`（兩張取較嚴重者）；hardware `Status post {description} of {bodyChain}.`（沒有節段時 `Status post {description}.`）；`Suspect ossification of posterior longitudinal ligament (OPLL) at {bodyChain} level.`；`{bodyChain} ankylosis/fusion suspected.`；`Suspect diffuse idiopathic skeletal hyperostosis (DISH).`（spec §6.1 沒有給 DISH 的位置，本計畫放在這裡）。OPLL 或 ankylosis 沒有節段時不輸出。若 `Unremarkable` 條件成立，在這個位置輸出 `Unremarkable bony structure.`
    3. `Generalized diminished bone density.`／`Osteoporotic change of visible bony structures.`
    4. `Degenerative disc disease with {segmentChain} disc space narrowing.`（動態取兩張聯集）
    5. `Loss of lordosis of spine.`／`Reversal of lordosis of spine.`（單張用該張；動態只用 extension 那張，flexion 永遠不輸出，R3）
    6. `Spondylosis of spine.`
    7. uncovertebral＋facet → `Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.`；只有 uncovertebral → `Uncovertebral joint hypertrophy of cervical spine.`；只有 facet → 不輸出
    8. `*Below {Cn} couldn't be evaluated at lateral view.`：Cn 取各張非 null `belowNote` 中最高的一節
    9. atlantoaxial：`true` → `The atlantoaxial distance is within normal limit.`；`false` → `Suspect widening of the atlantoaxial distance.`；`'unclear'` → 不輸出
    10. retropharyngeal：`false` → `No widening of retropharyngeal and retrotracheal space.`；`true` → `Suspect widening of retropharyngeal and retrotracheal space.`；`'unclear'` → 不輸出
    11. `Intimal calcification of aorta.`，再接 otherIncidental（去頭尾空白、補句點）。沒有空行。
  - **Unremarkable 條件**：以下全部成立才輸出。(a) fullyEvaluated：每張的 needsManual、reviewLevels、reviewSegments 都是空的，`narrowingBaseline` 不是 null，每個非 fixed 的 existingSegment 都有幾何；單張時 `lordosis` 不是 null；動態時 `dyn.allMeasurable` 且 extension 的 `lordosis` 不是 null。(b) 沒有任何所見：沒有陽性 hypermobility、滑脫、largeSlips、collapse、hardware、OPLL／ankylosis present、DISH；boneDensity 為 normal；沒有狹窄、沒有曲度所見；spondylosis、uncovertebral、facetArthrosis、aorticCalcification 都是 false；otherIncidental 為空；atlantoaxialNormal 不是 false；retropharyngealWidened 不是 true。

- [ ] **Step 1：寫失敗測試**（`analyzeCervical` 用合成矩形堆疊；`buildCervicalReport` 用手寫的 CAnalysis／CDyn 物件；句子逐字比對）
  - `bodyChain`／`segmentChain` 的五個例子如上。
  - 單張綜合例：C3/4 前滑 12%、C4/5 前滑 11%、C5 collapse 0.78、狹窄 C5/6 與 C6/7、diminished、曲度 loss、spondylosis、uncovertebral＋facet、belowNote C6、atlantoaxial true、retro false、aortic true、otherIncidental `['Bilateral apical pleural fibrotic changes']`。輸出必須**完全等於**：
    ```
    Grade I spondylolisthesis of C3/4/5.
    Suspect mild C5 collapse.
    Generalized diminished bone density.
    Degenerative disc disease with C5/6/7 disc space narrowing.
    Loss of lordosis of spine.
    Spondylosis of spine.
    Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.
    *Below C6 couldn't be evaluated at lateral view.
    The atlantoaxial distance is within normal limit.
    No widening of retropharyngeal and retrotracheal space.
    Intimal calcification of aorta.
    Bilateral apical pleural fibrotic changes.
    ```
  - 動態：沒有陽性、`allMeasurable` → 第一行 `No obvious hypermobility.`；C3/4 前滑只在 flexion → `Grade I spondylolisthesis of C3/4 during flexion.`；C4/5 後滑只在 extension → `Mild retrolisthesis of C4/5 during extension.`；C5/6 兩張都前滑 → `Grade I spondylolisthesis of C5/6.`；陽性 → 第一行 `Mild C4/5 hypermobility, angle change about 22 degree.`，而且沒有 `No obvious hypermobility.`；`allMeasurable:false` 且沒有陽性 → 兩句都沒有。動態的曲度句只用 extension 那張的 lordosis（同單張門檻，醫師 2026-12-13 核定）：extension 為 5° → 輸出 `Loss of lordosis of spine.`；flexion 的曲度永遠不輸出（測試：flexion −20°、extension 15° → 沒有曲度句）。
  - 句型：reversal → `Reversal of lordosis of spine.`；osteoporotic；只有 uncovertebral；只有 facet → 沒有任何含 `facet` 的行；hardware＋OPLL＋ankylosis＋DISH 依序為 `Status post anterior fixation of C4/5/6.`、`Suspect ossification of posterior longitudinal ligament (OPLL) at C4/5/6 level.`、`C5/6 ankylosis/fusion suspected.`、`Suspect diffuse idiopathic skeletal hyperostosis (DISH).`；atlantoaxial false 與 retro true 的兩句；兩者為 `'unclear'` 時沒有這兩類句子；不連續狹窄 → `Degenerative disc disease with C3/4, C5/6 disc space narrowing.`；largeSlips C4/5 → 沒有含 `C4/5` 的滑脫句。
  - Unremarkable：全部正常、T1 可見、fullyEvaluated → 輸出完全等於 `Unremarkable bony structure.\nThe atlantoaxial distance is within normal limit.\nNo widening of retropharyngeal and retrotracheal space.`；動態時前面多一行 `No obvious hypermobility.`。T1 不可見（belowNote `'C6'`）而其他都正常 → `Unremarkable bony structure.`、`*Below C6 couldn't be evaluated at lateral view.`、atlantoaxial 句、retro 句四行（`*Below` 不擋 Unremarkable）；atlantoaxial 為 `'unclear'` → 仍輸出 Unremarkable，但沒有 atlantoaxial 句（未涵蓋清單會列出）。**Review Focus 5**：同樣條件下，needsManual `['C4']`、`narrowingBaseline:null`、reviewSegments `['C3/4']`、existingSegment 沒有幾何，四種情況各自都不輸出 `Unremarkable bony structure.`；只有 facetArthrosis true 時也不輸出。
  - 所有測試輸出都不符合 `/L-S Spine|mm\b|%/`。
  - `analyzeCervical`：C2–C7＋T1 完整的直立堆疊 → belowNote null、collapses 空、`lordosis.finding 'loss'`（約 0°）。**Review Focus 1**：C7 只有上終板、沒有 T1 → belowNote `'C6'`、segments 有 `'C6/7'`、`lordosis.to === 'C6'`、collapses 不含 C7、reviewLevels 不含 C7。**Review Focus 2**：`fixedLevels ['C5','C6']`，C5/6 很窄且前滑 15% → fixedSegments `['C5/6']`，narrowing 與 listheses 都不含 C5/6。C4 上終板前後對調 → reviewLevels 含 C4、reviewSegments 含 C3/4。`mode 'flexion'` → lordosis null；**R3**：`mode 'extension'` → lordosis 不是 null（`finding` 與 neutral 同門檻）。**R11**：模型列出 C7 但四角全 null、T1 不可見 → existingSegments 不含 `C6/7`、`C7/T1`，reviewSegments 也不含，且 belowNote `'C6'`。**R12**：T1 上終板兩角都有、C7 缺一角 → belowNote null、needsManual 含 C7（走 Task 5 `computeNeedsManual`）。
  - `cervicalDynamic`：**Review Focus 3**：flex existingSegments 到 C6/7、ext 只到 C5/6 → C6/7 在 unjudged、`allMeasurable false`；flex belowNote `'C7'`、ext `'C6'` 時，`buildCervicalReport` 輸出 `*Below C6 …`，而且沒有 `No obvious hypermobility.`。**R13**：C5/6 只在 flexion 的 fixedSegments、extension 沒有 → 仍判 `'fused'`，不出現在 positives、judged、unjudged，也不當 C4/5 的比較對象（固定為「兩張聯集」語意）。
- [ ] **Step 2：** 跑該檔，預期 FAIL。
- [ ] **Step 3：** 實作。
- [ ] **Step 4：** PASS；跑 **R**。
- [ ] **Step 5：** Commit `feat(ai-report): cervical telegraphic report builder`。

### Task 5：ui-core 部位感知（請求、命名、補點、錯誤訊息）

**Files:**
- Modify: `spine-ai-report.html`（`<script id="ui-core">`）
- Create: `tests/spine_ai_cspine_ui.test.js`（載入 `pipeline-core`、`rules-core`、`report-core`、`cspine-rules`、`cspine-report`、`ui-core`）

**Interfaces:**
- Consumes: Task 1、2。
- Produces（加進 `UiCore`；新參數都在尾端、預設 `'L'`）：
  - `promptsFor(prompts, region = 'L')`：L 回傳原物件；C 回傳 `{version, effort, maskDefaults, anchorCrops: c.anchorCrops, stage1: c.stage1, stage2: {system: c.stage2.system, user: c.stage2.user, schema: prompts.stage2.schema}}`。`stageParams` 不改，直接吃這個物件。
  - `stage1Plan(w, h, anchorCrops, names = ['lumbosacral','thoracolumbar'])`。
  - `stage2CropText(c, anterior)`：`lowerIndex` 為 null 時寫 `inferior endplate of body {upperIndex}`。
  - `requiredCorners(name, region = 'L')`：C 依 `regionConfig('C').corners`；`requiredCorners('C5')`（腰椎預設）仍然是 `[]`。
  - `computeNeedsManual(levels, region = 'L')`：C 只列 `lowestCompleteLevel` **以上**缺必要角點的 C2–C7；`lowestCompleteLevel` 為 null 時，列出所有缺角點的 C2–C7。更下面的部分可見節不列（Review Focus 1）。**R12**：若 T1 上終板兩角都有，C7 為必要節，C7 不完整時列入（此時 `lowestCompleteLevel` 以上的規則照舊，C7 另外補列）。
  - `missingLevels(levels, region = 'L')`（C 用 `requiredLevels`）；`addCandidates(levels, region = 'L')`：L 等於 `missingLevels(levels)`；C 為 `reportLevels` 中不存在的節。
  - `insertPosition(labels, name, region = 'L')`、`insertLevel(im, name, point, region = 'L')`、`addableLevels(missing, labels, region = 'L')`、`contextAddItems(missing, labels, region = 'L')`、`addPrompt(name, doneCount, region = 'L')`：一律改用該部位的 `labelOrder`／`requiredCorners`。
  - `shiftStage1(stage1, k, d)`：另外位移 `suggestedC2Index`、`lowestVisibleLevel`、`qualitative.opll.levels`、`qualitative.ankylosis.levels`（欄位存在時才處理；腰椎不受影響）。
  - `stage2ResultFields(stage1, v2, region = 'L')`：用 `cfg.anchorField`／`cfg.anchorLabel`。
  - `resultResetFields() -> object`：`{status:'idle', phase:'', error:null, calls:[], model:null, stage1:null, bodies:null, labels:null, rejected:[], selected:-1, confirmed:false, confirmedAt:null}`，換部位時套用到每張影像（遮罩與影像保留）。
  - `regionMismatchMessage(region, stage1Json) -> string|null`：C 且 `regionCheck === 'lumbar'` → `'影像看起來是腰椎，請確認部位選擇。'`；`'other'` → `'影像看起來不是頸椎側照，請確認部位選擇。'`；其餘回 null。
  - `stage1ErrorMessage(region, stage1Json) -> string`：L 且 `suggestedS1Index === -1` → `'找不到薦椎（S1）：本模式只支援腰椎側照。若是頸椎影像，請把部位改成頸椎後重試。'`；L 其他情況 → `'第 1 階段回傳的椎體清單不合格，請重試。'`（原文字）；C → `'第 1 階段回傳的頸椎清單不合格。可能原因：部位選錯，或影像沒有拍到上段頸椎（需看得到 C2、C3、C4）。'`

- [ ] **Step 1：寫失敗測試**
  - `promptsFor(p,'L') === p`；`promptsFor(p,'C').stage2.schema === p.stage2.schema`；`stageParams(promptsFor(p,'C'),'stage1',m,[]).system` 符合 `/C2/`。
  - `stage1Plan(1462, 1755, cervical.anchorCrops, ['craniocervical','cervicothoracic'])` 的 names 為 `['panorama','craniocervical','cervicothoracic']`，而且每張都通過 `fitsApi`。
  - `stage2CropText({key:'bottom', upperIndex:5, lowerIndex:null, box:[0,0,10,10]}, 'left')` 含 `inferior endplate of body 5`，不含 `superior`。
  - `requiredCorners('C2','C')` 等於 `[['inf','a'],['inf','p']]`；`('T1','C')` 為 sup 兩角；`('C5','C')` 四角；`('L3','C')` 與 `('C5')` 都是 `[]`。
  - `computeNeedsManual`：C2–C6 完整、C7 只有 sup → `[]`；C4 缺 `inf.p`、C5–C6 完整 → `['C4']`；全部都不完整 → 列出所有缺角點的節；**R12**：C2–C6 完整、C7 只有一個下終板點、T1 上終板兩角都有 → `['C7']`。
  - `missingLevels({C2,C3},'C')` → `['C4']`；levels 到 C6 時 `addCandidates(...,'C')` → `['C7','T1']`，`addableLevels` → `['C7']`。
  - `stage2ResultFields({suggestedC2Index:1}, {bodies: 7 節, needsManual: []}, 'C').labels` → `[null,'C2','C3','C4','C5','C6','C7']`。
  - **Review Focus 4**：模型列 5 節，`labels` 原為 C2–C6，stage1 的 `suggestedC2Index 0`、`lowestVisibleLevel 4`、`opll.levels [2,3]`、`ankylosis.levels [3,4]`、hardware `bodyIndices [2,3]`。先 `assignLabels(5, 0, 'C3', 'C')`（醫師把第 0 節改成 C3），再 `insertLevel(im, 'C2', pt, 'C')` → `pos 0`，labels 為 C2–C7；stage1 變成 `suggestedC2Index 1`、`lowestVisibleLevel 5`、opll `[3,4]`、ankylosis `[4,5]`、hardware `[3,4]`。OPLL 的節段名稱（`labels[i]`）插入前後都是 `['C5','C6']`。`removeLevel` 之後還原原值。
  - `resultResetFields()` 等於上表。
  - `regionMismatchMessage` 四種情況；`stage1ErrorMessage` 三種情況，逐字比對。
- [ ] **Step 2：** `node --test tests/spine_ai_cspine_ui.test.js`，預期 FAIL。
- [ ] **Step 3：** 實作。
- [ ] **Step 4：** PASS；跑 **R**。
- [ ] **Step 5：** Commit `feat(ai-report): region-aware ui-core plumbing and stage-1 error messages`。

### Task 6：ui-core 頸椎報告組合、未涵蓋清單與匯出

**Files:**
- Modify: `spine-ai-report.html`（`ui-core`）
- Modify: `tests/spine_ai_cspine_ui.test.js`

**Interfaces:**
- Consumes: Task 4 `CervicalReport.*`、Task 5。
- Produces：
  - `cervicalQualitativeToLevels(q, labels) -> {qualitative, fixedLevels}`：hardware、opll、ankylosis 的索引換成名稱（無效索引丟掉、去重）；`fixedLevels` 為 hardware 與 ankylosis（present 時）名稱的聯集。其他欄位原樣保留。
  - `mergeQualitativeCervical(list)`：布林取 OR；boneDensity 取較嚴重者（normal < diminished < osteoporotic）；opll／ankylosis 的 present 取 OR、levels 取聯集並依 labelOrder 排序；hardware 與 otherIncidental 的合併方式同 `mergeQualitative`，但共用同一個 helper、排序改用 `regionConfig('C').labelOrder`，**不得**使用腰椎的 `LEVEL_SORT`（否則 `indexOf('C4')` 為 −1，R7）；`cervicalQualitativeToLevels` 同理；`atlantoaxialNormal`：任一張為 false → false，否則任一張為 true → true，否則 `'unclear'`；`retropharyngealWidened`：任一張為 true → true，否則任一張為 false → false，否則 `'unclear'`。
  - `uncheckedLinesCervical({mode, per, dyn, qualitative}) -> string[]`（`per = [{role, levels, analysis}]`；`who = ROLE_TEXT[role]`）：
    - `${who}：缺少 ${list}（整節未標出，未評估）`（requiredLevels）
    - `${who}：需人工補點 ${list}`
    - `${who}：前後角點方向不合理（可能前後點對調）${list}，未判讀`
    - `${who}：C2/3–C4/5 都量不到，未判讀椎間盤狹窄`
    - `${who}：未評估的椎間節段 ${list}`（非 fixed 的 existingSegments 中沒有幾何者）
    - 單張：`${who}：無法量測 C2 到最下可見椎體的下終板，未評估曲度`
    - `${who}：${seg} 前滑脫超過 25%，沒有核定句型，未寫入報告`／`後滑脫超過 25%`
    - 動態：`${seg}：滑脫只在 ${ROLE} 量得到；${ROLE} 同節段無法量測`；`hypermobility 無法判讀的節段：${list}`；extension 的 lordosis 為 null 時一行 `曲度未評估（extension 影像的 C2 或最下可見節終板缺點）`（動態曲度用 extension，見 spec §5.4）
    - 定性：`C1-2（atlantoaxial）距離：模型判斷不清楚，未寫入報告`；`咽後／氣管後軟組織：模型判斷不清楚，未寫入報告`；`facet joint arthrosis（無 uncovertebral 肥厚）：沒有核定句型，未寫入報告`；`OPLL：模型未提供節段，未寫入報告`；`ankylosis：模型未提供節段，未寫入報告`
  - `composeReport({mode, images, region = 'L'})`：C 分支依序呼叫 `toLevels(...,'C')` → `computeNeedsManual(...,'C')` → `cervicalQualitativeToLevels` → `analyzeCervical({mode: im.role, fixedLevels, needsManual})` → （動態）`cervicalDynamic` → `mergeQualitativeCervical` → `buildCervicalReport` → `uncheckedLinesCervical`。回傳形狀同腰椎 `{text, analyses, needsManual, unchecked}`。
  - `buildExport(im, exportDate, region = 'L')`：C 用 `toLevels(...,'C')`、`toV23Export(...,'C')`，`hasImplant`／`implantNote` 取自頸椎 hardware。

- [ ] **Step 1：寫失敗測試**
  - `cervicalQualitativeToLevels`：hardware `[2,3]` 與 ankylosis `[3,4]`（labels C2–C7）→ `fixedLevels ['C4','C5','C6']`；索引 9 被丟掉。
  - **R7**：`mergeQualitativeCervical` 合併兩張的 hardware（levels `['C6','C4']` 與 `['C5']`）→ levels 依 C labelOrder 排成 `['C4','C5','C6']`。
  - `mergeQualitativeCervical`：atlantoaxial `[true,'unclear'] → true`、`[false,true] → false`、`['unclear','unclear'] → 'unclear'`；retro `[false,'unclear'] → false`、`[true,false] → true`；boneDensity `['diminished','osteoporotic'] → 'osteoporotic'`；opll levels 聯集並排序。
  - `uncheckedLinesCervical`：每一種文字至少一例，用 `includes` 比對；**Review Focus 3**：兩張模式下 C6/7 只有 flexion 有 → 含 `hypermobility 無法判讀的節段：C6/7`。
  - `composeReport({mode:'single', images:[im], region:'C'})`：合成 im（6 節 C2–C7、C7 只有 sup、stage1 qualitative 全部正常、spondylosis true）→ text 含 `*Below C6 couldn't be evaluated at lateral view.`、unchecked 為空、`needsManual[0]` 為空。
  - **R3**：`composeReport({mode:'dynamic', images:[flex, ext], region:'C'})`：兩張都含 C2–C6 完整、C7 只有 sup；extension 的 C2–C6 曲度約 5° → text 含 `Loss of lordosis of spine.`；flexion 曲度為 −20°、extension 為 15° → text 沒有任何曲度句；`analyses[0].lordosis`（flexion）為 null、`analyses[1].lordosis`（extension）不是 null；unchecked 不含 `曲度未評估`。
  - `buildExport(im, d, 'C')`（同上的合成 im）：vertebrae 為 C2–C6、`spineType 'C'`、`annotationComplete false`、`truncatedReason 'obscured'`；hardware 存在時 `caseFlags.hasImplant true`。
- [ ] **Step 2：** 跑該檔，預期新測試 FAIL。
- [ ] **Step 3：** 實作。`CervicalReport` 只在 C 分支內引用。
- [ ] **Step 4：** PASS；跑 **R**（確認 `spine_ai_ui_core.test.js` 沒載入頸椎區塊也能通過）。
- [ ] **Step 5：** Commit `feat(ai-report): cervical report composition, unchecked list and export`。

### Task 7：介面（部位選擇）與頸椎 Chrome smoke

**Files:**
- Modify: `spine-ai-report.html`（設定區 HTML、`app-main`）
- Create: `tests/chrome_ai_report_cspine_smoke.mjs`、`tests/fixtures/ai_report_cspine_mock.json`

**Interfaces:**
- Consumes: Tasks 1–6。
- 介面：在「模式」那一列之前加一列 `部位`：`<input type="radio" name="region" id="regionLumbar" value="L" checked> 腰椎`、`id="regionCervical" value="C"> 頸椎`。`<h1>` 加 `id="pageTitle"`，文字隨部位切換為 `腰椎側照 AI 標註與報告`／`頸椎側照 AI 標註與報告`。
- `state.region`（預設 `'L'`）；`snapshot()` 多一個 `region` 欄位。換部位的處理器照模式切換的寫法：執行中就把 radio 改回原值；否則 `cancelAdding()`，部位不同時先 `applyStudyChange()`（C1），再對每張影像 `Object.assign(im, UiCore.resultResetFields())`，最後設 `state.region`、`state.active = 0`、`state.tool = 'mask'`、`state.placing = null`、`renderAll()`。
- `runImage`：在開頭把 `region` 記在 `im.region`；`P = UiCore.promptsFor(PROMPTS, region)`、`cfg = PipelineCore.regionConfig(region)`。`runImage` 裡所有 `PROMPTS.*` 一律改成 `P.*`（`stageParams(P, 'stage1'|'stage2', …)`、`P.stage1.user`、`P.stage2.user`、`P.anchorCrops`）；`maskDefaults` 照舊用 `PROMPTS`。stage 1 用 `stage1Plan(W, H, P.anchorCrops, cfg.anchorCropNames)`。收到回應後**先**檢查 `regionMismatchMessage`：不符就 `throw new LocalError(msg)`，不送 stage 2。接著驗證（C 用 `validateStage1Cervical`），失敗時 `throw new LocalError(UiCore.stage1ErrorMessage(region, r1.json), errors)`。stage 2 用 `stage2CropBoxes(..., {bottom: cfg.stage2Bottom})`，最後 `stage2ResultFields(stage1, v2, region)`。
- 其他傳入 `state.region` 的地方：`drawBodies`／`renderSide`／`openCtxMenu`／`startAdding`／`addCorner`／`advanceAdding` 裡的 `requiredCorners`、`computeNeedsManual`、`missingLevels`、`addCandidates`／`addableLevels`／`contextAddItems`、`insertLevel`；`relabel` 的 `assignLabels`；`labelSelect` 的選項改用 `regionConfig(state.region).labelOrder`；`updateReport` 的 `composeReport`；`exportJson` 的 `buildExport`；`snapshot` 的 needsManual。
- `renderSide` 在 C 時：「補這一節」按鈕改用 `addCandidates(levels,'C')` 判斷是否顯示（不要放在 `if (missing.length)` 裡，否則補不了 C7／T1）；前後對調提示改用 `CervicalReport.analyzeCervical`；需人工補點的說明文字不提 compression fracture，改寫 `補齊前這些節段不判讀，報告也不會寫 Unremarkable bony structure。`；缺少節段的說明不提 L1–L5。L 的文字與邏輯不變。
- `renderBanner` 在 C 時：提示文字改為 `每張都必須自行核對節數：確認最上面那節是 C2（上接齒突）；頸胸交界常被肩膀擋住，看不到下段是常態。`，並加一行 `模型判斷最下完整可見：${labels[stage1.lowestVisibleLevel] || '未提供'}`。L 的文字不變。
- fixture：合成影像 1000×1400，灰底，6 個白色矩形 C2–C7（C2 較高），左上與左下燒入文字。mock stage 1 `regionCheck 'cervical'`、`suggestedC2Index 0`、`lowestVisibleLevel 4`；qualitative 為 diminished、spondylosis、uncovertebral、facet 皆 true，`atlantoaxialNormal true`、`retropharyngealWidened false`，其餘 false 或空。mock stage 2 依幾何回傳點，但 **C7 的 inferior 兩角回 null**（模擬肩膀擋住）。flexion／extension 兩個變體：C5 上終板繞中點各傾斜 +10°／−10°（椎間距 ≤ 50 px，讓傾斜造成的 C4/5 滑脫量維持在 10% 以下）。另有 `regionCheck:'lumbar'` 與腰椎 `suggestedS1Index:-1` 兩個錯誤變體。

- [ ] **Step 1：寫 smoke** `tests/chrome_ai_report_cspine_smoke.mjs`。CDP 啟動、`evaluate`、`poll`、匯出攔截、對話框自動接受的樣板，從 `tests/chrome_ai_report_smoke.mjs` 複製（不改原檔；R6：這是凍結檔，重複是刻意的）：第 1–35 行、`pageHelpers`（第 37 行起，含 `makeFile`、`pixelHash`）、從第 207 行 `const results = []` 起的樣板，以及第 291 行之後的 `snap`、`waitDone`。第 190–206 行位於腰椎專用的 `installMock` 中段，不要複製；mock 自寫。C6、C7 的錯誤變體會讓狀態變成 failed，`waitDone` 遇到 failed 會拋 fatal，所以這兩項要另寫等待邏輯。另用 `window.__calls` 記錄 mock 每次收到的 request 與 meta。檢查項目：
  - `C1`：點 `regionCervical` → `snapshot().region === 'C'`、標題為頸椎。單張跑完後，stage 1 請求的 system 符合 `/C2/`，且有 3 張影像在前、文字在後；stage 2 請求含 `Crop bottom:` 文字，而且 stage 2 的 system 符合 `/bottom/`、不符合 `/iliac/`；labels 為 `C2..C7`。
  - `C2`（Review Focus 1）：按「節數已確認」後，needsManual 為 `[]`，報告**完全等於**：
    ```
    Generalized diminished bone density.
    Loss of lordosis of spine.
    Spondylosis of spine.
    Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.
    *Below C6 couldn't be evaluated at lateral view.
    The atlantoaxial distance is within normal limit.
    No widening of retropharyngeal and retrotracheal space.
    ```
  - `C3`：匯出 JSON 的 `spineType === 'C'`、C2 的 `boundaryType === 'lower'`、`imageInfo.pixelSha256` 等於塗黑前的 hash。
  - `C4`：兩張模式兩張都確認後，報告第一行等於 `Mild C4/5 hypermobility, angle change about 20 degree.`
  - `C5`（C1）：手動改報告文字後點 `regionLumbar` → 出現的對話框訊息等於 `UiCore.REPORT_DISCARD_TEXT`；接受後文字清空、每張影像 `status 'idle'`、`bodies === null`。
  - `C6`：`regionCheck:'lumbar'` 變體 → `images[0].error.userMessage === '影像看起來是腰椎，請確認部位選擇。'`，`window.__calls` 只有 1 筆（沒有送 stage 2）。
  - `C7`：腰椎模式加上 `suggestedS1Index:-1` 變體 → `userMessage` 等於 Task 5 的「找不到薦椎（S1）」全文。
  - `C9`（R4）：模型選 GPT、部位頸椎、mock 回頸椎 stage 1／stage 2（走 `toStrictSchema` 轉換後的 request）→ 單張跑完，`window.__calls` 的 stage 1 request 帶有頸椎 schema（含 `suggestedC2Index`），labels 為 `C2..C7`，報告與 C2 相同。
  - `C8`：執行中點 `regionCervical` → `region` 不變。
- [ ] **Step 2：** 實作介面，接著執行 `CDP_PORT=9242 node tests/chrome_ai_report_cspine_smoke.mjs "<chrome.exe>" "$TEMP/cspine_smoke"`，預期全部 PASS，而且 `consoleProblems` 為空。
- [ ] **Step 3：** 腰椎回歸：`CDP_PORT=9242 node tests/chrome_ai_report_smoke.mjs "<chrome.exe>" "$TEMP/ai_smoke"`，全部 PASS；跑 **R**。
- [ ] **Step 4：** Commit `feat(ai-report): region selector, cervical run flow and smoke test`。

### Task 8：llm_eval 頸椎評估（程式與測試；付費實跑需醫師核准）

**Files:**
- Modify: `spine-ai-report.html`（僅在 Step 5 需調 `PROMPTS.cervical.anchorCrops` 時，R8）、`llm_eval/imaging.py`、`llm_eval/run_two_stage.py`、`llm_eval/score_corners.py`、`llm_eval/README.md`
- Create: `tests/test_llm_eval_cspine.py`

**Interfaces:**
- Consumes: Task 1 的 fixture、Task 2 的 prompts 與對照表。
- Produces：
  - `imaging.stage2_crop_boxes(bodies, img_w, img_h, bottom=False)`：與 JS 逐值相同。
  - `run_two_stage`：`REGIONS = {"L": {...}, "C": {"anchor_label": "C2", "anchor_field": "suggestedC2Index", "crop_names": ("craniocervical", "cervicothoracic"), "bottom": True}}`；`region_prompts(prompts, region)`（同 `promptsFor`）；`validate_stage1_cervical(result, img_w, img_h)`（同 JS；bbox 檢查與 `validate_stage1` 共用同一個內部 helper，不複製迴圈，R7）；`stage1_images(img, prompts, region="L")`；`build_stage2_request(img, stage1, prompts, model, images=None, region="L")`；`crop_text(c, anterior)` 加 bottom 分支；`case_record(..., region="L")`、`run_case(..., region="L")`；`anchor_crop_coverage(gt_corners, img_h, anchor_crops) -> {"craniocervical": bool, "cervicothoracic": bool}`：前者要求 C2、C3 所有 GT 點都在範圍內；後者要求 GT 中 C6 以下各節的所有點都在範圍內。CLI 加 `--region {L,C}`（預設 L）與 `--check-anchor-crops`（不呼叫 API）。
  - `score_corners`：`LABELS_C = ['C2','C3','C4','C5','C6','C7','T1','T2']`、`KEEP_C = LABELS_C[:-1]`；`load_gt_corners(path, region="L")`（C2 只取 AI／PI、T1 只取 AS／PS，忽略中點）；`assign_labels(n, i, label, labels=LABELS)`；`to_levels(bodies, labels, region="L")`；`score_image(gt, pred, region="L")`；`score_relabel(gt, bodies, labels, region="L")`。CLI 加 `--region` 與 `--group {hospital,nhanes}`（依對照表的 `groups` 篩選）。

- [ ] **Step 1：寫失敗測試** `tests/test_llm_eval_cspine.py`
  - `test_stage2_crop_boxes_bottom_matches_js_fixture`：讀 `tests/fixtures/stage2_crop_cases_cspine.json`，逐值相等。
  - `test_validate_stage1_cervical_matches_js_cases`：同 Task 1 的 6 個案例。
  - `test_region_prompts_cervical_reuses_lumbar_stage2_schema`。
  - `test_stage1_images_cervical_names_order_and_masked`：200×400 白圖，回傳 3 張，左上遮罩區為黑。
  - `test_build_stage2_request_cervical_has_bottom_crop_text`：含 `Crop bottom: inferior endplate of body`，而且 `system` 符合 `bottom`、不含 `iliac`。
  - `test_case_record_cervical_labels_from_c2_anchor`：`suggestedC2Index 1`、7 節 → labels 第 1 個為 null、第 2 個為 `'C2'`。
  - `test_load_gt_corners_cervical_boundary_points`：C2 的鍵為 `{'AI','PI'}`、T1 為 `{'AS','PS'}`。
  - `test_score_relabel_cervical_detects_shift`：預測整體錯一節 → 最佳 shift 為 ±1，`corner_errors_at_best` 全為 0。
  - `test_anchor_crop_coverage`：合成 GT，C3 底端在 0.72H、crop `y1 0.70` → craniocervical False；改成 0.75 → True。
  - `test_main_region_c_paid_path_with_stub_client`：照 `test_main_paid_path_with_stub_client` 的 stub 寫法，`--region C` 寫出的 `caseC01.json` 中 `labels[0] == 'C2'`。
- [ ] **Step 2：** `python -m pytest tests/test_llm_eval_cspine.py -q`，預期 FAIL。
- [ ] **Step 3：** 實作。
- [ ] **Step 4：** PASS；跑 **R**（含 `tests/test_llm_eval_imaging.py`，確認腰椎 parity 不變）。
- [ ] **Step 5：錨點覆蓋（免費）。** `python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --check-anchor-crops`，預期印出 `craniocervical 20/20, cervicothoracic 20/20`。未達到時，只調 `PROMPTS.cervical.anchorCrops`（會改到 `spine-ai-report.html`），然後重跑本步驟、Task 2 Step 1 的測試、跑 **R**、Task 5 的 `stage1Plan` 測試與 Task 7 頸椎 smoke（R8）。
- [ ] **Step 6：費用估計（免費）。** `python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --dry-run --save-images llm_eval/runs/dry_c`，逐張目視 `dry_c` 裡實際要送出的錨點圖與 crop 都已塗黑，記下估計的 input tokens 與金額。
- [ ] **Step 7：需醫師核准費用（不得自動執行）。** 停下來回報醫師：dry-run 估計金額、預計每張約 0.2 美元、20 張約 2–4 美元。**等醫師在對話中明確同意後**才往下做。未核准時跳過 Step 8–9，在 `llm_eval/README.md` 記「頸椎離線評估：待醫師核准費用，尚未執行」，然後直接到 Step 10。
- [ ] **Step 8：（核准後）** 先跑 `--only caseC01`，回報實際費用；醫師同意後再跑全部：`python llm_eval/run_two_stage.py --images Images --aliases Images/cspine_aliases.json --region C --out llm_eval/runs/<日期>_c_opus`。
- [ ] **Step 9：（核准後）** 分別計分：`python llm_eval/score_corners.py --region C --gt-dir Images --pred-dir llm_eval/runs/<run> --aliases Images/cspine_aliases.json --group hospital`，再用 `--group nhanes` 跑一次。結果不擋上線，但要誠實記錄：院內 11 張與 NHANES 9 張分開寫（NHANES 中有 4 張的標註是由 mask 轉換而來，不是醫師逐點標註）。不自動調 prompt；若命名正確率低，回報醫師。
- [ ] **Step 10：** `git status --short` 確認沒有 `llm_eval/runs/`、`Images/` 下的檔案被追蹤。Commit `feat(llm_eval): cervical two-stage evaluation support`（程式、測試、README；Step 5 有調 anchorCrops 時加上 `spine-ai-report.html`）。

### Task 9：文件與最終回歸

**Files:**
- Modify: `README.md`（`## 快速開始` 的 AI 報告頁步驟加「先選部位」；`## 專案結構` 加 Task 1–8 的新測試檔；`## 版本歷史` 加一行；AI 報告頁的說明加頸椎小節）
- Modify: `llm_eval/README.md`

- [ ] **Step 1：** README 頸椎小節寫明：兩張模式的曲度用 extension 那張量；最下節被肩膀擋住時的處理與 `*Below Cn`；只有 facet 沒有 uncovertebral、滑脫超過 25%、unclear 項目都只列在未涵蓋清單；門檻表（照 Global Constraints）；頸椎提示詞第一版的評估狀態（Task 8 的數字，或「待醫師核准費用」）。不寫任何影像 ID。另寫一句：「*Below Cn 由醫師核對後的角點推得，偏離 spec §5.3」（R9）。
- [ ] **Step 2：完整回歸。** 跑 **R**、`python -m pytest tests/test_llm_eval_cspine.py -q`、兩個 Chrome smoke，全部 PASS。
- [ ] **Step 3：個資檢查。** 讀 `Images/case_aliases.json` 與 `Images/cspine_aliases.json` 的所有值（取 basename），對 `git ls-files` 與暫存區的所有檔案（含 `docs/`）做字串比對，預期零命中。
- [ ] **Step 4：** Commit `docs: cervical support usage and evaluation status`。
- [ ] **Step 5：上線條件。** spec §9 要求「第一版先跑離線評估再上線」。開 PR 時，若 Task 8 Step 8–9 還沒執行，PR 標 draft，並在描述中寫明「頸椎離線評估待醫師核准費用」。

## 實作者交接備註

- 頸椎影像要用真實 key 在網頁實跑時，一律由醫師本人操作。Task 7 的 mock smoke 涵蓋其餘流程。
- spec §8 引用 White 1975 作為「與相鄰節段變化量差 > 11°」的依據。但門檻查證檔 §3-1 指出，White 的兩個門檻都是量在單張片上的值，不是 flexion 與 extension 之間的變化量。本計畫照醫師核定的 spec 實作；README 的門檻表要註明這一點，供醫師日後調整。
