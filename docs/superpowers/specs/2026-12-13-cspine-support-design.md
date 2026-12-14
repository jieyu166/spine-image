# AI 報告頁頸椎（C-spine）側照支援 設計

- 日期：2026-12-13
- 狀態：醫師 2026-12-13 核可
- 前置：腰椎版設計 `docs/superpowers/specs/2026-12-13-claude-spine-report-design.md`（本檔沿用其架構，只寫差異）

## 1. 目的與緣由

醫師在醫院實際使用 `spine-ai-report.html` 時，送入頸椎側照得到錯誤訊息：「suggestedS1Index（-1）必須是 0 到 4」。原因是整套流程只針對腰椎，從薦椎往上數。醫師希望頸椎也能用同一套流程：Claude 標出每節椎體的 4 個角點，醫師核對與修正，再由規則產生和他平常寫法一致的電報體英文報告。

醫師這幾天的回饋集中在操作面，包括剪貼簿貼上、右鍵補點、遮罩外框、新增整節。頸椎應該直接共用這些操作。

## 2. 目標、非目標、反目標

**目標**
- 同一頁加入「部位：腰椎／頸椎」選擇。頸椎有自己的 Claude 提示詞、判讀規則與報告句型。
- 頸椎報告的句型與所見順序，照醫師過去 57 份頸椎報告的實際寫法（見 §6）。
- 由角點計算：頸椎前凸、靜態滑脫、椎間盤狹窄、壓迫變形、動態 hypermobility。
- 由 Claude 目視判斷：骨密度、spondylosis、uncovertebral／facet、OPLL、ankylosis、術後內固定、C1-2（atlantoaxial）距離、咽後與氣管後軟組織、主動脈鈣化與其他附帶所見。
- 依可見的最下節，自動產生影像品質註記「*Below {Cn} couldn't be evaluated at lateral view.」。
- 單張（neutral）與兩張（flexion＋extension）模式都支援。

**非目標**
- 斜位（4 views）的神經孔分級：只看側照，所以不做。
- AP 影像判讀。
- 寫報告表頭，例如 `C-Spine AP+Lat:`。這交給醫師的報告系統。
- 任何以 mm 為單位的判讀，例如軟組織厚度、動態平移 3.5 mm。剪貼簿貼上的影像沒有像素間距，無法換算 mm。
- 寰樞椎（C1）的幾何量測，例如 ADI。只交給 Claude 目視判斷。
- 本次不重新評估或修改腰椎的提示詞與規則。

**反目標**（技術上可行，但做了就算失敗）
- 腰椎的任何輸出改變。腰椎現有測試必須全部不改就通過。
- AI 自己編出醫師沒用過的句型。57 份樣本裡沒有的寫法，一律等醫師提供（§6.3）。
- 輸出 mm 或 % 數字，除了 hypermobility 的角度：這是醫師腰椎動態報告用過的格式。
- 送出未遮罩的影像。

## 3. 限制

- 單檔 HTML，classic script，可用 file:// 開啟，醫院電腦用 Chrome。
- 只用角點，沒有像素間距。凡是需要 mm 的門檻都改用角度或比例。
- C2 上方是齒突，沒有可定義的上終板，所以 C2 只標下終板（2 個角點）。C3 以下每節 4 個角點。
- 頸胸交界常被肩膀擋住，C7 甚至 C6 以下看不到是常態，不算錯誤。
- 模型照目前的選項，包括正在加的 GPT-6.3 Astra。頸椎提示詞依 Claude 撰寫。
- 費用：每張大約與腰椎相當（約 0.2 美元），評估另計，跑之前先問醫師。

## 4. 做法（已由醫師選定 A）

| 做法 | 說明 | 取捨 |
|---|---|---|
| **A. 同一頁加部位選擇（選定）** | 操作全部共用；提示詞、規則、句型依部位分開 | 程式最複雜，但只有一份要維護，操作改進兩個部位都受益 |
| B. 另做一頁頸椎專用網頁 | 複製腰椎頁再改 | 開發較快，但之後每個操作改進要改兩份 |
| C. 不標角點，Claude 直接寫報告 | 一次呼叫出報告 | 最便宜，但沒有點位可核對修正，也無法量準確度 |

醫師 2026-12-13 選 A。理由是醫師的回饋大多是操作改進，A 讓兩個部位共用；角點也讓醫師能核對、修正 AI 的判斷。

## 5. 設計

### 5.1 部位選擇與防呆
- 「1. 影像與設定」加單選：腰椎（預設）／頸椎。換部位視同換檢查，沿用既有的「換影像／換模式」流程：清除結果；報告若有手動修改要先確認（C1）。
- 頸椎第 1 階段的 schema 加 `regionCheck`：`cervical` | `lumbar` | `other`。Claude 判斷與所選部位不符時，顯示「影像看起來是腰椎，請確認部位選擇」，並停止這張的後續流程，不送第 2 階段。
- 腰椎的提示詞與 schema **不改**。改進腰椎模式下送入頸椎影像的錯誤訊息：當 `suggestedS1Index` 為 −1 時，顯示「找不到薦椎（S1）：本模式只支援腰椎側照。若是頸椎影像，請把部位改成頸椎後重試。」只動驗證失敗時的訊息文字，不動 prompt。

### 5.2 部位設定物件
把目前散落的腰椎常數整理成部位設定，腰椎的值完全不變：
- `labelOrder`：腰椎 `['T9'…'S2']`；頸椎 `['C2','C3','C4','C5','C6','C7','T1','T2']`
- `anchor`：腰椎從 S1 往上數（`suggestedS1Index`）；頸椎從 C2 往下數（`suggestedC2Index`）
- `boundary`：每節需要的角點。腰椎 T12 只要下終板、S1 只要上終板；頸椎 C2 只要下終板，T1 只要上終板。T1 不可見時，C7/T1 椎間盤不評估。
- 第 1 階段 `anchorCrops`：頸椎用「顱頸交界」（影像上方，涵蓋齒突、C2、C3）與「頸胸交界」（影像下方，涵蓋 C6–T1）兩張放大裁切。實際比例由建置者依 20 張頸椎標註影像調整。
- 提示詞與 schema：頸椎各自一套（§5.3）。
- 規則與報告組裝函式：頸椎各自一套（§5.4、§6）。

### 5.3 頸椎第 1 階段（Claude）
- 列出每節可見椎體，由上往下，從 C2 開始，到最下面可見的那節為止。
- 依據：齒突與 C2 的形狀（C2 椎體高、上接齒突），往下數。
- `suggestedC2Index`，以及 `lowestVisibleLevel`：最下面一節「完整可見」的椎體，用來產生影像品質註記。
- 每節回報 `discBelow`（normal／narrow／fused_or_absent／unclear）與 `shapeNote`，讓醫師核對時有依據。
- 驗證規則：至少要有 C2、C3、C4 三節，`suggestedC2Index` 必須在合理範圍內。不合格時顯示中文說明，並提示可能的原因：部位選錯，或影像沒有拍到上段頸椎。
- 定性所見 schema（全部是列舉值或布林，不讓 Claude 自由發揮句子）：
  - `boneDensity`：normal／diminished／osteoporotic
  - `spondylosis`：布林
  - `uncovertebral`：布林
  - `facetArthrosis`：布林
  - `opll`：`{present, levels}`
  - `ankylosis`：`{present, levels}`
  - `hardware`：`[{bodyIndices, description}]`，description 只寫通用類型，不寫商品名
  - `atlantoaxialNormal`：布林或 unclear
  - `retropharyngealWidened`：布林或 unclear
  - `aorticCalcification`：布林
  - `otherIncidental`：簡短英文片語陣列（例如肺尖纖維化）
  - `dish`：布林，句型待醫師提供（§6.3）
- 確保「節數由醫師確認」：沿用腰椎的流程。頸椎以 C2 為錨點，醫師可用「設為此名稱」改名，也可用右鍵補點、新增整節。

### 5.4 頸椎判讀規則（只用角點）

以下門檻均由醫師於 2026-12-13 核定，依據見查證整理（`docs/research/2026-12-13-cervical-thresholds.md`；醫師報告寫法整理見 `docs/research/2026-12-13-cspine-report-style.md`）。使用後可再調整。

| 所見 | 量法 | 門檻與輸出 | 依據 |
|---|---|---|---|
| 頸椎前凸 | C2 下終板與「最下可見椎體」下終板的夾角（Cobb，前凸為正）。C7 下終板可見時就是 C2–C7；被肩膀擋住時用 C2 到最下可見節，門檻相同。兩張模式用 extension 那張量（醫師 2026-12-13 核定），flexion 不量曲度 | < 10°：`Loss of lordosis of spine.`；≤ −10°：`Reversal of lordosis of spine.` | 醫師核定。文獻沒有 straightening 門檻；無症狀成人平均 0–14°，SD 約 12°。醫師實際報告在有 *Below Cn 註記時仍會寫曲度 |
| 靜態滑脫 | 沿用腰椎的後緣軸向投影法，以下節上終板寬的 % 表示 | 前滑脫 ≥ 10%：`Grade I spondylolisthesis of {C3/4}.`；後滑脫 ≥ 10%：`Mild retrolisthesis of {C3/4}.` | 醫師核定。文獻用 > 2 mm，以頸椎椎體前後徑約 15 mm 換算約 13%（推論） |
| 椎間盤狹窄 | 每節椎間高度（前、後緣平均），和 C2/3–C4/5 中最高的那節比較 | < 0.75 × 最高節：判為狹窄。最高節本身不判；C2/3–C4/5 都量不到時，該張不判狹窄並列入未涵蓋清單 | 醫師核定。可避免連續多節狹窄（例如 C5/6/7）時，相鄰平均被拉低而漏判；邏輯類似腰椎「L4/5 應最大」 |
| 壓迫變形 | C3–C7 的前高 ÷ 後高（Genant 精神）；C2 不判 | < 0.8：`Suspect mild {C5} collapse.`；< 0.75：`Mild {C5} collapse.` | 醫師核定。Genant 只驗證於胸腰椎；句型照醫師慣用的 collapse |
| 動態 hypermobility | 兩張模式下，每節分別算 flexion 與 extension 的節段角，取變化量。與「任一側」相鄰節段的變化量相差 > 11° 即判陽性；最上、最下節段只和單側比；融合節段（hardware 或 ankylosis）既不判，也不當作比較基準 | 陽性：`Mild {C4/5} hypermobility, angle change about {x} degree.`（醫師腰椎實際報告的寫法；x 取整數）；全部可量且無陽性：`No obvious hypermobility.` | 醫師核定。White 1975：與任一相鄰椎體角度差 > 11°。一般頸椎每節活動 10–20°，所以不套用腰椎的絕對 12° 門檻 |
| 動態滑脫 | 兩張各自算靜態滑脫 | 兩張都有：不加後綴。只有 flexion 有：`Grade I spondylolisthesis of {C3/4} during flexion.`（醫師寫法，沒有逗號）。只有 extension 有：`Mild retrolisthesis of {C3/4} during extension.` | 醫師核定 |
| 前後角點對調防呆 | 沿用腰椎：相鄰終板軸方向相反，或夾角 > 60° 時不判讀，列入人工核對 | 同腰椎 | 沿用 |
| 影像品質註記 | T1 上終板不可見時 | `*Below {Cn} couldn't be evaluated at lateral view.`，Cn 為最下面一節完整可見的椎體（含 C7） | 醫師報告用過 C4、C5、C6、C7 |

- 節段寫法照醫師慣例：連續節段用斜線串起來（`C5/6/7` 表示 C5/6 與 C6/7），不連續用逗號（`C3/4, C5/6`）。
- 不寫 Meyerding 百分比，也不寫 mm。

### 5.5 共用的操作與防護
完全沿用腰椎：遮罩、剪貼簿貼上、右鍵補點、新增整節、拖曳、節數確認、未評估清單、手動修改報告的保護、匯出 v2.3 JSON（`spineType: 'C'`；欄位對齊既有頸椎標註格式，標註工具已支援 C-spine）、GPT 選項。

## 6. 報告輸出

### 6.1 排列順序（照醫師 57 份報告統計）
1. （兩張模式）`No obvious hypermobility.` 或陽性 hypermobility 句，放第一行
2. 重要陽性：滑脫、collapse、術後（`Status post ...`）、OPLL、ankylosis
3. 骨密度
4. `Degenerative disc disease with {levels} disc space narrowing.`
5. 曲度
6. `Spondylosis of spine.`
7. uncovertebral／facet
8. `*Below {Cn} couldn't be evaluated at lateral view.`（T1 上終板不可見時；Cn 含 C7）
9. `The atlantoaxial distance is within normal limit.`
10. `No widening of retropharyngeal and retrotracheal space.`
11. 附帶所見，例如 `Intimal calcification of aorta.`

### 6.2 句型對照（樣本中有的，直接照用，拼字修正）
| 所見 | 句型 |
|---|---|
| 曲度 | `Loss of lordosis of spine.` |
| 前滑脫 | `Grade I spondylolisthesis of {C3/4}.` |
| 後滑脫 | `Mild retrolisthesis of {C3/4}.` |
| 椎間盤狹窄 | `Degenerative disc disease with {C5/6/7} disc space narrowing.` |
| spondylosis | `Spondylosis of spine.` |
| uncovertebral＋facet | `Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.`（只有 uncovertebral 時：`Uncovertebral joint hypertrophy of cervical spine.`） |
| 骨密度 | `Generalized diminished bone density.`（diminished）／`Osteoporotic change of visible bony structures.`（osteoporotic）（醫師核定依程度分用） |
| collapse | `Suspect mild {C5} collapse.`／`Mild {C5} collapse.` |
| OPLL | `Suspect ossification of posterior longitudinal ligament (OPLL) at {C4/5/6} level.` |
| ankylosis | `{C5/6} ankylosis/fusion suspected.` |
| 術後 | `Status post anterior fixation of {C4/5/6}.`（description 由 Claude 給通用類型） |
| C1-2 | `The atlantoaxial distance is within normal limit.` |
| 軟組織 | `No widening of retropharyngeal and retrotracheal space.` |
| 主動脈 | `Intimal calcification of aorta.` |
| 影像品質 | `*Below {C6} couldn't be evaluated at lateral view.` |
| 動態陰性 | `No obvious hypermobility.` |

### 6.3 樣本中沒有、由醫師核定的句型（2026-12-13）
| 情況 | 句型 |
|---|---|
| 曲度 reversal | `Reversal of lordosis of spine.` |
| 頸椎陽性 hypermobility | `Mild {C4/5} hypermobility, angle change about {15} degree.` |
| 只有 extension 才出現的滑脫 | `Mild retrolisthesis of {C3/4} during extension.`（前滑脫：`Grade I spondylolisthesis of {C3/4} during extension.`） |
| 咽後／氣管後軟組織增厚 | `Suspect widening of retropharyngeal and retrotracheal space.`（取代陰性句） |
| atlantoaxial 距離異常 | `Suspect widening of the atlantoaxial distance.`（取代陰性句） |
| DISH | `Suspect diffuse idiopathic skeletal hyperostosis (DISH).` |
| 完全沒有任何所見 | `Unremarkable bony structure.` |

Claude 回傳 `unclear` 的項目，例如 atlantoaxial、軟組織，不輸出句子，改列在「未涵蓋」清單。

## 7. 評估與測試

- **離線評估**：專案已有 20 張醫師標註的頸椎影像，用來量角點誤差與節段命名正確率。擴充 `llm_eval` 支援頸椎；跑一輪約 2–4 美元，**跑之前先問醫師**。結果寫進 README。和腰椎一樣，評估結果不擋醫師使用，但要誠實標示。
- **單元測試**：頸椎的命名（以 C2 為錨點）、boundary 角點需求、5 項規則（含門檻邊界）、報告組裝順序、句型與節段寫法（斜線串、逗號）、§6.3 未提供句型時改列清單。
- **Chrome smoke**：新增頸椎的 mock 流程，涵蓋單張與兩張、部位切換時的 C1 確認、regionCheck 不符時的提示、腰椎模式送頸椎時的新錯誤訊息。
- **腰椎回歸**：現有腰椎單元測試與 smoke 全部不改就通過。

## 8. 醫師已核定的決定（2026-12-13）

1. 門檻整組照提案：曲度 < 10° 為 loss，≤ −10° 為 reversal；滑脫 ≥ 10%；collapse 0.8／0.75；hypermobility 與相鄰節段變化量差 > 11°。
2. 椎間盤狹窄：和 C2/3–C4/5 中最高的那節比較，< 0.75 判為狹窄。
3. C7 下終板不可見時：曲度用 C2 到最下可見節，門檻相同。
4. §6.3 的句型全部照提案，骨密度依程度分用兩種寫法。

**建置者自行決定的部分**（依醫師報告資料與文獻；有疑義可再調整）：
- `*Below Cn` 的觸發條件：T1 上終板不可見，Cn 含 C7。
- hypermobility 的比較方式：任一側相鄰節段；端點節段只和單側比；融合節段不判，也不當作比較基準。
- 第 2 階段要涵蓋最下可見椎體的下終板，也就是多裁一張最下節下終板的圖，否則曲度與 C(n)/(n+1) 椎間盤無法計算。
- 開工順序：等 GPT-6.3 Astra 選項定案（合併或擱置）後，再從 main 開頸椎分支。頸椎的 schema 要寫成能經 `toStrictSchema` 轉換、給 GPT 使用的形式；但 GPT 的頸椎評估不在本次範圍。

## 9. 留給建置者決定

- 部位設定物件的具體資料結構與檔內位置。
- 頸椎第 1 階段 anchor crop 的比例（依 20 張標註影像調整）。
- 頸椎提示詞的實際文字。必須遵守 §5.3 的 schema，第一版先跑離線評估再上線。
- 匯出 JSON 對齊既有頸椎標註格式的細節（參考 `spinal-annotation-web.html` 的 C-spine 支援與 README 的 JSON 標註格式）。
