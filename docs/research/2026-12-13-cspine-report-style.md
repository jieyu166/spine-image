# 頸椎 X 光報告寫法整理（去識別化）

> 用途：設計 AI 報告頁的頸椎電報體輸出。
> 樣本：醫師本人簽發、原報告醫師也是本人的頸椎 X 光報告，共 57 份（佳里院區）。
> - 動態（Flex/Ext）21 份，其中 2 份另含 4 views
> - 4 views 共 7 份。推測是 AP、Lat 加雙斜位，因為 7 份都有神經孔描述；報告和 CSV 都沒有寫 oblique
> - AP+Lat 共 31 份（30 份標準表頭、1 份用不同表頭）
>
> 次數寫成「n／57 份」，指 C-spine 段落裡出現該句型的報告數。
> 範本中的 `{}` 是變數：`{levels}` 節段、`{n}` 級數、`{side}` 側別、`{sev}` 嚴重度。
> 「樣本中未出現」表示 57 份裡沒有這種句型，本文不自行編寫範本。
> ⚠ 樣本是分層抽樣，動態攝影和急診刻意多抽。n／57 只代表句型的相對常用度，不代表實際盛行率。

---

## (d) 整體風格

| 項目 | 觀察 |
|---|---|
| 電報體 | **是**。一行一個所見，大多是名詞片語，句尾加句點（431／451 行）。完整句只有固定句「The atlantoaxial distance is within normal limit.」 |
| Impression 段 | **沒有**（0／57）。也沒有 Conclusion 或摘要段，所見清單就是全文 |
| 語言 | **全英文**（0／57 含中文） |
| 多部位報告 | 21／57 份同一張單還有其他部位，例如 L-spine、Chest、Pelvis、肢體。各部位有自己的表頭，部位之間偶爾用一行 `-----` 分隔 |
| 前次比較 | 8／57 份第一行是 `Comparison with previous study: {date} {time}.`，術後追蹤最常見 |
| 拼字 | 有固定的 template 錯字：`retropharngeal` 5 次、`Loss lordosis of spine` 6 次。設計輸出時應統一成正確寫法 |

---

## (a) 結構與排列順序

### 表頭（一行，冒號結尾）
| 表頭 | 次數 |
|---|---|
| `C-Spine AP+Lat:` | 30 |
| `C-spine(AP+Flex.+Ext.):`（含尾端多一個 `.` 的版本） | 8 |
| `C-Spine (Flex.+Ext.), C-Spine AP:` | 6 |
| `C-Spine 4 views:` | 5 |
| `C-Spine (AP+Flex.+Ext.):` | 3 |
| `C-Spine 4 views, C-Spine (Flex.+Ext.):`（含順序相反的版本） | 2 |
| `C-Spine (Flex.+Ext.):`、`C-Spine (Flex.+Ext.), C-Spine Odontoid C1-C2:` | 各 1 |
| `AP and lateral views of C-spine show:`（另一套 template） | 1 |

### 標準順序（依 57 份的相對位置與兩兩先後統計）
```
[表頭]
(Comparison with previous study: {date}.)               ← 有前次才寫
(No obvious hypermobility.)                              ← 動態攝影；21 份中 18 份放第一行
[重要陽性：滑脫、塌陷/骨折、術後狀態、OPLL、半脫位]      ← 放在最前面
[骨密度：Generalized diminished bone density. 或 Osteoporotic change of visible bony structures.]
Degenerative disc disease with {levels} disc space narrowing.
Loss of lordosis of spine.
Spondylosis of spine.
Uncovertebral joint hypertrophy (and facet joint arthrosis) of cervical spine.
[4 views：神經孔狹窄，依 Severe → Moderate → Mild 分行]
(*Below {Cn} couldn't be evaluated at lateral view.)
The atlantoaxial distance is within normal limit.
No widening of retropharyngeal and retrotracheal space.
[附帶所見：Intimal calcification of aorta. 及肺尖、鼻竇等]
```
- 最常見的完整序列（7 份）：骨密度 > 椎間盤狹窄 > 曲度 > spondylosis > uncovertebral > atlantoaxial > retropharyngeal。
- 骨密度句的位置最不固定。約 7 成放在椎間盤狹窄之前，其餘放在 spondylosis 之後。
- 滑脫通常在椎間盤狹窄之前（7／9）。
- 結構是「alignment／重要陽性 → 骨密度 → disc → 曲度 → spondylosis → uncovertebral/facet → (神經孔) → C1-2 → 軟組織 → 附帶所見」。沒有 impression。
- 6／57 份走「簡短版」：沒有 atlantoaxial 和 retropharyngeal 兩行，改用 `Degenerative and osteoporotic change of spine.` 一句帶過。其中 4 份是術後追蹤。

---

## (b)(c) 各類句型範本與次數

### 1. 正常
- **樣本中沒有完全正常的頸椎報告。** 57 份都至少有退化性所見。CSV 的生日欄是空的，無法依年齡定向抽較年輕的病人。
- 幾乎每份都會出現的「陰性固定句」：
  - `The atlantoaxial distance is within normal limit.` — 51／57
  - `No widening of retropharyngeal and retrotracheal space.` — 51／57
- 另一套表頭（`AP and lateral views of C-spine show:`）裡出現的陰性句，各 1／57：
  - `No definite bony fracture.`
  - `No joint subluxation or dislocation.`
- 同份報告其他部位出現的陰性寫法（不是頸椎段落，僅供參考）：`No definite bony fracture.`、`No joint dislocation or subluxation.`、`Fracture or dislocation is not seen.`、`Unremarkable bony structure.`

### 2. 曲度
| 範本 | 次數 |
|---|---|
| `Loss of lordosis of spine.`（含 `Loss lordosis of spine.` 6 次） | 46／57 |
| reversal of lordosis／kyphosis／straightening | 樣本中未出現 |
| 頸椎 scoliosis | 樣本中未出現 |

- 曲度只用一種寫法，不分輕重，也不寫節段。

### 3. 滑脫
| 範本 | 次數 |
|---|---|
| `Grade {n} spondylolisthesis of {levels}.`（n 都是 I；節段寫法如 `C3/4`、`C3/4/5`） | 5／57 |
| `Grade {n} spondylolisthesis of {levels} during flexion.` | 1／57 |
| `Mild retrolisthesis of {levels}.` | 5／57 |
| `Grade {n} retrolisthesis of {levels}.`（節段寫法 `C3-4`） | 1／57 |

- 前滑脫用羅馬數字 `Grade I`，推測是 Meyerding 分級。後滑脫多半用 `Mild`，較少用 Grade。
- 用詞是 `spondylolisthesis`，不是 `anterolisthesis`。推測 spondylolisthesis 指前滑脫，因為後滑脫另外寫 retrolisthesis。
- 連續多節用斜線串，例如 `C3/4/5` 表示 C3/4 和 C4/5 兩節。

### 4. 椎間盤狹窄
| 範本 | 次數 |
|---|---|
| `Degenerative disc disease with {levels} disc space narrowing.` | 46／57 |
| `{levels} disc space narrowing.`（多在簡短版或比較報告） | 2／57 |
| `Mild {levels} disc space narrowing.` | 1／57 |

- 節段寫法：
  - 單節 `C5/6` — 18 份
  - 連續多節用斜線串 `C5/6/7`、`C4/5/6/7`、`C5/6/7/T1` — 28 份
  - 逗號列舉 — 3 份：2 份是不連續節（`C5/6, C7/T1`、`C3/4, C5/6`），1 份把連續節逐一列出（`C3/4, C4/5, C5/6, C6/7`，在比較報告中）
- 不分級，沒有 mild、moderate 或 severe。

### 5. Spondylosis／骨刺／uncovertebral
| 範本 | 次數 |
|---|---|
| `Spondylosis of spine.`（含 `Spondylosis of the cervical spine.` 2 次） | 51／57 |
| `Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.` | 28／57 |
| `Uncovertebral joint hypertrophy of cervical spine.` | 23／57 |
| `Degenerative and osteoporotic change of spine.` | 4／57 |
| `Mild degenerative change of spine.`（1 次後面接 `Suspect osteopenia.`） | 3／57 |
| `osteophyte`、`spur` 一詞 | 頸椎段落中未出現。Chest、L-spine 段落用 `Degenerative change and spur formation of spine.` |

- uncovertebral 只有兩種寫法，合計 51／57：單獨寫，或與 facet 合併成一句。

### 6. Facet
- 只以合併句出現：`Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.` — 28／57。
- 頸椎段落沒有單獨的 facet 句。
- `{C1-C2} osteoarthritis.` — 1／57。
- 腰椎段落的對應寫法是 `Facet joint arthrosis of lumbar spine.`。

### 7. OPLL／DISH／ankylosis
| 範本 | 次數 |
|---|---|
| `Suspect ossification of posterior longitudinal ligament (OPLL) at {levels} level.`（放在段落第一行） | 1／57 |
| `{levels} ankylosis/fusion suspected.` | 1／57 |
| DISH | 樣本中未出現 |

### 8. Prevertebral soft tissue 與 C1-2
| 範本 | 次數 |
|---|---|
| `No widening of retropharyngeal and retrotracheal space.` | 51／57 |
| `The atlantoaxial distance is within normal limit.` | 51／57 |
| 軟組織增厚的陽性寫法 | 樣本中未出現 |

- 用詞是 retropharyngeal／retrotracheal space，不寫 prevertebral soft tissue，也不寫 mm。
- 這兩行固定放在段落末尾，只在附帶所見之前。

### 9. 骨折／壓迫變形／脫位
| 範本 | 次數 |
|---|---|
| `Mild {level} collapse.` | 2／57 |
| `Suspect Mild {level} collapse.`（放在段落第一行） | 1／57 |
| `Mild collapse of {levels} vertebra.` | 1／57 |
| `Suspect {level} old fracture.`（放在段落第一行） | 1／57 |
| `{levels} left lateral subluxation, anterior dislocation.`（放在段落第一行） | 1／57 |

- 壓迫變形慣用 `collapse` 加輕重，不寫百分比，也不寫 Genant 分級。
- 不確定時用 `Suspect` 開頭。
- 同份報告其他部位：`{L1} compression fracture`。Pelvis 單一 view 的免責句：`*Subtle fracture may not be visible under one view, suggest follow up or correlate with other views if clinical indicated`。

### 10. 術後內固定（7／57 份）
| 範本 | 次數 |
|---|---|
| `Status post interbody cage fixation between {levels}.`（節段寫法如 `C4/5/6`） | 2 |
| `Status post anterior cage fixation of {levels}.`（節段寫法如 `C3-6`） | 1 |
| `s/p {levels} and {levels} cervical microdiscectomy, interbody fusion and anterior fixation with {implant} plate cages.` | 1 |
| `s/p {levels} and {levels} anterior fixation with {implant} plate cages.` | 1 |
| `s/p {levels} and {levels} total disc replacement with {implant}.` | 1 |
| `Post fixation of {levels}.` | 1 |
| `Post internal fixation of {levels} {side} facets, laminoplasty.` | 1 |

- 術後報告 5／7 份有 `Comparison with previous study`。
- 4／7 份走簡短版，省略 atlantoaxial 和 retropharyngeal 兩行。
- 會寫出植入物的商品名。
- 術後句放在比較行或 hypermobility 之後，位置在前段。

### 11. Flexion／Extension 動態攝影（21 份）
| 範本 | 次數 |
|---|---|
| `No obvious hypermobility.` | 21／21 |
| `Grade {n} spondylolisthesis of {levels} during flexion.` | 1／21 |
| 頸椎陽性 hypermobility | 樣本中未出現 |

- `No obvious hypermobility.` 有 18 份放在第一行（或緊接在比較行之後）。其餘幾份放在滑脫或半脫位之後，或放在段落中段。
- 不用 `instability`，用 `hypermobility`。
- 不寫 mm 或 %，也不分開描述 flexion 和 extension 兩張。
- 除了上面那句，`during flexion` 沒有其他用法。
- 同份報告的**腰椎**動態攝影有一則陽性寫法，可作為頸椎陽性的參考格式（不是頸椎）：
  `Mild {L5/S1} hypermobility, angle change about {13} degree.`
  → 格式是「嚴重度 + 節段 + hypermobility, angle change about {x} degree」，用角度變化，不用 mm。

### 12. 4 views（斜位）的神經孔描述（7 份）
| 範本 | 次數 |
|---|---|
| `{sev} {side} {levels} neuroforaminal narrowing.` | 6／7 |
| `No obvious neuroforaminal narrowing.` | 1／7 |

- 依嚴重度分行，順序固定 `Severe` → `Moderate` → `Mild`。各級出現的份數：Mild 6、Moderate 3、Severe 2。
- 同一行內先寫 `bilateral`，再寫 `right`，最後寫 `left`，節段用逗號分隔。例如 `Mild bilateral {C3/4}, {C6/7}, right {C4/5}, left {C7/T1} neuroforaminal narrowing.`
- 有 1 份每行前加 `- ` 條列。
- 只有 4 views 才寫神經孔，AP+Lat 和動態攝影都不寫（0 份）。

### 13. 骨密度
| 範本 | 次數 |
|---|---|
| `Generalized diminished bone density.` | 23／57 |
| `Osteoporotic change of visible bony structures.` | 20／57 |
| `Degenerative and osteoporotic change of spine.` | 4／57 |
| `Suspect osteopenia.`（接在退化句後） | 1／57 |

- 合計 48／57 份有骨密度描述。
- 兩種主要寫法交替使用，看不出規則。

### 14. 影像品質註記
| 範本 | 次數 |
|---|---|
| `*Below {Cn} couldn't be evaluated at lateral view.`（Cn 出現過 C4、C5、C6、C7） | 15／57 |
| `*Poor image contrast, lesion may be obscured` | 1／57 |

- 以星號開頭，放在 atlantoaxial 那行之前。

### 15. 其他附帶所見（放在段落最後）
| 範本 | 次數 |
|---|---|
| `Intimal calcification of aorta.` | 12／57 |
| `Bilateral apical pleural fibrotic changes.` | 1 |
| `Fibrocalcified change in both upper lungs, suspect old infection/inflammatory changes, eg. old TB or others.` | 1 |
| `Sphenoid sinus pneumatization.` | 1 |

---

## (c) 最常見句型 Top 10（n／57）
1. `Spondylosis of spine.` — 51
2. `The atlantoaxial distance is within normal limit.` — 51
3. `No widening of retropharyngeal and retrotracheal space.` — 51
4. `Degenerative disc disease with {levels} disc space narrowing.` — 46
5. `Loss of lordosis of spine.` — 45（另有 1 份與其他句寫在同一行，合計 46）
6. `Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.` — 28
7. `Generalized diminished bone density.` — 23
8. `Uncovertebral joint hypertrophy of cervical spine.` — 23
9. `No obvious hypermobility.` — 21（動態攝影 21／21）
10. `Osteoporotic change of visible bony structures.` — 20

接著依序是：`*Below {Cn} couldn't be evaluated at lateral view.` 15、`Intimal calcification of aorta.` 12、`Comparison with previous study: {date}.` 8。

---

## (e) 數字門檻

- **頸椎段落裡完全沒有 mm、%、度數或 cm**（0／57）。
- 定量只用文字等級：
  - 滑脫：`Grade I` 或 `Mild`
  - 神經孔：`Mild`／`Moderate`／`Severe`
  - 壓迫：`Mild collapse`
- 同份報告其他部位有出現數字，可作格式參考：
  - 腰椎動態：`Mild {L5/S1} hypermobility, angle change about {13} degree.`
  - 全脊椎：`Mild scoliosis of the thoracolumbar spine, {T12-L4}, apex at {L2/3}, convex to {Left}, measuring {25} degree.`
  - 膝：`Kellgren and Lawrence grade {2}.(1-4)`

---

## 對 AI 電報體輸出的設計建議（依上述觀察）

1. 用固定 template 依序輸出，不加 impression，全英文，一行一句，句尾加句點。
2. 結尾一律帶兩行固定陰性句：atlantoaxial 和 retropharyngeal。
3. 動態攝影第一行固定寫 hypermobility 結論。陰性寫 `No obvious hypermobility.`。陽性寫法樣本裡只有腰椎例，建議請醫師確認頸椎要用角度還是 mm。
4. 節段用斜線串連續節（`C4/5/6`），不連續節用逗號，這是主流寫法（28 比 2）。
5. 只有 4 views 才輸出神經孔分級行。
6. 修正 template 錯字：retropharngeal、Loss lordosis。
7. 樣本缺少的類別需另外向醫師確認寫法，不要讓 AI 自創：完全正常、reversal/kyphosis、頸椎陽性 hypermobility、軟組織增厚、DISH。
