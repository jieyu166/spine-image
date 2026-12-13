# 頸椎側照自動報告數值門檻查證

查證日期：2026-12-13。用途：AI 報告頁的頸椎規則。程式只拿到每節椎體 4 個角點（上終板前、後角，下終板前、後角），影像可能是 neutral 一張，或 flexion 加 extension 兩張。

## 查證範圍與方法摘要

- 共查 7 題：(1) C2–C7 前凸正常值與 loss of lordosis 門檻；(2) 靜態滑脫；(3) flexion–extension 動態不穩定；(4) 椎間盤狹窄；(5) 壓迫性骨折；(6) prevertebral soft tissue；(7) 節段命名與 C7 看不到時的處理。
- 實際讀到的來源：
  - PubMed 摘要（PubMed 工具）。
  - PMC 全文（WebFetch 轉述）：Yeh 2018、Yukawa 2012、Jiang 2011、Ofiram 2009、Grigoryan 2003、Lafage 2023、Martini 2021、Bogner 2009。
  - Radiopaedia（內建瀏覽器直接讀，WebFetch 回 402）。
  - AAPM&R PM&R KnowledgeNow 網頁（WebFetch）。
- 讀不到的來源：
  - White & Panjabi 原書、White 1975 全文、Hardacker 1997 全文、Machino 2016 全文、MEANS 2026 全文：只讀到摘要。
  - RadioGraphics 的 Skalski 2019：RSNA 網站出現機器人驗證頁，依規則不繞過，未讀。
- 符號慣例（本檔統一）：**前凸（lordosis）為正值，後凸（kyphosis）為負值**。原文慣例相反者（例如 MEANS：正值＝後凸）已換算，並在該列註明。
- C2–C7 Cobb 角＝C2 下終板與 C7 下終板夾角（Yeh 2018 的定義；Machino 2016 摘要只寫「Cobb method at C2-7」）。用角點計算時，C2 下終板由 C2 的下前角與下後角連線而得，C7 下終板同理。
- 標示：【文獻直接】＝原文給出的數值；【文獻直接（二手）】＝經由二手來源轉述；【推論】＝本檔依文獻推算或歸納；「未查到」＝本次沒有找到出處。

---

## 一、頸椎前凸（C2–C7 Cobb angle）

### 表 1-A：無症狀成人正常值（本檔慣例：前凸為正）

| 族群 | n | 量法 | 數值 | 出處與取得程度 |
|---|---|---|---|---|
| **台灣**（花蓮慈濟），20–80 歲 | 392（男 140／女 252） | C2 與 C7 下終板 Cobb 角；站立全脊椎側照 | 原文：「61 to 80 years age group … (11° ± 13° versus 8° ± 13° and 1° ± 13°; 95% CI of the difference, −14.64 to −6.57 and −11.57 to −3.45)」。全體平均未在文字中寫出 | Yeh KT et al. Clin Orthop Relat Res 2018;476(5):1010-7。DOI [10.1007/s11999.0000000000000140](https://doi.org/10.1007/s11999.0000000000000140)，PMID 29419634，PMC5916630（全文 WebFetch；表格是圖片）。【注意：內文數字有矛盾】同一句前段的腰椎數據依「20–40、41–60」順序排列，但頸椎數字若照同一順序（20–40 為 8°），與信賴區間不符。兩個 CI 的中點約 −10.6° 與 −7.5°，換算出的組平均約 0.4° 與 3.5°：前者與「1°」相符，後者與「8°」不符。結論：61–80 歲 11° 可信；**較年輕組約 1°**；另一組數值無法確認（8° 與 CI 矛盾），需看原文 Table 2 |
| **日本**，20–79 歲 | 1230（每個年代男女各 ≥100） | C2–C7 sagittal alignment（電腦數位化；未寫明用哪個終板）；1.5 m 管片距，**未做放大校正** | 全體 **13.9° ± 12.3°**；男 15.5 ± 12.2°、女 12.3 ± 12.3°。20 多歲 8.0 ± 11.8°（男 10.8、女 5.2）→ 70 多歲 19.7 ± 11.3°（男 20.7、女 18.7）。C2–C7 總 ROM 55.3 ± 16.0° | Yukawa Y, Kato F, Suda K, Yamagata M, Ueta T. Eur Spine J 2012;21(8):1492-8。DOI [10.1007/s00586-012-2167-5](https://doi.org/10.1007/s00586-012-2167-5)，PMID 22310883，PMC3535253（摘要＋全文 WebFetch）。**亞洲最大樣本，建議作為主要參考** |
| 多種族 MEANS（美、法、日、新加坡、突尼西亞），18–80 歲 | 468 | C2–C7 cervical sagittal angle（原文慣例：正值＝後凸） | 原文 −0.4°（SD 12.7°），換算為**前凸 +0.4° ± 12.7°**。最大節段 Cobb 3.2°（SD 4.8°），在 C4–C5（原文未說明此值的正負方向，無法確定是前凸還是後凸） | Sardar ZM et al. Spine 2026;51(11):773-82。DOI [10.1097/BRS.0000000000005692](https://doi.org/10.1097/BRS.0000000000005692)，PMID 41887753（摘要） |
| 美國 HSS 無症狀志願者，CBVA 正常者 | 84 | C2–C7 Cobb | 分出三群：後凸群 32.1%（−8.6° ± 7.3°）；中度前凸群 51.2%（8.7° ± 7.2°）；大前凸群 16.7%（21.2° ± 7.2°） | Virk S et al. J Bone Joint Surg Am 2020;102(19):e109。DOI [10.2106/JBJS.19.01384](https://doi.org/10.2106/JBJS.19.01384)，PMID 33027127（摘要）。作者結論：正常頸椎排列範圍很寬，包含後凸 |
| 美國無症狀成人，22–77 歲 | 87 | C2–C7 Cobb | 11° ± 14° | Theologis AA et al. Spine 2019;44(11):E634-9。DOI [10.1097/BRS.0000000000002941](https://doi.org/10.1097/BRS.0000000000002941)，PMID 30475347（摘要） |
| 日本無症狀成人（與 Yukawa 2012 同一批 1230 人，作為 CSM 病人的對照組） | 1230 | C2–7 Cobb | 摘要沒有數值，只說前凸隨年齡增加 | Machino M et al. Spine 2016;41(6):476-82。DOI [10.1097/BRS.0000000000001237](https://doi.org/10.1097/BRS.0000000000001237)，PMID 26571180（摘要）。人數相同屬【推論】 |
| 美國（引用 Gore） | 200 | — | 平均 23° | 經 Martini 2021 轉述 Gore et al.。Gore DR et al. Spine 1986;11(6):521-4（DOI [10.1097/00007632-198607000-00003](https://doi.org/10.1097/00007632-198607000-00003)，PMID 3787320）的摘要沒有給數值，屬【二手】 |

### 表 1-B：量法不同、不可與 C2–C7 Cobb 直接比較的數值

| 數值 | 量法 | 出處 |
|---|---|---|
| 4.1° ± 11.7°（日本 626 人） | **C3–C7**，非 C2–C7 | Yukawa Y et al. Eur Spine J 2018;27(2):426-32。DOI [10.1007/s00586-016-4807-7](https://doi.org/10.1007/s00586-016-4807-7)，PMID 27771788（摘要） |
| 40.0° ± 9.7°（原文為 −40.0°，100 人） | **total cervical lordosis**。摘要說前凸大多在 C1–C2，C4–C7 只占 6°（15%）。非 C2–C7 Cobb | Hardacker JW et al. Spine 1997;22(13):1472-80。DOI [10.1097/00007632-199707010-00009](https://doi.org/10.1097/00007632-199707010-00009)，PMID 9231966（摘要） |
| 「clinically normal」31–40°；<20° 與頸痛相關；≤0° 時頸痛勝算約 18 倍 | **posterior tangent 法**，C2–C7；277 張片子，來自脊骨神經科族群 | McAviney J et al. J Manipulative Physiol Ther 2005;28(3):187-93。DOI [10.1016/j.jmpt.2005.02.015](https://doi.org/10.1016/j.jmpt.2005.02.015)，PMID 15855907（摘要）。非 Cobb 法，族群也不是無症狀者 |

### 表 1-C：loss of lordosis／straightening／kyphosis 的門檻

| 定義 | 門檻 | 情境 | 出處 |
|---|---|---|---|
| 成人頸椎畸形（ACD）納入條件 | C2–C7 sagittal Cobb **後凸 ≥10°**（另有 C2–C7 SVA ≥4 cm、CBVA ≥25°、coronal Cobb ≥10°，符合任一項即可） | **手術研究的納入條件**，不是正常值下限 | Lafage R et al. Global Spine J 2023;13(8):2432-8。DOI [10.1177/21925682221086535](https://doi.org/10.1177/21925682221086535)，PMID 35350922，PMC10538337（全文 WebFetch）。文中沒有為此門檻引用出處 |
| Local kyphosis | **>13°** 時 laminoplasty 預後最差 | CSM 手術預後研究；local kyphosis 的量法與 C2–C7 Cobb 不同 | Suda K et al. Spine 2003;28(12):1258-62。DOI [10.1097/01.BRS.0000065487.82469.D9](https://doi.org/10.1097/01.BRS.0000065487.82469.D9)，PMID 12811268（摘要） |
| 局部後凸與整體反轉的區分 | 外傷 hyperflexion sprain 的特徵是「focal kyphosis at the site of ligament disruption」，可用來與 diffuse reversal of cervical lordosis 區別；同時可見 interspinous distance 增加、椎間盤前窄後寬 | 外傷 | Radiopaedia「Anterior subluxation of the cervical spine」，rID 35386（最後修訂 2024-07-19；引用 Green JD et al. AJNR 1981;2(3):243-50） |
| 「straightening」的角度門檻 | **未查到** | — | Daffin L et al. J Craniovertebr Junction Spine 2017;8(3):231-8（DOI [10.4103/jcvjs.JCVJS_84_17](https://doi.org/10.4103/jcvjs.JCVJS_84_17)，PMID 29021674，摘要）：150 位 18–30 歲無症狀者中，非前凸型占 66%（straight 37 人、global kyphosis 30 人），且分類方法之間一致性只有中等（κ = 0.531）。straight 用的是 centroid 等分類法，沒有給 Cobb 角門檻 |
| Radiopaedia「Lordosis」條目 | 無數值。站內搜尋「cervical lordosis」未見獨立條目；WebFetch 開 /articles/cervical-lordosis 回 402，未用瀏覽器開過該網址 | — | Radiopaedia「Lordosis」（最後修訂 2021-08-02） |

### 文獻分歧與解讀

1. 無症狀成人的 C2–C7 Cobb 平均落在約 0–14°，SD 12–14°。MEANS 為 +0.4°，Yukawa 2012 為 13.9°（20 多歲女性只有 5.2 ± 11.4°），Yeh 年輕組約 1°，Virk 的無症狀者有 32% 屬後凸群。結論：**在無症狀成人中，0° 附近甚至輕度後凸都很常見，年輕女性尤其如此**。
   - 【推論】以 Yukawa 2012 全體計算，平均 − 1 SD ＝ 1.6°，平均 − 2 SD ＝ −10.7°；20 多歲女性的平均 − 1 SD ＝ −6.2°。因此「<0°」在年輕人中屬常見範圍，「≤ −10°」大約落在全體 −2 SD。
2. 「clinically normal 31–40°」（McAviney）、「<20° 為 loss of lordosis」等說法，來自 posterior tangent 法與脊骨神經科族群，不適合直接套用到 Cobb 法。
3. 姿勢影響大：同一批人在自然站姿與標準化站姿之間，C2–C7 Cobb 平均差 6.9° ± 5.5°，足以讓前凸變成後凸。出處：van Santbrink E et al. Brain Spine 2026;6:107725。DOI [10.1016/j.bas.2026.107725](https://doi.org/10.1016/j.bas.2026.107725)，PMID 43036821（摘要）。
4. 年齡效應：台灣（Yeh）與日本（Yukawa 2012、Machino 2016、Yukawa 2018）都顯示前凸隨年齡增加。年輕人前凸小屬常見情況。

### C7 下終板被肩膀擋住時的替代量法（C2–C6）

- **未查到** C2–C6 的正常值，也未查到 C2–C6 與 C2–C7 等價性的研究。
- 使用案例只有 1 篇：Ghadiyaram A et al. Cureus 2025;17(8):e89497（DOI [10.7759/cureus.89497](https://doi.org/10.7759/cureus.89497)，PMID 40918875，PMC12413922，摘要），以術前 C2–C6 Cobb 角把 ACDF 病人分成前凸組與後凸組。這是手術族群，沒有正常值。
- 間接資料：Hardacker 1997 摘要指出，站姿 C4–C7 只占總前凸的 6°（15%）。據此，C6–C7 單一節段的貢獻可能不大，但無法量化【推論】。
- 【推論】若 C7 下終板不可見，可改算 C2–C6（C2 下終板對 C6 下終板），報告中標明「C2–C6」並註明 C7 未見，不與 C2–C7 的門檻混用。

---

## 二、靜態滑脫（antero／retrolisthesis）

| 來源 | 定義或門檻 | 片子條件 | 出處與取得程度 |
|---|---|---|---|
| Park 2019（韓、美） | 頸椎滑脫：**neutral 站立側照平移 >2 mm**；進展：再多 >2 mm | 靜態 neutral | Park MS et al. Spine 2019;44(1):E7-12。DOI [10.1097/BRS.0000000000002764](https://doi.org/10.1097/BRS.0000000000002764)，PMID 29952882（摘要） |
| Kawasaki 2007（日本，≥65 歲 CSM 病人） | 分級：mild **<2.0 mm**；moderate **2.0–3.4 mm**；severe **≥3.5 mm**（3.5 mm 引自 White et al.） | **flexion 或 extension 片上的最大水平位移**，不是 neutral | Kawasaki M et al. J Orthop Sci 2007;12(3):207-13。DOI [10.1007/s00776-007-1122-5](https://doi.org/10.1007/s00776-007-1122-5)，PMID 17530371（摘要）；分級細節經 Jiang 2011 全文確認 |
| Jiang 2011 系統回顧 | **沒有給 mm 門檻**，也沒有用椎體寬度百分比。量法是「上位椎相對於下位椎的水平位移，在側照上以 mm 量」；212 位病人平均 3.9 mm。各研究平均滑移：前滑 2.9–5 mm，Lee 1986 的後滑 2.5 mm；Kawasaki mild 組 1.1 mm | 各研究用 neutral 或 flexion／extension 片不一（Kawasaki 用 flex／ext 最大值），其餘未明 | Jiang SD, Jiang LS, Dai LY. Int Orthop 2011;35(6):869-75。DOI [10.1007/s00264-010-1203-5](https://doi.org/10.1007/s00264-010-1203-5)，PMID 21264670，PMC3103955（全文 WebFetch） |
| 好發節段 | 退化性頸椎滑脫最常見於 **C3/4（46%）與 C4/5（49.4%）**；Dean 2009 為 C4–C5（43%）；Park 2013 為 C4–C5 > C3–C4 > C5–C6 | — | Jiang 2011（同上）；Dean CL et al. Spine J 2009;9(6):439-46，DOI [10.1016/j.spinee.2008.11.010](https://doi.org/10.1016/j.spinee.2008.11.010)，PMID 19111509（摘要）；Park MS et al. Spine 2013;38(4):E205-10，DOI [10.1097/BRS.0b013e31827de4fd](https://doi.org/10.1097/BRS.0b013e31827de4fd)，PMID 23169076（摘要） |
| 分類系統 | Dean：Type I（adjacent，鄰近僵硬的退化節段）與 Type II（spondylotic）；Woiciechowsky：三型（只有 facet 退化／facet 加椎體退化／合併嚴重畸形）。兩者都是型態分類，**沒有以 mm 分級** | — | Jiang 2011 轉述；Woiciechowsky C et al. Eur Spine J 2004;13(8):680-4，DOI [10.1007/s00586-004-0673-9](https://doi.org/10.1007/s00586-004-0673-9)，PMID 15221569 |
| Meyerding 是否用於頸椎 | **未查到**。Jiang 2011 沒有提到頸椎使用 Meyerding；Radiopaedia「Spondylolisthesis」條目（最後修訂 2026-09-24）的 Meyerding 描述都以腰薦椎為例，沒有提到頸椎 | — | 同上 |

- 解讀：本次找到的頸椎文獻都用 **mm** 描述滑脫，沒有找到用椎體寬度百分比的頸椎分級。是否「不用」Meyerding 沒有直接證據，所以標為未查到，不寫成「不適用」。
- 【推論】角點可以算出平移量：上位椎下終板後角與下位椎上終板後角之間，沿下位椎上終板方向的水平距離。但 mm 需要像素間距校正（見第八節）。

---

## 三、動態不穩定（flexion／extension）

### 3-1 White et al. 1975 原始定義（摘要原文，已讀）

White AA, Johnson RM, Panjabi MM, Southwick WO. Biomechanical analysis of clinical stability in the cervical spine. Clin Orthop Relat Res 1975;(109):85-96。DOI [10.1097/00003086-197506000-00011](https://doi.org/10.1097/00003086-197506000-00011)，PMID 1132209。這是 8 具屍體共 17 個運動節段的生物力學研究，對象為 **C2 以下**。

摘要列出成人頸椎「unstable, or on the brink of instability」的條件（符合任一項）：
- a) 前柱或後柱結構全部破壞，或全部失去功能。
- b) **>3.5 mm 水平位移**：一節椎體相對於相鄰椎體，量在 resting 或 flexion–extension 的側照上。
- c) **>11° 旋轉差**：與上方或下方任一相鄰椎體的旋轉相比，量在 resting 或 flexion–extension 的側照上。摘要原句為 "more than 11 degrees of rotation difference to that of either adjacent vertebra"。

**重要：兩個門檻都是「單張片上的值」，不是 flexion 與 extension 之間的變化量。** 摘要寫的是「measured on lateral roentgenograms (resting or flexion-extension)」與「measured on a resting lateral or flexion-extension roentgenogram」，也就是在 resting、flexion 或 extension 任一張片子上量。

**「相鄰節段比較」的具體做法**
- 原文摘要只寫到「與任一相鄰椎體的旋轉差 >11°」，沒有寫出逐步的量法。原書（Clinical Biomechanics of the Spine）未取得。
- 【推論】主要解讀（照摘要字面）：在每一張片子上（neutral、flexion、extension 各自計算），某節段的節段角（上位椎下終板對下位椎上終板）減去上方或下方相鄰節段的節段角，差值 >11° 即符合。平移 >3.5 mm 也是逐張計算。
- 【推論】替代解讀（摘要沒有寫，只能列為備選）：某節段的角度變化量（flexion 減 extension）減去相鄰節段的角度變化量，差值 >11°。
- 二手轉述的分歧：AAPM&R PM&R KnowledgeNow 網頁（Lederman A，最後更新 2024-08-29）把同一條準則寫成「Segmental kyphosis greater than 11 degrees」，沒有寫「相對於相鄰節段」。這與 1975 摘要的措辭不同，以摘要為準。
- 另一個二手版本：Li XF, Dai LY, Lu H, Chen XD. A systematic review of the management of hangman's fractures. Eur Spine J 2006;15(3):257-69（DOI [10.1007/s00586-005-0918-2](https://doi.org/10.1007/s00586-005-0918-2)，PMID 16235100，PMC3489291；WebFetch 只讀到 Table 4）。表中把 White and Panjabi (1978) 寫成「<3.5 mm anterior displacement of C2 over C3 or <11° angulation between C2 and C3」為穩定，情境是 C2–C3（hangman）。

**「>20% 平移」：未查到。**
- 1975 摘要只有 3.5 mm，沒有百分比。
- 本次 3 次網路搜尋都沒有找到「3.5 mm 或 20%」的頸椎出處。另外查了 2 篇 PMC：PMC3611306（Panjabi 1998 whiplash）只有摘要頁，全文是 PDF，未讀；PMC3445174（Bogner 2009）全文沒有此數字。
- 一則搜尋摘要提到 Panjabi 2003 的回顧有點數制 checklist，但列的是腰椎數字（4.5 mm 或 15%、15–25°）。該文是 PDF，未讀。
- 腰椎版 White & Panjabi 的「4.5 mm 或 15%」不可套用在頸椎。

### 3-2 其他動態門檻（並列）

| 來源 | 門檻 | 量的是什麼 | 情境 | 出處與取得程度 |
|---|---|---|---|---|
| White 1975 | >3.5 mm；>11°（相對相鄰節段） | **單張片上的值**（resting 或 flex 或 ext） | 生物力學，C2 以下 | 見 3-1（摘要已讀） |
| Radiopaedia「Cervical spine (flexion and extension views)」 | 節段間平移 **>2.5–3.5 mm** 視為不穩定 | **兩張片加總**（flexion 與 extension 片上沿後緣線位移的總和） | 一般 | rID 58732（最後修訂 2024-10-14）。Radiopaedia 引用 Skalski MR et al. RadioGraphics 2019;39(3):820-1（DOI [10.1148/rg.2019180148](https://doi.org/10.1148/rg.2019180148)，PMID 31059402）。該文本次**未讀到**（RSNA 網站出現機器人驗證，摘要也沒有內容），屬【二手】 |
| Kawasaki 2007 | **≥3.5 mm**（引 White） | **flexion 或 extension 任一張的最大水平位移** | 退化性滑脫的 instability | Jiang 2011 Table 2 轉述 |
| Shigematsu 2010 | 位移 **>2.5 mm** | 量法未明（只寫「observed on flexion-extension views」） | 退化性滑脫 | Jiang 2011 Table 2 轉述（原文未讀） |
| Dean 2009 | 至少 **1 mm** 動作 | 量法未明 | 退化性滑脫 | Jiang 2011 Table 2 轉述 |
| Park 2013 | dynamic view 平移 **>2 mm**，作為分組依據（非不穩定的定義） | 量法未明 | 退化性滑脫自然病程 | Park 2013 摘要（PMID 23169076） |
| Bogner 2009 | 平移 **>3.5 mm**；角度 **>20°**（相鄰椎體之間） | 未明 | 運動員頸椎外傷；作者自己的敘述，**沒有**標明出自 White & Panjabi | Bogner EA. Sports Health 2009;1(5):384-91。DOI [10.1177/1941738109343160](https://doi.org/10.1177/1941738109343160)，PMC3445174（全文 WebFetch） |
| Reitman 2004 | 140 位無症狀者的 fluoroscopy 研究，認為現行 shear（平移）臨床門檻**除 C6–C7 外都應調高** | flexion 與 extension 之間的節段運動 | 正常人資料庫 | Reitman CA et al. Spine 2004;29(24):2832-43。DOI [10.1097/01.brs.0000147740.69525.58](https://doi.org/10.1097/01.brs.0000147740.69525.58)，PMID 15599287（摘要；沒有給新門檻數字） |
| AAPM&R | 「目前沒有普遍接受的定義」 | — | — | AAPM&R KnowledgeNow（同上） |
| 「退化性頸椎 >3 mm」 | **未查到**頸椎專用的 3 mm 門檻（3 mm 是腰椎 Boden 1990 的數字） | — | — | — |

- 正常人的整體活動度供參考：C2–C7 總 ROM 55.3 ± 16.0°；20 多歲 67.7 ± 17.0°，70 多歲 45.0 ± 12.5°（Yukawa 2012，PMID 22310883）。沒有分節段數據。

### 3-3 分歧整理

- 平移：1 mm（Dean）、2 mm（Park，分組用）、2.5 mm（Shigematsu）、2.5–3.5 mm（Radiopaedia／Skalski）、3.5 mm（White 1975、Kawasaki）。**3.5 mm 是唯一有原始生物力學出處的數字**。
- 角度：11°（White 1975，相對於相鄰節段）與 20°（Bogner 2009，未標出處）。
- Jiang 2011 指出各研究的不穩定定義並不一致。

---

## 四、椎間盤狹窄

| 來源 | 規則 | 參考基準 | 出處與取得程度 |
|---|---|---|---|
| Kellgren 頸椎退化分級（Radiopaedia 整理） | grade 2：輕微或無狹窄（**<25%**）；grade 3：中度狹窄（**25–75%**）；grade 4：重度狹窄（**>75%**）。同時要看骨刺與終板硬化 | **原文沒有說明 % 是相對於什麼**（相鄰節段或預期高度） | Radiopaedia「Cervical degenerative spondylosis (grading)」，rID 26707（最後修訂 2023-11-20）；引 Ball JR, Kellgren JH, Jeffrey MR. Atlas of Standard Radiographs of Arthritis Vol 2 (1963) 與 Ofiram 2009 |
| Cervical Degenerative Index（CDI） | 狹窄 0–25%（0 分）、25–50%（1）、50–75%（2）、75–100%（3）；C2–C3 至 C6–C7 共 5 節段 | **同樣沒有說明參考基準** | Ofiram E et al. J Orthop Traumatol 2009;10(1):21-6。DOI [10.1007/s10195-008-0041-3](https://doi.org/10.1007/s10195-008-0041-3)，PMID 19384631，PMC2657349（全文 WebFetch） |
| 好發節段 | **C5–C6** 的綜合退化分數最高（4.5 ± 2.8）。這是骨刺、狹窄、硬化等的總分，不單指狹窄 | — | Ofiram 2009 |
| 好發節段 | 後側骨刺大小與椎管矢狀徑的相關性在 **C5–6** 最強（r = 0.52）；60–65 歲男性 95%、女性 70% 至少有一項退化表現 | 200 位無症狀者 | Gore 1986 摘要（PMID 3787320） |
| C6–C7 也是好發節段 | **未查到**本次可引用的出處（Ofiram 明確寫最高的是 C5–C6，沒有點名 C6–C7） | — | — |
| 與相鄰節段比較的可操作規則 | **未查到** | — | — |
| 頸椎各節段正常椎間盤高度（日本 1230 位無症狀者，中央高度，mm） | C2/3 6.1 ± 1.0；C3/4 6.2 ± 1.0；C4/5 5.9 ± 1.0；**C5/6 5.8 ± 1.3（最低）**；**C6/7 6.4 ± 1.4（最高）**；C7/T1 5.9 ± 1.0。高度隨年齡遞減 | 絕對值，1.5 m、未做放大校正 | Yukawa 2012（PMID 22310883，PMC3535253，全文 WebFetch） |

- 【推論】角點可以算出椎間盤前高（上位椎下前角到下位椎上前角）與後高（兩個後角之間）。可操作的規則如下：
  - 以該節段平均高度除以上下相鄰節段平均高度的平均值，<0.75 判為狹窄，對應 Kellgren 的 ≥25%「moderate」。
  - 依 Yukawa 2012，正常人各節段中央高度只差約 5.8–6.4 mm（相差約 10%），所以 0.75 不太會被正常的節段差異觸發。但 C5/6 正常就是最矮的一節，比 C6/7 矮約 9%，判讀 C5/6 時可考慮稍放寬。
  - C2/3 與 C6/7 只有一側有相鄰節段，需另外處理。
  - Yukawa 量的是「中央」高度，角點只有前、後高，兩者並不等價。
- 【推論】滑脫好發 C3/4、C4/5，椎間盤退化則以 C5/6 為主。兩者好發節段不同，可作為規則合理性的檢查。

---

## 五、壓迫性骨折（Genant 是否適用頸椎）

| 項目 | 內容 | 出處 |
|---|---|---|
| Genant 的適用範圍 | 「Thoracic and lumbar vertebrae from **T4 to L4** are graded on visual inspection」 | Grigoryan M, Guermazi A, Roemer FW, Delmas PD, Genant HK. Eur Spine J 2003;12(Suppl 2):S104-12。DOI [10.1007/s00586-003-0613-0](https://doi.org/10.1007/s00586-003-0613-0)，PMID 13680316，PMC3591834（全文 WebFetch）。該文沒有討論頸椎 |
| 原始論文 | 57 位停經後女性，胸腰椎 | Genant HK et al. J Bone Miner Res 1993;8(9):1137-48。DOI [10.1002/jbmr.5650080915](https://doi.org/10.1002/jbmr.5650080915)，PMID 8237484（摘要；MeSH 只有 Thoracic、Lumbar Vertebrae） |
| Radiopaedia 的描述 | 「as seen on lateral radiographs of the **thoracic or lumbar spine**」。grade 1：高度減少 <25%；grade 2：25–40%；grade 3：>40%。wedge＝前高÷後高；crush＝後高÷前高；biconcave＝中高÷後高 | Radiopaedia「Genant classification of vertebral fractures」（最後修訂 2026-03-23） |
| 頸椎外傷的慣例 | 頸椎壓迫性骨折一般放在 AO Spine **subaxial** 分類的 type A（compression injuries）。此分類依型態與 CT，沒有用前後高比的門檻 | Schnake KJ et al. J Orthop Trauma 2017;31(Suppl 4):S14-23。DOI [10.1097/BOT.0000000000000947](https://doi.org/10.1097/BOT.0000000000000947)，PMID 28816871（摘要） |
| 頸椎正常椎體的前／後高比 | **未查到** | — |
| Genant 用在頸椎的驗證研究 | **未查到** | — |

- 與本專案現行設定比對：專案腰椎規則用比值 0.8（高度減少 20%）。Radiopaedia 的 grade 1 寫「<25%」，沒有寫下限。所以 0.8 與 Radiopaedia 寫的 25% 分界**不一致**，請醫師確認要用哪一個。
- 角點能算的形態只有兩種：wedge（前高÷後高）與 crush（後高÷前高）。**biconcave 需要椎體中央高度，4 個角點算不出來。**
- 【推論】頸椎可以借用相同的比值計算，但輸出應限於 C3–C7，並用「possible」等較保守的措辭。C2 的椎體形狀特殊（有齒突），不適用。
- 頸椎正常椎體的前／後高比**未查到**。Yukawa 2012 只給 C3–C7 的椎體高度（C3 13.4、C4 13.0、C5 12.8、C6 12.6、C7 14.0 mm），沒有分前後。

---

## 六、Prevertebral soft tissue

**這一項需要軟組織前緣的量測，單靠椎體角點無法計算。** 角點只能提供椎體前緣的位置，程式無法得知咽後壁或氣管後壁在哪裡。

| 來源 | 上段（C2／C3，咽後） | 下段（C5–C7，氣管後） | 性質 | 出處與取得程度 |
|---|---|---|---|---|
| Radiopaedia 正常參考值 | **C2：7 mm** | **C7：2 cm**（口訣「7 at 2 and 2 at 7」） | 口訣型參考值 | Radiopaedia「Normal radiological reference values」，rID 25700（最後修訂 2026-03-25） |
| DeBehnke & Havel 1994 | 「已報告的」門檻 **C2 >6 mm** | **C6 >22 mm** | 外傷骨折偵測：C2 >6 mm 敏感度 59%、特異度 84%；C6 >22 mm 敏感度 **5%**、特異度 95% | DeBehnke DJ, Havel CJ. Ann Emerg Med 1994;24(6):1119-24。DOI [10.1016/s0196-0644(94)70242-x](https://doi.org/10.1016/s0196-0644(94)70242-x)，PMID 7978594（摘要） |
| Plewa 1997 | 異常 **C3 >7 mm** | 異常 **C6 >20 mm** | 外傷 | Plewa MC et al. Am J Emerg Med 1997;15(3):256-9。DOI [10.1016/s0735-6757(97)90008-5](https://doi.org/10.1016/s0735-6757(97)90008-5)，PMID 9148980（摘要） |
| Omercikoglu 2017（**CT**） | 上限 C1 6.5、C2 5.7、C3 6.3 mm（實用上 C1–3 取 6 mm） | C4 11.7 mm；C5–7 17 mm | 500 位外傷病人的 CT，**不是 X 光** | Omercikoglu S et al. Am J Emerg Med 2017;35(3):383-90。DOI [10.1016/j.ajem.2016.11.019](https://doi.org/10.1016/j.ajem.2016.11.019)，PMID 27863890（摘要） |
| Chen & Bohrer 1999（比值法；**兩個值都量在 C5 高度**，不是 C2／C3） | — | 在 C5 高度：retrocricoid 最大 **0.7 × C5 椎體前後徑**；retrotracheal 最大 **1.0 × C5 椎體前後徑**（mean + 1 SD） | 54 位正常人 | Chen MY, Bohrer SP. Skeletal Radiol 1999;28(8):444-6。DOI [10.1007/s002560050543](https://doi.org/10.1007/s002560050543)，PMID 10486012（摘要） |
| Haug 1991 | 成人 retropharyngeal 平均 3.7 mm | 成人 retrotracheal 平均 12.1 mm | 平均值，不是上限 | Haug RH et al. J Oral Maxillofac Surg 1991;49(11):1149-51。DOI [10.1016/0278-2391(91)90405-b](https://doi.org/10.1016/0278-2391(91)90405-b)，PMID 1941327（摘要） |
| Wholey 1958 原著 | **未查到**（PubMed 沒有收錄） | — | — | — |

- 分歧：任務描述的「C2 <7 mm、C6 <22 mm」其實混用了兩個來源：7 mm@C2 來自 Radiopaedia，22 mm@C6 來自 DeBehnke 引述的文獻值。C6 另有 20 mm（Plewa）與 C7 2 cm（Radiopaedia）兩種說法。
- 臨床限制：DeBehnke 1994 與 Karlin 2022（兒童，J Pediatr Orthop 2022;42(8):e901-9，DOI [10.1097/BPO.0000000000002218](https://doi.org/10.1097/BPO.0000000000002218)，PMID 35878414）都顯示敏感度低。數值正常不能排除損傷。
- 【推論】Chen 1999 的比值法不需要 mm 校正，因為 C5 前後徑可由角點算出。但軟組織厚度本身仍需另外標點，例如加標一個「咽後壁點」或「氣管後壁點」。

---

## 七、節段命名（從 C2 往下數）與 C7 不可見時的處理

- 頸椎側照的技術標準：應清楚顯示 **C1 至 T1（至少到 T1）**。若看不到 T1，可能需要 swimmer's lateral 投照。出處：Radiopaedia「Cervical spine (lateral view)」（最後修訂 2025-01-07）。
- Swimmer's lateral：用於肩膀厚實、標準側照拍不到頸胸交界時，目標是清楚顯示 C7 到 T1。出處：Radiopaedia「Cervical spine (swimmer's lateral view)」（最後修訂 2023-03-23）。該文也提到多數情況已被 CT 取代。
- Flexion／extension 片的技術標準同樣要求顯示 C1 至 T1，並清楚標示 flexion 或 extension。出處：Radiopaedia rID 58732。
- C2 的辨識要點（齒突、C2 椎體較高、C1 只有前弓沒有椎體）：本次**沒有讀到**專文，以下屬一般解剖慣例，非本次查證所得：
  - C1 沒有椎體，側照上只看到前弓的小圓形影。
  - C2 是第一個有完整椎體的頸椎，上方有齒突向上延伸，椎體比下方各節高。
  - 從 C2 往下依序計數，C3–C7 椎體大致呈長方形。
- 【推論】給程式的處理建議：
  - 角點標註從 C2 開始。C2 只用下終板（上方是齒突，沒有可用的上終板）。
  - 若最下方可見的椎體下終板不完整，報告寫「C7/T1 not adequately visualized」，並建議加做 swimmer's view 或 CT。這時前凸改用 C2–C6，不輸出 C6/7 的節段判讀。
  - 計數錯誤的風險：若 C2 判錯，以下節段名稱會全部錯位。應以「第一個有完整椎體、上方有齒突的椎體＝C2」作為檢核規則。

---

## 八、實作限制：mm 門檻需要像素校正

- 剪貼簿貼上的影像沒有 DICOM PixelSpacing，**所有 mm 門檻都無法直接計算**。這包括滑脫 mm、動態平移 3.5 mm 與 prevertebral 厚度。
- 可以只靠角點算出、不需校正的量：
  - 角度：C2–C7 Cobb、節段角、相鄰節段角度差、flexion–extension 角度變化。
  - 比值：椎體前／後高比、椎間盤高度與相鄰節段的比、平移量除以椎體前後徑。
- 【推論】平移量的替代表示法是「平移 ÷ 下位椎上終板前後徑」的百分比。但頸椎**沒有查到**以百分比表示的門檻（「20%」未查到出處）。若要使用，需由醫師自行選定，並在報告中標明是比例門檻。
- 【推論】若影像有 DICOM 像素間距或可校正的參照物，才啟用 mm 門檻。放大率（SID、物距）也會影響 mm 值，本次未查證 White 3.5 mm 是否已含放大校正。

---

## 九、建議門檻（供醫師選定）

標示：「角點可算」指只用 4 個角點、不需像素校正就能算。

| 項目 | 文獻直接給 | 推論 | 角點可算？ |
|---|---|---|---|
| C2–C7 前凸「正常」範圍 | 無症狀成人平均 0–14°，SD 12–14°（日本 Yukawa 2012：13.9 ± 12.3°，20 多歲 8.0° → 70 多歲 19.7°；MEANS +0.4 ± 12.7°；Theologis 11 ± 14°；台灣 Yeh 年輕組約 1°、61–80 歲 11 ± 13°） | 不設「前凸過小」的硬門檻；0° 附近在正常人中常見 | 可（角度） |
| Kyphotic alignment（C2–C7 <0°） | 無專門定義；Virk 2020 後凸群平均 −8.6°（無症狀者有 32%） | C2–C7 Cobb <0° 輸出「kyphotic alignment」（依正負號定義）；建議措辭偏描述性，不判定為異常 | 可 |
| 明顯後凸 | C2–C7 後凸 ≥10°（ACD 手術研究的納入條件，Lafage 2023） | C2–C7 ≤ −10° 輸出「reversal of cervical lordosis／kyphosis」（約為 Yukawa 2012 全體平均 −2 SD） | 可 |
| Straightening | 未查到 | 若要輸出：0° 至 <10° 為「straightened」【推論】，但此範圍與正常人平均重疊（MEANS、Virk 中度前凸群 8.7 ± 7.2°），偽陽性高；建議只作描述，或不輸出 | 可 |
| Focal kyphosis | 外傷：「focal kyphosis at the site of ligament disruption」（Radiopaedia）；local kyphosis >13°（Suda 2003，手術預後） | 單一節段角後凸 >11°，且比相鄰節段大 >11°（套用 White 1975 的相鄰比較） | 可 |
| C7 不可見時 | 未查到 C2–C6 正常值 | 改算 C2–C6，標明量法，不套用 C2–C7 門檻 | 可 |
| 靜態滑脫 | neutral 平移 >2 mm（Park 2019）；Kawasaki 分級 <2／2–3.4／≥3.5 mm（但是量在 flexion 或 extension 片） | 有校正時：>2 mm 輸出「anterolisthesis／retrolisthesis」，≥3.5 mm 加註可能不穩定；沒有校正時改用 % 椎體前後徑（門檻未查到，需醫師自訂） | mm：否；%：可 |
| Meyerding 分級 | 未查到頸椎使用 | 頸椎不輸出 Meyerding 分級，改用 mm 或描述性措辭 | — |
| 平移（不穩定） | >3.5 mm，**量在單張片上**（resting 或 flex 或 ext；White 1975，摘要已讀）；另有 >2.5–3.5 mm（兩張片加總，Radiopaedia／Skalski，二手）、≥3.5 mm（flex 或 ext 最大值，Kawasaki）、>2.5 mm（Shigematsu，量法未明，二手）、≥1 mm（Dean，量法未明，二手） | 有校正時：每張片子各自算，>3.5 mm 為主要門檻；flex 與 ext 平移加總 2.5–3.5 mm 列為 borderline | mm：否 |
| 平移 % | 「20%」**未查到**出處 | 若使用，標明是醫師自訂的比例門檻 | 可 |
| 角度不穩定 | >11° 旋轉差（相對任一相鄰椎體），**量在單張** resting 或 flexion–extension 片（White 1975）；另有 >20°（Bogner 2009，未標出處） | 主要：每張片子各自算，節段角與上或下相鄰節段角之差 >11°。備選：flex–ext 角度變化量與相鄰節段之差 >11°（摘要未支持，暫定） | 可 |
| 椎間盤狹窄 | Kellgren：<25%、25–75%、>75%（參考基準未說明）；CDI：25／50／75% 分段；C5–C6 退化分數最高（Ofiram 2009）；正常 C5/6 最矮 5.8 mm、C6/7 最高 6.4 mm（Yukawa 2012） | 平均椎間盤高度 ÷ 相鄰節段平均 <0.75 判為狹窄（≥25%），<0.25 判為重度（>75%）；C5/6 可略放寬 | 可（比值） |
| 壓迫性骨折 | Genant 只驗證於 T4–L4（Grigoryan 2003）；grade 1 <25%、grade 2 25–40%、grade 3 >40%（Radiopaedia） | 只用於 C3–C7，排除 C2；前／後高比或後／前高比 <0.8 輸出「possible compression deformity」（0.8 與 Radiopaedia 的 25% 不同，請醫師擇一）；biconcave 無法算；正常頸椎的前後高比未查到 | 可（只限 wedge／crush） |
| Prevertebral soft tissue | C2 7 mm、C7 20 mm（Radiopaedia）；C2 >6 mm、C6 >22 mm（DeBehnke 引述）；C3 >7 mm、C6 >20 mm（Plewa）；retrotracheal ≤1.0 × C5 前後徑（Chen 1999） | 只靠角點**無法計算**；若要做，需另標軟組織點，並優先用 Chen 的比值法（不需校正） | 否 |
| 節段命名 | 側照應顯示 C1–T1；看不到 T1 時考慮 swimmer's view（Radiopaedia） | 從 C2（第一個有完整椎體、上方有齒突）往下數；最下節不完整時報告 C7/T1 未見 | — |

---

## 十、參考來源清單

資料庫標示：PubMed 摘要（P）、PMC 全文（F）、Radiopaedia 網頁（R）、其他網頁（W）、二手轉述（S）。

1. Yeh KT, Lee RP, Chen IH, et al. Are there age- and sex-related differences in spinal sagittal alignment and balance among Taiwanese asymptomatic adults? Clin Orthop Relat Res. 2018;476(5):1010-7. DOI 10.1007/s11999.0000000000000140. PMID 29419634；PMC5916630。（F；表格是圖片）
2. Sardar ZM, Miller R, Reyes JL, et al. Proposal of a cervical sagittal classification system to guide surgical treatment for adult cervical deformity: a MEANS cohort analysis. Spine. 2026;51(11):773-82. DOI 10.1097/BRS.0000000000005692. PMID 41887753。（P）
3. Virk S, Lafage R, Elysee J, et al. The 3 sagittal morphotypes that define the normal cervical spine. J Bone Joint Surg Am. 2020;102(19):e109. DOI 10.2106/JBJS.19.01384. PMID 33027127。（P）
4. Theologis AA, Iyer S, Lenke LG, et al. Cervical and cervicothoracic sagittal alignment according to Roussouly thoracolumbar subtypes. Spine. 2019;44(11):E634-9. DOI 10.1097/BRS.0000000000002941. PMID 30475347。（P）
5a. Yukawa Y, Kato F, Suda K, Yamagata M, Ueta T. Age-related changes in osseous anatomy, alignment, and range of motion of the cervical spine. Part I: radiographic data from over 1,200 asymptomatic subjects. Eur Spine J. 2012;21(8):1492-8. DOI 10.1007/s00586-012-2167-5. PMID 22310883；PMC3535253。（F）
5. Machino M, Yukawa Y, Imagama S, et al. Age-related and degenerative changes in the osseous anatomy, alignment, and range of motion of the cervical spine. Spine. 2016;41(6):476-82. DOI 10.1097/BRS.0000000000001237. PMID 26571180。（P；摘要無數值）
6. Yukawa Y, Kato F, Suda K, et al. Normative data for parameters of sagittal spinal alignment in healthy subjects. Eur Spine J. 2018;27(2):426-32. DOI 10.1007/s00586-016-4807-7. PMID 27771788。（P；C3–C7）
7. Hardacker JW, Shuford RF, Capicotto PN, Pryor PW. Radiographic standing cervical segmental alignment in adult volunteers without neck symptoms. Spine. 1997;22(13):1472-80. DOI 10.1097/00007632-199707010-00009. PMID 9231966。（P）
8. Gore DR, Sepic SB, Gardner GM. Roentgenographic findings of the cervical spine in asymptomatic people. Spine. 1986;11(6):521-4. DOI 10.1097/00007632-198607000-00003. PMID 3787320。（P；23° 為 S）
9. Martini ML, Neifert SN, Chapman EK, Mroz TE, Rasouli JJ. Cervical spine alignment in the sagittal axis: a review of the best validated measures in clinical practice. Global Spine J. 2021;11(8):1307-12. DOI 10.1177/2192568220972076. PMC8453677。（F；Gore 23° 的轉述來源）
10. McAviney J, Schulz D, Bock R, Harrison DE, Holland B. Determining the relationship between cervical lordosis and neck complaints. J Manipulative Physiol Ther. 2005;28(3):187-93. DOI 10.1016/j.jmpt.2005.02.015. PMID 15855907。（P）
11. Lafage R, Smith JS, Soroceanu A, et al. Predicting mechanical failure following cervical deformity surgery. Global Spine J. 2023;13(8):2432-8. DOI 10.1177/21925682221086535. PMID 35350922；PMC10538337。（F）
12. Suda K, Abumi K, Ito M, et al. Local kyphosis reduces surgical outcomes of expansive open-door laminoplasty for cervical spondylotic myelopathy. Spine. 2003;28(12):1258-62. DOI 10.1097/01.BRS.0000065487.82469.D9. PMID 12811268。（P）
13. Daffin L, Stuelcken MC, Sayers MGL. The efficacy of sagittal cervical spine subtyping. J Craniovertebr Junction Spine. 2017;8(3):231-8. DOI 10.4103/jcvjs.JCVJS_84_17. PMID 29021674。（P）
14. van Santbrink E, Schuermans V, Smeets A, et al. Natural posture versus standardized position for the measurement of cervical sagittal alignment on X-rays. Brain Spine. 2026;6:107725. DOI 10.1016/j.bas.2026.107725. PMID 43036821。（P）
15. Ghadiyaram A, Krishnakumar A, Schwieder AK, et al. Influence of preoperative cervical spine curvature in postoperative radiographic outcomes following ACDF. Cureus. 2025;17(8):e89497. DOI 10.7759/cureus.89497. PMID 40918875。（P）
16. Park MS, Moon SH, Oh JK, Lee HW, Riew KD. Natural history of cervical degenerative spondylolisthesis. Spine. 2019;44(1):E7-12. DOI 10.1097/BRS.0000000000002764. PMID 29952882。（P）
17. Park MS, Moon SH, Lee HM, et al. The natural history of degenerative spondylolisthesis of the cervical spine with 2- to 7-year follow-up. Spine. 2013;38(4):E205-10. DOI 10.1097/BRS.0b013e31827de4fd. PMID 23169076。（P）
18. Kawasaki M, Tani T, Ushida T, Ishida K. Anterolisthesis and retrolisthesis of the cervical spine in cervical spondylotic myelopathy in the elderly. J Orthop Sci. 2007;12(3):207-13. DOI 10.1007/s00776-007-1122-5. PMID 17530371。（P）
19. Jiang SD, Jiang LS, Dai LY. Degenerative cervical spondylolisthesis: a systematic review. Int Orthop. 2011;35(6):869-75. DOI 10.1007/s00264-010-1203-5. PMID 21264670；PMC3103955。（F）
20. Dean CL, Gabriel JP, Cassinelli EH, Bolesta MJ, Bohlman HH. Degenerative spondylolisthesis of the cervical spine: analysis of 58 patients. Spine J. 2009;9(6):439-46. DOI 10.1016/j.spinee.2008.11.010. PMID 19111509。（P）
21. Woiciechowsky C, Thomale UW, Kroppenstedt SN. Degenerative spondylolisthesis of the cervical spine. Eur Spine J. 2004;13(8):680-4. DOI 10.1007/s00586-004-0673-9. PMID 15221569。（P）
22. White AA, Johnson RM, Panjabi MM, Southwick WO. Biomechanical analysis of clinical stability in the cervical spine. Clin Orthop Relat Res. 1975;(109):85-96. DOI 10.1097/00003086-197506000-00011. PMID 1132209。（P）
23. White AA, Panjabi MM. Update on the evaluation of instability of the lower cervical spine. Instr Course Lect. 1987;36:513-20. PMID 3437146。（P；摘要只描述 checklist 的五個元素，沒有數字）
24. White AA, Panjabi MM. Clinical Biomechanics of the Spine. 原書未取得。
25. Lederman A. Spinal instability: definition, theory and assessment. PM&R KnowledgeNow (AAPM&R). 最後更新 2024-08-29。（W）
26. Li XF, Dai LY, Lu H, Chen XD. A systematic review of the management of hangman's fractures. Eur Spine J. 2006;15(3):257-69. DOI 10.1007/s00586-005-0918-2. PMID 16235100；PMC3489291。（只讀到 Table 4；S）
27. Bogner EA. Imaging of cervical spine injuries in athletes. Sports Health. 2009;1(5):384-91. DOI 10.1177/1941738109343160. PMC3445174。（F）
28. Reitman CA, Mauro KM, Nguyen L, Ziegler JM, Hipp JA. Intervertebral motion between flexion and extension in asymptomatic individuals. Spine. 2004;29(24):2832-43. DOI 10.1097/01.brs.0000147740.69525.58. PMID 15599287。（P）
29. Skalski MR, Matcuk GR, Gibbs WN. The art of interpreting cervical spine radiographs. RadioGraphics. 2019;39(3):820-1. DOI 10.1148/rg.2019180148. PMID 31059402。（未讀；經 Radiopaedia 引用）
30. Ofiram E, Garvey TA, Schwender JD, et al. Cervical degenerative index. J Orthop Traumatol. 2009;10(1):21-6. DOI 10.1007/s10195-008-0041-3. PMID 19384631；PMC2657349。（F）
31. Genant HK, Wu CY, van Kuijk C, Nevitt MC. Vertebral fracture assessment using a semiquantitative technique. J Bone Miner Res. 1993;8(9):1137-48. DOI 10.1002/jbmr.5650080915. PMID 8237484。（P）
32. Grigoryan M, Guermazi A, Roemer FW, Delmas PD, Genant HK. Recognizing and reporting osteoporotic vertebral fractures. Eur Spine J. 2003;12(Suppl 2):S104-12. DOI 10.1007/s00586-003-0613-0. PMID 13680316；PMC3591834。（F）
33. Schnake KJ, Schroeder GD, Vaccaro AR, Oner C. AOSpine classification systems (subaxial, thoracolumbar). J Orthop Trauma. 2017;31(Suppl 4):S14-23. DOI 10.1097/BOT.0000000000000947. PMID 28816871。（P）
34. DeBehnke DJ, Havel CJ. Utility of prevertebral soft tissue measurements in identifying patients with cervical spine fractures. Ann Emerg Med. 1994;24(6):1119-24. DOI 10.1016/s0196-0644(94)70242-x. PMID 7978594。（P）
35. Plewa MC, Stavros M, Boorstein JM, Weaver E. Cervical prevertebral soft-tissue measurements and chest radiographic findings in acute traumatic aortic injury. Am J Emerg Med. 1997;15(3):256-9. DOI 10.1016/s0735-6757(97)90008-5. PMID 9148980。（P）
36. Omercikoglu S, Altunbas E, Akoglu H, Onur O, Denizbasi A. Normal values of cervical vertebral measurements according to age and sex in CT. Am J Emerg Med. 2017;35(3):383-90. DOI 10.1016/j.ajem.2016.11.019. PMID 27863890。（P）
37. Chen MY, Bohrer SP. Radiographic measurement of prevertebral soft tissue thickness on lateral radiographs of the neck. Skeletal Radiol. 1999;28(8):444-6. DOI 10.1007/s002560050543. PMID 10486012。（P）
38. Haug RH, Wible RT, Lieberman J. Measurement standards for the prevertebral region in the lateral soft-tissue radiograph of the neck. J Oral Maxillofac Surg. 1991;49(11):1149-51. DOI 10.1016/0278-2391(91)90405-b. PMID 1941327。（P）
39. Karlin LI, Jordan EM, Miller PE, Shore BJ. Prevertebral soft tissue thickness of the cervical spine in children. J Pediatr Orthop. 2022;42(8):e901-9. DOI 10.1097/BPO.0000000000002218. PMID 35878414。（P）
40. Radiopaedia.org 條目（2026-12-13 以內建瀏覽器瀏覽）（R）：
    - Normal radiological reference values，rID 25700。
    - Cervical degenerative spondylosis (grading)，rID 26707。
    - Cervical spine (flexion and extension views)，rID 58732。
    - Anterior subluxation of the cervical spine，rID 35386。
    - Genant classification of vertebral fractures。
    - Cervical spine (lateral view)。
    - Cervical spine (swimmer's lateral view)。
    - Spondylolisthesis。
    - Lordosis。
    - Cervical spine radiograph (checklist)。

---

## 十一、因需登入或未取得而未查的來源

- STATdx、ClinicalKey：未查（需登入或機構訂閱，依規則不代登入）。
- RadioGraphics（Skalski 2019）：RSNA 網站出現機器人驗證，依規則不繞過；PubMed 沒有摘要。Radiopaedia 的 2.5–3.5 mm 因此只能算二手。
- AJR：未查。
- 原書與全文：White & Panjabi 原書（含頸椎 checklist 的點數與「20%」是否存在）、White 1975 全文、Hardacker 1997 各節段數據、MEANS 2026 各節段表、Machino 2016 各年齡層數值、Yeh 2018 Table 2（用來解決 8° 與 CI 的矛盾），都未取得。
- 待醫師核對：Bogner 2009 的「>20° 角度」可能對應原書中另一條 flexion–extension 旋轉準則。原書確認前，「flexion–extension 角度變化量與相鄰節段差 >11°」這條備選規則只能算暫定。
- 未查到的項目：
  - 頸椎「20%」平移門檻的出處。
  - 「straightening」的角度門檻。
  - C2–C6 的正常值與等價性。
  - Meyerding 是否用於頸椎。
  - 頸椎專用的 3 mm 動態門檻。
  - 椎間盤狹窄與相鄰節段比較的可操作規則、各節段正常高度比。
  - C6–C7 為狹窄好發節段的出處。
  - 頸椎正常椎體前／後高比、Genant 用於頸椎的驗證。
  - Wholey 1958 原著。
  - C2 辨識要點的專文（第七節屬一般慣例）。
- 工具限制：PubMed 工具以 AND 連接所有詞，長查詢常得零筆，所以文獻檢索並非窮盡。
