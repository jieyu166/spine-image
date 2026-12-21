# 腰椎／頸椎側照滑脫（antero／retrolisthesis）量測方法與門檻查證

查證日期：2026-12-21。用途：網頁工具以每節椎體 4 個角點計算滑脫百分比，醫師覺得過度敏感，懷疑正常腰椎前凸（節段楔角）造成後角系統性位移，詢問基準線是否改用「後緣點的平滑曲線」，或依文獻另訂。

## 查證範圍與方法摘要

- 目前演算法（任務背景）：滑脫% ＝（上位椎下後角 − 下位椎上後角）在下位椎上終板方向的帶號投影 ÷ 下位椎上終板寬；腰椎 |slip| > 5% 即報（前滑用 Meyerding 分級，後滑措辭 mild ≤25%）；頸椎 ≥10%。
- 實際讀到的來源（取得程度標在每列）：
  - 【摘要】PubMed 摘要（PubMed 工具）。
  - 【全文轉述】WebFetch 讀 PMC／期刊網頁後由工具轉述；幾何描述屬轉述，不是原文字句。
  - 【二手】只看到搜尋結果摘要，或他人文章對原始文獻的描述（標「轉引自」）。
- 本次**沒有**取得任何原書全文（White & Panjabi、Meyerding 1932、Taillard 1954、Dupuis 1985、Morgan & King 1957、Wiltse & Winter 1983〔PMID 6863359，PubMed 無摘要〕、Posner 1982〔PMID 7135070，PubMed 無摘要〕）。
- 符號慣例：slip% ＝ 位移 ÷ 下位椎上終板前後徑；單位 mm 或 %。標示「【推論】」者是本檔自己推導，不是文獻結論。
- 工具限制：PubMed 工具以 AND 連接所有詞，長查詢常得零筆，檢索並非窮盡。

---

## 一、量測方法與基準線的建構方式

### 表 1-A：各方法怎麼畫線（誰受節段前凸／椎體形狀影響）

| 方法 | 分子（位移）怎麼量 | 分母 | 取得程度與出處 | 受前凸／楔形影響？ |
|---|---|---|---|---|
| **Meyerding** | 將下位椎上終板分成四等分，上位椎後緣落在第幾等分即為 I–IV 級；V 級為完全滑脫 | 下位椎上終板 | 【二手】Hebelka & Brisby，Wheeless' Textbook（網頁，無年份）；Xu 2025 Diagnostics〔DOI 10.3390/diagnostics15162015〕、Zhang 2023〔DOI 10.3389/fbioe.2023.1194009〕的方法段亦如此轉述（【全文轉述】）。原書未讀 | 分級本身是目視，以終板為尺；上位椎「後緣」是哪一點／哪條線文獻未規定 |
| **Taillard %** | 兩條後緣線（下位椎後壁與上位椎後壁）之間的距離 | L5（或上位椎）前後徑 | 【二手】轉引自 Wheeless（Taillard 較可重複，多數作者偏好）與 Glavas 2009（modified Taillard：兩條通過 S1、L5 後緣的切線）〔DOI 10.1007/s00586-008-0818-3；PMC2899337，【全文轉述】〕。Taillard 原文未讀 | 用「後壁線」而非單一角點；兩壁不平行（節段有楔角）時，量在哪個高度會改變數值——文獻未討論 |
| **Dupuis 1985** | 以下位椎後緣線 L 與其平行線 R 之間的垂直距離為 translation（R 通過上位椎後緣）；另以兩條後緣線夾角為 rotation | 上位椎寬 W（用來抵銷放大率） | 【全文轉述】Cabraja 2012〔DOI 10.1007/s00586-011-1870-y，PMID 21670945〕對 Dupuis 的描述；Dupuis 原文（Spine 1985）**未讀**。R 線究竟穿過上位椎哪一點，Cabraja 的轉述沒寫清楚，未查到 | 同 Taillard：隨後壁線取法而變 |
| **Boden & Wiesel 1990** | 以相對位置的變化（flexion→extension）定義「動態」位移，不是靜態位移 | 椎體寬 | 【摘要】PMID 2402698〔DOI 10.1097/00007632-199006000-00026〕。PubMed 註明有勘誤（Spine 1991;16(7):855），勘誤內容未讀 | 以變化量取代絕對值，可抵銷與姿勢無關的固定偏移（含固定的楔角效應）【推論】 |
| **Frobin／Brinckmann DCRA（Distortion Compensated Roentgen Analysis）** | 由椎體輪廓計算地標，位移以「平均椎體深度」為單位；補償中心投影變形、離心、軸向旋轉與側傾，不受放大率影響 | 平均椎體深度（無因次） | 【摘要】Frobin 1997 Clin Biomech 12 Suppl 1:S1-63〔PMID 11430783，DOI 10.1016/s0268-0033(96)00067-8〕；Frobin 1996 Clin Biomech 11:457-65〔PMID 11415660，DOI 10.1016/s0268-0033(96)00039-3〕 | 設計目標就是排除旋轉／傾斜／變形造成的誤差；正常資料庫排除了已有 listhesis 的節段。**逐節段的常模數字摘要沒有給，未查到** |
| **QMA（Quantitative Motion Analysis）** | 電腦輔助、以影像配準量測節段間 rotation／translation／COR；translation 以 mm 與「% endplate width」呈現 | 終板寬 | 【摘要】Staub 2015〔PMID 26296193，DOI 10.3171/2015.3.SPINE14898〕；Pearson 2011〔PMID 21217439，DOI 10.1097/BRS.0b013e3181e11c13〕。QMA 的地標定義（用哪些角點）**未查到** | 配準法，不靠單一角點 |
| **Posner／White & Panjabi（腰椎）** | flexion–extension 片的 sagittal translation | mm 或 % 椎體寬 | Posner 1982 PMID 7135070〔DOI 10.1097/00007632-198207000-00008〕**無摘要，原文未讀**。「>4.5 mm 或 15%」僅在二手文章看到，且我讀到的那張表（Alp 等，BMC Infect Dis 2006〔DOI 10.1186/1471-2334-6-72〕Table 1）沒有標明出處，所以**無法確認出自 White & Panjabi 或 Posner** | — |
| **Morgan & King、Bernhardt、Wiltse–Winter 的量法細節** | **未查到** | — | 本次沒有取得這些方法的描述 | — |
| **「posterior vertebral line／George's line」曲線法** | **未查到**可引用的量化來源。PubMed 與網路搜尋都沒有找到以多節後緣點擬合曲線、再看偏離量的腰椎研究 | — | — | — |
| **Xu 2025 的角點法（DL）** | 由分割結果的凸包／外接矩形求每節椎體前後角點；摘要型轉述未說明位移如何由角點算出 | — | 【全文轉述】Xu C 等，Diagnostics 2025;15(16):2015〔DOI 10.3390/diagnostics15162015〕 | — |

### 1-B：與本工具最相關的三件事

1. **Yuan 2024（Frontiers，【全文轉述】）用的是「後緣線」而非角點：**延長上位椎與下位椎的後緣線，兩線之間的距離為 N；M 為下位椎上終板前後緣的距離；slip% ＝ N/M×100%。僅量 L4–L5 與 L5–S1。與外科醫師平均值比，ICC 0.92（L4–L5）、0.90（L5–S1），MAE 1.95 與 2.93 個百分點，RMSE 2.52 與 3.70 個百分點。作者沒有給診斷門檻。Yuan S 等，Front Bioeng Biotechnol 2024;12:1404058，DOI [10.3389/fbioe.2024.1404058](https://doi.org/10.3389/fbioe.2024.1404058)，PMID 39011157，PMC11246908。
2. **McCarty 2009（兒童 L5–S1）：**分子用「兩條後緣線之間的距離」（線法）比「通過 L5 下後角的平行線」（角點法）可重複性高；分母用上終板長度最高。線法／上終板（A/D）ICC 0.87（intra）與 0.85（inter），B/C 與 B/D 的 inter ICC 只有 0.59。McCarty ME 等，J Pediatr Orthop 2009;29(7):755-9，DOI [10.1097/BPO.0b013e3181b76a2c](https://doi.org/10.1097/BPO.0b013e3181b76a2c)，PMID 20104158（【摘要】）。**限制：兒童、L5–S1、高度滑脫為主。**
3. **Trinh 2022（台北醫學大學附設醫院，【全文轉述】）：**P-grade ＝ 滑脫距離 ÷ 上位椎寬，以下位椎上終板為基準線，把上位椎的後角投影到該線上量距離，與本工具的做法相近。706 張腰椎 X 光，闊值 K1=10（單位未說清）；內文另提 20% 與 K1 不一致，作者未解釋。Trinh GM 等，J Clin Med 2022;11(18):5450，DOI [10.3390/jcm11185450](https://doi.org/10.3390/jcm11185450)，PMC9501139。**該文沒有評估觀察者間差異。**

### 1-C：有沒有「前滑 vs 後滑該用哪條基準線」的指引？

- **未查到。** Wheeless 該章也說沒有給後滑獨立的量法（【二手】）。Hey 2023、He 2014 的後滑定義都只是「同一標準的反方向」（見第二節）。

---

## 二、靜態（neutral／站立）側照的門檻

### 表 2-A：大型研究與臨床研究的操作型定義

| 研究 | 族群／n | 門檻 | 分母／量法 | 影像姿勢 | 結果 | 取得程度與出處 |
|---|---|---|---|---|---|---|
| **He 2014（MrOS／MsOS 香港，Wáng 為共同作者）** | ≥65 歲華人 3,990 人 | 前滑或後滑 **≥5%**（相對下位椎）；分級 I 5–<25%、II 26–50%（原文留下 25% 的縫隙） | 未指定基準線；兩位肌肉骨骼放射科醫師共識讀片 | **左側臥**側照 | 男 19.1%、女 25.0% 至少一節；前滑男 283、女 459 人；後滑男 85、女 34 人。後滑最常在 L3/4，前滑最常在 L4/5。**未報告 kappa**；重測 100 張，有無滑脫一致率 100% | 摘要＋【全文轉述】Eur Radiol 2014;24(2):441-8，DOI [10.1007/s00330-013-3041-5](https://doi.org/10.1007/s00330-013-3041-5)，PMID 24126641，PMC3913732 |
| **Wáng 2016（同族群 4 年追蹤）** | 3,065 人 | Meyerding 分級（細節摘要未寫） | — | — | 4 年進展：男 13.0%、女 16.5%；新發：男 12.4%、女 12.7% | 【摘要】Spine 2016;41(13):1096-103，DOI [10.1097/BRS.0000000000001507](https://doi.org/10.1097/BRS.0000000000001507)，PMID 26890951 |
| **Denard 2010（MrOS 美國）** | 男 ≥65 歲，隨機 300 人（295 可用） | 前滑 **≥5%**；進展＝滑脫量再增 5% | 未指定 | 側照 | 盛行 31%；滑脫量 5–28%，幾乎全為 Meyerding I；96% 為單節 | 【摘要】Spine 2010;35(10):1072-8，DOI [10.1097/BRS.0b013e3181bd9e19](https://doi.org/10.1097/BRS.0b013e3181bd9e19)，PMID 20393398；同批資料 Spine J 2010;10(10):865-73，DOI [10.1016/j.spinee.2010.07.004](https://doi.org/10.1016/j.spinee.2010.07.004)，PMID 20869000 |
| **Vogt 1998（SOF，白人女性）** | ≥65 歲 788 人 | 前滑或後滑 **≥3 mm**（L3-4、L4-5、L5-S1） | mm（片子數位化） | 側照 | 前滑 29%、後滑 14%；僅 L3-L4 後滑與背痛相關 | 【摘要】Spine 1998;23(23):2640-7，DOI [10.1097/00007632-199812010-00020](https://doi.org/10.1097/00007632-199812010-00020)，PMID 9854764 |
| **Vogt 2003（SOF，非裔女性）** | ≥65 歲 470 人 | **≥3 mm** | mm | 側照 | 前滑 58.3%、後滑 4% | 【摘要】Spine J 2003;3(4):255-61，DOI [10.1016/s1529-9430(03)00024-x](https://doi.org/10.1016/s1529-9430(03)00024-x)，PMID 14589183 |
| **Mihara 2019（日本）** | 志願者 >50 歲 639 人（平均 73 歲） | 後滑 **≥3 mm** | mm | 站立全脊椎 | **41% 有後滑**；與脊椎後凸、LL 小有關；L4-5 以下的後滑 ODI 較差 | 【摘要】Spine Deform 2019;7(4):602-9，DOI [10.1016/j.jspd.2018.11.013](https://doi.org/10.1016/j.jspd.2018.11.013)，PMID 31202378 |
| **Hey 2023（新加坡，EOS 站立）** | 256 人、2,304 個椎間盤 | 平移 **≥3 mm**；後滑同標準；Meyerding 分級 | mm；兩位外科醫師（無 ICC／kappa） | 站立 EOS | 前滑 25.9%（L4/5 最多 16.3%）、後滑 17.1%（L3/4 最多 6.8%）；多為 I 級 | 【摘要】＋【全文轉述】Global Spine J 2024;14(4):1137-47，DOI [10.1177/21925682221134044](https://doi.org/10.1177/21925682221134044)，PMID 36749604，PMC11289555。全文未寫基準線 |
| **SPORT（美國，L5-S1 椎間盤突出）** | 125 人 | 後滑 **≥8%** | % | **MRI**（不是 X 光），僅 L5-S1 | 後滑 23.2% | 【摘要】Shen 2007 Spine J 7(4):406-13，DOI [10.1016/j.spinee.2006.08.011](https://doi.org/10.1016/j.spinee.2006.08.011)，PMID 17630138；Kang 2013 Spine J 13(4):367-72，DOI [10.1016/j.spinee.2012.10.017](https://doi.org/10.1016/j.spinee.2012.10.017)，PMID 23201024 |
| **Iguchi 2002（日本，門診）** | 3,259 人 | 定義細節摘要未寫 | — | — | 退化性滑脫 8.7%；單節 132 人中前滑 93、後滑 39；後滑最常在 L2，兩性相等；前滑與後滑成因不同 | 【摘要】J Spinal Disord Tech 2002;15(2):93-9，DOI [10.1097/00024720-200204000-00001](https://doi.org/10.1097/00024720-200204000-00001)，PMID 11927816 |
| **He D 2021（北京社區，CT 定位像）** | 50–64 歲 4,548 人 | 摘要未寫定義 | — | CT 側位定位像 | 盛行 17.26%；**後滑占滑脫節段 61.5%（521/847）**，多於前滑 | 【摘要】Orthop Surg 2021;13(1):202-6，DOI [10.1111/os.12871](https://doi.org/10.1111/os.12871)，PMID 33438343 |
| **Jacobsen 2007（Copenhagen OA Study）** | 4,151 人 | 摘要未寫定義 | — | — | 滑脫 男 2.7%、女 8.4% | 【摘要】Spine 2007;32(1):120-5，DOI [10.1097/01.brs.0000250979.12398.96](https://doi.org/10.1097/01.brs.0000250979.12398.96)，PMID 17202902。**定義未查到** |
| **Kalichman（Framingham CT）** | — | **未查到**其後滑／前滑定義。我讀到的 2011 Spine J 論文〔PMC3686271〕對退化性滑脫沒有給量法，也沒有提 retrolisthesis | — | — | — | 【全文轉述】僅確認 kappa 0.75–1.00 |

### 2-B：由上表歸納的觀察

- **三個門檻家族**：**≥5%**（He、Denard，皆未指定基準線）、**≥3 mm**（Vogt、Mihara、Hey）、**≥8%**（SPORT 後滑；Boden 的動態 8%，見第四節）。三者無法互相取代，因為分母與姿勢不同。
- **3 mm 在老年人中並不罕見**：Mihara 的志願者有 41% 後滑；Vogt 白人女性後滑 14%、前滑 29%。【推論】這些數字顯示 ≥3 mm 的後滑在高齡族群很常見，不能直接當成「有症狀」的證據。後滑與症狀的關係在文獻中不一致：Vogt 1998 只有 L3-L4 後滑與背痛有關；Denard 2010 的前滑與神經症狀有關但與背痛無關。
- **前滑與後滑的流行病學並不對稱**：He 2014 男性後滑較常見；He D 2021 以 CT 定位像為主的族群中後滑占多數；Vogt 2003 後滑只有 4%。各研究的定義、姿勢與年齡不同，不宜直接合併。
- **正常人的靜態偏移，逐節段的數字：未查到。** Frobin 1997 有正常資料庫但摘要沒有數字（只說位移隨年齡「增加得很少」）。Boden 1990（摘要）：40 位正常志願者，有 42% 至少一節在 flexion **或** extension 單張片上靜態位移 >3.0 mm（**不是 neutral**），但動態位移 >3.0 mm 的只有 5%。
- **Hey 2023 的 EOS 研究與兩篇 SPORT／MRI 研究量法都沒有寫基準線**，所以「5%」「3 mm」「8%」都是在「讀片者目視決定基準線」的前提下得到的，與本工具「角點投影公式」之間沒有驗證過的對應。**【推論】**

---

## 三、量測誤差與可重複性（門檻應高於雜訊）

| 研究 | 內容 | 數字 | 取得程度與出處 |
|---|---|---|---|
| **Danielson 1988（屍體標本）** | 三個 L5-S1 人工滑脫標本，傾斜／旋轉擺位，6 位放射科醫師，改良 Boxall 量法 | 觀察者內、觀察者間與擺位造成的誤差**各約 15%**（作者結論「highly unreliable」） | 【摘要】Acta Radiol 1988;29(3):345-51，PMID 2968107（無 DOI）。限制：標本、L5-S1、高度滑脫 |
| **Cabraja 2012（症狀性滑脫）** | 兩位檢查者獨立量 | 觀察者間誤差：translation **1.4 mm**、rotation 2.6° | 【全文轉述】DOI 10.1007/s00586-011-1870-y，PMID 21670945 |
| **Timon 2005（兒童 L5-S1，8 種 grading 工具）** | 4 位評估者，30 張 | slip%、Meyerding 級、sacral inclination 的觀察者間相關 >0.75（excellent） | 【摘要】Clin Orthop Relat Res 2005;(434):157-62，DOI [10.1097/01.blo.0000154205.10944.72](https://doi.org/10.1097/01.blo.0000154205.10944.72)，PMID 15864046 |
| **Pearson 2011（flexion–extension）** | 3 位醫師「數位化手動」vs 3 位用 QMA，各 30 組 | AP translation ICC：手動 intra 0.557／inter **0.151**；QMA intra 0.959／inter 0.862 | 【摘要】PMID 21217439 |
| **Breen 2016（quantitative fluoroscopy）** | 20 位志願者 | translation 觀察者內／間重複性 **SEM ≤1.1 mm** | 【摘要】Med Eng Phys 2016;38(7):607-14，DOI [10.1016/j.medengphy.2016.03.009](https://doi.org/10.1016/j.medengphy.2016.03.009)，PMID 27129784 |
| **Frobin 1996（距離補償法）** | 標本與重複量測 | 位移誤差 **1.2–2.4% 椎體深度**（L5/S1 最大）；觀察者間 SD 約為量測誤差 ×√2 | 【摘要】PMID 11415660 |
| **Frobin 1997** | 位移誤差 0.015 個椎體深度（35 mm 椎體約 0.5 mm） | 同上 | 【摘要】PMID 11430783 |
| **Yuan 2024（DL 角點／後緣線）** | 與三位外科醫師平均值比 | 差距 MAE 1.95–2.93、RMSE 2.52–3.70 個百分點（見 1-B） | 【全文轉述】PMID 39011157 |
| **Wheeless 章節（二手）** | 「進展 ≥20% 才算相關，因為量測誤差可達 15%」；擺位、放大、傾斜／旋轉造成 10–15% 變異 | — | 【二手】該章原始出處在網頁上未標清，此數字可能就是 Danielson 1988，**未能確認** |

【推論】綜合：手動量測的觀察者間誤差大約 1–1.5 mm（Cabraja、Breen），在 30–37 mm 的終板上就是 **約 3–5 個百分點**；演算法與醫師之間的差距也在 2–4 個百分點。**因此 5% 的門檻與雜訊同一量級，在單張靜態片上不具備可靠的分辨力**，8%（約 3 mm）也只是剛超出雜訊。手動 AP translation 的觀察者間 ICC 低至 0.151（Pearson）更說明了這一點，但那是 flexion–extension、手動數位化，不能直接套用到本工具。
**本次未查到** slip% 在站立側照上的 SEM／MDC 已發表值。

---

## 四、動態（flexion–extension）平移門檻（簡要）

| 門檻 | 來源與取得程度 | 備註 |
|---|---|---|
| **<3.0 mm 動態 AP 平移（<8% 椎體寬）為正常** | Boden & Wiesel 1990，【摘要】PMID 2402698 | 40 位志願者；動態平移 >3 mm 只有 5%，靜態 >3 mm 有 42% |
| **>4 mm 或 >8%（L1–5）；L5–S1 ≥6%（Cabraja 方法段）；rotation ≥10°（L1–5）／≥2°（L5–S1）** | Cabraja 2012 轉述，【全文轉述】PMID 21670945 | Dupuis 定義；Dupuis 原文未讀 |
| **>8% 平移或 >12° 角度（abnormal motion）** | Wood 1994，【摘要】Spine 1994;19(15):1697-703，DOI [10.1097/00007632-199408000-00008](https://doi.org/10.1097/00007632-199408000-00008)，PMID 7973963 | 50 位滑脫病人；側臥比站立更易顯示 |
| **>4 mm 或 >10°（QMA 研究中的「instability」定義）** | Pearson 2011，【摘要】PMID 21217439 | 該研究的操作型定義，非原創 |
| **>4.5 mm 或 >15% 椎體寬；rotation >15°（二手）** | 僅見二手網頁，標為 White & Panjabi，**我無法在自己讀到的來源確認**（Alp 表格未標出處） | 標【二手，出處未確認】 |
| **≥3 mm 差異視為「額外活動」** | Kashigar 2021，【摘要】Spine 2021;46(7):E458-62，DOI [10.1097/BRS.0000000000003809](https://doi.org/10.1097/BRS.0000000000003809)，PMID 33181769 | 191 位 I 級退化性滑脫，僅 16% 的 flexion–extension 提供新資訊 |
| **正常無症狀者的 AP 平移上限（95% CI 上限）：2.1 mm（6.2% 終板寬）～4.6 mm（13.3% 終板寬），依節段而異** | Staub 2015（QMA、坐姿），【摘要】PMID 26296193 | 658 個無症狀、未退化的節段；逐節段數字摘要未給 |
| **Wáng 2016／Cabraja：% 比 mm 更能抵銷放大率** | Cabraja【全文轉述】 | 但 Cabraja 也指出兩者結果有落差（見第六節） |

**說明**：本工具只有單張靜態片，**不能**套用上表的動態門檻；表列用於說明「動態門檻（3–4 mm、8%）本來就高於靜態 5% 的口徑」。

---

## 五、自動／深度學習的角點式滑脫偵測

| 研究 | 幾何定義 | 門檻 | 評估 | 取得程度與出處 |
|---|---|---|---|---|
| **Yuan 2024**（北京朝陽醫院，Frontiers） | 兩條後緣線的距離 N，除以下位椎上終板前後距離 M；僅 L4–L5、L5–S1 | **未給**診斷門檻 | ICC 0.90–0.92；MAE 1.95–2.93 個百分點；992 張訓練（偏小） | 【全文轉述】DOI 10.3389/fbioe.2024.1404058 |
| **Ma 2026**（同團隊，Neurospine） | 標註 T11–L5（側位含 S1）的椎體角點；另以 YOLOv8 偵測 spondylolisthesis；規則整合分割與偵測 | 摘要未寫 | 3 mm 內正確關鍵點 95.7–98.6%；5,964 人，外部 BUU-Spine 600 人；報告 93.4% 臨床可接受 | 【摘要】Neurospine 2026;23(2):393-403，DOI [10.14245/ns.2551672.836](https://doi.org/10.14245/ns.2551672.836)，PMID 42097752。全文未讀 |
| **Xu 2025**（北京同仁／海淀，Diagnostics） | 分割 L1–L5、S，用凸包與外接矩形求前後角點；Meyerding 分級（I ≤25%、II >25–50%、III >50–75%、IV >75%），I 級以上即算滑脫 | Meyerding 25% 級距 | F1 0.92／0.91（內／外部），分級準確率 96.1%／94.4%；作者報的觀察者間 kappa 僅 0.02，卻稱「substantial」，自相矛盾 | 【全文轉述】DOI 10.3390/diagnostics15162015。**位移如何由角點算出，轉述沒有說明** |
| **Zhang 2023**（Frontiers） | 人工圈出後緣區域，Faster R-CNN 偵測；Meyerding 以四等分為基準 | 未給 % 或 mm 門檻 | 1,596 張；F1 0.935；加 AI 後醫師 F1 0.91→0.974 | 【全文轉述】DOI 10.3389/fbioe.2023.1194009 |
| **Trinh 2022**（台北醫學大學附設醫院，J Clin Med） | P-grade＝滑脫距離÷上位椎寬；基準線＝下位椎上終板；另有分段斜率偵測（PSD）與動態位移（flexion/extension） | K1=10（P-grade）；內文另有「20%」，**內部不一致** | 706 張；P-grade 加 PSD 準確率 88.83%，敏感度 91.24%、特異度 83.33%；作者承認沒評估觀察者間差異 | 【全文轉述】DOI 10.3390/jcm11185450 |

【推論】本工具的做法（角點投影到下位椎上終板）與 Trinh 的 P-grade 最接近；Yuan 的後緣線法與 Taillard／McCarty 的線法同族。**沒有任何一篇 DL 論文以臨床結果驗證其角點門檻**；唯一明確給出「資料擬合門檻」的是 Trinh，但單位與內文矛盾。

---

## 六、頸椎（簡要）

頸椎與靜態／動態門檻的完整查證已在 [2026-12-13-cervical-thresholds.md](2026-12-13-cervical-thresholds.md)，以下只列與本題直接相關者（**以下取得程度均沿用該檔，本次未重新檢索原文**，除非另標）：

- **靜態**：Park 2019 以 neutral 站立側照平移 >2 mm 定義頸椎滑脫（PMID 29952882，DOI 10.1097/BRS.0000000000002764，【摘要】）；Kawasaki 2007 分級 <2.0／2.0–3.4／≥3.5 mm，但量在 flexion 或 extension 的最大水平位移（PMID 17530371，DOI 10.1007/s00776-007-1122-5，【摘要】）。
- **動態**：White 1975 以單張 resting／flexion／extension 上 >3.5 mm 水平位移或 >11° 旋轉差為「不穩定或瀕臨不穩定」（PMID 1132209，DOI 10.1097/00003086-197506000-00011，【摘要】）。
- **Jiang 2011 系統回顧**：頸椎滑脫研究都用 mm，沒有以椎體寬 % 的門檻（PMID 21264670，DOI 10.1007/s00264-010-1203-5，【全文轉述】，轉引自 12-13 檔）。
- **本次新增**：Kopacz 1999 對 174 位非頸椎問題的病人，以 >2 mm 前滑計，盛行率 5.2%（9 人，範圍 2–4 mm），**後滑 0 人**，且 9 人皆無頸痛（PMID 10418863，Orthopedics 1999;22(7):677-9，【摘要】；無 DOI）。
- **頸椎無 % 門檻出處**：12-13 檔也標「20%」未查到。頸椎椎體前後徑的引用值本次未查到，因此頸椎 2 mm 對應幾 % **無法在本檔以文獻數字換算**。

---

## 七、結論與建議

### 7-1 文獻直接支持的事

1. **沒有一份文獻規範「從四個角點計算滑脫%」的標準公式。** 流行病學的 5%（He 2014、Denard）、3 mm（Vogt、Mihara、Hey）與 8%（SPORT 後滑）都是讀片者以目視決定基準線，沒有寫明是角點或後壁線。
2. **以「後壁線」建構基準線的做法有可重複性的支持**（McCarty 2009：線法優於穿過 L5 下後角的平行線；Yuan 2024、Taillard、Dupuis 同族），但證據來自兒童 L5–S1 或單一 DL 研究。
3. **雜訊量級**：手動量測的觀察者間誤差約 1.4 mm（Cabraja）或 1.2–2.4% 椎體深度（Frobin，距離補償法），演算法與醫師差距 2–4 個百分點（Yuan）；Danielson 的標本研究誤差更大（各約 15%，但為高度滑脫、標本）。
4. **後滑在高齡族群很常見**：Mihara 志願者 41%（≥3 mm）；Vogt 白人女性 14%（≥3 mm）；He 2014 男性 85 人有後滑。
5. **終板寬度的 mm↔% 換算**（供轉換用）見 7-3。

### 7-2 關於「前凸造成系統性偏移」的假說

- **文獻狀況：未查到**任何直接檢驗「節段前凸／椎間盤楔角造成角點式滑脫%系統性偏移」的研究。Hey 2022（PMID 34785359）、Mihara 2019、Jacobsen 2007 談的是**前凸與疾病的關聯**，不是量測偏差；Staub 2015 的「translation per degree of rotation」最接近間接證據，但那是動態、坐姿、上限值。Frobin 1996 的摘要指出「手動作法在對椎體輪廓作切線時就有誤差」，並說明他們的地標演算法可減少主觀誤差，但沒有講楔角。

**【推論】幾何推導（非文獻結論）**：令 h＝兩後角之間的距離（後緣椎間盤高度），θ＝上位椎後壁與下位椎上終板法線的夾角（約等於節段楔角）。若節段是以接近椎間盤中心的軸旋轉，上位椎下後角相對下位椎上後角的「平行終板方向位移」約為 h·sinθ。以終板寬 32 mm 估算：

| h（後緣椎間盤高度） | θ=5° | θ=10° | θ=15° |
|---|---|---|---|
| 4 mm | 約 1.1% | 約 2.2% | 約 3.2% |
| 6 mm | 約 1.6% | 約 3.3% | 約 4.9% |
| 8 mm | 約 2.2% | 約 4.3% | 約 6.5% |

- 上表是**上限估計**，實際大小取決於旋轉中心位置；**方向（偏向前滑還是後滑）也取決於旋轉中心，本檔不斷言**。h 與 θ 的範圍是假設值，**本次沒有查到可引用的逐節段後緣椎間盤高度**；總腰椎前凸的正常值只在搜尋結果摘要看到（L1–L5 約 45.5°、L4–S1 約 34.2°，【二手】，出處在 7-3 之外未逐篇核對），不足以換算逐節段 θ。
- 結論：在 L4–5、L5–S1 這些 θ 大、h 也大的節段，偏移**可能達數個百分點**，量級與 5% 門檻相當；這與醫師的感覺相符，但**仍是推論，需要用自己的資料驗證**。
- **前提提醒**：本工具已把位移投影到下位椎上終板方向，所以**整體前凸造成的傾斜已被消除**；殘留的只是節段楔角與椎體形狀（例如 L5 後緣楔形、梯形椎）。純以 X 軸（影像水平軸）量測才會被整體傾斜影響。

### 7-3 mm ↔ % 換算假設

| 來源 | 換算 | 取得程度 |
|---|---|---|
| Boden 1990 | 3.0 mm ≈ 8% 椎體寬 → 隱含寬度約 37.5 mm（含放大率） | 【摘要】PMID 2402698 |
| Staub 2015（QMA） | 2.1 mm ↔ 6.2%；4.6 mm ↔ 13.3% → 隱含終板寬約 34 mm | 【摘要】PMID 26296193（由數字反推，【推論】） |
| Frobin 1997 | 以 35 mm 椎體為例 | 【摘要】PMID 11430783 |
| 頭側 L1 終板 AP 深度 | 約 30–31 mm（上終板 30.4 ± 3.1、下終板 31.3 ± 3.0 mm）；Springer 統合分析下終板約 32 mm；L1→L5 逐漸增加 | 【二手】只看到搜尋結果摘要；Thieme 網頁被機器人驗證擋下，Springer 原文未開。DOI 10.1055/s-0044-1796668；10.1007/s00276-024-03509-4 |
| Cabraja 2012 | 4 mm ↔ 8% → 隱含寬度約 50 mm，**與上列不一致**（不同定義、放大率與人群） | 【全文轉述】PMID 21670945 |

【推論】採用**終板寬 32–38 mm** 作為估計範圍：1 mm ≈ 2.6–3.1%；2 mm ≈ 5.3–6.3%；3 mm ≈ 7.9–9.4%（台灣成人實測寬度本次未查到；影像放大 10–15% 會使 mm 變大，比例則不變）。

### 7-4 對本工具的建議選項（**以下為本檔自己的推論，文獻沒有給出此題的答案**）

**門檻方面**

- **選項 A：不改公式，只調高門檻。** 腰椎前滑／後滑 ≥8%（約 3 mm，與 Vogt、Mihara、Hey、Boden、SPORT 後滑 8% 相容）才報「anterolisthesis／retrolisthesis」；**5–8% 只寫「minimal translation, within measurement error」，不放進 impression**。理由：5% 與雜訊（約 3–5 個百分點）同量級，且與前凸偏移上限（至多數個百分點）同量級。
- **選項 B：維持 5% 以與香港 MrOS／MsOS 的流行病學口徑相容，但後滑加標註**。缺點：5% 在本工具的角點公式下並不等於 He 2014 的 5%（讀片者目視），兩者沒有驗證過的對應。
- 後滑措辭 mild ≤25%：He 2014 的 Meyerding 級距只描述前滑，沒有後滑專用級距；後滑的分級來源**未查到**。
- 頸椎：維持 ≥10% 或改以 mm 為主；**頸椎沒有文獻支持的 % 門檻**，也沒有頸椎椎體寬度的引用值，建議 mm（有像素間距時，2 mm）為主，% 為輔且標明為自訂。

**基準線方面**

- **選項 1（建議先做）：用「自己的正常病例」做經驗性校準。**【推論】對專案已標註的無滑脫病例，逐節段算出角點式 slip%，並與節段角、椎間盤高度、節段別做迴歸；若殘差有明顯的角度相依性，就用迴歸或 h·sinθ 項扣除，門檻改設在殘差的 95／97.5 百分位。這需要的只是現有資料，不需要新標註；**文獻沒有逐節段的靜態正常值可以直接借用**（Frobin 1997 有但摘要無數字）。
- **選項 2：後壁線法（Taillard／Dupuis 族）。**用每節椎體的兩個後角建一條後壁線，量上位椎與下位椎兩線在**椎間盤中線高度**的間距（把兩條線各自延伸到盤中點）。這是為了在「繞盤中心旋轉、無平移」時讓偏移為零，屬於【推論】；文獻只支持「用後壁線」，**不支持「在盤中線高度評估」這一步**。
- **選項 3：多節後緣曲線（醫師建議的做法）。**用整串椎體的後緣點（例如各椎後上角與後下角中點）擬合平滑曲線（二次式或樣條），看每一節偏離曲線的量。優點：可吸收整段前凸；缺點：至少需 4 節以上才穩定、單點標註誤差會牽動鄰近節段、曲線會把「多節同時滑脫」吃掉，且 S1 沒有後下角可用，**本次沒有找到任何量化文獻或正常值**（George's line 同樣未查到可引用來源）。屬於實驗性選項，需要選項 1 的資料先驗證。
- **無論選哪個，都建議保留**：單張靜態片的結果標明「單張靜態片，不能判斷動態不穩定」；有 flexion／extension 兩張時，改以動態位移（Boden：<3 mm 或 <8% 為正常）判斷。

---

## 八、未能驗證／未查到的項目

- 原書與原文均未讀：White & Panjabi 原書與腰椎 4.5 mm／15% 出處、Posner 1982（PubMed 無摘要）、Meyerding 1932、Taillard 1954、Dupuis 1985（只讀到 Cabraja 的轉述）、Morgan & King 1957、Wiltse & Winter 1983（PubMed 無摘要）、Boden & Wiesel 1990 之勘誤內容。
- 未查到：Bernhardt 與 Morgan & King 的量法；「posterior vertebral line／George's line」曲線法的量化來源；QMA 的角點定義；前滑與後滑應採哪條基準線的指引；站立側照 slip% 的 SEM／MDC；逐節段的無症狀者靜態位移常模（Frobin 1997 摘要無數字，全文未讀）；逐節段後緣椎間盤高度與節段楔角的引用值；Jacobsen 2007、Kalichman（Framingham）、Iguchi 2002 的 listhesis 操作型定義；台灣成人腰椎終板 AP 深度；頸椎椎體 AP 深度與頸椎 % 門檻；Ma 2026 全文。
- 取得程度受限：Hey 2023、He 2014 的量法細節來自 WebFetch 轉述；Wheeless 章節為二手網頁；終板深度為搜尋結果摘要（Thieme 被機器人驗證擋下，依規則未繞過）。
- 內部矛盾（並列，不擇一）：He 2014 的 Meyerding 級距有 25% 缺口；Xu 2025 的 kappa 0.02 卻稱 substantial；Cabraja 的 8% 與 6%（L5–S1）；Cabraja 4 mm↔8% 與 Boden 3 mm↔8%；Trinh 的 K1=10 與 20%。

---

## 九、參考來源清單

資料庫標示：P＝PubMed 摘要；F＝PMC／網頁全文（WebFetch 轉述）；S＝二手。

1. Boden SD, Wiesel SW. Lumbosacral segmental motion in normal individuals. Spine 1990;15(6):571-6. DOI [10.1097/00007632-199006000-00026](https://doi.org/10.1097/00007632-199006000-00026)，PMID 2402698。（P）
2. Posner I, White AA, Edwards WT, Hayes WC. A biomechanical analysis of the clinical stability of the lumbar and lumbosacral spine. Spine 1982;7(4):374-89. DOI [10.1097/00007632-198207000-00008](https://doi.org/10.1097/00007632-198207000-00008)，PMID 7135070。（無摘要，未讀）
3. Wiltse LL, Winter RB. Terminology and measurement of spondylolisthesis. J Bone Joint Surg Am 1983;65(6):768-72. PMID 6863359。（無摘要，未讀）
4. He LC, Wang YX, Gong JS, et al. Prevalence and risk factors of lumbar spondylolisthesis in elderly Chinese men and women. Eur Radiol 2014;24(2):441-8. DOI [10.1007/s00330-013-3041-5](https://doi.org/10.1007/s00330-013-3041-5)，PMID 24126641，PMC3913732。（P＋F）
5. Wáng YXJ, Deng M, Griffith JF, et al. Lumbar spondylolisthesis progression and de novo spondylolisthesis in elderly Chinese men and women: a year-4 follow-up study. Spine 2016;41(13):1096-103. DOI [10.1097/BRS.0000000000001507](https://doi.org/10.1097/BRS.0000000000001507)，PMID 26890951。（P）
6. Wang YXJ, Káplár Z, Deng M, Leung JCS. Lumbar degenerative spondylolisthesis epidemiology: a systematic review with a focus on gender-specific and age-specific prevalence. J Orthop Translat 2017;11:39-52. DOI [10.1016/j.jot.2016.11.001](https://doi.org/10.1016/j.jot.2016.11.001)，PMID 29662768，PMC5866399。（P；摘要：華人與白人盛行率比較，未列量法）
7. Denard PJ, Holton KF, Miller J, et al. Lumbar spondylolisthesis among elderly men: prevalence, correlates, and progression. Spine 2010;35(10):1072-8. DOI [10.1097/BRS.0b013e3181bd9e19](https://doi.org/10.1097/BRS.0b013e3181bd9e19)，PMID 20393398。（P）
8. Denard PJ, Holton KF, Miller J, et al. Back pain, neurogenic symptoms, and physical function in relation to spondylolisthesis among elderly men. Spine J 2010;10(10):865-73. DOI [10.1016/j.spinee.2010.07.004](https://doi.org/10.1016/j.spinee.2010.07.004)，PMID 20869000。（P）
9. Vogt MT, Rubin D, Valentin RS, et al. Lumbar olisthesis and lower back symptoms in elderly white women. Spine 1998;23(23):2640-7. DOI [10.1097/00007632-199812010-00020](https://doi.org/10.1097/00007632-199812010-00020)，PMID 9854764。（P）
10. Vogt MT, Rubin DA, Palermo L, et al. Lumbar spine listhesis in older African American women. Spine J 2003;3(4):255-61. DOI [10.1016/s1529-9430(03)00024-x](https://doi.org/10.1016/s1529-9430(03)00024-x)，PMID 14589183。（P）
11. Jacobsen S, Sonne-Holm S, Rovsing H, et al. Degenerative lumbar spondylolisthesis: an epidemiological perspective: the Copenhagen Osteoarthritis Study. Spine 2007;32(1):120-5. DOI [10.1097/01.brs.0000250979.12398.96](https://doi.org/10.1097/01.brs.0000250979.12398.96)，PMID 17202902。（P）
12. Mihara Y, Togawa D, Hasegawa T, et al. Lumbar retrolisthesis compensates spinal kyphosis. Spine Deform 2019;7(4):602-9. DOI [10.1016/j.jspd.2018.11.013](https://doi.org/10.1016/j.jspd.2018.11.013)，PMID 31202378。（P）
13. Hey HWD, Low TL, Soh HL, et al. Prevalence and risk factors of degenerative spondylolisthesis and retrolisthesis in the thoracolumbar and lumbar spine: an EOS study using updated radiographic parameters. Global Spine J 2024;14(4):1137-47. DOI [10.1177/21925682221134044](https://doi.org/10.1177/21925682221134044)，PMID 36749604，PMC11289555。（P＋F）
14. Hey HWD, Lim JCL, Law GW, et al. Understanding the pathophysiology of L5-S1 loss of lordosis and retrolisthesis: an EOS study of lumbopelvic movement between standing and slump sitting postures. World Neurosurg 2022;158:e654-61. DOI [10.1016/j.wneu.2021.11.034](https://doi.org/10.1016/j.wneu.2021.11.034)，PMID 34785359。（P）
15. Shen M, Razi A, Lurie JD, et al. Retrolisthesis and lumbar disc herniation: a preoperative assessment of patient function. Spine J 2007;7(4):406-13. DOI [10.1016/j.spinee.2006.08.011](https://doi.org/10.1016/j.spinee.2006.08.011)，PMID 17630138。（P）
16. Kang KK, Shen MS, Zhao W, et al. Retrolisthesis and lumbar disc herniation: a postoperative assessment of patient function. Spine J 2013;13(4):367-72. DOI [10.1016/j.spinee.2012.10.017](https://doi.org/10.1016/j.spinee.2012.10.017)，PMID 23201024。（P）
17. Iguchi T, Wakami T, Kurihara A, et al. Lumbar multilevel degenerative spondylolisthesis: radiological evaluation and factors related to anterolisthesis and retrolisthesis. J Spinal Disord Tech 2002;15(2):93-9. DOI [10.1097/00024720-200204000-00001](https://doi.org/10.1097/00024720-200204000-00001)，PMID 11927816。（P）
18. He D, Li ZC, Zhang TY, Cheng XG, Tian W. Prevalence of lumbar spondylolisthesis in middle-aged people in Beijing community. Orthop Surg 2021;13(1):202-6. DOI [10.1111/os.12871](https://doi.org/10.1111/os.12871)，PMID 33438343，PMC7862163。（P）
19. Kalichman L, Li L, Hunter D, Been E. Association between CT-evaluated lumbar lordosis and features of spinal degeneration, evaluated in supine position. Spine J 2011;11(4):308-15. PMC3686271。（F；退化性滑脫／後滑定義未提供）
20. Danielson B, Frennered K, Irstam L. Roentgenologic assessment of spondylolisthesis. I. A study of measurement variations. Acta Radiol 1988;29(3):345-51. PMID 2968107。（P）
21. Cabraja M, Mohamed E, Koeppen D, Kroppenstedt S. The analysis of segmental mobility with different lumbar radiographs in symptomatic patients with a spondylolisthesis. Eur Spine J 2012;21(2):256-61. DOI [10.1007/s00586-011-1870-y](https://doi.org/10.1007/s00586-011-1870-y)，PMID 21670945，PMC3265590。（F）
22. McCarty ME, Mehlman CT, Tamai J, et al. Spondylolisthesis: intraobserver and interobserver reliability with regard to the measurement of slip percentage. J Pediatr Orthop 2009;29(7):755-9. DOI [10.1097/BPO.0b013e3181b76a2c](https://doi.org/10.1097/BPO.0b013e3181b76a2c)，PMID 20104158。（P）
23. Timon SJ, Gardner MJ, Wanich T, et al. Not all spondylolisthesis grading instruments are reliable. Clin Orthop Relat Res 2005;(434):157-62. DOI [10.1097/01.blo.0000154205.10944.72](https://doi.org/10.1097/01.blo.0000154205.10944.72)，PMID 15864046。（P）
24. Glavas P, Mac-Thiong JM, Parent S, de Guise JA, Labelle H. Assessment of lumbosacral kyphosis in spondylolisthesis: a computer-assisted reliability study of six measurement techniques. Eur Spine J 2009;18(2). DOI [10.1007/s00586-008-0818-3](https://doi.org/10.1007/s00586-008-0818-3)，PMC2899337。（F；期別頁碼依轉述，未核對）
25. Frobin W, Brinckmann P, Biggemann M, Tillotson M, Burton K. Precision measurement of disc height, vertebral height and sagittal plane displacement from lateral radiographic views of the lumbar spine. Clin Biomech 1997;12(Suppl 1):S1-63. DOI [10.1016/s0268-0033(96)00067-8](https://doi.org/10.1016/s0268-0033(96)00067-8)，PMID 11430783。（P）
26. Frobin W, Brinckmann P, Leivseth G, Biggemann M, Reikerås O. Precision measurement of segmental motion from flexion-extension radiographs of the lumbar spine. Clin Biomech 1996;11(8):457-65. DOI [10.1016/s0268-0033(96)00039-3](https://doi.org/10.1016/s0268-0033(96)00039-3)，PMID 11415660。（P）
27. Hake A, Frobin W, Brinckmann P, Biggemann M. [Sagittal plane rotational and translational motion of lumbar segments with decreased intervertebral disc height]. Rofo 2002;174(8):996-1002. DOI [10.1055/s-2002-32928](https://doi.org/10.1055/s-2002-32928)，PMID 12142977。（P；結論：椎間盤變矮與節段過動或相鄰上位椎後滑無統計關聯）
28. Staub BN, Holman PJ, Reitman CA, Hipp J. Sagittal plane lumbar intervertebral motion during seated flexion-extension radiographs of 658 asymptomatic nondegenerated levels. J Neurosurg Spine 2015;23(6):731-8. DOI [10.3171/2015.3.SPINE14898](https://doi.org/10.3171/2015.3.SPINE14898)，PMID 26296193。（P）
29. Pearson AM, Spratt KF, Genuario J, et al. Precision of lumbar intervertebral measurements: does a computer-assisted technique improve reliability? Spine 2011;36(7):572-80. DOI [10.1097/BRS.0b013e3181e11c13](https://doi.org/10.1097/BRS.0b013e3181e11c13)，PMID 21217439。（P）
30. Breen A, Breen A. Accuracy and repeatability of quantitative fluoroscopy for the measurement of sagittal plane translation and finite centre of rotation in the lumbar spine. Med Eng Phys 2016;38(7):607-14. DOI [10.1016/j.medengphy.2016.03.009](https://doi.org/10.1016/j.medengphy.2016.03.009)，PMID 27129784。（P）
31. Wood KB, Popp CA, Transfeldt EE, Geissele AE. Radiographic evaluation of instability in spondylolisthesis. Spine 1994;19(15):1697-703. DOI [10.1097/00007632-199408000-00008](https://doi.org/10.1097/00007632-199408000-00008)，PMID 7973963。（P）
32. Kashigar A, Laratta JL, Carreon LY, et al. Is there additional value to flexion-extension radiographs for degenerative spondylolisthesis? Spine 2021;46(7):E458-62. DOI [10.1097/BRS.0000000000003809](https://doi.org/10.1097/BRS.0000000000003809)，PMID 33181769。（P）
33. Yuan S, Chen R, Liu X, et al. Artificial intelligence automatic measurement technology of lumbosacral radiographic parameters. Front Bioeng Biotechnol 2024;12:1404058. DOI [10.3389/fbioe.2024.1404058](https://doi.org/10.3389/fbioe.2024.1404058)，PMID 39011157，PMC11246908。（F）
34. Ma Z, Wang A, Liu X, et al. Deep learning-assisted lumbar degeneration evaluation using plain radiographs: development and validation of a novel dual-mechanism architecture. Neurospine 2026;23(2):393-403. DOI [10.14245/ns.2551672.836](https://doi.org/10.14245/ns.2551672.836)，PMID 42097752，PMC13152691。（P）
35. Xu C, Wu Y, Bao B, et al. Deep learning-based diagnosis of lumbar spondylolisthesis using X-ray imaging. Diagnostics 2025;15(16):2015. DOI [10.3390/diagnostics15162015](https://doi.org/10.3390/diagnostics15162015)。（F）
36. Zhang J, Lin H, Wang H, et al. Deep learning system assisted detection and localization of lumbar spondylolisthesis. Front Bioeng Biotechnol 2023. DOI [10.3389/fbioe.2023.1194009](https://doi.org/10.3389/fbioe.2023.1194009)，PMC10394621。（F）
37. Trinh GM, Shao HC, Hsieh KLC, et al. Detection of lumbar spondylolisthesis from X-ray images using deep learning network. J Clin Med 2022;11(18):5450. DOI [10.3390/jcm11185450](https://doi.org/10.3390/jcm11185450)，PMC9501139。（F）
38. Hwang JH, Modi HN, Suh SW, et al. Reliability of lumbar lordosis measurement in patients with spondylolisthesis: a case-control study comparing the Cobb, centroid, and posterior tangent methods. Spine 2010;35(18):1691-700. DOI [10.1097/BRS.0b013e3181c9a75f](https://doi.org/10.1097/BRS.0b013e3181c9a75f)，PMID 20543767。（P；結論：後切線法在節段角度的可重複性較佳；**測的是前凸角，不是滑脫**）
39. Kopacz KJ, Connolly PJ. The prevalence of cervical spondylolisthesis. Orthopedics 1999;22(7):677-9. PMID 10418863。（P）
40. 頸椎項目：沿用 [2026-12-13-cervical-thresholds.md](2026-12-13-cervical-thresholds.md) 的 Park 2019（PMID 29952882）、Kawasaki 2007（PMID 17530371）、White 1975（PMID 1132209）、Jiang 2011（PMID 21264670）。
41. Hebelka H, Brisby H. Radiology and degenerative spondylolisthesis. In: Wheeless' Textbook of Orthopaedics, ISSLS Section 15 Chapter 2（網頁，無年份）。（S，二手）
42. Alp 等. BMC Infect Dis 2006;6:72. DOI [10.1186/1471-2334-6-72](https://doi.org/10.1186/1471-2334-6-72)。（僅作為「4.5 mm／15%」未標出處的例子，F）

---

## 十、本專案實測（2026-12-21）

以醫師標註的角點，比較不同基準線與門檻在本專案影像上的表現。以下只列彙總統計；個別影像與病人資訊不放進本檔。

### 10-1 資料與限制

- **資料**：醫師標註角點，腰椎 96 張 562 節、頸椎 22 張 101 節。
- **沒有滑脫真值**：只能比較各方法的偏差與觸發率，**算不出敏感度、特異度或假陽性率**。標註工具 JSON 內的 `listhesis` 欄位是工具以 X 軸規則自動算出，不是醫師判讀，不能當真值。
- **疑似標註錯誤**：頸椎 3 張、腰椎 1 張出現滑脫值 >50%（頸椎多節連續 >100%），高度懷疑角點語意錯置。下文頸椎的「乾淨樣本」指排除這 3 張後的 19 張 90 節；腰椎沿用全部 96 張 562 節。
- **其他限制**：樣本小（頸椎尤其小：C6/7 14 節、C7/T1 僅 4 節）、標註者單一；部分影像來自公開資料集（NHANES），角點定義可能與醫院影像不同，兩種來源的偏差方向也不完全一致。

### 10-2 方法定義

位移皆除以下位椎上終板寬（正值＝上位椎在前）。

| 代號 | 做法 |
|---|---|
| **A（現行）** | 上位椎下後角相對下位椎上後角的位移，投影到下位椎上終板方向，÷ 下位椎上終板寬 |
| **B** | 同 A，但改投影到「上位椎下終板與下位椎上終板兩方向的角平分線」 |
| **EB** | 前緣（上位椎前下角對下位椎前上角）沿角平分線的位移，同分母 |
| 後壁線法 | 上下位椎各以兩個後角建後壁線，在椎間盤中點沿角平分線量兩線距離；缺後上角或後下角的節段（T12/L1、L5/S1、C2/C3、C7/T1）改用單側延伸，會產生反向偏差 |
| 後緣平滑曲線法 | 以全片後緣角點擬合曲線（二次、三次多項式或平滑樣條），每節取兩個後角相對曲線的殘差差值 |

**後緣曲線法的實務限制**：至少需要 5–6 個後緣點；兩端節段（T12/L1、L5/S1）要外插，結果不穩；平滑樣條會把真正的台階一併吸收，在四法皆 ≥10% 的 44 個明確滑脫節段中，樣條值只剩 B 的約 0.54 倍，**約壓掉一半真滑脫**（三次多項式約保留 93–98%）。因此曲線法只能當輔助，**不採用為判斷依據**。

### 10-3 椎間盤夾角造成的偏差

對相鄰椎體的夾角（椎間盤前開為正）做線性迴歸，腰椎 562 節，斜率為「每 10° 夾角，滑脫值平均改變多少個百分點」（95% 信賴區間以影像為單位 bootstrap）：

| 方法 | 每 10° 夾角的偏差 |
|---|---|
| A（現行） | **−4.5%**（95% CI −6.4 到 −3.0） |
| B（角平分線） | 約 −2.3% |
| 後壁線法 | 約 −1.4% |
| 後緣平滑曲線法 | −0.8 到 +0.8 |

- 夾角越大越偏向後滑；A 與 B 的相關係數為 0.97，B 約把偏差減半。
- 純幾何（矩形椎體、兩後壁與同一圓弧相切）下，B 與後壁線法的偏差為 0；實測 A 的偏差約為純幾何預測的 2 倍，多出的部分可能來自椎體非矩形、後上角圓鈍，或退化性後滑本身與角度相關，無真值無法分開。
- 即使改用 B，上中段腰椎（L1/2–L3/4）仍有約 −3% 的平均後滑偏移，各方法都有。

### 10-4 腰椎觸發率

被報節段＝562 節中被報的比例；至少一節被報的影像＝96 張中的比例。

| 規則 | 被報節段 | 至少一節被報的影像 |
|---|---|---|
| A >5%（現行） | 51% | 98% |
| A ≥8% | 28% | 82% |
| A ≥10% | 17% | 60% |
| B >5% | 44% | 94% |
| **B ≥8%（核可）** | **22%**（121/562） | **71%**（68/96） |
| B ≥10% | 13% | 51% |

- 現行 5% 門檻下，幾乎每張影像都至少有一節被報，原因是 5% 落在量測本身的離散度之內（各方法在每節的標準差約 5–9 個百分點）。
- **腰椎不加前緣條件**：在四種方法（A、B、後壁線法、三次多項式曲線外插）皆 ≥10% 的 44 個明確滑脫節段中，「B ≥8% 且 EB 同向 ≥4%」會濾掉其中 15 節，代價過大。

### 10-5 頸椎觸發率（乾淨樣本：19 張 90 節）

| 規則 | 被報節段 | 至少一節被報的影像 |
|---|---|---|
| A ≥10%（現行） | 40% | 95% |
| B ≥10% | 38% | 95% |
| **B ≥10% 且 EB 同方向 ≥5%（核可）** | **14%**（13/90） | **37%**（7/19） |

- 上表「核可」一列是**通過前緣條件**的比例。其中滑脫超過 25% 的沒有核定句型，只列未涵蓋清單；實際在報告寫出滑脫句的是 10/90 節（11%）、6/19 張（32%）。
- 以頁面實際的規則程式重跑同一批標註，數字相同（腰椎 121/562 節、68/96 張；頸椎通過前緣條件 13/90 節、7/19 張；只有後緣錯位 21/90 節、15/19 張）。
- **對 `Unremarkable bony structure.` 的影響**：後緣 ≥10% 的節段不是寫入報告就是列為「只有後緣錯位」，兩者都會擋這一句，所以 19 張中仍有 18 張不會自動出現它，和修改前相同。這批是訓練用的標註影像（已排除 3 張疑似標錯），不是確認正常的樣本。
- 核可規則依來源分層：醫院影像 13 張，節段 19%、影像 31%；NHANES 9 張，節段 29%、影像 67%（此分層含疑似標註錯誤影像的全樣本，因此 13＋9＝22 張，與乾淨樣本的 19 張不同）。
- **「只有後緣錯位」**（B ≥10%，但前緣條件不成立）：佔 23% 的節段、79% 的影像（15/19）；這 21 節全部是後滑方向。
- 頸椎後緣量法有約 −6 到 −10% 的系統性後滑偏差，前緣（EB）平均只有約 0，且兩種影像來源都有此現象；可能與後上角定位慣例（鉤突、終板後唇被當成後上角）或逐節椎體前後徑變化有關，不一定是真的普遍後滑。
- 對照：醫師本人 57 份頸椎報告中約 12 份提到 listhesis（約 21%），低於上表兩種規則的影像觸發率（37% 與 95%），僅供參考，不是真值。

**幾何說明**：沿角平分線方向，前緣位移減後緣位移，等於「上位椎下終板寬 − 下位椎上終板寬」乘以 cos(θ/2)，再除以下位椎上終板寬（θ 為兩終板夾角）。所以「只有後緣錯位」反映的是上下終板寬度不一致（例如終板後唇、骨刺、標點位置），不是椎體平移。

### 10-6 AI 角點雜訊

未經醫師修正的 AI 角點，與醫師角點算出的滑脫值（A）相比：

| 部位 | 差值中位數 | 穩健標準差 | P95 |
|---|---|---|---|
| 腰椎 | 約 4% | 5–6% | 14–19% |
| 頸椎（排除標註錯誤後） | 約 10% | 約 12% | 約 24% |

- 這個雜訊大於各方法之間的差異（A 與 B 差 1–2 個百分點），也大於 5% 門檻；A、B、後壁線法、曲線法對角點雜訊的敏感度相近（都只靠 2–4 個點），只有平滑樣條因過度平滑而較小（但同時壓掉真訊號）。
- 該比較只有腰椎 11 例、頸椎 19 例，且多個 run 重複同一批案例，不是獨立樣本。
- 頸椎 AI 角點誤差多屬整點錯位，而非小幅偏移。

### 10-7 核可的規則（2026-12-21，醫師）

1. 基準線由「下位椎上終板方向」改為上下終板的角平分線（B）。
2. 腰椎：|滑脫| ≥8% 才報（原為 >5%）；**不加前緣條件**。
3. 頸椎：後緣（B）≥10% **且**前緣（EB）同方向 ≥5% 才寫入報告；只有後緣錯位的，列入「未涵蓋清單」，不進報告。這類節段仍會讓報告不寫 `Unremarkable bony structure.`（醫師裁定：較保守；實測約八成影像至少有一節，所以這一句多半要由醫師自行補上）。
4. 後緣平滑曲線法不採用。

【註】本節是以本專案自己的標註所做的描述性分析。門檻是依偏差與觸發率並經醫師核可，**不是**以診斷準確度驗證；日後若有醫師判讀的滑脫真值，應回頭計算敏感度與特異度。
