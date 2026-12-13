# 脊椎椎體偵測專案 (Spine Vertebra Detection)

基於深度學習的脊椎側位 X 光「椎體終板點位」自動偵測系統。新訓練管線對每節椎體使用 4 個角點加 `middleSuperior`、`middleInferior`（共 6 點），再自動算出椎間盤高度、Wedge angle、壓迫性骨折、滑脫等指標。

- **目前生產配置**：V3.4（aspect-aware）+ baseline + fold3 ensemble + 全推論後處理鏈
- **定位精度**：overall_mean **97.6 px** / median **41.9 px** / 29 of 32 影像 < 100 px
- **訓練資料**：~35 張人工標註（是的，就這麼少 —— 後面會講這件事為什麼是整個故事的主角）
- **最後更新**：2026-07-29

> 現有 97.6 px 生產權重仍是舊 4-point / 32-channel 模型；推論端會從 checkpoint 自動辨識 4 或 6 點。新 6-point / 48-channel head 必須完成重訓後才會取代既有權重。

> 下面這份 changelog 我用上課的方式寫。不是因為想搞花樣，而是這個專案最值錢的東西不是「程式碼」，是「為什麼這樣做」。技巧本身網路上都查得到，但「在什麼情況下、為了解決什麼痛、最後付出什麼代價」—— 這個才是別人帶不走的。所以我們一個一個講。

---

## 教學式 Changelog：一個 35 張圖的模型，怎麼從 144 px 走到 97.6 px

好，各位同學大家好啊，我們今天要來搞懂一件事：**這個專案到底做了什麼，讓誤差掉了快一半。**

先講結論。一言以蔽之，這個故事其實就是在講一句話：**當你的資料只有 35 張，你能改的東西，比你想的少很多。** 大改架構的全死了，真正有用的，全部是「不重訓、只改推論」的小手術。

那這堂課我們照著時間軸走。我們先看模型長什麼樣（V3.0），再看一條走錯的岔路（V3.3），然後重點來了 —— 五個真正有效的技巧：**keep-aspect resize、命名錨定、TTA、DARK decode、ensemble**。最後講我自己怎麼看這件事。

精度是這樣一路掉下來的，你先有個印象：

```
144.0 px   起點（V3.4 + aspect-fix）
131.6 px   + 命名錨定
128.0 px   + TTA
103.5 px   + DARK decode   ← 單一最大躍進
 97.6 px   + ensemble       ← 首度跌破 100
```

median（中位數）更明顯：79 px → **41.9 px**，掉了 47%。

---

### 起手式：V3.0 ~ V3.2 —— 先把「黑盒子」講清楚

在開始之前，我們先用黑盒子的角度看這個模型。**輸入是什麼？輸出是什麼？它在 optimize 什麼？**

- 輸入：一張 512×512 的脊椎 X 光。
- 輸出：32 張 heatmap。為什麼是 32？因為 8 節椎體 × 每節 4 個角點 = 32。每一張 heatmap 負責「畫一個亮點」，亮點的位置就是那個角點的座標。
- 它在 optimize 什麼？讓亮點畫在對的地方。用的是 Focal Loss，因為背景佔了 99% 以上的像素，正負樣本超級不平衡。

所以你會發現，這個模型其實就是在玩「在 32 張紙上各點一個點」的遊戲而已。V3.0 到 V3.2 做的事情，是把 backbone 換成 RadImageNet（放射影像預訓練，比貓狗車的 ImageNet 貼近 X 光）、加 CoordConv 讓模型知道空間座標、用兩階段解凍訓練。這些把 val_loss 從 1.36 壓到 0.69。

好，到這邊都還算順。那問題就來了。

---

### 走錯的岔路：V3.3 ~ V3.6 —— 大改架構，全部陣亡

你可能會想說：要更準，那就把模型改強一點嘛。解析度調高、加 decoder、換更聰明的架構。對不對？這是每個人都會有的直覺。

我們試了。而且試了很多次。結果呢？**全部更糟。**

- **V3.3**：heatmap 解析度 128→256、高斯核縮小。結果 32 個 channel 塌縮在一起，多個角點全擠到影像同一個角落。val_loss 從 0.69 暴增到 2.22。
- **V3.5**：改成 CenterNet 那種「先找中心、再算偏移」的架構，試了三輪（sigma 4→2、NMS 3→5、區域監督）。每一輪都失敗，誤差 320~370 px。
- **V3.6**：加 geometric consistency loss，想強迫椎體形狀正確。結果 soft-argmax 在訓練初期亂給座標，反而把 heatmap 學壞，誤差衝到 508 px。

那為什麼會這樣呢？這邊是整個專案最重要的一課：**你的資料只有 35 張。** CenterNet 的 offset head 想學「每節椎體多大」，可是 35 張圖根本不夠，它最後學到的是「一個平均大小的椎體模板」套到所有人身上。不是架構爛，是資料餵不飽它。

所以這個任務**沒辦法硬 train 一發**。你硬 train 一發是 train 不起來的。資料量擺在那，再聰明的架構也補不回來。我們認賠，退回 V3.4，從此改變策略：**不動模型，只動推論。**

好，那神奇的地方來了。光是「只改推論」，我們就把 144 px 壓到了 97.6 px。

---

### 技巧一：keep-aspect resize —— 不要把人壓扁

先讓 naive 做法撞牆。

一張典型的腰椎側位片，大概是 1318 寬、3082 高。長寬比 2.34，瘦瘦長長的，對不對？那模型吃的是 512×512 的正方形。怎麼辦？

最直覺的做法叫 squash —— 直接把它「壓」成正方形。可是你想想看，2.34 倍高的東西硬壓成 1:1，垂直方向是不是被擠扁了 2.34 倍？椎體本來圓圓胖胖的，壓完變成一條一條的。模型看到的是被你捏扁的脊椎，它當然學不好 Y 方向。

怎麼辦呢？**keep-aspect resize。** 白話文就是：等比例縮，縮到最長邊剛好 512，短邊不夠的地方補黑邊（padding）。這樣椎體的形狀完整保留，不會被捏扁。

這就是 V3.4。它其實就是「縮圖的時候不要變形」這麼一件事而已。但它把 val_loss 從 0.75 壓到 0.69，是整個 V3.x 系列的轉捩點。

---

### 技巧二：命名錨定 —— 從哪一頭開始數，差很多

這個技巧最有趣，因為它修的不是「模型算錯」，是「我們會錯意」。

我們的 32 個 channel 是有順序的：channel 0~3 是「最上面那節」，4~7 是「第二節」，以此類推。模型只負責由上而下找出椎體。那「最上面那節到底叫什麼名字」—— 是我們在程式裡硬指定的。

舊的做法：從上面數，第一節就叫 T12，第二節 L1，以此類推。

那問題就來了。假設這張片子最上面其實是 L1（T12 被裁掉了，沒入鏡），可是模型的 count head 多數了一節。會發生什麼事？最上面那節被你叫成 T12，於是 L1 變 L2、L2 變 L3…… **整條脊椎的名字全部往下錯一格。** 跟正確答案一比，每一節都對到隔壁，誤差直接爆炸到 700~800 px。

你可能會想說：那把 count 數準一點不就好了？沒那麼簡單，count head 在 35 張圖下本來就不穩。

怎麼辦呢？換個地方下錨。**腰椎片裡，最穩定的解剖標誌是哪個？是 S1，薦椎。** 它是底部那塊大大的三角骨，幾乎每張片子都拍得到。反而是頂端常常被裁掉。所以我們改成「**從 S1 往上數**」—— 最底下那節一定是 S1，往上 L5、L4……數幾節算幾節。頸椎則相反，從最明顯的 C2 往下數（因為 T1 常被肩膀擋住）。

這個改完，18971571 那批從 306 px 掉到 87 px，零回歸。它其實就是「換一頭開始數名字」而已，一行邏輯，但效果立竿見影。

> 老實說一句：81161252、21584353 這兩張，名字修對了，誤差還是 700+。為什麼？因為它們是**模型真的看錯了**，heatmap 的亮點整片飄掉，不是命名問題。這種就不是後處理能救的，得靠更多資料。我們後面用一個「可信度旗標」把它們標記出來提醒醫師複查 —— 誠實面對救不了的東西，也是一種負責任。

---

### 技巧三：TTA（Test-Time Augmentation）—— 同一張圖，問模型好幾次

先講 TTA 是什麼。一言以蔽之，它其實就是：**同一張圖，我稍微轉一下、調個亮度，丟給模型問好幾次，再把答案平均起來。**

為什麼這樣有用？你可以想像，模型對某些角度、某些對比特別敏感。單問一次，可能剛好踩到它的盲點。問五次再平均，雜訊會互相抵消，剩下穩定的訊號。

實作上有兩個眉角，這是踩過坑才知道的：

第一，**heatmap 要在「機率空間」平均**。旋轉過的那次，輸出的 heatmap 也是斜的，要先把它轉正回來，才能跟其他次對齊相加。

第二，這個坑很經典 —— **count（椎體數量）不能跟著平均。** 我們一開始把 count 也平均了，結果旋轉的版本讓 count 翻了一格，連帶觸發剛剛講的「命名錯位」，18971571-1 從 87 暴衝到 291。後來改成「**count 只認沒動過的原圖那一次**」，才解決。

所以記住：TTA 是好東西，但它會搖動 count，而 count 一動，名字就亂。把這兩件事拆開，就沒事了。

對了，我們**不做水平翻轉**。為什麼？因為側位脊椎的前緣、後緣是有醫學意義的，翻過去前後就顛倒了，那是錯的。掃描下來發現，旋轉是主力，亮度幾乎沒貢獻。

---

### 技巧四：DARK decode —— 取亮點之前，先把它「糊」一下 ★最大功臣

這個是本專案單一最有效的技巧，128 px 一口氣掉到 103.5。我們慢慢講。

先讓你感受問題有多大。heatmap 是 128×128，可是原圖是 3082 高。換算一下，**heatmap 上動一格，原圖就是 24 px。** 所以你抓亮點的位置只要差個半格、一格，放回原圖就是十幾二十 px 的誤差。sub-pixel（次像素）的精度在這裡，是天大的事。

那原本怎麼抓亮點？就是找最大值那一格（argmax），再用泰勒展開微調一點點。可是如果 heatmap 有雜訊、有好幾個小峰，argmax 可能剛好跳到一個假的峰上，整個位置就歪了。怎麼辦呢？

**DARK 的做法：抓亮點之前，先用高斯把整張 heatmap 糊一下（blur）。**

你可能會想說：糊掉不是更不準嗎？欸，剛好相反。你想想看，一個對稱的高斯亮點，你把它模糊，**峰的位置不會動**，因為它本來就對稱。模糊只會把旁邊的雜訊小峰抹平、跟主峰融合，讓 argmax 老老實實落在真正的質心上。對好的亮點無害，對髒的亮點救命。

那要糊多少？這裡有個很漂亮的理論：**糊的程度（sigma）要對齊你訓練時標籤用的高斯大小。** 我們訓練時 label 的 sigma 是 6，所以 decode 也用 sigma=6。掃描下來，剛好就是 6~7 之間誤差最低。理論跟實驗對上了。

結果呢？32 張圖裡 23 張改善超過 20 px，**零回歸**。而且每一節對 GT 的距離都單調下降 —— 這點很重要，它證明亮點是「更靠近真值」，不是被你糊到塌縮在一起。

它其實就是「取點之前先模糊」這一個動作而已。一個 `cv2.GaussianBlur`。但它是整個專案最值錢的一行。

---

### 技巧五：ensemble —— 三個臭皮匠，但你要慎選皮匠

最後一招。ensemble，一言以蔽之就是：**養好幾個模型，把它們的答案平均起來。** 群體智慧，互相抵消個別的錯。

我們跑了 5-fold cross validation，訓出 5 個模型。那直覺上，5 個一起平均一定最強嘛，對不對？

**結果輸給單一模型。** 全 5-fold ensemble 是 107.6 px，比 baseline 單模型 103.5 還差。

為什麼？你看這 5 個 fold 的 val_loss：0.82、0.97、**0.62**、1.03、**1.67**。看到那個 1.67 沒有？那是個爛模型（35 張圖的 CV，分到難的驗證集就 train 不起來）。**你把一個爛模型平均進來，它不是幫忙，它是拖油瓶。** 三個臭皮匠勝過諸葛亮的前提，是三個都得是「皮匠」，不能有一個是豬隊友。

怎麼辦呢？**慎選。** 我們只挑「程度相當」的：baseline（val 0.6234）配 fold3（val 0.6230），兩個一樣強。結果 **97.6 px**，首度跌破 100。

這裡還有一個小細節：count 要用 baseline 那顆當主（它的 count head 比較準）。fold3 當主的話會退回 107。

所以 ensemble 的真正教訓不是「越多越好」，是 **「品質相當才有綜效，弱模型是毒藥」**。

> 工程上怎麼上線？我們用一個 sidecar 檔（`best_vertebra_model.pth.ensemble`），裡面就寫一行 fold3 的檔名而已。`VertebraInference` 載入時自動偵測、自動把 fold3 加進來。所以 compare、API、Colab 全部不用改一行 code。那 sidecar 就是一個文字檔而已。

---

### 好，我們來總結一下今天這堂課

今天我們走過一個 35 張圖的模型，從 144 px 到 97.6 px 的旅程。三個重點：

1. **資料少的時候，改架構基本上是死路。** V3.3/V3.5/V3.6 全軍覆沒就是證明。真正有用的是不重訓、只改推論的小手術。
2. **最值錢的常常是最簡單的。** DARK decode 就是取點前糊一下，一行；命名錨定就是換一頭數，一個邏輯。但它們加起來貢獻了大半。
3. **誠實面對救不了的東西。** 那 2 張 catastrophe 是真的看錯，後處理救不了，就老實標記「請複查」，等資料變多再說。

那如果你想再往下走 —— 攻那兩張難圖、攻側彎、攻滑脫 —— 答案不在程式裡了，在標註上。把 hard case 補到 60~80 張，故事才有下一章。那就留到下一堂課再跟大家講。

以上就是我今天想跟大家分享的內容。

---

## 推論後處理鏈：開關與參數

全部後處理都可以在 `VertebraInference` 物件上開關：

```python
from inference_vertebra import VertebraInference

inf = VertebraInference('best_vertebra_model.pth')   # 自動讀 sidecar 載入 fold3 ensemble

# 各技巧開關（預設全開）
inf.tta = False               # 關 TTA
inf.decode_blur_sigma = 0     # 關 DARK decode（預設 6.0）
inf.aspect_min = 0.0          # 關 aspect-fix（椎體長寬比修正）
inf.anchor_mode = 'top'       # 命名錨定改回從頂端數（L 預設 'bottom'）
inf.reliability_threshold = 0.5  # 可信度旗標門檻

result = inf.predict('spine.png', spine_type='L')
result['low_confidence']         # True = 建議人工完整複查
result['corner_confidence_min']  # 與誤差相關 -0.68
```

---

## 快速開始

### 前置需求
```bash
pip install -r requirements.txt
pip install albumentations==1.3.1   # 1.4+ 在 Python 3.14 有安裝問題
# RadImageNet 權重放 pretrained/RadImageNet-ResNet50.pt（找不到會 fallback 到 ImageNet）
```

### 工作流程

```bash
# 1. 標註：打開 spinal-annotation-web.html，標每節椎體 4 角點 + 上下 middle point，匯出 JSON
#    L-spine 由下到上 (S1→L5→...)；C-spine 由上到下 (C2→C3→...)
#    存回原檔：首次按「📂 授權 Images 資料夾」（Chrome/Edge，只需一次），之後「💾 存回原檔」或 Ctrl+S
#    直接覆蓋原本讀取的 JSON，舊版自動備份到 Images/_json_backups/*.bak（訓練與 viewer 都不會讀到）。
#    覆蓋會改變檔案 SHA-256，之後需重建 training allowlist。
#    影像與 JSON 配對：尺寸必須相同；像素雜湊（imageInfo.pixelSha256）或檔案 SHA-256 相同就通過，
#    否則看「JSON 主檔名＝影像主檔名」或「記錄的檔名＝影像檔名」。剪貼簿貼上的 image.png 不算檔名，
#    所以「貼上→標註→另存成病歷號.png」的影像配病歷號.json 可以直接載入；線索互相矛盾或只剩尺寸可比時會先詢問。
#    驗證：node tests/chrome_identity_smoke.mjs <chrome.exe> <暫存資料夾> <a.png> <a.json> [...]
# 1b. 檢查並修正：annotation-viewer.html 看到標錯的案例，按「✏️ 送到標註工具修正」（批次模式按 E），
#    會在同一個標註工具分頁開啟該影像與 JSON；修正後存回原檔或匯出，viewer 立即重畫修正版。
#    自動化測試：node --test tests/viewer_editor_bridge.test.js tests/save_to_original.test.js
#    真實 Chrome：node tests/chrome_viewer_editor_bridge_smoke.mjs <chrome.exe> <png> <json> <暫存資料夾>
# 1c. MedSAM 框選輔助（2026-11 實驗功能）：先啟動本機服務，再在標註工具按「🧠 MedSAM 框選 (M)」，
#    在椎體上拉框就產生該節 6 點（S1／T12 等邊界椎體只產生該終板 3 點）；先點選某一節再拉框＝修正該節；
#    「🧠 修整全部」用現有點位外接框重算所有完整椎體。點位一定要再看過、必要時拖曳修正。
#    匯出 JSON 會記錄每節 assist {method, iou, edited} 與 annotationReview.assistedBy。
#    外部測試集（manifests/holdout_*.json）的影像服務會拒絕，避免測試集標準答案偏向模型。
#    MedSAM 權重：Hugging Face wanglab/medsam-vit-base（Apache-2.0），預設放 C:\Users\jai16\.cache\medsam-vit-base，
#    可用環境變數 MEDSAM_DIR 改位置；微調後的 decoder 由 medsam_refine.py --train-final 產生。
python medsam_server.py   # http://127.0.0.1:8003
# 1d. 醫院電腦不能跑 Python：瀏覽器內推論（onnxruntime-web，WebGPU）。影像不離開該電腦，也不上傳。
#    先在家裡匯出模型（512 輸入版，醫院 Intel 內顯每節約 1.3 秒；1024 版約 6 秒）：
python medsam_refine.py --stage1-run endplate_training_data/runs/learning_curve_20261013/frac_100 --annotations-dir endplate_training_data/runs/sixpoint_reviewed_20260922b_cv5/annotations --out-dir endplate_training_data/runs/medsam_refine_<日期>_s512 --epochs 20 --side 512 --skip-zeroshot --train-final
python export_medsam_onnx.py --decoder endplate_training_data/runs/medsam_refine_<日期>_s512/medsam_decoder_all.pth --out endplate_training_data/onnx/medsam_<日期>_s512 --skip-int8
#    把該資料夾的 meta.json、decoder.onnx、encoder_fp16.onnx、holdout_hashes.json 與 spinal-annotation-web.html 帶到醫院電腦，
#    用 Chrome 直接打開 HTML，按「📦 瀏覽器模型」選這 4 個檔（Ctrl+A），之後「🧠 MedSAM 框選」「🧠 修整全部」都在瀏覽器裡算。
#    模型會暫存在該電腦瀏覽器（IndexedDB），下次開啟不用重選。需要能連 cdn.jsdelivr.net 載入 onnxruntime-web。
#    holdout_hashes.json 是外部測試集的檔案雜湊與像素指紋（只有雜湊）；缺少這個檔就不啟用，外部測試集影像一律拒絕。
#    匯出時外部測試集清單必須完整（每張都讀得到、是不透明 8-bit PNG），否則停止匯出；meta.json 記錄清單的筆數與 SHA-256，
#    瀏覽器載入時核對，不一致就不啟用。找不到 --decoder 會停止（要匯出未微調版請加 --allow-zeroshot）。
#    一致性檢查影像預設自動挑 Images/ 裡第一張不在外部測試集的影像，也可用 --check-image／--check-json 指定。
#    測速：medsam_onnx_bench.html 直接打開、選 encoder 與 decoder，量那台電腦每節幾秒（輸入是隨機數字，不用影像）。
#    驗證：node --test tests/medsam_core.test.js（JS 移植 vs Python 標準答案，python tests/make_medsam_core_fixtures.py 產生）
#          node tests/chrome_medsam_browser_smoke.mjs <chrome.exe> <onnx 資料夾> <png> <json> <參考答案.json> <暫存資料夾> [holdout.png]
#          （參考答案：python tests/medsam_reference_points.py <png> <json> <decoder.pth> <參考答案.json>）

# 1e. AI 輔助報告頁（2026-12，實驗功能）：用 Claude 看 1–2 張腰椎側位 X 光，先標每節椎體 4 角點，再產生電報體英文報告。
#    直接用 Chrome 打開 spine-ai-report.html（不需要 Python）。流程：
#    (1) 輸入自己的 Anthropic API Key（只存在這個分頁的記憶體，不提供「記住」，重新整理就要重填）。
#    (2) 上傳 1–2 張影像，遮罩病歷號與日期區塊（遮罩後的影像才會送出）。
#    (3) 兩階段標註：第一階段判斷節段命名與各節大致位置，第二階段在放大裁切圖上逐節標 4 角點。
#    (4) 每張影像都必須由醫師核對節段命名（數到 S1／L5 是否正確），確認後才會產生報告；
#        信心高低不能當成略過檢查的理由（評估時第一階段信心無法分辨命名錯誤）。
#    (5) 可拖曳、新增角點；被拒絕的椎體會顯示紅色「需人工標點」（刻意偏離設計規格 §5.3：第二階段不重試被拒絕的椎體，改由醫師手動標點，以節省 API 用量）；匯出 JSON（v2.3）與電報體英文報告。
#    成本與表現（claude-opus-5-5，11 張調整集；關卡數字以排除 case04、case06 後的 9 張子集量測）：每張約 54 秒、約 0.19 美元；
#    節段命名 5/9 正確、角點誤差中位數 19.5 px、角點 coverage 78.7%、104/216（約 48%）的角點誤差 ≤ 25 px。關卡未達標，醫師於 2026-12-13 接受此做法，
#    所以輸出一律是「草稿」，節段命名與每個角點都要人工看過。第二階段裁切範圍於最後一次評估後加寬，尚未重新量測。
#    限制：本機以 9 張影像比對「AI 角點」與「醫師角點」各自套用同一套規則所產生的報告，只有部分報告行一致：
#    兩者相同 13 行、只出現在 AI 角點報告 13 行、只出現在醫師角點報告 40 行。這次比對的節段命名是用已知答案校正過的，
#    而且是在最新一次裁切範圍調整之前跑的（實際使用時節段命名也可能出錯）。所以報告只是草稿，每一行所見都必須由醫師自行核對。
#    首次在醫院電腦使用前：先開 ai-report-probe.html 一次，確認顯示 401（代表該電腦連得到 API；用假 key，不會產生費用）。
#    驗證：node --test tests/spine_ai_api_client.test.js tests/spine_ai_pipeline_core.test.js tests/spine_ai_report_core.test.js tests/spine_ai_rules_core.test.js tests/spine_ai_ui_core.test.js
#          CDP_PORT=9242 node tests/chrome_ai_report_smoke.mjs <chrome.exe> <暫存資料夾>        （mock Claude，真滑鼠操作的端到端）
#          CDP_PORT=9242 node tests/chrome_ai_report_cors_probe.mjs <chrome.exe> <暫存資料夾>   （file:// 對 API 的 CORS 探測）
#          python -m pytest tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py
#    離線評估（含計分）見 llm_eval/README.md；設計與計畫見 docs/superpowers/specs/ 與 docs/superpowers/plans/。

# 2. 重生 train/val split（從 Images/ 掃描配對）
python regenerate_splits.py --group-regex '(?:^|/)(\d{8}|[CL]\d{5})[^/]*$'

# Reviewed-only cohort: build a SHA-256-locked allowlist from physician review.
python build_training_allowlist.py --review-manifest Images/20260802pair_review.json --output endplate_training_data/manifests/training_allowlist_20260802.json --approve-stem 20285873L1 --approve-stem 81340744 --approve-stem 52780208 --approve-stem 80324056

# Preview the patient-grouped split without changing train/val JSON.
python regenerate_splits.py --allowlist endplate_training_data/manifests/training_allowlist_20260802.json --group-regex '(?:^|/)(\d{8}|[CL]\d{5})[^/]*$' --dry-run

# 3. 訓練（單模型）
python train_vertebra_model.py --epochs 30 --unfreeze-epoch 5

# 3b. 訓練（5-fold ensemble，~100 分鐘；先停睡眠 powercfg /change standby-timeout-ac 0）
#     預設依 8 位病歷號或 C/L+5 位 dataset ID 做 group-aware folds。
#     2026-10 起預設 --fold-strategy stratified（scikit-learn StratifiedGroupKFold，
#     病人不跨 fold，並依「脊椎類型＋植入物」分層）；--fold-strategy greedy 可重現舊 run。
#     切分方式與每折成員會寫進 cv_results.json，eval_oof.py 會自動讀取並核對。
python train_vertebra_model_cv.py --n-folds 5 --epochs 30 --unfreeze-epoch 5

# 3c. OOF 評估：每例只用沒看過它的 fold 權重推論；報告附 95% 信賴區間
#     （以病人群為單位的 bootstrap，--bootstrap 0 可關閉）
python eval_oof.py --run-dir endplate_training_data/runs/<run>

# 3d. 兩輪 OOF 配對比較：同一批案例的差值與 95% CI，區間不含 0 才算真的有變化
python compare_oof_runs.py --baseline endplate_training_data/runs/<舊>/oof_eval/oof_predictions.json --candidate endplate_training_data/runs/<新>/oof_eval/oof_predictions.json --output endplate_training_data/runs/<新>/oof_eval/compare.md

# 3e. 第二階段細修實驗（不改節數與命名，只改點位；沿用第一階段 run 的 fold）
#     refine_stage2.py：高解析度 heatmap 細修器（2026-10-15）
#     medsam_refine.py：MedSAM 分割輪廓 → 6 點（2026-11-24；6 點連成六邊形當遮罩，只微調 mask decoder，
#                       每 epoch 約 1 分鐘；--train-final 另訓練標註工具用的 decoder）
python medsam_refine.py --stage1-run endplate_training_data/runs/learning_curve_20261013/frac_100 --annotations-dir endplate_training_data/runs/sixpoint_reviewed_20260922b_cv5/annotations --out-dir endplate_training_data/runs/medsam_refine_<日期> --epochs 20 --train-final

# 4. 推論
python inference_vertebra.py --model best_vertebra_model.pth --input spine.png --spine-type L

# 5. QA：手標 vs 模型推論對照（產出 overlay + 統計）
python compare_annotations.py --input-dir Images --output-dir comparison_out --spine-type L --model best_vertebra_model.pth

# 6. 5-fold ensemble 評估
python eval_ensemble.py

# 7. API 伺服器
python api_server_vertebra.py   # http://localhost:8001
```

---

## 生產部署：三個檔缺一不可

上線（Drive / Docker / Colab）時，**這三個檔要放在同一層**，少了 sidecar 或 fold3 會 silently 退回 baseline 單模型（103.5 px，差 6 px）：

```
best_vertebra_model.pth            ← baseline 主模型 (val 0.6234)
best_vertebra_model_fold3.pth      ← ensemble 成員 (val 0.6230)
best_vertebra_model.pth.ensemble   ← sidecar 純文字（內容一行：best_vertebra_model_fold3.pth）
```

**Colab 步驟**：上傳上面 3 檔到 `MyDrive/Spine/weights/` → 開 [notebook](spine_inference_colab.ipynb) → 切 T4 GPU → 依序執行 cell。載入時務必看到 `Ensemble 啟用：主模型 + 1 個成員` 才表示 fold3 有載到。詳見 [HANDOFF_2026-06-11.md](docs/handoff/HANDOFF_2026-06-11.md)。

---

## 模型架構 V3.4

```
輸入: [B, 3, 512, 512]   （aspect-aware：等比縮 + 黑邊 padding）
  ↓
ResNet50 Backbone (RadImageNet 預訓練):
├── layer0~4，多層 skip connection
  ↓
UNet Decoder (skip connections) + CoordConv + Channel Embedding
  ↓
輸出:
├── heatmaps: [B, 48, 128, 128]   (8 椎體 × 6 點 = 48 通道)
└── count_logits: [B, 9]           (0~8 椎體計數)

推論後處理鏈:
  命名錨定 (S1 往上) → TTA (旋轉/亮度, count 解耦)
  → DARK decode (取峰前 σ=6 高斯平滑) → aspect-fix → ensemble 平均 → reliability 旗標
```

### 損失函數
```
L_total = Focal_Loss(heatmaps) + 0.5 × CrossEntropy(count)
Focal Loss (alpha=2.0, beta=4.0)：處理背景佔 99%+ 的正負樣本不平衡
```

---

## 專案結構（重點檔案）

```
Spine/
├── 核心
│   ├── train_vertebra_model.py      # V3.4 訓練（aspect-aware + 48-channel heatmap）
│   ├── train_vertebra_model_cv.py   # 5-fold CV 訓練
│   ├── inference_vertebra.py        # 推論 + 全後處理鏈（anchor/TTA/DARK/aspect-fix/ensemble）
│   ├── api_server_vertebra.py       # FastAPI 服務 (port 8001)
│   ├── regenerate_splits.py         # 從 Images/ 重生 train/val split
│   ├── compare_annotations.py       # QA：手標 vs 模型對照（overlay + 統計）
│   └── eval_ensemble.py             # 5-fold ensemble 評估
│
├── 標註工具
│   ├── spinal-annotation-web.html   # 椎體 4 角點 + 上下 middle point 標註工具（含 MedSAM 框選輔助）
│   ├── medsam_server.py             # MedSAM 框選輔助本機服務 (127.0.0.1:8003)
│   ├── export_medsam_onnx.py        # MedSAM → ONNX（瀏覽器內推論用）
│   ├── medsam_onnx_bench.html       # 瀏覽器 MedSAM 測速頁（可帶到醫院電腦）
│   └── pkl-contour-editor.html      # 外部 mask → 終板輪廓點編輯器
│
├── AI 輔助報告（Claude）
│   ├── spine-ai-report.html         # 單檔頁面：上傳、遮罩、兩階段標註、命名確認、拖曳修正、電報體報告、JSON v2.3
│   ├── ai-report-probe.html         # 假 key 探測頁（顯示 401 代表該電腦連得到 API）
│   └── llm_eval/                    # 離線評估：score_corners.py、run_two_stage.py、imaging.py、html_blocks.py、grid.py
│
├── 部署
│   ├── Dockerfile / docker-compose.yml   # Synology NAS 部署
│   └── spine_inference_colab.ipynb       # Colab 推論 (Gradio)
│
├── docs/
│   ├── handoff/                     # 交班文件（HANDOFF_YYYY-MM-DD.md，最新為 2026-11-24：MedSAM 瀏覽器版 + 醫院測試步驟）
│   ├── USAGE_GUIDE.md               # 操作說明
│   ├── TECHNICAL_REFERENCE.md       # 參數與技術細節
│   ├── SYNOLOGY_DEPLOY.md           # NAS 部署
│   └── ANNOTATION_CORRECTION_NOTES.md
│
└── 資料夾（不進 git）
    ├── Images/                      # 訓練影像 + 標註 JSON
    ├── endplate_training_data/      # 訓練數據 split
    └── comparison_ensemble/         # 目前生產配置的 QA 疊圖（較舊版本已封存到 OneDrive 外）
```

---

## JSON 標註格式

```json
{
  "version": "2.0",
  "spineType": "L",
  "vertebrae": [
    {
      "name": "L5",
      "points": {
        "anteriorSuperior": {"x": 100, "y": 200},
        "posteriorSuperior": {"x": 300, "y": 210},
        "posteriorInferior": {"x": 310, "y": 350},
        "anteriorInferior": {"x": 110, "y": 340}
      },
      "anteriorHeight": 140,
      "posteriorHeight": 140,
      "anteriorWedgingFracture": false
    }
  ],
  "discs": [...],
  "abnormalities": {...}
}
```

---

## 常見問題

| 問題 | 解決方案 |
|------|----------|
| 推論沒看到 `Ensemble 啟用` | sidecar 或 fold3 沒放對 → 確認三個檔在同一層 |
| 找不到標註檔案 | 確認 JSON 放在 `Images/` 資料夾 |
| CUDA out of memory | `--batch-size` 改 1 或 2 |
| ensemble 推論變慢 | 正常：2 模型 × TTA 5 變體 = 10 次 forward/張，約慢 2× |
| 5-fold 訓練半夜中斷 | 電腦睡眠所致 → 先 `powercfg /change standby-timeout-ac 0` |
| V2 舊 checkpoint | `inference_vertebra.py` 自動偵測 V2/V3 架構 |

---

## 版本歷史（精簡版）

| 版本 | 重點 | overall_mean |
|------|------|--------------|
| 實驗 (12-13) | spine-ai-report.html：Claude 兩階段角點標註 + 電報體報告（命名 5/9、@best 中位數 19.5 px，醫師接受但須人工核對） | — |
| **生產 (06-11)** | baseline + fold3 ensemble + 全後處理鏈 | **97.6 px** |
| 06-10 | 推論優化鏈：命名錨定 / TTA / DARK / reliability | 103.5 px |
| V3.4 (06-06) | keep-aspect resize + aspect-fix v2 | 144 px |
| V3.3 ~ V3.6 | 大改架構實驗（全失敗，已退回） | 321~508 px |
| V3.2 | RadImageNet backbone + 兩階段解凍 | 180 px |
| V3.0 | ResNet50 + UNet decoder + 多通道 heatmap | — |
| V2.0 | 椎體 4 角點 + 回歸分支 | — |
| V1.0 | 終板標註 + U-Net 分割 | — |

完整逐步紀錄與每個技巧的「為什麼」，見 [HANDOFF_2026-06-11.md](docs/handoff/HANDOFF_2026-06-11.md)。
