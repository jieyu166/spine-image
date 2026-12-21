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

這個改完，91000016 那批從 306 px 掉到 87 px，零回歸。它其實就是「換一頭開始數名字」而已，一行邏輯，但效果立竿見影。

> 老實說一句：91000077、91000025 這兩張，名字修對了，誤差還是 700+。為什麼？因為它們是**模型真的看錯了**，heatmap 的亮點整片飄掉，不是命名問題。這種就不是後處理能救的，得靠更多資料。我們後面用一個「可信度旗標」把它們標記出來提醒醫師複查 —— 誠實面對救不了的東西，也是一種負責任。

---

### 技巧三：TTA（Test-Time Augmentation）—— 同一張圖，問模型好幾次

先講 TTA 是什麼。一言以蔽之，它其實就是：**同一張圖，我稍微轉一下、調個亮度，丟給模型問好幾次，再把答案平均起來。**

為什麼這樣有用？你可以想像，模型對某些角度、某些對比特別敏感。單問一次，可能剛好踩到它的盲點。問五次再平均，雜訊會互相抵消，剩下穩定的訊號。

實作上有兩個眉角，這是踩過坑才知道的：

第一，**heatmap 要在「機率空間」平均**。旋轉過的那次，輸出的 heatmap 也是斜的，要先把它轉正回來，才能跟其他次對齊相加。

第二，這個坑很經典 —— **count（椎體數量）不能跟著平均。** 我們一開始把 count 也平均了，結果旋轉的版本讓 count 翻了一格，連帶觸發剛剛講的「命名錯位」，91000016-1 從 87 暴衝到 291。後來改成「**count 只認沒動過的原圖那一次**」，才解決。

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
#    (1) 選模型（Claude Opus 5.6（預設，試用中）、Claude Opus 5.5（前一版，可切回）、Claude Sonnet 5.5，或 GPT-6.3 Astra（OpenAI）），輸入對應的 API Key：
#        選 Claude 顯示 Anthropic API Key 欄，選 GPT 顯示另一個 OpenAI API Key 欄；兩欄各自保留、切換模型不互相覆蓋，
#        都只存在這個分頁的記憶體（不提供「記住」，重新整理就要重填），錯誤訊息一律遮蔽 key。
#        GPT-6.3 Astra 是醫師每次自己選的另一個選項：沒有經過本專案評估（下方的成本與表現數字都是 Claude 的），
#        提示詞與 schema 是為 Claude 調的。價格：輸入每百萬 token 8 美元、輸出（含推理 token）每百萬 token 40 美元。
#        送 OpenAI 的是同一批遮罩後影像（detail: original，不讓 OpenAI 縮圖）、store: true（存成 response 物件，可在 OpenAI 後台 Logs 查看，至少保留 30 天；只有模型的輸入輸出，沒有醫師校正）、失敗不自動重試。
#        限制：OpenAI 的錯誤回應沒有 CORS 標頭，瀏覽器讀不到；key 無效、專案未開通 gpt-6.3-astra、額度不足、請求格式不被接受或斷網，
#        頁面都只能顯示同一句「無法讀取 OpenAI 的回應…」，詳細原因只能到 OpenAI 後台（platform.openai.com 的 Logs）查。
#        逾時另有訊息（可能已計費，按「重試這張」會再收費）；兩張影像用了不同模型時，報告區會提醒。
#        請求格式檢查（付費，最多約 0.11 美元，需醫師同意才跑）：node llm_eval/openai_format_check.mjs
#        用頁面自己的程式碼組出 stage 1、stage 2 請求（合成灰圖、max_output_tokens 調小），在 Node 送出（沒有 CORS，讀得到錯誤內容），
#        印出「格式被接受（status=…）」或「被拒：…」。加 --dry-run 只印請求結構、不送出；key 讀 .env 的 OPENAI_API_KEY（不會印出）。
#    (1b) 先在「1. 影像與設定」選部位：腰椎（預設）或頸椎。換部位視同換檢查（清除結果，手動修改過的報告會先詢問）；頸椎的規則與門檻見「AI 輔助報告頁」的「頸椎側照（C-spine）」一節。
#    (2) 上傳 1–2 張影像（也可在頁面按 Ctrl+V 貼上截圖，或按各欄的「從剪貼簿貼上」），遮罩病歷號與日期區塊（遮罩後的影像才會送出）。
#    (3) 兩階段標註：第一階段判斷節段命名與各節大致位置，第二階段在放大裁切圖上逐節標 4 角點。
#    (4) 每張影像都必須由醫師核對節段命名（數到 S1／L5 是否正確），確認後才會產生報告；
#        信心高低不能當成略過檢查的理由（評估時第一階段信心無法分辨命名錯誤）。
#    (5) 可拖曳、新增角點（影像上按右鍵可直接補點或移動角點；模型漏列整節時，在框外右鍵選「新增 L1」或按側欄「補這一節」自己標）；被拒絕的椎體會顯示紅色「需人工標點」（刻意偏離設計規格 §5.3：第二階段不重試被拒絕的椎體，改由醫師手動標點，以節省 API 用量）；匯出 JSON（v2.3）與電報體英文報告。
#    成本與表現（claude-opus-5-5，11 張調整集；關卡數字以排除 case04、case06 後的 9 張子集量測）：每張約 54 秒、約 0.19 美元（Claude Opus 5.6 於 2026-12-22 離線試跑同一批，數字見 llm_eval/README.md）；
#    節段命名 5/9 正確、角點誤差中位數 19.5 px、角點 coverage 78.7%、104/216（約 48%）的角點誤差 ≤ 25 px。關卡未達標，醫師於 2026-12-13 接受此做法，
#    所以輸出一律是「草稿」，節段命名與每個角點都要人工看過。第二階段裁切範圍於最後一次評估後加寬，尚未重新量測。
#    限制：本機以 9 張影像比對「AI 角點」與「醫師角點」各自套用同一套規則所產生的報告，只有部分報告行一致：
#    兩者相同 13 行、只出現在 AI 角點報告 13 行、只出現在醫師角點報告 40 行。這次比對的節段命名是用已知答案校正過的，
#    而且是在最新一次裁切範圍調整之前跑的（實際使用時節段命名也可能出錯）。所以報告只是草稿，每一行所見都必須由醫師自行核對。
#    首次在醫院電腦使用前：先開 ai-report-probe.html 一次，確認顯示 401（代表該電腦連得到 API；用假 key，不會產生費用）。
#    要用 GPT-6.3 Astra 的醫院電腦，另外開 ai-report-probe-openai.html 一次。它分兩部分：
#      第 1 部分自動用假 key 探測（免費）。正常結果是「CORS 或網路錯誤」：OpenAI 的 401 回應沒有 CORS 標頭，瀏覽器讀不到（已知現象）；
#      若顯示「SDK 載入失敗」，代表連不到 cdn.jsdelivr.net。
#      第 2 部分「真 key 最小測試」要醫師自己貼 OpenAI key，按「送出最小測試」（gpt-6.3-astra、一句英文、最多 64 tokens、
#      store: false、不重試、不送影像；會產生真實費用，低於 0.01 美元；只在自己的電腦上用，key 送出後就清空、不會儲存）。
#      結果代表：「成功」＝瀏覽器讀得到 OpenAI 的成功回應，GPT 選項可行（2026-12-13 醫師已在自己電腦確認；但錯誤回應仍讀不到）；
#      「被 CORS 擋」＝瀏覽器連成功回應都讀不到，頁面直接呼叫 OpenAI 不可行；「OpenAI 回錯誤」＝讀得到錯誤內容
#      （例如 404 model_not_found 代表這把 key 的專案未啟用 gpt-6.3-astra）。
#    驗證：node --test tests/spine_ai_api_client.test.js tests/spine_ai_pipeline_core.test.js tests/spine_ai_report_core.test.js tests/spine_ai_rules_core.test.js tests/spine_ai_ui_core.test.js
#          node --test tests/spine_ai_training_capture.test.js
#          CDP_PORT=9242 node tests/chrome_ai_report_smoke.mjs <chrome.exe> <暫存資料夾>        （mock Claude，真滑鼠操作的端到端）
#          CDP_PORT=9242 node tests/chrome_ai_report_training_smoke.mjs <chrome.exe> <暫存資料夾>   （儲存訓練資料：假資料夾與下載退回）
#          CDP_PORT=9242 node tests/chrome_ai_report_restore_smoke.mjs <chrome.exe> <暫存資料夾>    （上一頁／重新整理後控制項與狀態一致）
#          CDP_PORT=9242 node tests/chrome_ai_report_cors_probe.mjs <chrome.exe> <暫存資料夾>   （file:// 對 API 的 CORS 探測）
#          CDP_PORT=9242 node tests/chrome_ai_report_cors_probe.mjs <chrome.exe> <暫存資料夾> ai-report-probe-openai.html
#            （OpenAI 版：只用假 key，預期 cors-or-network；也檢查真 key 區塊存在、假 key 按下後分類為「被 CORS 擋」或「OpenAI 回錯誤」）
#          python -m pytest tests/test_score_corners.py tests/test_html_blocks.py tests/test_llm_eval_imaging.py
#    離線評估（含計分）見 llm_eval/README.md；設計與計畫見 docs/superpowers/specs/ 與 docs/superpowers/plans/。

# 1f. 匯入「儲存訓練資料」資料夾（spine-ai-report.html 存出的 capture 資料夾）→ Images/capture_YYYYMM/
#     先 --dry-run 看結果；檢查項目與命名見下方「匯入儲存訓練資料」
python import_training_capture.py <capture 資料夾> --dry-run
python import_training_capture.py <capture 資料夾> --allowlist-out endplate_training_data/manifests/training_allowlist_<日期>.json

# 2. 重生 train/val split（從 Images/ 掃描配對）
#    分組 regex 也收 CAP<14 碼>-<角色>（匯入影像每張各自一組）
python regenerate_splits.py --group-regex '(?:^|/)(CAP\d{14}-[a-z]+|\d{8}|[CL]\d{5})[^/]*$'

# 只用醫師審閱過的資料：依審閱結果建立以 SHA-256 鎖定的訓練 allowlist。
python build_training_allowlist.py --review-manifest Images/20260802pair_review.json --output endplate_training_data/manifests/training_allowlist_20260802.json --approve-stem 91000020L1 --approve-stem 91000084 --approve-stem 91000052 --approve-stem 91000064

# 預覽依病人分組的切分結果，不改動 train/val JSON。
python regenerate_splits.py --allowlist endplate_training_data/manifests/training_allowlist_20260802.json --group-regex '(?:^|/)(CAP\d{14}-[a-z]+|\d{8}|[CL]\d{5})[^/]*$' --dry-run

# 3. 訓練（單模型）
python train_vertebra_model.py --epochs 30 --unfreeze-epoch 5

# 3b. 訓練（5-fold ensemble，~100 分鐘；先停睡眠 powercfg /change standby-timeout-ac 0）
#     預設依 8 位病歷號或 C/L+5 位 dataset ID 做 group-aware folds（匯入的 CAP<14 碼>-<角色> 每張各自一組）。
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

### 匯入儲存訓練資料（import_training_capture.py，2026-12-14）

把 `spine-ai-report.html`「儲存訓練資料」存出的資料夾（格式見下方「儲存訓練資料（2026-12-14）」）匯入 `Images/`。設計：`docs/superpowers/specs/2026-12-14-training-capture-import-design.md`。

```bash
python import_training_capture.py <capture 資料夾> [--dry-run] [--holdout <manifest> ...] [--allowlist-out <新檔>] [--allowlist-in <舊檔>]
```

- `--dry-run`：只列出每張的結果，不複製、不寫紀錄與 allowlist。
- `--holdout`：外部測試集清單。預設檢查 `endplate_training_data/manifests/` 裡**全部** `holdout_*.json`（2026-12-14 修訂，與 `regenerate_splits.py` 一致）；可重複指定，只檢查指定的清單（指定的檔不是 holdout 清單也會停止）。
- `--allowlist-out`：寫一個新的 allowlist，內容是舊 allowlist 加上這批匯入的影像與 JSON 的 SHA-256；舊檔不修改，新檔已存在時拒絕。舊檔預設是檔名排序最後的 `training_allowlist_*.json`，也可用 `--allowlist-in` 指定。
- **逐張檢查，不符合就拒絕並點名原因，不中止整批**：
  - 三個檔齊全。
  - `<id>.json` 的 `imageInfo.sha256`、`pixelSha256` 等於 PNG 本身（r-channel-v1）。標註工具重存過的檔也會通過。
  - `<id>.json` 有 `vertebrae`。
  - `ai/<id>.json` 的 `sourcePixelSha256` 前 8 碼等於 `<id>` 的 8 碼；沒有這個欄位就拒絕。
  - `role`、`region` 與 `<id>` 一致。
  - `savedAt` 可以解析。
- **外部測試集**：拿 `ai/<id>.json` 的 `sourcePixelSha256` 比 holdout 影像的像素指紋（與 `export_medsam_onnx.rchannel_fingerprint` 同算法），`sourceSha256` 比 holdout 的 `image.sha256`，任一相符就不匯入。找不到清單、或任一清單不是 JSON 物件、holdout 原圖讀不到、不是 PNG、PNG 帶 EXIF 方向（eXIf 不是 1，瀏覽器會旋轉而指紋對不上）、清單不完整時，整批停止（exit 3），什麼都不寫。
- **重複**：以下三種情況都不匯入：
  - 原圖已在 `Images/`（PNG 像素指紋或檔案雜湊相同，跳過 `_json_backups/`；`capture_*/` 裡先前匯入的 CAP PNG 也比，把匯入過的影像再拿去報告頁重存也會被擋），或已在先前的匯入紀錄裡。
  - 同一批裡同一張原圖出現兩次：兩張都拒絕。
  - 目標檔名已經存在：不覆蓋。
- **命名與位置**：複製到 `Images/capture_YYYYMM/CAP<YYYYMMDDHHMMSS>-<角色>.png`／`.json`。時間取 `ai/<id>.json` 的 `savedAt`，**換算成 UTC**；資料夾的年月也取 UTC。PNG 位元組不變，JSON 只把 `imageInfo.filename` 改成新檔名。同一批有兩張會得到同一個新主檔名時，兩張都拒絕。
- **病人分組**：醫師 2026-12-14 核定，不同條件、姿勢視為不同病人，所以每張匯入影像各自一組，分組鍵是完整的 `CAP<14 碼>-<角色>`。`regenerate_splits.py` 的 `HOLDOUT_GROUP_REGEX` 與 `train_vertebra_model_cv.py` 的 `DEFAULT_GROUP_REGEX` 都已收這個格式，病歷號與 `[CL]\d{5}` 的行為不變。
- **AI 輸出**：留在原 capture 資料夾，不複製進 `Images/`（避免被當成缺影像的標註）。匯入紀錄寫有 capture 資料夾路徑與 `ai/<id>.json` 檔名，可以回頭查。
- **匯入紀錄**：寫在 `endplate_training_data/manifests/capture_import_<YYYYMMDD-HHMMSS>.json`（不進 git），內容包括：
  - 每張的狀態：imported／duplicate／already_imported／holdout／rejected，以及原因。
  - 新舊檔名。
  - PNG、原 JSON、新 JSON 的 SHA-256。
  - `sourcePixelSha256`、`sourceSha256`。
- **exit code**：
  - 0：完成（含部分跳過或拒絕）。
  - 2：參數或環境錯誤，複製任何檔之前就停止。例如 capture 資料夾不存在或放在 `Images/` 裡；allowlist 找不到、輸出檔已存在、或輸出位置的上層不是資料夾；先前的匯入紀錄讀不到或格式不對。
  - 3：外部測試集檢查失敗。
  - 4：影像已匯入，但新 allowlist 寫不出來。匯入紀錄會先寫，失敗時在紀錄裡補記 `allowlistError`，修正後要另外重建 allowlist。
- **已知限制**：
  - **外部測試集病人的影像不要用「儲存訓練資料」流程儲存。** 外部測試集排除只認得位元組完全相同或像素完全相同的影像。從剪貼簿貼上會重新編碼，`sourceSha256` 一定不同；截圖、縮放、裁切、存成 JPEG 都會改變像素。這些情況腳本都認不出來。
  - 已匯入的 CAP 影像不會再拿日後新增的外部測試集清單重新比對；新增 holdout 清單時，要自己確認先前的匯入紀錄（`sourcePixelSha256`／`sourceSha256`）沒有落在新清單裡。
  - 重複比對只有 PNG 會比像素指紋；`Images/` 裡的 JPG 只比檔案雜湊（瀏覽器與 OpenCV 的 JPEG 解碼結果可能不同），DICOM 不比。原圖如果是 JPG 或 DICOM 而且已在 `Images/`，可能判斷不出重複，匯入前請自己確認。
  - 複製到一半中斷（斷電、磁碟錯誤）時，已複製的檔不會寫進匯入紀錄。下次執行會因為目標已存在而拒絕那幾張（不覆蓋），要先手動刪掉 `Images/capture_YYYYMM/` 裡那幾個 `CAP…` 檔再重跑。
- 測試：`python -m pytest tests/test_import_training_capture.py`（合成影像，不碰真實 `Images/`）。

---

## AI 輔助報告頁：程式說明

`spine-ai-report.html` 是單一 HTML 檔，用 Chrome 直接打開即可使用（`file://`，不需要 Python 或伺服器）。操作步驟見上方「工作流程」1e，這一節說明程式怎麼運作。

### 整體流程

```
上傳 1–2 張影像（側照，或 flexion + extension）
  → 遮罩病歷號／日期區域（只有塗黑後的影像會送出）
  → 第一階段：全景圖 + 腰薦／胸腰兩張錨點圖 → 每節椎體外框、S1 位置、前方朝向、定性所見
  → 第二階段：每個椎間交界一張放大裁切圖（加格線、拉對比）→ 每節 4 個角點
  → 驗證器把不合理的點改成 null，該節標成紅色「需人工標點」
  → 醫師核對節段命名（可改名、拖曳或補點），每張按「節數已確認」
  → 規則引擎計算 → 電報體英文報告 ＋ 未評估清單 ＋ v2.3 JSON 匯出
```

- **第一階段**送 3 張圖：全景（不拉對比，每 200 px 一條格線）、腰薦交界（影像高度 55–100%）、胸腰交界（0–45%），後兩張拉對比、每 100 px 一條格線。格線標的都是原圖像素座標。回傳 `bodies[]`（`bbox`、`discBelow`、`ribAttached`、`shapeNote`）、`suggestedS1Index`、`anteriorDirection` 與 `qualitative`（spondylosis、facet 關節病變、Baastrup、骨密度、內固定、椎體成形術、主動脈鈣化等）。
- **第二階段**：`stage2CropBoxes` 為最上面那節的上終板切一張，之後每對相鄰椎體切一張。x 取兩節外框聯集左右各外推 50% 寬，y 各外推上、下節自身高度的 50%。裁切圖放大不超過 2 倍、長邊不超過 1400 px，以 1–99 百分位拉對比，每 25 px 一條格線。所有裁切圖放在同一個請求裡送出，每張前面附文字說明：涵蓋哪幾節、原圖像素範圍、前方在左或右。
- **節段命名**一律取第一階段的 `suggestedS1Index`（第二階段不覆寫）。醫師改名時用 `assignLabels` 整串平移，點位不動；改名、重跑後都要重新按「節數已確認」。

### 程式區塊

頁面由 7 個 `<script id=...>` 組成：1 個 JSON 資料區塊、5 個不碰 DOM 的純函式區塊（可以用 node 直接測試）與主介面 `app-main`。Python 評估程式也讀同一份 prompt。

| 區塊 | 內容 | 主要函式／欄位 |
|---|---|---|
| `pipeline-prompts` | JSON：兩階段的 system／user prompt 與 JSON schema、預設遮罩 `maskDefaults`、錨點裁切 `anchorCrops`、`effort`（兩階段都是 high） | `llm_eval/html_blocks.py` 的 `read_json_block` 讀同一個區塊，瀏覽器與評估不會各改各的 |
| `pipeline-core` | API 縮圖尺寸、裁切範圍、回傳驗證、命名、v2.3 匯出 | `apiResizedSize`、`stage2CropBoxes`、`cropZoom`、`validateStage1`、`validateStage2`、`assignLabels`、`toLevels`、`toV23Export` |
| `rules-core` | 判讀規則與門檻 `RULES`（只用角點計算） | `axesOpposed`、`vertebraHeights`、`fractureFinding`、`segmentGeometry`、`listhesisFinding`、`narrowingFindings`、`wedgeAngleFinding`、`lordosisFinding` |
| `report-core` | 把每張影像的判讀結果組成電報體報告 | `analyzeImage`、`dynamicFindings`、`buildReport` |
| `api-client` | 依模型分流到 Anthropic／OpenAI、載入 SDK、組請求、呼叫、schema 轉換、錯誤分類與遮蔽 | `providerOf`、`createClient`、`buildRequest`、`buildOpenAIRequest`、`toStrictSchema`、`denullOptional`、`callStage`、`classifyError`、`redact` |
| `ui-core` | 遮罩覆蓋檢查、影像規劃與拉對比、請求內容、未評估清單、報告文字框狀態、匯出組裝 | `stage1Plan`、`stage2Plan`、`stretchLut`、`computeNeedsManual`、`uncheckedLines`、`composeReport`、`mergeQualitative`、`buildExport`、`maskCoverage`、`reportView`、`studyChangeReport`、`runStartCheck`、`pasteTargetRole`、`isTextInputTarget`、`contextTargetBody`、`contextMenuItems`、`contextAddItems`、`insertPosition`、`insertLevel`、`removeLevel`、`refitBox`、`addPrompt` |
| `app-main` | DOM、Canvas、拖曳與流程控制 | `maskedCanvas`、`renderGrid`、`runImage`、`startRun`、`relabel`、`setConfirmed`、`updateReport`、`exportJson`、`saveTraining` |

`validateStage1` 要求至少 7 節、`index` 連續、外框在影像內且由上往下排列、S1 下方至少還有兩節、`anteriorDirection` 為 left 或 right，不合格就整張失敗。`validateStage2` 把落在該張裁切圖外的點、前後順序與前方朝向矛盾的點、上終板不在下終板上方的點改成 null，並把該節列入 `needsManual`。

### API 呼叫方式

- 瀏覽器直接呼叫 Anthropic API：從 jsdelivr 動態載入釘選版本的 `@anthropic-ai/sdk`（`+esm`），以 `dangerouslyAllowBrowser: true` 建立 client，金鑰由醫師在頁面輸入。
- 模型預設 `claude-opus-5-6`，下拉選單可改選 `claude-opus-5-5`（前一版，可切回）或 `claude-sonnet-5-5`。每張影像記錄要求的模型與每次呼叫實際回應的模型；兩者不同時頁面會標示，匯出 JSON 也會寫入 `servedModels`。
- Claude Opus 5.6 自 2026-12-22 起試用，只離線試跑過一次（11 張調整集，結果見 `llm_eval/README.md`），網頁上的實際呼叫尚未實測；安全界線也比 5.5 高。可能遇到三種情況，對策都是在下拉選單改選 Claude Opus 5.5 後重試：
  - 輸出不符合指定格式（`stop_reason` 為 `schema_enforcement_failed`）：這次輸出會被捨棄，但仍會計費。
  - HTTP 400 提到資料保留：Opus 5.6 需要 API 帳戶設定 30 天資料保留，可到 Anthropic Console 調整，或改選 Opus 5.5。
  - 拒答（`stop_reason` 為 `refusal`）：安全分類較嚴，可改選 Opus 5.5 或改為人工標註。
- 要整個退回前一版：把 `spine-ai-report.html` 內 `UiCore.DEFAULT_MODEL` 改回 `'claude-opus-5-5'`，選單的「預設」標記會跟著移到 5.5。在下拉選單改選 Opus 5.5 只對目前這個分頁有效，重新整理頁面後會回到預設的 5.6。
- `buildRequest` 組出請求，`callStage` 以 `client.beta.messages.stream(...).finalMessage()` 送出。請求用 `output_config.format`（`json_schema`）強制結構化輸出，`output_config.effort` 取自 `pipeline-prompts`。`max_tokens` 第一階段 32000、第二階段 16000，不送 thinking 參數。另帶 server-side fallback beta（`fallbacks: 'default'`），主要模型無法服務時，可能由伺服器端改用備援模型回應。
- 影像以 base64 PNG 送出，並設定 `oversized_image: 'error'`，不讓 API 自行縮圖。送出前先在本機檢查尺寸（長邊 ≤ 2576 px、以 28 px 為一格估算不超過 4784 格），超過就停止，不會送出。
- `callStage` 遇到 `stop_reason` 為 `refusal` 時顯示拒絕類別，建議換模型或改人工標註；`max_tokens` 視為截斷；`schema_enforcement_failed`（Opus 5.6 的輸出不符合格式）會捨棄輸出並提示重試；其他不是 `end_turn` 的停止原因一律不解析；只讀最後一個文字區塊，沒有文字區塊或 JSON 無法解析視為 `invalid_json`。頁面不會自動重跑失敗的階段，失敗的影像有個別的「重試這張」鈕，由醫師決定是否再付費呼叫。

#### Provider 分流（GPT-6.3 Astra）

- `providerOf(model)`：`gpt-` 開頭走 OpenAI，其餘走 Anthropic。`createClient(key, importFn, provider)` 依 provider 載入釘選的 `@anthropic-ai/sdk@1.20.0` 或 `openai@7.74.0`（jsdelivr `+esm`）；OpenAI client 設 `maxRetries: 0`（SDK 不自動重送付費請求）與 20 分鐘 timeout（非串流呼叫，推理 high 可能要好幾分鐘）。
- `callStage` 依 `params.model` 分流，兩條路徑都回傳 `{ json, usage, model, stopReason, latencyMs, responseId }`（`responseId`＝Claude message id 或 OpenAI response id，沒有時為 null；只用於儲存訓練資料），錯誤都交給 `classifyError`，所以 `pipeline-core`、`rules-core`、`report-core` 完全不用改。`model` 是實際回應的模型（servedModel），記入進度區與匯出的 `servedModels`；OpenAI 若回帶日期的 snapshot id（例如 `gpt-6.3-astra-2026-12-11`），以前綴比對視為同一個模型，不會標成備援。匯出的 `method` 寫 `GPT two-stage (gpt-6.3-astra)`。
- OpenAI 路徑用 `client.responses.create`（Responses API，非串流）：`system` 改放 `instructions`；影像區塊轉成 `input_image`（data URL、`detail: 'original'`），文字轉成 `input_text`；`reasoning.effort` 取自 `pipeline-prompts`（兩階段都是 high）；`max_output_tokens` 為 Claude 版的 1.5 倍（第一階段 48000、第二階段 24000，因為推理 token 也算在內）；`store: true`（2026-12-14 起，供在 OpenAI 後台查看）；不送 temperature。
- 影像沿用送 Claude 的同一批（已依 Claude 上限縮過，長邊 ≤ 2576 px）。送出前從 PNG 標頭讀寬高，以 32 px 為一個 patch 檢查不超過 OpenAI original 模式的 30,000 patches，超過就停止，不讓 OpenAI 縮圖。
- `toStrictSchema(schema)`：純函式，送 OpenAI 前把 `pipeline-prompts` 的 schema 轉成 strict 相容格式（不改動原物件，Claude 照舊用原 schema）：每層 object 的所有屬性列入 `required`、加 `additionalProperties: false`；原本可選的屬性改成可為 null（`type` 加 `'null'`、`enum` 加 `null`，`$ref`／`anyOf` 包成 `anyOf: [..., {type:'null'}]`）；遇到 `allOf`、`not`、`if/then/else`、`dependentRequired` 等不支援的關鍵字直接拋錯。現有兩份 schema 本來就全部 required，轉換後內容不變。
- `denullOptional(json, schema)`：OpenAI 回傳後、交給 `validateStage1`／`validateStage2` 之前，只刪除「原本可選、被改成可為 null」且值為 null 的欄位（視同欄位不存在）。原本就允許 null 的欄位（第二階段無法判定的角點）保留。
- 回應解析順序：`status: 'incomplete'`（`max_output_tokens` → 截斷；`content_filter` → 拒答）→ 內容有 `refusal` → 拒答（顯示拒答文字）→ 取 `output_text`（沒有便利屬性時串接 `output[].content[]` 的 `output_text`）並解析 JSON。
- 錯誤：OpenAI 的錯誤回應沒有 CORS 標頭，瀏覽器只看得到 Connection error，所以 SDK 已載入、請求已送出後的連線類失敗都顯示同一句「無法讀取 OpenAI 的回應。可能原因：API key 無效、專案未開通 gpt-6.3-astra、額度不足、請求格式不被 OpenAI 接受，或網路中斷…（請到 OpenAI 後台的 Logs 頁面查看）」。逾時另有類別（`timeout`，提醒可能已計費、重試會再收費）；TypeError 等程式錯誤歸為 `internal`，不當成連線問題；回應狀態不是 `completed`／`incomplete`／`failed`（例如 cancelled、queued）時另有錯誤。CDN 載不到 SDK 另有專屬訊息。401／403／404 `model_not_found`／429 的中文訊息仍保留，供將來讀得到錯誤回應時使用。
- `toStrictSchema` 另外拒絕 `oneOf`、`prefixItems`，並檢查巢狀不超過 10 層（根層算第 1 層，每進一層 properties 或 items 加 1）。
- `llm_eval/openai_format_check.mjs`：因為瀏覽器讀不到錯誤，另用這支 Node 腳本確認請求格式。放在 `llm_eval/` 而不是 `tests/`，因為它會付費呼叫 API、讀 `.env`，和 `run_two_stage.py` 同類，不屬於可隨時重跑的免費測試。

### 判讀規則

門檻都在 `rules-core` 的 `RULES`。解剖方向由角點語意（前上、後上、前下、後下）決定，不依賴影像左右。

| 項目 | 規則與門檻 | 報告用語 |
|---|---|---|
| 滑脫（listhesis） | 上節後下角相對下節後上角，沿上下終板角平分線方向的位移 ÷ 下節上終板寬；絕對值 ≥ 8% 才報（2026-12-21 起，依據見 `docs/research/2026-12-21-listhesis-measurement.md`）。前滑依 Meyerding（≤25%、≤50%、≤75%、≤100%、>100% 為 Grade 1–5），後滑 ≤25% Mild、≤50% Moderate、其餘 Severe。上下兩節都在第一階段回報的內固定範圍內的節段不報 | `Grade 1 spondylolisthesis of L4 on L5.`、`Mild retrolisthesis of L2 on L3.` |
| 椎間盤狹窄 | 三條規則取聯集：① 終板前或後緣重疊；或（至少 3 個節段時）小於相鄰節段平均的 0.6 倍；② L1/2→L4/5 逐節比較，下方 < 上方 × 0.9（容差 10%）；③ L4/5 應該最大，小於 L1/2–L3/4 最大值 × 0.9 就算。L5/S1 不參與 ①～③ 的比較，只有終板重疊時才報 | `L4/5 disc space narrowing.`（第一階段有退化性終板變化時改成 `Degenerative disc disease with ...`） |
| 前楔形壓迫性骨折 | 前緣高 ÷ 後緣高（Genant）：< 0.8 為可能、< 0.75 為確定。只判 L1–L5（T12 只有下終板） | `L1 compression fracture cannot be excluded.`、`L1 compression fracture.` |
| 楔形角（wedge angle） | 相鄰終板夾角：L1/2 > 8°、L2/3 > 14°、L3/4 > 18°、L5/S1 > 25°（White & Panjabi；文獻平均 21.6°），其他節段（T12/L1、L4/5）> 20°。只在單張側照模式報 | `Increased L3/4 wedge angle, 20 degree.` |
| 前凸角（lordosis） | T12 下終板到 L5 下終板：< 20° 為 loss、> 45° 為 hyper。只在單張側照模式報 | `Loss of lordosis.`、`Hyperlordosis.` |
| 過度活動（hypermobility） | 同一節段 flexion 與 extension 的夾角差 > 12°，內固定節段（定義同上）不判。所有節段兩張都量得到且沒有過度活動時，才寫 `No obvious hypermobility.` | `L4/5 hypermobility, with approximately 15-degree angular change.` |
| 動態滑脫用語 | 兩張同方向：取較大者，不加後綴；方向相反：各寫一行，分別加 `, during flexion.`／`, during extension.`；只有一張有滑脫：加該張的後綴；另一張同節段量不到：同樣加後綴，並列入未評估清單提醒醫師 | `Grade 1 spondylolisthesis of L4 on L5, during flexion.` |
| 前後角點對調防呆 | 兩條終板軸（各自由後往前）方向相反，或夾角 > 60°（前凸角用 > 90°），就不計算該椎體／節段，列入未評估清單「前後角點方向不合理」；前凸角另列「T12 與 L5 下終板方向相反，未評估前凸角」（僅單張側照模式），請醫師人工核對 | 不寫入報告 |
| `No definite compression fracture.` | 沒有任何骨折所見、所有影像都沒有需人工標點的椎體，而且每張的 L1–L5 都完成評估，三者同時成立才寫 | — |

報告第一行是 `L-S Spine (Lat.):` 或 `L-S Spine (Flex.+Ext.):`。沒有評估到的椎體與節段（缺節、需人工標點、方向不合理、只有一張量得到）由 `uncheckedLines` 列在複製鈕上方，報告本身不會寫「正常」來帶過。

### 頸椎側照（C-spine）

在「1. 影像與設定」選「頸椎」，流程同腰椎（遮罩、兩階段標註、醫師核對節段命名、拖曳修正、電報體英文報告、v2.3 JSON 匯出 `spineType: 'C'`），差別如下。腰椎的提示詞、schema、規則與報告組裝都沒有改動。

- **錨點**：以 C2 為起點由上往下數（`suggestedC2Index`），第一階段另回報 `lowestVisibleLevel`（最下面一節完整可見的椎體）與 `regionCheck`（影像看起來是頸椎、腰椎或其他）。部位與影像不符時顯示提醒並停止該張，不送第二階段；反過來，腰椎模式送進頸椎影像找不到 S1 時，錯誤訊息會提示改選頸椎。錨點圖是「顱頸交界」與「頸胸交界」兩張放大裁切。
- **第二階段**：比腰椎多裁一張最下可見椎體的下終板（`bottom`），否則曲度與最下一個椎間盤無法計算。
- **補點**：C7、T1 被肩膀擋住或模型漏列時，頁面會列出缺少的節段，醫師按「補這一節」自己標；最下節的角點也可用右鍵補點。
- **兩張模式（flexion + extension）**：曲度（前凸）用 extension 那張量，flexion 不量曲度。
- **最下節被肩膀擋住**：T1 上終板不可見時，報告加一行 `*Below Cn couldn't be evaluated at lateral view.`（Cn 為最下面一節完整可見的椎體，含 C7；模型說可見但角點待補的節也算在內）；曲度改用 C2 到最下可見節，門檻不變，C7/T1 椎間盤不評估。`*Below Cn` 由醫師核對後的角點推得，偏離 spec §5.3。
- **只列在未涵蓋清單、不寫進報告的項目**：只有 facet 關節病變而沒有 uncovertebral 的所見、滑脫超過 25%（不寫百分比，也不套 Meyerding）、只有後緣錯位（前緣未同向 ≥ 5%）的頸椎節段、第一階段回 `unclear` 的項目（atlantoaxial、咽後軟組織等）、沒有描述的植入物、含數字或量測的模型自由文字（附帶所見、植入物描述）、缺漏或不合法的定性欄位（`hardware`／`otherIncidental` 整欄缺漏不當成「沒有」）、本身量不到、或相鄰節段都量不到（融合節段不當比較基準）而無法判讀的 hypermobility 節段。報告不寫 mm 與 %，數字只有 hypermobility 的整數角度。除了回 `unclear` 的項目，這些項目（包含只有後緣錯位的頸椎節段）出現時報告不會寫 `Unremarkable bony structure.`。
- **第二階段被驗證器拒絕的節**：模型說完整可見（`lowestVisibleLevel` 以上）或第二階段點位被拒絕的節，列為需人工補點（紅框），不當成被肩膀擋住、不併進 `*Below Cn`；醫師補齊角點後紅框才消失。
- **下終板看不到（被肩膀擋住）**：模型說某節完整可見（或該節第二階段被拒絕）但其實下終板被肩膀擋住時，側欄在該紅框節旁會有「下終板看不到（被肩膀擋住）」按鈕（只出現在最下一節完整椎體以下的紅框節）；按下表示該節（含）以下看不到，不再要求補點，報告改寫 `*Below` 上一節（需重新按「節數已確認」，可按「取消（重新要求補點）」復原；T1 上終板已標出時不提供）。
- **曲度至少要 C2–C4**：最下只量得到 C3 下終板時不量曲度，列入未涵蓋清單。
- **植入物節段**：hardware 列出不連續的節（例如 C4、C6）時，中間的節段也視為固定、不判讀；報告文字仍只寫列出的節。

| 項目 | 規則與門檻（醫師 2026-12-13 核定） | 報告用語 |
|---|---|---|
| 曲度 | C2 下終板與最下可見椎體下終板的 Cobb 角（前凸為正）：< 10° 為 loss，≤ −10° 為 reversal | `Loss of lordosis of spine.`、`Reversal of lordosis of spine.` |
| 滑脫 | 沿上下終板角平分線投影，以下節上終板寬的 % 計：後緣位移 ≥ 10% 且前緣同方向位移 ≥ 5% 才報；只有後緣錯位（前緣未同向 ≥ 5%）的列入未涵蓋清單、不寫進報告；超過 25% 只列未涵蓋清單（依據見 `docs/research/2026-12-21-listhesis-measurement.md`） | `Grade I spondylolisthesis of C3/4.`、`Mild retrolisthesis of C3/4.` |
| 椎間盤狹窄 | 每節前後緣平均高度，和 C2/3–C4/5 中最高的那節比較：< 0.75 ×；最高節本身不判；C2/3–C4/5 都量不到時該張不判狹窄並列入未涵蓋清單 | `Degenerative disc disease with C5/6/7 disc space narrowing.` |
| 壓迫變形 | C3–C7 的前高 ÷ 後高（Genant 精神，C2 不判）：< 0.8 suspect，< 0.75 mild | `Suspect mild C5 collapse.`、`Mild C5 collapse.` |
| hypermobility | 僅兩張模式。每節分別算 flexion 與 extension 的節段角取變化量，與任一側相鄰節段的變化量相差 > 11° 即判陽性；最上、最下節段只和單側比；融合節段（hardware 或 ankylosis）不判也不當比較基準。全部可量且無陽性才寫 `No obvious hypermobility.` | `Mild C4/5 hypermobility, angle change about 15 degree.` |
| 動態滑脫 | 兩張各自算；兩張都有不加後綴，只有一張有則加 `during flexion`／`during extension` | `Grade I spondylolisthesis of C3/4 during flexion.` |
| 前後角點對調防呆 | 沿用腰椎：相鄰終板軸方向相反或夾角 > 60° 就不判讀，列入人工核對 | 不寫入報告 |

比較門檻前先四捨五入到 1e-6，避免浮點雜訊跨過邊界。連續節段用斜線串起來（`C5/6/7` 表示 C5/6 與 C6/7），不連續用逗號。

**hypermobility 門檻的出處與限制**：「與相鄰節段變化量相差 > 11°」依醫師核定的 spec §8 實作，引用 White 1975。但門檻查證檔 `docs/research/2026-12-13-cervical-thresholds.md` §3-1 指出，White 1975 的兩個門檻（> 3.5 mm 位移、> 11° 旋轉差）都是量在單張片（resting 或 flexion 或 extension）上的值，不是 flexion 與 extension 之間的變化量。這個數字因此只是暫用值，供醫師日後調整（調整處為 `cspine-rules` 區塊的 `C_RULES.hypermobilityDiffDeg`）。

**評估狀態**：頸椎提示詞第一版已做離線評估（2026-12-14，20 張）：節段命名院內 9/11、NHANES 8/9；角點誤差中位數院內 28 px、NHANES 114 px；3 張模型回報角點無法辨識。頸椎輸出和腰椎一樣只是草稿，節段命名與每個角點都要人工核對。細節見 [llm_eval/README.md](llm_eval/README.md)。

### 安全與隱私

- **API Key**：Anthropic 與 OpenAI 各一個欄位，都只存在這個分頁的記憶體（輸入框為 password 型別），不寫入 localStorage、sessionStorage、IndexedDB 或 cookie，也沒有「記住」選項，重新整理就要重填。錯誤訊息由固定字串加 HTTP 狀態碼組成；API 回傳的說明經 `redact` 遮蔽 `sk-` 開頭的字串（含 `sk-ant-`、`sk-proj-` 與 OpenAI 訊息裡半遮的 `sk-xxxx****yyyy`）與兩個欄位目前的金鑰，最多保留 300 字。
- **只送塗黑後的影像**：`maskedCanvas` 先把遮罩區塊塗黑，所有全景圖與裁切圖都從這張塗黑影像切出，用完即清除。預設遮罩是左上與左下角的病歷號／日期區域，可拖曳調整或「遮罩恢復預設」。
- **遮罩確認**：送出前檢查預設區域是否仍被完整覆蓋（只檢查覆蓋範圍，不會辨識影像上的文字）；未完整覆蓋時跳出確認視窗。等待 SDK 載入期間遮罩若被改動，送出前會再問一次。
- **重複送出防呆**：執行中再按開始鈕不會有動作，避免重複付費呼叫。
- **報告閘門**：每張影像都按下「節數已確認」才會產生報告，並開放複製與匯出。取消確認、改名或重跑後，手動修改過的報告會保留，但標示可能過時，不能複製或匯出。
- **跨檢查的手動報告（C1）**：換影像、換模式或整批重跑時，如果報告有手動修改，會詢問是否清除。選「取消」時文字保留，但標成上一份檢查的報告，直到醫師按「重新產生報告」或「保留為本次報告」之前都不能複製或匯出；清空文字也不會解除。關閉分頁前若有手動修改，瀏覽器會先詢問。

### 儲存訓練資料（2026-12-14）

報告區「匯出 v2.3 JSON」旁的「儲存訓練資料」，啟用條件同匯出（每張影像都按下「節數已確認」）。原本的匯出不變。存出的資料夾可以直接給標註工具（`spinal-annotation-web.html`）開啟與修正，也可以由 `regenerate_splits.py` 配對（醫師 2026-12-14 核可的格式，見設計文件的修訂節）。`<id>` = `部位_原圖像素雜湊前8碼_角色`（例如 `C_3fa9c1d2_neutral`；用原圖的雜湊，改遮罩後重存也同名）。每張影像三個檔：

```
<選的資料夾>/
├── <id>.png        遮罩後的原尺寸全圖（就是送模型的那張；塗黑送出時與儲存時遮罩的聯集）。不存原圖
├── <id>.json       校正後標註：與「匯出 JSON」相同的 v2.3，imageInfo 描述這個 PNG
└── ai/<id>.json    AI 輸出（子資料夾 ai）
```

- `<id>.json` 的 `imageInfo`：`filename` = `<id>.png`；`sha256`、`pixelSha256`、`size` 都是寫出的 PNG 本身的值（標註工具因此直接配對通過），`lastModified` 為 null；原圖的雜湊另存為 `sourceSha256`、`sourcePixelSha256`。
- `ai/<id>.json`：模型名稱、提示詞版本、部位、模式、角色、儲存時間（`savedAt`）、API 回應識別碼（Claude message id／OpenAI response id，可對照後台 logs）、第 1、2 階段原始 JSON、第 2 階段模型原本給的點（第 2 階段結果寫入時深拷貝的校正前快照）、被驗證器拒絕的節（含模型原本的座標）、needsManual（AI 當時與儲存時）、醫師標示的「下終板看不到」、最後的報告文字與未涵蓋清單、`sourceSha256`／`sourcePixelSha256`，以及送出時（`image.masks`）與儲存時（`image.masksAtSave`）的遮罩。
- 資料夾：Chrome 用 File System Access API。第一次按時選資料夾（讀寫），handle 存在這台電腦瀏覽器的 IndexedDB，旁邊顯示資料夾名稱與「更換資料夾」；之後每次開頁面第一次儲存時，若尚未授權，Chrome 會跳一次「允許」詢問。儲存中不能換部位、換模式或重新標註。
- 同一個 `<id>` 再存一次直接覆蓋；但既有 `ai/<id>.json` 屬於另一張原圖（`sourcePixelSha256` 不同）或無法讀取時不覆蓋，訊息會寫出是哪張影像。寫檔失敗時也會寫出是哪張影像（角色與 `<id>`）沒存成，新檔失敗不留空檔。
- 不完整寫入的判讀：`ai/<id>.json` 最後寫；`<id>.json` 的 `exportDate` 等於 `ai/<id>.json` 的 `savedAt`，才是同一次儲存完整寫出的。這條只適用於還沒在標註工具重存過的檔：標註工具重存 `<id>.json` 時會換新 `exportDate`，也不會保留 `sourceSha256`／`sourcePixelSha256`。
- 用標註工具修正後存回原檔，請經由 `annotation-viewer.html` 的批次模式開啟（帶完整路徑）；直接用檔案選擇開 `<id>.json` 再「存回原檔」時，工具會同時找到 `<id>.json` 和 `ai/<id>.json` 而拒絕存檔（不會覆蓋錯檔）。
- 不支援選資料夾的瀏覽器改為下載三個檔：`<id>.png`、`<id>.json`、`<id>.ai.json`（下載沒有子資料夾，AI 輸出改用 `.ai.json` 結尾）。
- 沒有像素雜湊的影像不儲存（不退回用檔名命名）。
- **訓練匯入注意**：`regenerate_splits.py` 會把 `<id>.png` 配 `<id>.json`，`ai/` 裡的 JSON 找不到同名影像，只計入 missing_image、不會配對。但它剔除外部測試集與病人分組都靠檔名開頭的病歷號，`<id>` 沒有病歷號，所以這兩項都不會套用。**不要把 capture 資料夾直接放進 `Images/`**；請用 `import_training_capture.py` 匯入（見「工作流程」後的「匯入儲存訓練資料」）。它依同一個 `<id>` 讀 `ai/<id>.json` 的 `sourcePixelSha256`／`sourceSha256` 排除外部測試集，不依 `<id>.json` 裡的 source 欄位（在標註工具重存過後就沒有了），並把檔名改成可分組的 `CAP<14 碼>-<角色>`。

隱私：檔名與內容不含原始檔名、病歷號或 API Key；但遮罩外若還有燒入資訊會一起存進 PNG，存前要確認遮罩。資料夾位置由醫師決定。

### 測試

指令見「工作流程」1e 的「驗證」：
- **node 單元測試**：`tests/spine_ai_*.test.js` 共 10 個檔，對應 `api-client`、`pipeline-core`、`report-core`、`rules-core`、`ui-core`、頸椎的 `spine_ai_cspine_{pipeline,rules,report,ui}.test.js`，以及儲存訓練資料的 `spine_ai_training_capture.test.js`，直接載入 HTML 裡的區塊測試。要逐檔執行（`node --test tests/` 會失敗）。
- **pytest**：計分器、HTML 區塊讀取、`llm_eval/imaging.py`（與瀏覽器版的裁切和縮圖數學逐值相同），以及頸椎評估的 `tests/test_llm_eval_cspine.py`。
- **Chrome 端到端測試**：`tests/chrome_ai_report_smoke.mjs` 用合成影像，以 `window.__SPINE_AI_MOCK__` 取代 Claude（不連網、不需金鑰），在真實 Chrome 走完標註、確認節數、改名、拖曳角點、報告與匯出，並檢查實際送出的影像已塗黑、連點開始鈕只送出一次、C1 詢問與兩張模式的 hypermobility。mock 依 `meta.provider` 回應 Anthropic Message 或 OpenAI Response；G 系列檢查選 GPT 才顯示 OpenAI key 欄、請求形狀、送出影像的遮罩區仍為黑色、完整跑完並產生報告、匯出 `servedModels`、帶日期 id 不顯示備援，以及 Connection error 的訊息。
- **頸椎 Chrome 端到端測試**：`tests/chrome_ai_report_cspine_smoke.mjs` 用 `tests/fixtures/ai_report_cspine_mock.json` 的 mock 走頸椎單張與兩張流程、部位切換的 C1 詢問、`regionCheck` 不符的提示與腰椎模式送頸椎的新錯誤訊息（不連網、不需金鑰）。用真實 key 跑頸椎影像一律由醫師本人操作。
- **儲存訓練資料 Chrome 端到端測試**：`tests/chrome_ai_report_training_smoke.mjs` 把 `window.showDirectoryPicker` 換成記憶體裡的假資料夾，檢查三個檔的檔名與內容（PNG 原尺寸、送出時與儲存時的遮罩區都是黑色、`<id>.json` 等於匯出且 imageInfo 是 PNG 的雜湊、`ai/<id>.json` 有模型原本的點與回應 id）、覆蓋與碰撞保護、權限詢問（含已授權不詢問）與拒絕、寫檔失敗點名影像且不留空檔、更換資料夾、重新標註清除快照、沒有 `showDirectoryPicker` 時改為下載（頸椎＋Claude、腰椎＋GPT、兩張模式，都是 mock），最後在標註工具載入寫出的 PNG，`validateAnnotationForCurrentImage` 直接通過。
- **CORS 探測**：`tests/chrome_ai_report_cors_probe.mjs` 確認 `file://` 頁面能連到 API（Anthropic 預期 401；加參數 `ai-report-probe-openai.html` 探 OpenAI，預期 cors-or-network，原因見上）；醫院電腦上則手動開 `ai-report-probe.html`，看到 401 即代表連得到。

### llm_eval（離線評估）

`llm_eval/` 是同一套兩階段做法的 Python 版：`run_two_stage.py` 讀 `pipeline-prompts` 批次呼叫 API，`imaging.py` 負責遮罩、縮圖與裁切（與 `pipeline-core` 逐值相同），`score_corners.py` 和醫師標註比對計分。結果一律用 caseNN 代號輸出。評估關卡、各輪 prompt 調整與最終決定見 [llm_eval/README.md](llm_eval/README.md)。

### 已知限制

這個頁面的輸出只是**草稿**：評估關卡沒有通過，節段命名與每個角點都要醫師看過，每一行報告所見也都要自行核對。成本、關卡數字與 AI 角點和醫師角點的報告比對結果，見「工作流程」1e 的說明，這裡不重複。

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
│   ├── import_training_capture.py   # 匯入「儲存訓練資料」資料夾 → Images/capture_YYYYMM/（排除外部測試集與重複）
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
├── 測試（AI 報告頁，頸椎部分）
│   ├── tests/spine_ai_cspine_pipeline.test.js   # 頸椎命名、boundary、第一／二階段驗證
│   ├── tests/spine_ai_cspine_rules.test.js      # 頸椎 5 項規則與門檻邊界
│   ├── tests/spine_ai_cspine_report.test.js     # 頸椎報告組裝順序、句型、未涵蓋清單
│   ├── tests/spine_ai_cspine_ui.test.js         # 部位選擇、補這一節、未評估清單
│   ├── tests/chrome_ai_report_cspine_smoke.mjs  # 頸椎 Chrome 端到端（mock，不連網）
│   ├── tests/fixtures/stage2_crop_cases_cspine.json
│   ├── tests/fixtures/ai_report_cspine_mock.json
│   └── tests/test_llm_eval_cspine.py            # 頸椎離線評估（錨點、計分、region C）
│
├── 測試（AI 報告頁，儲存訓練資料）
│   ├── tests/spine_ai_training_capture.test.js  # id、三個檔的內容組裝、API 回應 id
│   ├── tests/chrome_ai_report_training_smoke.mjs # Chrome 端到端（假資料夾、權限、下載退回、兩張）
│   ├── tests/chrome_ai_report_restore_smoke.mjs  # Chrome：上一頁／重新整理後控制項與 JS 狀態一致、key 欄為空
│   └── tests/test_import_training_capture.py     # 匯入腳本：檢查、外部測試集、重複、改名、allowlist、分組 regex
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
| 2026-12-21 | spine-ai-report.html：上一頁／還原分頁／重開瀏覽器後，Chrome 填回的模型、部位、模式與 JS 狀態不符（選 GPT 卻顯示 Anthropic key 欄、顯示頸椎卻跑腰椎）；改為 `autocomplete="off"`＋`pageshow` 以狀態為準同步，key 欄一律清空；新增 `tests/chrome_ai_report_restore_smoke.mjs` | — |
| 2026-12-14 | `import_training_capture.py`：把「儲存訓練資料」資料夾匯入 `Images/capture_YYYYMM/`，命名為 `CAP<UTC 14 碼>-<角色>`；排除外部測試集與重複，寫匯入紀錄，可另寫新的 allowlist；分組 regex 收 `CAP…` | — |
| 實驗 (12-14) | spine-ai-report.html：「儲存訓練資料」按鈕（`<id>.png`＋`<id>.json`＋`ai/<id>.json` 存到醫師選的資料夾，標註工具可直接配對） | — |
| 實驗 (12-14) | spine-ai-report.html：頸椎側照支援（部位選擇、C2 錨點、頸椎規則與報告；離線評估命名院內 9/11、NHANES 8/9） | — |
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
