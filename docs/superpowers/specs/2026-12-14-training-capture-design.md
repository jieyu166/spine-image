# 「儲存訓練資料」按鈕：簡短設計（2026-12-14，醫師核可）

## 目的
醫師每次在 `spine-ai-report.html` 校正完 AI 標點後，把「遮罩後影像＋校正後角點＋AI 原始輸出」留在醫院電腦的固定資料夾，日後當訓練資料、也能分析 AI 錯在哪。OpenAI／Anthropic 後台的 log 只有模型輸入輸出，沒有醫師校正，所以留存必須在網頁做。

## 已核定
- **影像**：存遮罩後的圖（原尺寸，就是實際送模型的那張；遮罩區塗黑）。不存原圖。〔2026-12-14 修訂：塗黑「送出時」與「儲存時」遮罩的聯集，見文末〕
- **方式**：Chrome 的 File System Access API。實測（2026-12-14）Chrome 以 file:// 開本機 html 時 `isSecureContext === true`，`showDirectoryPicker` 可用。
- **按鈕**：在「匯出 JSON」旁加「儲存訓練資料」，啟用條件同匯出（全部影像節數已確認）。原本的「匯出 JSON」不變。
- **資料夾**：第一次按時選資料夾（readwrite），handle 存在 IndexedDB；旁邊顯示資料夾名稱與「更換資料夾」。之後每次開頁面第一次儲存時呼叫 `requestPermission`（Chrome 會跳一次允許）。
- **每張影像三個檔**（`<id>` = `部位_像素雜湊前8碼_角色`，例如 `C_3fa9c1d2_neutral`）：〔2026-12-14 修訂：檔名與 imageInfo 改為標註工具可直接配對的格式，見文末；以下 1–3 為原設計〕
  1. `<id>_masked.png`：遮罩後全圖。
  2. `<id>.json`：與「匯出 JSON」相同的 v2.3 校正結果，但 `imageInfo.filename` 改成 `<id>_masked.png`，不留原始檔名。
  3. `<id>_ai.json`：模型名稱、提示詞版本、部位、模式、角色、儲存時間、API 回應識別碼（OpenAI response id／Claude message id，可對照後台 logs）、第 1 階段原始 JSON、第 2 階段模型原本給的點（校正前快照）、被驗證器拒絕的點、needsManual、醫師標示的「看不到」、最後的報告文字與未涵蓋清單。
- **重複**：同一 `<id>` 再存一次直接覆蓋。
- **不支援的瀏覽器**：退回一次下載這三個檔。〔修訂後下載檔名：`<id>.png`、`<id>.json`、`<id>.ai.json`〕
- **隱私**：檔名與內容不含病歷號或原始檔名；遮罩外若還有燒入資訊會一起存，醫師存前要確認遮罩。資料夾位置由醫師決定。

## 留給實作者
- 校正前快照的保存時機（第 2 階段結果寫入時深拷貝一份）。
- 寫檔錯誤（權限被拒、磁碟錯誤）的訊息文字，要能看出哪張沒存成功。
- 測試：純函式（檔名、三個檔的內容組裝）用 node:test；Chrome smoke 用假的 directory handle 或 mock `showDirectoryPicker` 驗證寫出的三個檔內容。

## 修訂（2026-12-14，醫師核可）：存成標註工具與訓練流程可直接使用的格式

偏離上面原設計的部分，以此節為準：

- **檔案配置**：資料夾內 `<id>.png`（遮罩後影像）＋ `<id>.json`（校正後標註，同主檔名，標註工具與 `regenerate_splits.py` 直接配對）＋ `ai/<id>.json`（AI 輸出，放子資料夾 `ai`，以 `getDirectoryHandle({create:true})` 建立）。下載退回時檔名為 `<id>.png`、`<id>.json`、`<id>.ai.json`。
- **`<id>.json` 的 imageInfo 描述寫出的 PNG**：`filename` = `<id>.png`；`sha256`、`pixelSha256` = 該 PNG 本身的檔案雜湊與像素雜湊（r-channel-v1，與標註工具相同算法），所以 `validateAnnotationForCurrentImage` 直接通過；`size` = PNG 位元組數；`lastModified` = null。原圖的雜湊保留為 `sourceSha256`、`sourcePixelSha256`（排除外部測試集用）。
- **`<id>` 不變**：`部位_原圖像素雜湊前8碼_角色`（用原圖、不是 PNG 的雜湊，遮罩改了重存也同名）。
- **遮罩（隱私）**：PNG 塗黑送出時（`aiOriginal.masks`）與儲存時（`im.masks`）遮罩的聯集。`ai/<id>.json` 的 `image.masks` 是送出時的遮罩，另記 `image.masksAtSave`。
- **覆蓋保護**：既有 `ai/<id>.json` 的 `sourcePixelSha256` 與這張原圖不同（前 8 碼碰撞）或無法解析時不覆蓋，訊息點名影像。
- **不完整寫入的判讀**：`ai/<id>.json` 最後寫；`<id>.json` 的 `exportDate` 等於 `ai/<id>.json` 的 `savedAt` 才是同一次儲存寫完整的。新檔寫入失敗時移除空檔。
- **訓練匯入**：`regenerate_splits.py` 的外部測試集剔除與病人分組都依檔名開頭的病歷號（`HOLDOUT_GROUP_REGEX`），`<id>` 不含病歷號，所以不會套用；匯入這個資料夾當訓練資料前，必須另以 `sourceSha256`／`sourcePixelSha256` 排除外部測試集。
