# 訓練匯入腳本：簡短設計（2026-12-14，醫師核可）

## 目的
把 `spine-ai-report.html`「儲存訓練資料」存出的資料夾（`<id>.png`、`<id>.json`、`ai/<id>.json`；`<id>` = `L|C_<原圖像素雜湊前8碼>_<角色>`）安全地匯入既有訓練資料 `Images/`，讓 `regenerate_splits.py` 與 `train_vertebra_model*.py` 直接使用。

## 已核定
- **腳本**：`import_training_capture.py <capture資料夾> [--dry-run] [--allowlist-out <path>] [--holdout <manifest>]`（~~holdout 預設最新的 `endplate_training_data/manifests/holdout_*.json`~~〔2026-12-14 修訂：預設檢查全部 holdout 清單（`endplate_training_data/manifests/holdout_*.json`）；`--holdout` 可重複指定，只檢查指定的清單；任一清單的原圖讀不到仍整批停止〕）。
- **逐張檢查（不符合就拒絕並點名）**：三個檔齊全；`<id>.json` 的 `imageInfo.sha256`／`pixelSha256` 與 PNG 本身一致（r-channel-v1）；`ai/<id>.json` 有 `sourcePixelSha256`（或 `sourceSha256`）且與 `<id>` 的前 8 碼相符。
- **排除外部測試集**：以 `ai/<id>.json` 的 `sourcePixelSha256` 比 holdout 影像的 r-channel 指紋（與 `export_medsam_onnx.rchannel_fingerprint` 同算法），`sourceSha256` 比 holdout 的 `image.sha256`；任一相符就不匯入。holdout 原圖讀不到時整批停止（fail closed）。
- **排除重複**：同一原圖已在 `Images/` 訓練資料（像素指紋相同）或已匯入過（依匯入紀錄）就跳過。
- **改名與位置**：複製到 `Images/capture_YYYYMM/`，主檔名 `CAP<ai/<id>.json 的 savedAt，14 碼 YYYYMMDDHHMMSS>-<角色>`（例如 `CAP20261214093012-flexion`），PNG 與 JSON 同主檔名；JSON 的 `imageInfo.filename` 同步改名。AI 輸出不複製進 `Images/`（避免被掃描成缺影像），保留在匯入紀錄引用的原 capture 資料夾。
- **病人分組（醫師 2026-12-14）**：不需要擋「外部測試集病人的新片」或合併「同一病人不同天」；**不同條件、姿勢視為不同病人**。所以每張影像各自一組：分組鍵為完整的 `CAP\d{14}-<角色>`。`regenerate_splits.py` 的 `HOLDOUT_GROUP_REGEX` 與 CV 的 `DEFAULT_GROUP_REGEX`（`train_vertebra_model_cv.py`）擴充接受此格式，既有病歷號與 `[CL]\d{5}` 行為不變。
- **匯入紀錄**：`endplate_training_data/manifests/capture_import_<YYYYMMDD-HHMMSS>.json`，列匯入／跳過／拒絕（含原因）、新舊檔名、PNG 與 JSON 的 sha256、`sourcePixelSha256`。
- **allowlist（選用）**：`--allowlist-out` 時，以最新的 `training_allowlist_*.json`（或 `--allowlist-in`）加上這批匯入的影像與 JSON sha256，寫成新的 allowlist 檔（不改舊檔）。
- **`--dry-run`**：只列出結果，不複製、不寫紀錄。
- **進度回饋**：逐張印出進度與結果。

## 隱私
`Images/`、`endplate_training_data/` 的資料與紀錄不 commit（確認既有 .gitignore）；程式與測試只用合成資料。
