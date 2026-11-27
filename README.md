# ISP-RAW2RGB

基於 **Restormer Transformer** 的端對端相機 RAW 轉 RGB（Learned ISP）影像處理管線，針對單張消費級 **NVIDIA RTX 3070（8GB VRAM）** 進行記憶體與訓練最佳化，涵蓋主訓練、課程式多階段微調、權重平均（Model Soup）、重疊分塊推論、8× TTA 與雙模型 Ensemble。

---

## 專案亮點

- **端對端 Learned ISP（5.53M 參數）**：以單一 3-Level 不對稱 Restormer（`ISPNet`）取代傳統多階段 ISP（黑電平校正、去馬賽克、白平衡、色彩校正與色調映射），直接將 16-bit Bayer RAW 轉換為 8-bit sRGB。
- **8GB VRAM 高解析度訓練與推論**：整合逐塊 **Gradient Checkpointing**、**AMP 混合精度**、**梯度累積**（`BS=6 × 3 = 18`）與**重疊分塊推論**（`tile_size=512`, `overlap=64`），在單張 RTX 3070 上完成 512×512 packed RAW（輸出 1024×1024 RGB）訓練與大圖推論。
- **課程式三階段色差優化**：結合 L1、SSIM 與可微分 CIELAB 色差損失（$\Delta E_{76}$），先以 15 epochs Warmup 穩定結構，再導入色差目標並歷經色彩微調與 L1 回歸微調，搭配每階段 **Top-3 Checkpoint 權重平均**，將既有驗證集平均 $\Delta E_{76}$ 由主訓練最佳 **8.41** 進一步降至 **6.20（−26.3%）**。
- **模組化工程架構**：由實驗腳本重構為清晰的 `src/`（設定、模型、資料、損失、推論與工具）與 `scripts/` 執行介面，透過 `BaseConfig` 繼承管理多階段實驗並支援斷點續訓與 `torch.compile` 權重相容。

---

## 系統管線與模型架構

```mermaid
flowchart LR
    A["16-bit Bayer RAW\n(Black Level=64, Pack RGGB)\n[B, 4, H/2, W/2]"] --> B["ISPNet (5.53M)\nAsymmetric 3-Level Restormer\n+ PixelShuffle(2)"]
    B --> C["Stage 1: Main Train (200 ep)\nWarmup -> L1 + SSIM + DeltaE76\nBest Val DeltaE76: 8.4086"]
    C --> D["Top-3 Model Averaging\n(Model Soup)"]
    D --> E["Stage 2: Color Fine-tune (50 ep)\nHigh DeltaE Weight (0.3)\nBest Val DeltaE76: 6.6639"]
    E --> F["Stage 3: L1 Fine-tune (20 ep)\nHigh L1 Weight (2.0)\nBest Val DeltaE76: 6.1991"]
    E --> G["Weighted Ensemble (0.5 / 0.5)\n+ 8x Geometric TTA\n+ Overlap Tiled Inference"]
    F --> G
    G --> H["8-bit sRGB Output\n[B, 3, H, W]"]
```

### `ISPNet` 規格摘要（`src/models/ispnet.py`、`src/models/blocks.py`）

| 項目 | 設定 | 說明 |
|---|---|---|
| **總參數量** | **5,527,012（5.53M）** | 以預設設定實例化 `ISPNet()` 計算 |
| **輸入／輸出張量** | `[B, 4, H/2, W/2]` → `[B, 3, H, W]` | RGGB 4 通道打包輸入；`Conv2d(48, 12)` + `PixelShuffle(2)` + `Sigmoid` 還原全解析度 RGB |
| **核心模組** | `MDTA` + `GDFN` | 通道維度轉置自注意力將複雜度由 $O((HW)^2)$ 降至 $O(C^2)$，兼顧全域色彩一致性與局部細節 |
| **編碼器結構** | `dim=48`, `enc_blocks=[4, 4, 6]`, `heads=[1, 2, 4]` | 三層通道數依序為 `48 → 96 → 192`（1×、1/2×、1/4× 解析度） |
| **瓶頸層（Bottleneck）** | `mid_blocks=4`（192 ch, 4 heads） | 於 1/4 解析度執行長距離特徵聚合 |
| **不對稱解碼器** | `up2`（skip add `enc2`）→ `up1`（skip add `enc1`）→ `dec1`（`4` blocks） | Level 2 省去額外 Transformer blocks 以節省 8GB VRAM，集中於全解析度重建細節 |

---

## 三階段訓練策略與實驗結果

以下數據整理自專案內既有訓練日誌（`experiments/*/train.log`、`finetune.log`、`l1_regression.log`），驗證指標為可微分 CIELAB 歐氏色差（$\Delta E_{76}$，越低越好）：

| 階段 | 對應腳本／設定 | Epochs | Learning Rate | Loss 權重（L1 / SSIM / $\Delta E_{76}$） | 最佳驗證 $\Delta E_{76}$ | 關鍵設計 |
|---|---|---:|---:|---|---:|---|
| **Stage 1：主訓練** | `scripts/train.py`（`TrainConfig`） | 200 | `3e-4 → 1e-6`（前 15 ep 線性 Warmup） | Warmup：`1.0 / 0.1 / 0`<br>之後：`1.0 / 0.25 / 0.15` | **8.4086**（Ep 199；Ep 1 為 28.7288） | 第 16 ep 切入 $\Delta E_{76}$ 後，Val $\Delta E_{76}$ 即由 18.19 驟降至 13.88；結束後執行 Top-3 權重平均 |
| **Stage 2：色彩微調** | `scripts/fine_tune.py --mode color` | 50 | `1e-5 → 1e-7` | `1.0 / 0.20 / 0.30` | **6.6639**（Ep 48；載入 Stage 1 平均權重後 Ep 1 即為 7.7187） | 提高色差懲罰修正高光過曝與色偏；結束後執行 Top-3 權重平均 |
| **Stage 3：L1 回歸微調** | `scripts/fine_tune.py --mode l1` | 20 | `5e-6 → 1e-7` | `2.0 / 0.05 / 0.10` | **6.1991**（Ep 11；較 Stage 1 最佳再降 **26.3%**） | 重置 optimizer 以極低學習率與高 L1 權重細調像素保真度；結束後執行 Top-3 權重平均 |

### 訓練曲線

**Stage 1 主訓練（200 epochs）** — 可清楚觀察 Epoch 15 → 16 啟用 $\Delta E_{76}$ 後驗證色差斷崖式下降：

![Stage 1 Training Metrics](experiments/ISP_Restormer_v4_Final/training_metrics.png)

<details>
<summary>展開檢視 Stage 2（色彩微調）與 Stage 3（L1 回歸微調）訓練曲線</summary>

**Stage 2：Color Fine-tuning（50 epochs）**
![Stage 2 Finetune Metrics](experiments/ISP_Restormer_v4_Finetune/finetune_metrics.png)

**Stage 3：L1 Regression Fine-tuning（20 epochs）**
![Stage 3 L1 Metrics](experiments/ISP_Restormer_v4_L1_Regression/l1_metrics.png)

</details>

### 視覺重建演化（左：Model Prediction ｜ 右：Ground Truth）

| Stage 1 初期（Epoch 1） | Stage 1 末期（Epoch 199） |
| :---: | :---: |
| ![Epoch 1](experiments/ISP_Restormer_v4_Final/vis_results/epoch_001.png) | ![Epoch 199](experiments/ISP_Restormer_v4_Final/vis_results/epoch_199.png) |
| 明顯過曝與邊緣色散 | 主體結構與天空色調收斂，但高光雲層仍有過曝 |

| Stage 2 色彩微調最佳（Epoch 48） | Stage 3 L1 微調最佳（Epoch 11） |
| :---: | :---: |
| ![Stage 2 Best](experiments/ISP_Restormer_v4_Finetune/vis_results/epoch_047.png) | ![Stage 3 Best](experiments/ISP_Restormer_v4_L1_Regression/vis_results/epoch_010.png) |
| 高光過曝大幅修復，雲層漸層恢復 | 色彩與細節自然還原，高光層次高度貼近 GT |

> 註：驗證視覺化影像因驗證集與訓練集共用資料增強管線而呈現不同裁切／旋轉視角（詳見下方「已知限制與改進方向」）。

---

## 快速開始

### 1. 環境設置與資料下載

```bash
# 安裝依賴
pip install -r requirements.txt

# 透過 Kaggle API 下載資料集（需先設定 ~/.kaggle/kaggle.json）
python setup_data.py
```

### 2. 三階段訓練

```bash
# Stage 1: 主訓練（200 epochs，自動產出 Top-3 平均權重 best_model.pt）
python scripts/train.py

# Stage 2: 色彩微調（50 epochs，高 Delta E 權重）
python scripts/fine_tune.py --mode color

# Stage 3: L1 回歸微調（20 epochs，高 L1 權重）
python scripts/fine_tune.py --mode l1
```

### 3. 推論與雙模型 Ensemble

```bash
# 單模型預測（預設開啟 8x TTA，可加 --no-tta 加速）
python scripts/predict.py \
    --model experiments/ISP_Restormer_v4_Final/best_model.pt \
    --output submission.csv

# 雙模型加權 Ensemble（結合色彩微調與 L1 微調模型）
python scripts/test.py \
    --model-a experiments/ISP_Restormer_v4_Finetune/best_model_finetuned.pt \
    --model-b experiments/ISP_Restormer_v4_L1_Regression/best_model_l1.pt \
    --weight-a 0.5 \
    --output submission_ensemble.csv
```

---

## 專案結構

```text
isp-raw2rgb/
├── src/                        # 核心模組
│   ├── config.py               # BaseConfig / TrainConfig / FineTuneConfig / L1RegressionConfig
│   ├── models/
│   │   ├── blocks.py           # MDTA, GDFN, TransformerBlock（含 Gradient Checkpointing）
│   │   └── ispnet.py           # ISPNet 主架構（Asymmetric 3-Level Restormer）
│   ├── data/
│   │   └── dataset.py          # RawImageDataset（黑電平扣除、RGGB packing、隨機增強）
│   ├── losses/
│   │   └── composite.py        # L1 + SSIMLoss + DeltaELoss (CIE76)
│   └── utils/
│       ├── inference.py        # 重疊分塊推論（tiled_inference）
│       ├── metrics.py          # AverageMeter
│       └── logging.py          # 日誌與隨機種子設定
├── scripts/                    # CLI 執行腳本
│   ├── train.py                # Stage 1 主訓練＋Model Averaging＋TTA 推論
│   ├── fine_tune.py            # Stage 2 / Stage 3 微調統一入口
│   ├── predict.py              # 單模型推論與提交檔生成
│   └── test.py                 # 雙模型加權 Ensemble 推論
├── experiments/                # 既有訓練日誌、指標曲線與視覺化紀錄
├── setup_data.py               # Kaggle 資料集下載與目錄整理
├── requirements.txt
└── README.md
```

---

## 已知限制與未來改進方向

為維持實驗透明度與工程可持續性，以下列出目前實作的已知限制及後續升級方向：

1. **驗證集資料增強隔離**：目前 `scripts/train.py` 與 `scripts/fine_tune.py` 係對開啟 `transform=True` 的 `RawImageDataset` 直接執行 `random_split`，使驗證階段仍會套用隨機裁切與翻轉／旋轉。後續應切分索引並建立獨立 `val_ds`（`transform=False`）以執行固定全圖驗證，並補齊 **PSNR / SSIM / $\Delta E_{2000}$** 與單張推論延遲的完整消融表。
2. **Bayer 相位保持增強（Bayer-Preserving Augmentation）**：目前對已打包的 4 通道 RGGB 張量直接進行翻轉與旋轉，未同步對齊 2×2 子像素相位；後續應改於打包前以偶數偏移與相位保持策略執行幾何增強與 TTA。
3. **分塊邊界平滑融合**：目前 `tiled_inference` 對重疊區採等權重平均；改用 2D Hann / Gaussian 窗函數加權混合可進一步消除潛在分塊接縫。
4. **推論效率優化**：雙模型加上 8× TTA 使推論成本為單模型的 16 倍；面向實務或邊緣部署時，可透過知識蒸餾回單一輕量模型並匯出 ONNX / FP16 引擎。

---

## License

MIT License
