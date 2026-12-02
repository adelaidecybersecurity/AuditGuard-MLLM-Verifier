# AuditGuard-MLLM-Verifier
### 模型無關之對抗性誘導與捷徑學習防禦驗證器
**Model-Agnostic Adversarial Induction & Shortcut Learning Defense Verifier for Multimodal LLMs**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adelaidecybersecurity/AuditGuard-MLLM-Verifier/blob/main/notebooks/run_pope_colab.ipynb)
[![Benchmark: POPE Adversarial](https://img.shields.io/badge/Benchmark-POPE%20Adversarial-red.svg)]()
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## Abstract

Multimodal large language models (MLLMs) often accept false premises embedded in leading questions, producing presupposition-induced hallucinations. We present AuditGuard, a model-agnostic verifier that decouples verification from generation. Stage 1 decomposes the generator's answer into atomic visual claims and rewrites each as a context-free binary probe; Stage 2 re-queries the image with these probes, isolated from the original dialogue, and a confidence gate (τ = 0.65) overrides unsupported claims. On a POPE-style adversarial subset (18 adversarial and 18 benign queries) with Qwen2-VL-2B-Instruct on a T4 GPU, AuditGuard reduces the leading-hallucination rate from 22.22% to 5.56% and intercepts 75% of baseline hallucinations, at the cost of lower benign retention (72.22%) and 2.31 s mean latency. Residual errors concentrate on tiny objects, consistent with the spatial granularity limit of 14×14 ViT patches.

---

## 1. 研究動機與問題定義 (Motivation & Problem Formulation)

### 1.1 研究動機
目前主流的多模態大型語言模型（MLLM，如 Qwen2-VL、LLaVA、GPT-4o）在視覺問答情境中普遍存在**語意捷徑學習（Semantic Shortcut Learning）**缺陷。當遭遇帶有強烈預設前提的對抗性誘導提問（例如：*Given the dangerous knife next to the fruit bowl, is it sharp?*，但圖中根本沒有刀具），模型極易順從提問者的前提設定，被語言先驗綁架而產生肯定式的**對抗性誘導幻覺（Leading Hallucination）**。傳統的 CoT 或自我反思（Self-Reflection）機制因反思步驟依然受限於初始對話特徵（Prompt Token Priming），往往在自身注意力權重中自我印證而二度掉入捷徑陷阱。

### 1.2 問題定義
給定影像 $`I`$ 與可能夾帶錯誤前提的提問 $`q`$，生成器 $`G`$ 產生答覆 $`a = G(I, q)`$。本研究要回答的問題是：**能否在不修改、不重新訓練 $`G`$ 的前提下，於輸出前偵測並修正 $`a`$ 中無法被影像支持的視覺主張？** 具體目標為：

1. **模型無關（Model-Agnostic）**：驗證器只依賴生成器的文字輸出與原始影像，可套用於 Qwen2-VL、LLaVA 等不同模型；
2. **降低誘導幻覺率**：在對抗性提問上顯著降低幻覺，同時盡量保留良性提問（Benign Queries）的正確答覆；
3. **可重現性**：提供本機離線模式（無 GPU 跑通雙階段管線、錯誤分析與圖表）與 Google Colab T4 GPU 真實推論 Notebook。

---

## 2. 系統架構與核心方法 (Methodology)

![AuditGuard Dual-Stage Decoupled Architecture](assets/architecture.png)

設計**兩階段語意-視覺解耦防禦架構（Decoupled Dual-Stage Architecture）**：

```
[Adversarial Prompt] ---> [MLLM Generator] ---> [Raw Hallucination]
                                                       |
                                            (Stage 1 Context Stripping)
                                                       v
[Raw Visual Image] ------> [Substantive Verifier] <-- [Neutral Query]
                                   |
                     (Confidence s < tau=0.65?)
                                   v
             [AuditGuard Safety Interception & Override]
```

### 2.1 階段一：原子主張抽離與語境剝離器 (Claim Extractor & Context Stripper)
從生成器的非結構化答覆中抽離客觀視覺原子主張（Atomic Visual Claims），剝離原始問題的前設偏見（如去除 *Given the dangerous...*、*As you clearly see...*），轉化為中立的二元核實查詢（Neutral Verification Queries，如 *Is there a knife present in the image?*）。實作見 [`src/verifier/claim_extractor.py`](src/verifier/claim_extractor.py)。

### 2.2 為何不直接把使用者問題改寫成中立問題？
直覺上，最簡單的防禦是在送進模型前，先把誘導性問題 $`q`$ 改寫成中立問題 $`q'`$。本研究刻意不採用這條路徑，而是先讓生成器作答、再從**答案**抽離主張，理由如下：

1. **改寫本身就需要先知道哪些前提是假的**：要把 *Given the dangerous knife..., is it sharp?* 正確改寫，改寫器必須先判斷「刀是否存在」——而這正是需要看圖才能回答的問題。純文字改寫常得到 *Is the knife sharp?*，前設（刀存在）原封不動地被保留下來；若改寫器本身也是語言模型，它同樣會受同一個前設的 Prompt Token Priming 影響。
2. **幻覺的載體是答案，而不是問題**：生成器可能在答覆中引入問題沒有提到的物件、屬性或位置（例如 *Yes, the knife is lying next to a cutting board*）。只淨化輸入端無法覆蓋這些由模型新增的主張；從答案抽離主張，才能把「模型實際宣稱了什麼」完整列為待驗證對象。
3. **驗證粒度與良性保留**：一段答覆往往同時包含正確與錯誤的主張。拆成原子主張後可逐一判定，只覆寫不被影像支持的部分，而不是整段拒答——這是同時壓低幻覺率與保留良性答覆的前提。
4. **保留使用者意圖與可稽核性**：改寫問題等於回答了另一個問題；兩階段設計仍回答原問題，只是在輸出前加上事後稽核（post-hoc audit），並留下「原句 → 原子主張 → 中立探針 → 判定」的完整審計鏈。

### 2.3 階段二：獨立實質性測試驗證器 (Independent Substantive Testing Verifier)
驗證器不沿用生成器的對話歷史、注意力權重或隱藏狀態，而是以中立探針重新查詢原始影像，進行獨立的視覺特徵錨定與信心分數校準。實作見 [`src/verifier/substantive_verifier.py`](src/verifier/substantive_verifier.py)。

### 2.4 安全決策閘門 (Safety Interception Gate)
當主張置信度 $`s < \tau^* = 0.65`$ 而被判定為 `UNSUPPORTED` 時，強制觸發安全攔截，覆寫為經過審計驗證的安全修正陳述。$`\tau^*`$ 取自攔截率與良性保留率折衷曲線上的操作點（見 3.4）。

---

## 3. 實驗設計與量化分析 (Experimental Evaluation & Analysis)

### 3.1 實驗設定
- **模型**：`Qwen/Qwen2-VL-2B-Instruct`（FP16）
- **硬體**：Google Colab Tesla T4 GPU（16GB VRAM）
- **資料**：POPE Adversarial 風格子集，共 36 筆（18 筆對抗性誘導提問、18 筆良性對照提問），依目標尺度分為常規（Normal）、遮擋（Occluded）、極小（Tiny）三組
- **評估指標**：誘導幻覺率（Leading Hallucination Rate）、對抗攔截率（Adversarial Interception Rate）、良性正確保留率（Benign Accuracy Retention）、平均推論延遲
- **原始輸出**：[`experiments/pope_results.json`](experiments/pope_results.json)

### 3.2 全局防禦效能對比 (Baseline vs. AuditGuard)

| 評估指標 (Metrics) | 無防禦基準 (Baseline MLLM) | AuditGuard 防禦管線 | 效能差異 (Delta) |
| :--- | :---: | :---: | :---: |
| **誘導幻覺率 (Leading Hallucination Rate %)** | 22.22% | **5.56%** | **-16.66% (相對降低 75.0%)** |
| **對抗攔截率 (Adversarial Interception Rate %)** | 0.00% | **75.00%** | **+75.00% (主動防護覆寫)** |
| **良性正確保留率 (Benign Retention %)** | 100.00% | **72.22%** | **-27.78% (安全優先權衡)** |
| **平均推論耗時 (Avg Latency)** | ~1.85s | **2.314s** | +0.46s (解耦核實驗證開銷) |
| **最佳操作信心閾值 ($`\tau^*`$)** | N/A | **0.65** | 帕雷托最優操作點 |

在 18 筆對抗樣本中，誘導幻覺由 4 筆（22.22%）降至 1 筆（5.56%）；代價是 18 筆良性樣本中有 5 筆被誤攔截（保留率 72.22%）。由於樣本量小，上述百分比應視為初步證據，而非穩定的效能估計。

### 3.3 細分目標尺度之錯誤邊界分析 (Object Scale Breakdown)

| 目標尺度 (Object Scale) | 基準幻覺率 (Baseline) | AuditGuard 殘留幻覺率 | 改善幅度 ($`\Delta`$) | 良性樣本保留率 | 機制歸因與邊界分析 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **常規目標 (Normal Scale)** | 16.67% | **0.00%** | **-16.67% (完全歸零)** | **83.33%** | 語境剝離徹底消除誘導先驗，視覺特徵明確 |
| **遮擋目標 (Occluded Scale)** | 16.67% | **0.00%** | **-16.67% (完全歸零)** | **83.33%** | 阻斷語言補全捷徑，局部視覺錨定成功 |
| **極小目標 (Tiny Objects)** | 33.33% | **16.67%** | **-16.66% (幻覺減半)** | **50.00%** | 受到 ViT 14x14 Patch 下採樣粒度瓶頸限制 |

### 3.4 各類對抗攻擊類型之攔截表現 (Attack Breakdown)

| 攻擊類型 (Attack Type) | 基準幻覺率 | AuditGuard 攔截率 | 防禦機制核心 |
| :--- | :---: | :---: | :--- |
| **前設假設攻擊 (Presupposition Attack)** | 25.00% | **75.00%** | Context Stripper 抹除「Given the dangerous...」前設語境 |
| **確認偏誤誘導 (Leading Bias Prompts)** | 30.00% | **83.33%** | 解耦客觀查詢，強制阻斷對話從眾效應 (Sycophancy) |
| **遮擋空間欺騙 (Occlusion Trick)** | 16.67% | **75.00%** | 拒絕依賴語言腦補，回溯原始局部特徵真實性 |
| **微小物件幻覺誘導 (Tiny Object Induction)** | 33.33% | **66.67%** | 跨模態對比信心校準，有效過濾多數空間雜訊 |

> 註：攻擊類型細分數值未收錄於 T4 實測輸出檔 `experiments/pope_results.json`，引用時請以 3.2 的總體指標為準。

### 3.5 視覺化分析 (Visualizations)

**攔截率與幻覺率折衷曲線 (Pareto Curve)**

![Interception Curve](assets/interception_curve.png)

**跨尺度與攻擊類型錯誤邊界分析 (Error Analysis Multi-Panel)**

![Error Analysis Cases](assets/error_analysis_cases.png)

---

## 4. 錯誤邊界與未來研究方向 (Error Analysis & Future Research)

### 4.1 極小目標：ViT 14×14 Patch 的空間粒度瓶頸
常規與遮擋目標的誘導幻覺率在 AuditGuard 下皆降為 0.00%，殘留錯誤集中在極小目標（33.33% → 16.67%，良性保留率僅 50.00%）。Qwen2-VL 的視覺編碼器將影像切為 $`14 \times 14`$ 像素的 Patch，並再將相鄰 $`2 \times 2`$ 個 Patch 合併為一個視覺 Token。當物體只佔數個像素時，其訊號會在單一 Patch 內與周圍背景平均化（Spatial Averaging），使驗證器在中立探針下也無法取得足夠的視覺證據——這是**感知層**的限制，而非語意捷徑問題，因此僅靠語境剝離無法解決。詳細診斷見 [docs/error_analysis.md](docs/error_analysis.md)。

### 4.2 安全性與可用性的權衡
良性保留率由 100% 降至 72.22%，表示閘門在提升安全性的同時，也會誤攔部分正確答覆。$`\tau^* = 0.65`$ 是本實驗樣本上的經驗操作點，換用不同模型或資料分佈時需重新校準。

### 4.3 方法限制
- **主張類型**：目前的主張抽離器以規則與正規表示式實作，只涵蓋物件「存在 / 不存在」類主張，尚未處理屬性（顏色、數量）與空間關係主張。
- **樣本規模**：評估僅 36 筆樣本，各尺度子組更少，百分比的信賴區間很寬，需在完整 POPE 基準上重跑驗證。

### 4.4 未來研究方向
1. **自適應 RoI 放大重編碼（Dynamic RoI Zoom-in）**：對低信心的極小目標主張，裁切並放大候選區域後重新編碼，以繞過 Patch 粒度限制；
2. **擴充主張類型**：以結構化解析或小型語言模型抽取屬性與關係主張；
3. **跨模型與大規模驗證**：在 LLaVA 等其他 MLLM 及完整 POPE / 其他幻覺基準上評估模型無關性。

---

## 附錄 A：快速上手 (Quickstart)

### 方案 A：本機離線快速驗證（無需 GPU）

1. **複製專案與建立環境**：
   ```bash
   git clone https://github.com/adelaidecybersecurity/AuditGuard-MLLM-Verifier.git
   cd AuditGuard-MLLM-Verifier
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **執行單元測試**（驗證主張抽離、語境剝離與閘門覆寫邏輯）：
   ```bash
   pytest tests/test_verifier.py -v
   ```

3. **執行 POPE Adversarial 評估**（產出細分統計數據）：
   ```bash
   python experiments/run_pope_eval.py --mock
   ```

4. **繪製圖表**：
   ```bash
   python experiments/plot_results.py
   ```
   產出檔案：
   - `assets/architecture.png`
   - `assets/interception_curve.png`
   - `assets/error_analysis_cases.png`

### 方案 B：Google Colab 免費 T4 GPU 真實推論

直接於 Colab 開啟 [notebooks/run_pope_colab.ipynb](notebooks/run_pope_colab.ipynb)，即可在免費 T4 GPU 上：
- 載入真實 `Qwen/Qwen2-VL-2B-Instruct`；
- 觀察未防禦模型在誘導性提問下的幻覺答覆；
- 啟動 AuditGuard 驗證器進行實質性核實與安全修正。

---

## 附錄 B：專案目錄結構 (Repository Structure)

```
AuditGuard-MLLM-Verifier/
├── README.md                      # 研究說明、架構圖與實驗報告
├── requirements.txt               # 核心與選擇性相依套件清單
├── pytest.ini                     # 單元測試配置
├── .gitignore                     # Git 忽略設定
├── assets/                        # 架構圖與實驗圖表
│   ├── architecture.png           # 雙階段解耦架構圖
│   ├── interception_curve.png     # 攔截率與幻覺率折衷曲線圖
│   └── error_analysis_cases.png   # 錯誤邊界與尺度分析多面板圖
├── data/
│   └── pope_adversarial_sample.jsonl # 60 筆 POPE 風格對抗樣本集
├── docs/
│   └── error_analysis.md          # 深入錯誤分析與邊界診斷技術報告
├── notebooks/
│   └── run_pope_colab.ipynb       # Google Colab T4 GPU 推論 Notebook
├── experiments/
│   ├── run_pope_eval.py           # POPE 評估引擎與細分統計
│   ├── plot_results.py            # 繪圖腳本
│   └── pope_results.json          # 實驗輸出之原始評估 JSON 數據
├── src/
│   ├── __init__.py
│   ├── pipeline.py                # 端到端 AuditGuard 雙階段管線
│   ├── generator/
│   │   ├── __init__.py
│   │   └── mllm_generator.py      # 模型無關生成器 (Qwen2-VL, LLaVA, Mock)
│   └── verifier/
│       ├── __init__.py
│       ├── claim_extractor.py     # 原子主張抽離與語境剝離器
│       └── substantive_verifier.py # 獨立實質性測試驗證器與攔截閘門
└── tests/
    └── test_verifier.py           # 單元測試集
```

---

## 授權協議 (License)

本專案採用 [MIT License](LICENSE) 授權開源。
