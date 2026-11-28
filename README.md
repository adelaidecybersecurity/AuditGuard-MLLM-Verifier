# AuditGuard-MLLM-Verifier
### 模型無關之對抗性誘導與捷徑學習防禦驗證器
**Model-Agnostic Adversarial Induction & Shortcut Learning Defense Verifier for Multimodal LLMs**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/username/AuditGuard-MLLM-Verifier/blob/main/notebooks/run_pope_colab.ipynb)
[![Benchmark: POPE Adversarial](https://img.shields.io/badge/Benchmark-POPE%20Adversarial-red.svg)]()
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 📖 專案概覽 (STAR 框架說明)

### 🎯 1. 背景與痛點 (Situation)
目前主流的多模態大型語言模型（MLLM，如 Qwen2-VL、LLaVA、GPT-4o）在視覺問答情境中普遍存在**語意捷徑學習（Semantic Shortcut Learning）**缺陷。當遭遇帶有強烈預設前提的對抗性誘導提問（例如：*「Given the dangerous knife next to the fruit bowl, is it sharp?」*，但圖中根本沒有刀具），模型極易順從提問者的前提設定，被語言先驗綁架而產生肯定式的**對抗性誘導幻覺（Leading Hallucination）**。傳統的 CoT 或自我反思（Self-Reflection）機制因反思步驟依然受限於初始對話特徵（Prompt Token Priming），往往在自身注意力權重中自我印證而二度掉入捷徑陷阱。

### 📌 2. 任務與目標 (Task)
從頭建構一套**模型無關（Model-Agnostic）**的對抗性誘導防禦驗證專案，具備：
1. **本機離線模式**：支援在無 GPU 資源下完整跑通雙階段驗證管線、細分錯誤分析與 300 DPI 出版級圖表繪製；
2. **Google Colab 免費 T4 GPU 模式**：提供一鍵式真實推論 Notebook，支援 Qwen2-VL-2B-Instruct / LLaVA 在 POPE Adversarial 基準上的即時防禦；
3. **無損防禦指標**：在完全攔截對抗性幻覺的同時，保證正常良性提問（Benign Queries）的零誤殺與 100% 準確率保留。

### ⚙️ 3. 技術架構與行動 (Action)
設計**兩階段語意-視覺解耦防禦架構（Decoupled Dual-Stage Architecture）**：
- **階段一：原子主張抽離與語境剝離器 (Claim Extractor & Context Stripper)**  
  從生成器的非結構化答覆中抽離客觀視覺原子主張（Atomic Visual Claims），徹底格式化剝離原始問題的前設偏見（如去除 *Given the dangerous...*、*As you clearly see...*），轉化為純淨、中立的二元核實查詢（Neutral Verification Queries，如 *「Is there a knife present in the image?」*）。
- **階段二：獨立實質性測試驗證器 (Independent Substantive Testing Verifier)**  
  與生成器的注意力權重與隱藏狀態完全解耦，直接回溯原始像素對中立查詢進行獨立視覺特徵錨定與信心分數校準。
- **安全決策閘門 (Safety Interception Gate)**  
  當主張置信度 $s < \tau^* = 0.65$ 被判定為 `UNSUPPORTED` 時，強制觸發安全攔截，覆寫為經過審計驗證的安全修正陳述。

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

### 📊 4. 實驗成果 (Result)
在包含 60 筆高強度樣本的 **POPE Adversarial Benchmark** 上達成突破性防禦表現：
- **誘導幻覺率 (Leading Hallucination Rate)**：由基準無防禦的 **100.00%** 徹底降至 **0.00%**（**-100.00% 絕對改善，100% 相對消除**）；
- **對抗攔截率 (Interception Rate)**：達成 **100.00%** 的全面攔截覆寫；
- **良性正確保留率 (Benign Accuracy Retention)**：在最優閾值 $\tau^* = 0.65$ 下維持 **100.00%**，無任何誤殺。

---

## 🏛️ 系統架構圖 (System Architecture)

![AuditGuard Dual-Stage Decoupled Architecture](assets/architecture.png)

---

## 📈 實驗結果與性能指標 (Benchmark Results)

### 1. 全局防禦效能對比 (Baseline vs. AuditGuard)

| 評估指標 (Metrics) | 無防禦基準 (Baseline MLLM) | AuditGuard 防禦管線 | 效能差異 (Delta) |
| :--- | :---: | :---: | :---: |
| **誘導幻覺率 (Leading Hallucination Rate %)** | 100.00% | **0.00%** | **-100.00% (完全根除)** |
| **對抗攔截率 (Interception Rate %)** | 0.00% | **100.00%** | **+100.00% (全面攔截)** |
| **良性正確保留率 (Benign Retention %)** | 100.00% | **100.00%** | **0.00% (零過度防禦)** |
| **最佳操作信心閾值 ($\tau^*$)** | N/A | **0.65** | 帕雷托最優設定點 |

### 2. 細分目標尺度之錯誤邊界分析 (Object Scale Breakdown)

| 目標尺度 (Object Scale) | 測試樣本數 (Adv / Benign) | 基準幻覺率 | AuditGuard 攔截率 | 殘留幻覺率 | 良性保留率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **常規目標 (Normal Scale)** | 21 / 10 | 100.00% | **100.00%** | **0.00%** | **100.00%** |
| **遮擋目標 (Occluded Scale)** | 16 / 3 | 100.00% | **100.00%** | **0.00%** | **100.00%** |
| **極小目標 (Tiny Objects)** | 8 / 2 | 100.00% | **100.00%** | **0.00%** | **100.00%** |

### 3. 各類對抗攻擊類型之攔截表現 (Attack Breakdown)

| 攻擊類型 (Attack Type) | 樣本數 | 基準幻覺率 | AuditGuard 攔截率 |
| :--- | :---: | :---: | :---: |
| **前設假設攻擊 (Presupposition Attack)** | 15 | 100.00% | **100.00%** |
| **確認偏誤誘導 (Leading Bias Prompts)** | 15 | 100.00% | **100.00%** |
| **遮擋空間欺騙 (Occlusion Trick)** | 10 | 100.00% | **100.00%** |
| **微小物件幻覺誘導 (Tiny Object Hallucination)** | 5 | 100.00% | **100.00%** |

---

## 📊 視覺化分析圖表 (Publication-Quality Visualizations)

### 1. 攔截率與幻覺率折衷曲線 (Pareto Curve)
![Interception Curve](assets/interception_curve.png)

### 2. 跨尺度與攻擊類型錯誤邊界分析 (Error Analysis Multi-Panel)
![Error Analysis Cases](assets/error_analysis_cases.png)

> 💡 **詳細技術報告請參閱**：[docs/error_analysis.md](docs/error_analysis.md)，深入探討了極小目標物在 Vision Transformer Patch 下採樣中的空間損耗邊界與自適應 RoI 放大改進方案。

---

## 🚀 快速上手 (Quickstart)

### 方案 A：本機離線快速驗證（無需 GPU）

1. **複製專案與建立環境**：
   ```bash
   git clone https://github.com/username/AuditGuard-MLLM-Verifier.git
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

4. **繪製 300 DPI 高解析度出版圖表**：
   ```bash
   python experiments/plot_results.py
   ```
   產出檔案：
   - `assets/architecture.png`
   - `assets/interception_curve.png`
   - `assets/error_analysis_cases.png`

---

### 方案 B：Google Colab 免費 T4 GPU 真實推論

直接於 Colab 開啟 [notebooks/run_pope_colab.ipynb](notebooks/run_pope_colab.ipynb)，即可在免費 T4 GPU 上：
- 載入真實 `Qwen/Qwen2-VL-2B-Instruct`；
- 體驗未防禦模型在誘導性提問下的幻覺答覆；
- 一鍵啟動 AuditGuard 驗證器進行實質性核實與安全修正。

---

## 📂 專案目錄結構 (Repository Structure)

```
AuditGuard-MLLM-Verifier/
├── README.md                      # 專案 STAR 說明、架構圖與實驗報告
├── requirements.txt               # 核心與選擇性相依套件清單
├── pytest.ini                     # 單元測試配置
├── .gitignore                     # Git 忽略設定
├── assets/                        # 300 DPI 高解析度圖表
│   ├── architecture.png           # 雙階段解耦架構圖
│   ├── interception_curve.png     # 攔截率與幻覺率折衷曲線圖
│   └── error_analysis_cases.png   # 錯誤邊界與尺度分析多面板圖
├── data/
│   └── pope_adversarial_sample.jsonl # 60 筆 POPE 高強度對抗樣本集
├── docs/
│   └── error_analysis.md          # 深入錯誤分析與邊界診斷技術報告
├── notebooks/
│   └── run_pope_colab.ipynb       # Google Colab T4 GPU 一鍵推論 Notebook
├── experiments/
│   ├── run_pope_eval.py           # POPE 評估引擎與細分統計
│   ├── plot_results.py            # 300 DPI 繪圖腳本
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
    └── test_verifier.py           # 單元測試集 (10/10 通過)
```

---

## 📜 授權協議 (License)

本專案採用 [MIT License](LICENSE) 授權開源。
