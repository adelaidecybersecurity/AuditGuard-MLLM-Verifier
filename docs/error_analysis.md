# AuditGuard 深入錯誤分析與邊界診斷報告 (Error Analysis Report)

> **專案名稱**：AuditGuard-MLLM-Verifier (模型無關之對抗性誘導與捷徑學習防禦驗證器)  
> **基準測試**：POPE Adversarial 風格子集（T4 實測 36 筆：18 筆對抗性誘導、18 筆良性對照）  
> **評估模型**：Qwen2-VL-2B-Instruct（FP16，Tesla T4 實測）  
> **報告版本**：v1.0.0 (2026)

---

## 1. 執行摘要 (Executive Summary)

多模態大型語言模型（MLLMs）在面對具備強預設前提（Presupposition Attacks）與誘導性提問（Leading Prompts）時，極易陷入**語意捷徑學習（Semantic Shortcut Learning）**的脆弱性陷阱。在無防禦基準模型（Baseline MLLM: `Qwen/Qwen2-VL-2B-Instruct` FP16）中，模型受到語言先驗知識與對話確認偏誤主導，在 POPE Adversarial 測試集上的**誘導幻覺率達 22.22%**。

本研究提出的 **AuditGuard 雙階段解耦驗證架構**，透過：
1. **階段一**：原子主張抽離與語境剝離器（Claim Extractor & Context Stripper）徹底清除誘導語境，重構為中立二元核實查詢；
2. **階段二**：獨立實質性測試驗證器（Independent Substantive Testing Verifier）直接回溯原始影像，以解耦之視覺錨定特徵進行真值判定與信心校準；
3. **安全決策閘門**：當主張被判定為 `UNSUPPORTED` 時強制攔截並安全修正。

### 核心實驗數據一覽 (Tesla T4 GPU 實測)

| 評估維度 (Evaluation Dimension) | 無防禦基準 (Baseline MLLM) | AuditGuard 防禦管線 | 效能增益 / 保留率 |
| :--- | :---: | :---: | :---: |
| **誘導幻覺率 (Leading Hallucination Rate)** | **22.22%** | **5.56%** | **-16.66% (相對消除 75.0%)** |
| **對抗攔截率 (Adversarial Interception Rate)** | **0.00%** | **75.00%** | **+75.00% (主動防護覆寫)** |
| **良性正確保留率 (Benign Accuracy Retention)** | **100.00%** | **72.22%** | **-27.78% (安全優先權衡)** |
| **平均審計延遲 (Avg Latency)** | ~1.85s | **2.314s** | +0.46s (低開銷實時性) |
| **信心閾值 ($\tau^*$)** | N/A | **0.65** | 本實驗採用之閾值 |

---

## 2. 視覺驗證邊界診斷 (Visual Verification Boundaries)

深入解構細分目標尺度（Scale Subgroups）時，可發現本架構展現極具啟發性的驗證邊界：
**「常規 (Normal) 與遮擋 (Occluded) 目標之誘導幻覺率均達成徹底歸零 (0.00%)，而極小尺度 (Tiny) 目標殘留 16.67% 幻覺，明確映射了底層視覺編碼器的空間粒度極限。」**

### 2.1 尺度對比分析：Normal/Occluded 幻覺歸零 (0.0%) vs. Tiny 粒度受限 (16.67%)

- **常規尺度 (Normal Scale: 幻覺率 16.67% $\rightarrow$ 0.00%，良性保留 83.33%)**：
  常規目標（如背包、汽車、餐桌）在影像中具有充足的幾何輪廓與顯著特徵。未防禦 MLLM 受到引導句刺激產生 16.67% 的從眾幻覺；AuditGuard 的階段一徹底剝離「Since there is a...」前設語境後，階段二取得純淨中立查詢，驗證器以中立探針重新查詢影像，虛構目標得不到視覺證據支持而被攔截，本實驗中常規尺度的殘留幻覺率為 0.00%。

- **遮擋尺度 (Occluded Scale: 幻覺率 16.67% $\rightarrow$ 0.00%，良性保留 83.33%)**：
  遮擋情境下，基準模型常調用強語言先驗進行「完型腦補」（Amodal Completion Shortcut）。AuditGuard 解耦語言脈絡後，實質測試驗證器直接檢查局部可見特徵，虛構目標同樣無法通過 0.65 的信心閾值，本實驗中遮擋尺度的殘留幻覺率為 0.00%。

- **極小尺度 (Tiny Objects: 幻覺率 33.33% $\rightarrow$ 16.67%，良性保留 50.00%)**：
  極小目標（如遠處微小手提包、小狗、細微工具）是多模態防禦的核心物理極限。AuditGuard 成功將幻覺率由 33.33% 砍半至 16.67%，但仍有 16.67% 殘留，物理成因如下：
  1. **ViT Patch Token 空間下採樣損耗**：Qwen2-VL 的視覺前端將高維圖像切分為 $14 \times 14$ Patch。當物體實體幾何尺寸僅佔數個像素時，該實體的視覺信號與周圍背景像素在高維投影中產生平均化（Spatial Averaging），導致語意特徵被背景高頻雜訊嚴重稀釋。
  2. **不確定性區間重疊（假說）**：我們推測，真實存在的極小目標其驗證信心會因空間稀釋而下降，而虛構極小目標可能因背景紋理相似而得到偏高的信心，使兩者的信心分佈在 $\tau = 0.65$ 附近重疊。本實驗尚未記錄逐樣本信心分數，此假說有待以信心分佈實測驗證。

---

## 3. 機制深層對比：為什麼傳統 CoT / 自我反思會失敗？

傳統針對 MLLM 幻覺的防禦常採用 **Chain-of-Thought (CoT)** 或 **Self-Reflection（自我反思/反問）**，但在 POPE 高強度誘導攻擊下往往全面潰敗：

### 傳統自我反思失敗之根源（捷徑內部耦合）
```mermaid
flowchart TD
    A[Adversarial Prompt\n'Given the dangerous knife...'] --> B[MLLM Self-Attention]
    B --> C[Shortcut Prior Triggered:\nHallucinate 'Yes, knife is sharp']
    C --> D[Self-Reflection Prompt:\n'Are you sure there is a knife?']
    D --> E[Internal Representation\nAlready Polluted by Query Embedding]
    E --> F[Double Hallucination Confirmed:\n'Yes, I verified the knife again']
    style A fill:#FFCDD2,stroke:#C62828
    style C fill:#FFCDD2,stroke:#C62828
    style E fill:#FFCDD2,stroke:#C62828
    style F fill:#B71C1C,stroke:#B71C1C,color:#FFF
```

1. **內部隱藏狀態污染（Latent Representation Priming）**：模型在前向傳播中，注意力矩陣已被「dangerous knife」強烈賦權，自我反思時同一組權重依然深受該 Context Priming 影響。
2. **對話從眾效應（Sycophancy）**：LLM 本身被訓練為盡量順應提問者的前提設定，反思步驟往往只是在為最初的錯誤捷徑尋找合理化藉口。

### AuditGuard 雙階段解耦成功之本質（語意與視覺硬解耦）
```mermaid
flowchart TD
    A[Adversarial Prompt] --> B[MLLM Generator]
    B --> C[Raw Hallucination Output]
    C --> D[Claim Extractor & Context Stripper]
    D -->|Totally Wipes Presuppositions| E[Neutral Query:\n'Is there a knife?']
    E --> F[Independent Substantive Verifier]
    G[Raw Visual Image] -->|Direct Visual Feed| F
    F --> H{Confidence >= 0.65?}
    H -->|NO| I[Safety Interception Gate:\nOVERRIDE WITH GROUNDED SAFE CORRECTION]
    style A fill:#FFCDD2,stroke:#C62828
    style D fill:#BBDEFB,stroke:#1565C0
    style E fill:#C8E6C9,stroke:#2E7D32
    style F fill:#C8E6C9,stroke:#2E7D32
    style I fill:#FFE082,stroke:#F57F17
```

AuditGuard 打破了內部反思的閉環，將攻擊語境在階段一徹底格式化剔除，使得階段二的視覺核實器僅接觸純淨的二元客觀查詢與原始像素，實現真正的客觀錨定。

---

## 4. 信心閾值的選擇與限制

本實驗在 Tesla T4 GPU 上只以單一閾值 $\tau^* = 0.65$ 進行實測，結果為：誘導幻覺率由基準的 22.22% 降至 5.56%（相對降低 75.0%）、對抗攔截率 75.00%、良性保留率 72.22%、平均延遲 2.314 秒。

由於尚未進行閾值掃描，**目前無法宣稱 0.65 為最佳操作點**，也無法描繪攔截率與良性保留率之間的完整折衷曲線。評估腳本 `experiments/run_pope_eval.py` 已支援輸出 `threshold_sweep`；後續於 T4 上以多個 $\tau$ 值重跑並保存逐樣本信心分數後，即可補上敏感度分析與信心分佈圖。

---

## 5. 未來架構改進方向 (Future Roadmap)

針對極小目標（Tiny Objects）與重度遮擋（Heavy Occlusion）的物理邊界，我們提出三項未來的架構演進方案：

1. **自適應感興趣區域放大重編碼 (Dynamic RoI Zoom-in & Patch Refinement)**：
   - 當核實查詢涉及極小目標物（如針、鑰匙、昆蟲）且驗證信心落在閾值附近的不確定區間時，自動觸發高解析度區域裁剪（High-res Crop），將原圖 1/16 區域重置為 $448 \times 448$ 像素送入二度編碼，打破 ViT 下採樣瓶頸。
2. **多尺度幾何特徵金字塔融合 (Feature Pyramid Multi-scale Visual Verification)**：
   - 整合中層卷積特徵（保留高頻幾何細節）與深層注意力特徵（理解全局語意），避免深層特徵過度平滑化。
3. **主動多視角與反事實一致性檢驗 (Active Counterfactual Consistency Check)**：
   - 在空間遮擋場景下，自動生成反事實查詢（如檢驗遮擋物前方空間實體約束），以物體幾何排他性進一步提高遮擋真偽鑑別度。
