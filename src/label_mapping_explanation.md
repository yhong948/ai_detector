# 数据集标签映射说明文档 (Label Mapping Explanation)

本文档制定了 **原始数据集 (Original Dataset)** 与 **AI 模型推理结果 (AI Model Predictions)** 之间的标签 ID 映射关系。
由于两个系统使用了完全不同的 ID 编码规则，直接对比会导致“类别不匹配”。在进行自动化分类或训练转换时，请参考此表。

## 1. 装置缩写释义 (Legend)

在 RoboMaster 比赛中，常见的缩写如下：

*   **1**: 英雄机器人 (Hero)
*   **2**: 工程机器人 (Engineer)
*   **3 / 4 / 5**: 步兵机器人 (Infantry)
*   **O (Outpost)**: 前哨站
*   **S (Sentry/Guard)**: 哨兵
*   **B (Base)**: 基地 (注：原始数据集似乎没有 Base，或者混淆了)

---

## 2. 原始数据集 (XJTLU RoboMaster)

基于 `docs/XJTLU RoboMaster/data.yaml` 的定义：
`names: ['B1', 'B2', 'B3', 'B4', 'B5', 'BO', 'BS', 'R1', 'R2', 'R3', 'R4', 'R5', 'RO', 'RS']`

| ID | Label | Description |
| :--- | :--- | :--- |
| **0** | B1 | **蓝色** 英雄 (Blue Hero) |
| **1** | B2 | **蓝色** 工程 (Blue Engineer) |
| **2** | B3 | **蓝色** 步兵3 (Blue Infantry 3) |
| **3** | B4 | **蓝色** 步兵4 (Blue Infantry 4) |
| **4** | B5 | **蓝色** 步兵5 (Blue Infantry 5) |
| **5** | BO | **蓝色** 前哨站 (Blue Outpost) |
| **6** | BS | **蓝色** 哨兵 (Blue Sentry) |
| **7** | R1 | **红色** 英雄 (Red Hero) |
| **8** | R2 | **红色** 工程 (Red Engineer) |
| **9** | R3 | **红色** 步兵3 (Red Infantry 3) |
| **10** | R4 | **红色** 步兵4 (Red Infantry 4) |
| **11** | R5 | **红色** 步兵5 (Red Infantry 5) |
| **12** | RO | **红色** 前哨站 (Red Outpost) |
| **13** | RS | **红色** 哨兵 (Red Sentry) |

*注意：原始数据集似乎缺少“基地 (Base)”和“能量机关 (Rune)”的类别，或者未在该列表中列出。*

---

## 3. AI 模型推理结果 (AI Prediction)

基于 `src/ai_detector_model.py` 和通用 RM 视觉协议：
算法公式：`Class_ID = Color_ID * 9 + Number_ID`
*   Color: Red=0, Blue=1
*   Number: Outpost=0, 1=1, 2=2, 3=3, 4=4, 5=5, Guard=6, Base=7, Rune=8

| ID | Description | Color | Number | 原始数据集对应 ID |
| :--- | :--- | :--- | :--- | :--- |
| **0** | **红色** 前哨站 (Red Outpost) | 0 | 0 | **12 (RO)** |
| **1** | **红色** 英雄 (Red Hero) | 0 | 1 | **7 (R1)** |
| **2** | **红色** 工程 (Red Engineer) | 0 | 2 | **8 (R2)** |
| **3** | **红色** 步兵3 (Red Infantry 3) | 0 | 3 | **9 (R3)** |
| **4** | **红色** 步兵4 (Red Infantry 4) | 0 | 4 | **10 (R4)** |
| **5** | **红色** 步兵5 (Red Infantry 5) | 0 | 5 | **11 (R5)** |
| **6** | **红色** 哨兵 (Red Sentry) | 0 | 6 | **13 (RS)** |
| **7** | **红色** 基地 (Red Base) | 0 | 7 | *None* |
| **8** | **红色** 能量机关 (Red Rune) | 0 | 8 | *None* |
| **9** | **蓝色** 前哨站 (Blue Outpost) | 1 | 0 | **5 (BO)** |
| **10** | **蓝色** 英雄 (Blue Hero) | 1 | 1 | **0 (B1)** |
| **11** | **蓝色** 工程 (Blue Engineer) | 1 | 2 | **1 (B2)** |
| **12** | **蓝色** 步兵3 (Blue Infantry 3) | 1 | 3 | **2 (B3)** |
| **13** | **蓝色** 步兵4 (Blue Infantry 4) | 1 | 4 | **3 (B4)** |
| **14** | **蓝色** 步兵5 (Blue Infantry 5) | 1 | 5 | **4 (B5)** |
| **15** | **蓝色** 哨兵 (Blue Sentry) | 1 | 6 | **6 (BS)** |
| **16** | **蓝色** 基地 (Blue Base) | 1 | 7 | *None* |
| **17** | **蓝色** 能量机关 (Blue Rune) | 1 | 8 | *None* |

---

## 4. 转换/对比建议

如果需要比较两个数据集，需要先将 **原始数据集 ID** 映射到 **AI ID** (或者反过来)。

**映射表 (Original -> AI):**

```python
MAPPING_ORIG_TO_AI = {
    0: 10,  # B1 -> Blue Hero
    1: 11,  # B2 -> Blue Engineer
    2: 12,  # B3 -> Blue Inf 3
    3: 13,  # B4 -> Blue Inf 4
    4: 14,  # B5 -> Blue Inf 5
    5: 9,   # BO -> Blue Outpost
    6: 15,  # BS -> Blue Sentry
    7: 1,   # R1 -> Red Hero
    8: 2,   # R2 -> Red Engineer
    9: 3,   # R3 -> Red Inf 3
    10: 4,  # R4 -> Red Inf 4
    11: 5,  # R5 -> Red Inf 5
    12: 0,  # RO -> Red Outpost
    13: 6   # RS -> Red Sentry
}
```

*注意：原始数据集缺失了 Base (基地) 的标签，如果 AI 识别出了 Base (ID 7 或 16)，在对比时会直接导致“Diff”。*
