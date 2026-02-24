# New AI Detector

Project description goes here.

我的主要任务:
  1.通过脚本先处理数据集使其满足我们的标签
  2.写一个脚本将所有数据分类成跑的结果和原本标注一样和不一样的两类



步骤一:
   使用src文件中的脚本处理我的数据集
   
   运行脚本所需要使用的命令行：
   # 1. 确保在 WSL 里安装了依赖 (如果没有的话)
pip install opencv-python openvino numpy

   # 2. 运行脚本 (注意用了 python3 和 反斜杠 \)
python3 src/ai_detector_model.py \
  --model "models/RobotDetectionModel/Model/0526.onnx" \
  --images "docs/XJTLU RoboMaster/train/images" \
  --output "docs/output_dataset/labels_auto_generated"


步骤二:
    使用 src/classify_dataset.py 脚本将数据集分类为 Same 和 Diff 两组。

## 分类逻辑详解

### 1. GT 标签预处理（过滤非装甲板框）

GT 数据集（Roboflow OBB 格式）中包含整机轮廓框和侧面细长框，AI 模型只检测装甲板，
因此先过滤掉以下两类 GT 框，再进行比较：

| 过滤条件 | 含义 | 示例 |
|----------|------|------|
| `w > 0.3 且 h < 0.15` | 宽且薄 → 整机轮廓框 | w=0.77, h=0.016 |
| `w / h > 10` | 极细长 → 侧面 OBB 框 | w=0.41, h=0.02 |

> 注意：近景大装甲板（如 w=0.43, h=0.71）不受影响，正常保留。
> 若过滤后 GT 为空（整张图只有轮廓框），该图跳过，不计入任何组。

---

### 2. AI 预测置信度过滤

过滤掉置信度 `conf < 0.6` 的 AI 预测框，避免低质量误检干扰分类结果。
可通过 `--conf-thresh` 参数调整阈值。

---

### 3. 类别 ID 映射关系

GT 标签（Roboflow 定义，14 类）与 AI 输出 ID（`color_id × 9 + class_id`）的对应关系：

| GT ID | 名称 | AI ID | 计算方式 |
|-------|------|-------|----------|
| 0 | B1 | 10 | 1×9+1 |
| 1 | B2 | 11 | 1×9+2 |
| 2 | B3 | 12 | 1×9+3 |
| 3 | B4 | 13 | 1×9+4 |
| 4 | B5 | 14 | 1×9+5 |
| 5 | BO（蓝哨站）| 9 | 1×9+0 |
| 6 | BS（蓝哨兵）| 15 | 1×9+6 |
| 7 | R1 | 1 | 0×9+1 |
| 8 | R2 | 2 | 0×9+2 |
| 9 | R3 | 3 | 0×9+3 |
| 10 | R4 | 4 | 0×9+4 |
| 11 | R5 | 5 | 0×9+5 |
| 12 | RO（红哨站）| 0 | 0×9+0 |
| 13 | RS（红哨兵）| 6 | 0×9+6 |

---

### 4. 核心比较逻辑（单向匹配）

采用 **Pred → GT 单向匹配**，逐条判断每个 AI 预测框能否在 GT 中找到对应项。

#### 判定为 **Diff** 的条件（满足任意一条）：

| 条件 | 说明 |
|------|------|
| GT 为空，Pred 非空 | AI 检测到目标，但 GT 无标注（误检） |
| Pred 为空，GT 非空 | GT 有标注，但 AI 未检测到任何目标（漏检） |
| `len(Pred) > len(GT) + 2` | AI 检测数量远超 GT（严重过检） |
| 某个 Pred 找不到匹配的 GT，且未匹配数量超过 2 | 类别错误或位置偏差过大 |

**匹配成功的条件**（两者同时满足）：
1. **类别匹配**：Pred 的 AI ID 通过映射表对应的 GT ID 与目标 GT 的 class_id 一致
2. **IoU ≥ 0.10**（可通过 `--iou-thresh` 调整）：两个框的重叠率满足阈值

#### 判定为 **Same** 的条件：

- 所有 Pred 框都能在 GT 中找到匹配项（未匹配数量 ≤ 2）
- GT 可以多于 Pred（允许 GT 标注了 AI 看不到的背面/遮挡装甲板）

---

### 5. 输出文件结构

```
docs/classified_output_dataset/
├── same_data/
│   ├── images/   # AI 标注正确的图片
│   └── labels/   # 对应的 AI 生成标签
└── diff_data/
    ├── images/   # AI 标注有误的图片
    └── labels/   # 对应的 AI 生成标签（需人工复核）
```

---

### 运行脚本:

```bash
python3 src/classify_dataset.py \
  --gt "docs/XJTLU RoboMaster/train/labels" \
  --pred "docs/output_dataset/labels_auto_generated" \
  --images "docs/XJTLU RoboMaster/train/images" \
  --output "docs/classified_output_dataset"
```

输出日志到文件（推荐）：
```bash
python3 src/classify_dataset.py --gt "docs/XJTLU RoboMaster/train/labels" --pred "docs/output_dataset/labels_auto_generated" --images "docs/XJTLU RoboMaster/train/images" --output "docs/classified_output_dataset" 2>&1 | tee diff_log.txt
```

可选参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--conf-thresh` | `0.6` | 过滤低置信度 AI 预测框 |
| `--iou-thresh` | `0.10` | GT/Pred 框匹配的最低 IoU 阈值 |


