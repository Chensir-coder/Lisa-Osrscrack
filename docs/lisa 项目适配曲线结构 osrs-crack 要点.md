# LISA 项目适配曲线结构 OSRS-Crack 要点

> 本文档记录将 OSRS-Crack（面向裂缝等曲线结构的指代分割数据集）适配到 LISA（Large Language Instructed Segmentation Assistant）模型上进行训练与评估的完整要点。

---

## 目录

- [1. 背景与动机](#1-背景与动机)
  - [1.1 LISA 是什么](#11-lisa-是什么)
  - [1.2 OSRS-Crack 是什么](#12-osrs-crack-是什么)
  - [1.3 为什么要在 LISA 上适配](#13-为什么要在-lisa-上适配)
- [2. OSRS-Crack 数据集构建](#2-osrs-crack-数据集构建)
  - [2.1 数据来源与规模](#21-数据来源与规模)
  - [2.2 语义属性体系](#22-语义属性体系)
  - [2.3 多 Prompt 模板设计](#23-多-prompt-模板设计)
- [3. 数据格式规范](#3-数据格式规范)
  - [3.1 JSON 标注文件结构](#31-json-标注文件结构)
  - [3.2 字段详解](#32-字段详解)
  - [3.3 目录组织](#33-目录组织)
  - [3.4 与 LISA 原生数据集的差异](#34-与-lisa-原生数据集的差异)
- [4. 评估指标体系](#4-评估指标体系)
  - [4.0 整体架构：SegMetricEvaluator 类设计](#40-整体架构segmetricevaluator-类设计)
  - [4.1 数据加载与掩码预处理](#41-数据加载与掩码预处理)
  - [4.2 标准分割指标（IoU / Dice）](#42-标准分割指标)
  - [4.3 曲线结构专用指标](#43-曲线结构专用指标)
    - [4.3.1 CLDice](#431-cldicecenterline-dice)
    - [4.3.2 Boundary F-score](#432-boundary-f-score边界-f-分数davis-风格)
    - [4.3.3 Skeleton Recall & Precision](#433-skeleton-recall--precision)
  - [4.4 指代分割专用指标](#44-指代分割专用指标)
    - [4.4.1 RefAcc@k](#441-refacckreferring-accuracy)
    - [4.4.2 SuccessIoU AUC](#442-successiou-auc)
  - [4.5 缓存与一次读取策略](#45-缓存与一次读取策略)
  - [4.6 缓存策略示意](#46-缓存策略示意)
  - [4.7 细粒度评估维度](#47-细粒度评估维度)
  - [4.8 完整评估流程](#48-完整评估流程)
- [5. LISA 模型架构适配](#5-lisa-模型架构适配)
  - [5.1 原始 LISA 架构回顾](#51-原始-lisa-架构回顾)
  - [5.2 数据集接入机制](#52-数据集接入机制)
  - [5.3 训练配置调整](#53-训练配置调整)
  - [5.4 Loss 函数组合](#54-loss-函数组合)
  - [5.5 Benchmark 评估集成](#55-benchmark-评估集成)
- [6. 对细线结构的适配性分析](#6-对细线结构的适配性分析)
  - [6.1 裂缝 vs 常规分割目标的本质差异](#61-裂缝-vs-常规分割目标的本质差异)
  - [6.2 SAM 对细线结构的原生能力](#62-sam-对细线结构的原生能力)
  - [6.3 各指标的指导意义](#63-各指标的指导意义)
  - [6.4 可能的改进方向](#64-可能的改进方向)
- [7. 代码运行指南](#7-代码运行指南)
  - [7.1 环境依赖](#71-环境依赖)
  - [7.2 训练启动命令](#72-训练启动命令)
  - [7.3 训练迭代次数计算](#73-训练迭代次数计算)
  - [7.4 仅评估模式](#74-仅评估模式)
  - [7.5 权重保存与合并](#75-权重保存与合并)
  - [7.6 关键代码文件索引](#76-关键代码文件索引)
- [8. 踩坑记录与注意事项](#8-踩坑记录与注意事项)
  - [8.1 训练相关](#81-训练相关)
  - [8.2 评估相关](#82-评估相关)
  - [8.3 显存管理](#83-显存管理)
  - [8.4 数据相关](#84-数据相关)
- [9. 附录](#9-附录)
  - [9.1 完整训练命令参考](#91-完整训练命令参考)
  - [9.2 权重文件路径速查](#92-权重文件路径速查)
  - [9.3 关键代码文件索引](#93-关键代码文件索引)

---

## 1. 背景与动机

### 1.1 LISA 是什么 

LISA 是一个多模态大模型，结合了 **LLaVA（视觉-语言大模型）** 和 **SAM（Segment Anything Model）** 的能力。它能够理解自然语言中的复杂推理指令，并据此在图像中生成精确的分割掩码。

核心流程：`图像 + 自然语言查询 → LLM 推理 → 输出 [SEG] token → 提取 hidden state → 投影层 → SAM 解码器 → 分割掩码`

### 1.2 OSRS-Crack 是什么

OSRS-Crack 是一个面向**裂缝等曲线结构**的**指代分割（Referring Segmentation）** 数据集。与传统语义分割数据集不同：

- 不依赖固定的类别标签，而是通过自然语言描述来指定目标
- 每条裂缝附有多种语义属性（几何、方向、位置、极值等）
- 每张图可能包含多条裂缝，需要通过语言描述来区分

### 1.3 为什么要在 LISA 上适配

| 对比维度 | 常规分割目标（人/车/猫） | 裂缝（曲线结构） |
|---------|---------------------|----------------|
| 像素占比 | 较大（通常 >5%） | 极小（常 <1%） |
| 拓扑重要性 | 低（边界容错高） | 高（断裂即失败） |
| 边界定义 | 较清晰 | 模糊，渐变 |
| 语义描述 | 类别名为主 | 需多属性组合 |

LISA 原生面向常规物体，对裂缝这种极细结构的适配需要专门的分析和调优。

---

## 2. OSRS-Crack 数据集构建

### 2.1 数据来源与规模

- 训练集：**41,325** 个样本（每个样本 = 一张图的一条裂缝 × 多条 prompt）
- 每条裂缝固定 **3 条同义 prompt**，总训练对：41,325 × 3 = **123,975** 个 (image, prompt) 对
- 测试集：独立划分，格式与训练集一致

### 2.2 语义属性体系

裂缝通过多维语义属性描述，支持精确的指代表达：

| 属性类别 | 示例属性 | 说明 |
|---------|---------|------|
| **geometry**（几何） | `thin`, `thick`, `short`, `long` | 裂缝的宽度和长度 |
| **direction**（方向） | `vertical`, `horizontal`, `left_high_right_low` | 裂缝的走向 |
| **position**（位置） | `center`, `top`, `left`, `upper-left` | 裂缝在图像中的位置 |
| **extremal**（极值） | `topmost`, `bottommost`, `leftmost`, `rightmost` | 多条裂缝中的最值关系 |
| **two_attribute** | 如 `center + thin` | 双属性组合 |
| **three_attribute** | 如 `center + thin + left_high_right_low` | 三属性组合 |

**训练集分布统计：**

| 语义类型 | 样本数 | 占比 |
|---------|-------|------|
| two_attribute | 14,348 | 34.7% |
| position | 8,930 | 21.6% |
| three_attribute | 7,787 | 18.8% |
| geometry | 4,122 | 10.0% |
| extremal | 3,353 | 8.1% |
| direction | 2,785 | 6.7% |

**实例数分布：**

| 实例数 | 样本数 |
|-------|-------|
| 1 | 24,434 |
| 2 | 10,150 |
| 3 | 3,527 |
| 4 | 2,268 |
| 5 | 946 |

### 2.3 多 Prompt 模板设计

每条裂缝配备 3 条语义等价但表述不同的 prompt，增强模型鲁棒性。模板遵循以下规则：

- 模板 1：`the {attribute} crack`（简洁指代）
- 模板 2：`the crack with {attribute} {category}`（属性展开）
- 模板 3：`the crack that is/has {attribute} in {category}`（完整描述）

示例（`geometry_width_thin`）：
```
"the thin crack"
"the crack with thin width"
"the crack that has thin width"
```

多属性组合示例（`two_attribute_pos3_vertical_center_width_thin`）：
```
"the thin crack in the center part of the image"
"the crack in the center part of the image with thin"
"the crack that is center vertically and is thin"
```

---

## 3. 数据格式规范

### 3.1 JSON 标注文件结构

数据集以 JSON 数组存储，每个元素为一个样本对象：

```json
[
  {
    "id": "geometry_width_thin_CrackSeg_00001_01",
    "image_id": "CrackSeg_00001",
    "num_instances": 1,
    "image_path": "images/CrackSeg/CrackSeg_00001.png",
    "mask_path": "masks/CrackSeg/CrackSeg_00001_01.png",
    "highlighted_path": "highlighted/CrackSeg/CrackSeg_00001_01.png",
    "prompts": [
      "the thin crack",
      "the crack with thin width",
      "the crack that has thin width"
    ],
    "semantic_attribute": {
      "width": "thin"
    },
    "semantic_type": "geometry"
  }
]
```

### 3.2 字段详解

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | string | 样本唯一标识，编码了语义类型和图像来源 |
| `image_id` | string | 原始图像标识，同一张图的多条裂缝共享 |
| `num_instances` | int | 该图像中的裂缝总数（1~5） |
| `image_path` | string | 相对路径（相对于 dataset root），指向原图 |
| `mask_path` | string | 相对路径，指向该裂缝的二值掩码 PNG |
| `highlighted_path` | string | 相对路径，指向高亮可视化图 |
| `prompts` | list[string] | 固定 3 条自然语言指代描述 |
| `semantic_attribute` | dict | 语义属性键值对，如 `{"width": "thin"}` |
| `semantic_type` | string | 语义类型：`geometry`/`direction`/`position`/`extremal`/`two_attribute`/`three_attribute` |

### 3.3 目录组织

```
dataset/osrs_crack/
├── OSRS-Crack_train.json          # 训练集标注
├── OSRS-Crack_test.json           # 测试集标注
├── images/                        # 原始图像（按来源子目录）
│   └── CrackSeg/
│       └── CrackSeg_00001.png
├── masks/                         # 二值掩码（PNG，0/255）
│   └── CrackSeg/
│       └── CrackSeg_00001_01.png
└── highlighted/                   # 高亮可视化图
    └── CrackSeg/
        └── CrackSeg_00001_01.png
```

### 3.4 与 LISA 原生数据集的差异

| 维度 | LISA 原生（ReasonSeg） | OSRS-Crack |
|------|----------------------|------------|
| 目标形态 | 常规物体（区域） | 曲线结构（线状） |
| Prompt 数量 | 1 条/样本 | 3 条/样本（同义） |
| 语义元数据 | 无 | 丰富的语义属性标注 |
| 多实例 | 较少 | 1~5 条裂缝共存 |
| 评估方式 | 标准 IoU/Dice | IoU + CLDice + BoundaryF + RefAcc 等 |

---

## 4. 评估指标体系

OSRS-Crack 的评估全部实现在 `osrs_crack/Metric.py` 的 `SegMetricEvaluator` 类中。整体设计遵循**一次读取、全部指标并行计算、缓存复用**的策略，避免对同一张 mask 的重复 IO。

### 4.0 整体架构：SegMetricEvaluator 类设计

```python
# osrs_crack/Metric.py

from skimage.morphology import skeletonize

class SegMetricEvaluator:
    """裂缝指代分割的指标评估器"""

    def __init__(
        self,
        mask_threshold: int = 0,        # 二值化阈值：像素值 > 0 即为前景
        max_size: Optional[int] = None,  # 可选的降采样最大边长
        empty_union_iou: float = 1.0,    # 双空 mask 的 IoU 定义
        cache_intermediates: bool = True, # 启用缓存，避免重复计算
    ):
        self.mask_threshold = mask_threshold
        self.max_size = max_size
        self.empty_union_iou = empty_union_iou
        self.cache_intermediates = cache_intermediates
        self._cache: Dict[str, Dict[str, Any]] = {}  # 缓存各指标的 numpy 数组
```

**核心设计思路：**

1. **输入**：一个 JSON 文件，包含 `[{id, prompt, gt_mask, pred_mask}, ...]`
2. **指标分层**：
   - `compute_primary_metrics()` → RefAcc@0.5、mIoU、Dice、CLDice（主表）
   - `compute_aux_metrics()` → RefAcc@0.3~0.9、SuccessIoU AUC（附表）
   - `compute_diagnostic_metrics()` → BoundaryF、SkelRecall、SkelPrecision（诊断）
3. **缓存机制**：每个指标首次计算后，其 numpy 数组缓存到 `self._cache[key]`，后续指标复用

---

### 4.1 数据加载与掩码预处理

在计算任何指标之前，需要先将 GT mask 和预测 mask 加载并对齐。

**4.1.1 读取单张 mask → 布尔数组**

```python
def _read_mask_bool(self, mask_path: Path) -> np.ndarray:
    """读取 mask PNG 并转为 bool 数组"""
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    img = Image.open(mask_path).convert("L")       # 灰度模式
    mask = np.asarray(img, dtype=np.uint8)
    mask_bool = mask > self.mask_threshold          # 像素 > 0 → True
    return mask_bool
```

**4.1.2 对齐 GT 与预测 mask**

```python
def _read_pair(self, gt_path: Path, pred_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    gt = self._read_mask_bool(gt_path)
    pr = self._read_mask_bool(pred_path)

    # (A) 尺寸对齐：pred → gt
    if pr.shape != gt.shape:
        pr_img = Image.fromarray((pr.astype(np.uint8) * 255), mode="L")
        th, tw = gt.shape
        pr_img = pr_img.resize((tw, th), resample=Image.NEAREST)  # 最近邻，保持二值性
        pr = (np.asarray(pr_img, dtype=np.uint8) > 0)

    # (B) 可选降采样（加速大图评估）
    max_side = getattr(self, "max_size", None)
    if max_side is not None and max_side > 0:
        h, w = gt.shape
        m = max(h, w)
        if m > max_side:
            scale = max_side / float(m)
            new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
            gt_img = Image.fromarray(...).resize((new_w, new_h), resample=Image.NEAREST)
            pr_img = Image.fromarray(...).resize((new_w, new_h), resample=Image.NEAREST)
            gt, pr = (np.asarray(gt_img) > 0), (np.asarray(pr_img) > 0)

    return gt, pr
```

> 两个 bool 数组尺寸一致后，进入各指标的计算。

---

### 4.2 标准分割指标

**mIoU（Mean Intersection over Union）**

$$\text{IoU}_i = \frac{|P_i \cap G_i|}{|P_i \cup G_i|}, \qquad \text{mIoU} = \frac{1}{N}\sum_{i=1}^{N} \text{IoU}_i$$

**代码实现：**

```python
def _compute_iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
    """单样本 IoU，在已对齐的 bool mask 上计算"""
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return float(self.empty_union_iou)   # 双空 → 1.0
    return float(inter / union)
```

**Dice 系数**

$$\text{Dice}_i = \frac{2|P_i \cap G_i|}{|P_i| + |G_i|}, \qquad \text{Dice} = \frac{1}{N}\sum_{i=1}^{N} \text{Dice}_i$$

**代码实现：**

```python
def _compute_dice(self, pred: np.ndarray, gt: np.ndarray) -> float:
    """单样本 Dice，在已对齐的 bool mask 上计算"""
    inter = np.logical_and(pred, gt).sum()
    size_p = pred.sum()
    size_g = gt.sum()
    denom = size_p + size_g
    if denom == 0:
        return 1.0    # 双空 → 完美一致
    return float(2.0 * inter / denom)
```

**聚合逻辑（两个指标共享同一套 IoU 数组）：**

```python
def miou(self, json_path: str | Path) -> float:
    ious = self._get_or_compute_ious(json_path)   # 首次计算后缓存
    return float(ious.mean())

def dice(self, json_path: str | Path) -> float:
    dices = self._get_or_compute_dices(json_path)
    return float(dices.mean())
```

---

### 4.3 曲线结构专用指标

#### 4.3.1 CLDice（Centerline Dice）

CLDice 专门衡量预测掩码与真值掩码在**拓扑骨架**上的匹配程度。对于裂缝这类细线结构，即使 IoU 很高，只要骨架断裂就说明分割不完整。

设 $S(\cdot)$ 为 `skimage.morphology.skeletonize` 骨架化操作：

$$T_{\text{prec}} = \frac{|S(G) \cap P|}{|S(G)|}, \qquad T_{\text{sens}} = \frac{|S(P) \cap G|}{|S(P)|}$$

$$\text{CLDice} = \frac{2 \times T_{\text{prec}} \times T_{\text{sens}}}{T_{\text{prec}} + T_{\text{sens}}}$$

**代码实现：**

```python
def _compute_cldice(self, pred: np.ndarray, gt: np.ndarray) -> float:
    def cl_score(v: np.ndarray, s: np.ndarray) -> float:
        """v=前景掩码, s=骨架 → 计算骨架被覆盖的比例"""
        s_sum = int(np.sum(s))
        if s_sum == 0:
            return 1.0 if int(np.sum(v)) == 0 else 0.0
        inter = int(np.sum(np.logical_and(v, s)))
        return float(inter / s_sum)

    # T_prec: GT 骨架有多少被预测掩码覆盖
    tprec = cl_score(pred, skeletonize(gt))
    # T_sens: 预测掩码的骨架有多少落在 GT 内
    tsens = cl_score(gt, skeletonize(pred))

    denom = tprec + tsens
    if denom == 0.0:
        return 0.0
    return float(2.0 * tprec * tsens / denom)
```

**边界情况：**
- $|S(G)| = 0$ 且 $|P| = 0$ → `tprec = 1.0`（双空视为一致）
- $|S(G)| = 0$ 且 $|P| > 0$ → `tprec = 0.0`（GT 空但预测有东西）
- `tprec + tsens == 0` → CLDice = 0.0

#### 4.3.2 Boundary F-score（边界 F 分数，DAVIS 风格）

衡量预测掩码与 GT 掩码在**边界**上的对齐程度，引入 **2px 像素容差**允许轻微偏移。

**算法步骤：**

1. `seg2bmap`：将二值掩码转为 1 像素宽的边界图
2. `binary_dilation(disk(tol))`：用圆形结构元素膨胀边界
3. 在膨胀后的边界上计算 Precision / Recall / F1

**代码实现：**

```python
from skimage.morphology import binary_dilation, disk

def _compute_boundary_fscore(self, pred: np.ndarray, gt: np.ndarray,
                              tolerance_px: int = 2) -> float:

    # 1) seg2bmap：从二值掩码提取 1px 边界
    def seg2bmap(seg: np.ndarray) -> np.ndarray:
        seg = seg.astype(bool)
        e = np.zeros_like(seg, dtype=bool)    # 东邻居
        s = np.zeros_like(seg, dtype=bool)    # 南邻居
        se = np.zeros_like(seg, dtype=bool)   # 东南邻居

        e[:, :-1] = seg[:, 1:]
        s[:-1, :] = seg[1:, :]
        se[:-1, :-1] = seg[1:, 1:]

        b = (seg ^ e) | (seg ^ s) | (seg ^ se)   # 异或检测边界
        b[-1, :] = seg[-1, :] ^ e[-1, :]
        b[:, -1] = seg[:, -1] ^ s[:, -1]
        b[-1, -1] = False
        return b.astype(bool)

    fg_boundary = seg2bmap(pred)           # B_P
    gt_boundary = seg2bmap(gt)             # B_G

    # 2) 膨胀边界（容差）
    tol = int(max(0, tolerance_px))
    if tol == 0:
        fg_dil, gt_dil = fg_boundary, gt_boundary
    else:
        fg_dil = binary_dilation(fg_boundary, disk(tol))   # B_P^dil
        gt_dil = binary_dilation(gt_boundary, disk(tol))   # B_G^dil

    # 3) 匹配边界
    gt_match = gt_boundary & fg_dil        # G ∩ P_dil
    fg_match = fg_boundary & gt_dil        # P ∩ G_dil

    n_fg = int(np.sum(fg_boundary))
    n_gt = int(np.sum(gt_boundary))

    # 4) Precision / Recall（DAVIS 惯例）
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        precision = float(np.sum(fg_match)) / float(n_fg)
        recall = float(np.sum(gt_match)) / float(n_gt)

    # 5) F1
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))
```

**边界情况（DAVIS 惯例）：**

| 情况 | Precision | Recall | F1 |
|------|-----------|--------|-----|
| pred 无边界，gt 有边界 | 1.0 | 0.0 | 0.0 |
| pred 有边界，gt 无边界 | 0.0 | 1.0 | 0.0 |
| 两者均无边界 | 1.0 | 1.0 | 1.0 |

#### 4.3.3 Skeleton Recall & Precision

这两个指标从**骨架维度**独立评估覆盖率和精确率。

**公式：**

$$\text{SkelRecall} = \frac{|S(G) \cap P|}{|S(G)|}, \qquad \text{SkelPrecision} = \frac{|S(P) \cap G|}{|S(P)|}$$

**代码实现：**

```python
def _compute_skel_recall(self, pred: np.ndarray, gt: np.ndarray) -> float:
    """GT 骨架有多少被预测掩码覆盖"""
    S_g = skeletonize(gt).astype(bool)
    denom = int(S_g.sum())
    if denom == 0:
        return 1.0 if int(pred.sum()) == 0 else 0.0
    inter = int(np.logical_and(S_g, pred).sum())
    return float(inter / denom)

def _compute_skel_precision(self, pred: np.ndarray, gt: np.ndarray) -> float:
    """预测掩码的骨架有多少落在 GT 内"""
    S_p = skeletonize(pred).astype(bool)
    denom = int(S_p.sum())
    if denom == 0:
        return 1.0 if int(gt.sum()) == 0 else 0.0
    inter = int(np.logical_and(S_p, gt).sum())
    return float(inter / denom)
```

> **解读：** SkelRecall 高但 SkelPrecision 低 → 掩码过粗（膨胀）；SkelPrecision 高但 SkelRecall 低 → 掩码断裂。

---

### 4.4 指代分割专用指标

#### 4.4.1 RefAcc@k（Referring Accuracy）

衡量"指代是否正确"的严格程度。RefAcc@0.5 是**训练时选择最佳 checkpoint 的主指标**。

$$\text{RefAcc@k} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\text{IoU}_i \geq k]$$

**代码实现：**

```python
def refacc(self, json_path: str | Path, thr: float) -> float:
    """RefAcc@thr = mean(IoU >= thr)"""
    ious = self._get_or_compute_ious(json_path)  # 复用 IoU 缓存
    return float((ious >= thr).mean())
```

**辅助指标注册（7 个阈值）：**

```python
def compute_aux_metrics(self, json_path: str | Path) -> List[MetricResult]:
    return [
        MetricResult("RefAcc@0.3", self.refacc(json_path, thr=0.3)),
        MetricResult("RefAcc@0.4", self.refacc(json_path, thr=0.4)),
        MetricResult("RefAcc@0.6", self.refacc(json_path, thr=0.6)),
        MetricResult("RefAcc@0.7", self.refacc(json_path, thr=0.7)),
        MetricResult("RefAcc@0.8", self.refacc(json_path, thr=0.8)),
        MetricResult("RefAcc@0.9", self.refacc(json_path, thr=0.9)),
        MetricResult("SuccessIoU_AUC", self.success_iou_auc(json_path, num_thresholds=101)),
    ]
```

#### 4.4.2 SuccessIoU AUC

对 RefAcc@t 在 $t \in [0, 1]$ 上的积分，使用 **101 个等距阈值 + 梯形法则**：

$$\text{AUC} = \int_{0}^{1} S(t) \; dt \approx \sum_{j=1}^{M} \frac{S(t_{j-1}) + S(t_j)}{2} \cdot \Delta t$$

其中 $S(t) = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\text{IoU}_i \geq t]$，$\Delta t = \frac{1}{M-1} = 0.01$。

**代码实现：**

```python
def success_iou_auc(self, json_path: str | Path, num_thresholds: int = 101) -> float:
    ious = self._get_or_compute_ious(json_path)           # 复用缓存
    ts = np.linspace(0.0, 1.0, num_thresholds)            # [0, 0.01, ..., 1.0]
    S = np.array([(ious >= t).mean() for t in ts], dtype=np.float32)
    return float(np.trapz(S, ts))                         # 梯形积分
```

> AUC 综合了所有阈值下的表现，比单一 RefAcc@0.5 更全面地反映模型的分割质量分布。

---

### 4.5 缓存与一次读取策略

这是 `SegMetricEvaluator` 最核心的工程优化：**一次遍历，全部指标并行计算，缓存复用**。

**4.5.1 各指标的缓存访问模式**

每个指标都通过 `_get_or_compute_*` 方法访问，首次调用计算并缓存，后续直接返回：

```python
def _get_or_compute_ious(self, json_path: str | Path) -> np.ndarray:
    key = self._cache_key(json_path)
    if self.cache_intermediates and key in self._cache and "ious" in self._cache[key]:
        return self._cache[key]["ious"]    # 缓存命中

    samples = self._load_samples(json_path)
    ious = []
    for s in tqdm(samples, desc="compute_ious"):
        gt, pr = self._read_pair(s.gt_mask, s.pred_mask)
        ious.append(self._compute_iou(pr, gt))

    arr = np.array(ious, dtype=np.float32)
    self._cache.setdefault(key, {})["ious"] = arr   # 写入缓存
    return arr
```

同样模式也用于 `_get_or_compute_dices`、`_get_or_compute_cldices`、`_get_or_compute_boundary_fs`、`_get_or_compute_skel_recalls`、`_get_or_compute_skel_precisions`。

**4.5.2 核心：precompute_all_metrics（一次遍历计算所有指标）**

```python
def precompute_all_metrics(self, json_path, *, tolerance_px=2,
                           num_thresholds=101, compute_auc=True) -> Dict[str, float]:
    key = self._cache_key(json_path)
    cache_name_bf = f"boundary_fs@tol={tolerance_px}"

    # 如果全部缓存已命中，直接返回
    if (self.cache_intermediates and key in self._cache
            and all(k in self._cache[key]
                    for k in ["ious", "dices", "cldices", cache_name_bf,
                              "skel_recalls", "skel_precisions"])):
        return self.evaluate_all(json_path)   # 纯缓存路径，零 IO

    samples = self._load_samples(json_path)

    ious, dices, cldices, bfs, srec, sprec = [], [], [], [], [], []

    for s in tqdm(samples, desc=f"precompute_all_metrics(tol={tolerance_px})"):
        gt, pr = self._read_pair(s.gt_mask, s.pred_mask)  # 一次 IO

        # 一次遍历，计算全部 6 个指标
        ious.append(self._compute_iou(pr, gt))
        dices.append(self._compute_dice(pr, gt))
        cldices.append(self._compute_cldice(pr, gt))
        bfs.append(self._compute_boundary_fscore(pr, gt, tolerance_px=tolerance_px))
        srec.append(self._compute_skel_recall(pr, gt))
        sprec.append(self._compute_skel_precision(pr, gt))

    # 转为 numpy 数组并写入缓存
    self._cache.setdefault(key, {})["ious"] = np.asarray(ious, dtype=np.float32)
    self._cache[key]["dices"] = np.asarray(dices, dtype=np.float32)
    self._cache[key]["cldices"] = np.asarray(cldices, dtype=np.float32)
    self._cache[key][cache_name_bf] = np.asarray(bfs, dtype=np.float32)
    self._cache[key]["skel_recalls"] = np.asarray(srec, dtype=np.float32)
    self._cache[key]["skel_precisions"] = np.asarray(sprec, dtype=np.float32)

    # 聚合为标量指标
    results = self.evaluate_all(json_path)

    if compute_auc:
        ts = np.linspace(0.0, 1.0, num_thresholds)
        S = np.array([(self._cache[key]["ious"] >= t).mean() for t in ts],
                     dtype=np.float32)
        results["SuccessIoU_AUC"] = float(np.trapz(S, ts))

    return results
```

**4.5.3 保存结果**

```python
def precompute_all_metrics_and_save(self, json_path, out_path, *,
                                     tolerance_px=2, num_thresholds=101,
                                     compute_auc=True, extra_meta=None) -> Dict[str, float]:
    results = self.precompute_all_metrics(
        json_path, tolerance_px=tolerance_px,
        num_thresholds=num_thresholds, compute_auc=compute_auc,
    )
    meta = dict(extra_meta or {})
    meta.update({"json_path": str(Path(json_path)), "tolerance_px": tolerance_px})
    self.save_results(results, out_path, extra_meta=meta)
    return results
```

保存的 JSON 格式：
```json
{
  "metrics": {
    "RefAcc@0.5": 0.7234,
    "mIoU": 0.6512,
    "Dice": 0.7123,
    "CLDice": 0.5834,
    "BoundaryF": 0.4512,
    "SkelRecall": 0.6234,
    "SkelPrecision": 0.5912,
    "RefAcc@0.3": 0.8512,
    "RefAcc@0.7": 0.5234,
    "SuccessIoU_AUC": 0.6812
  },
  "meta": {
    "model": "lisa", "split": "epoch_5",
    "json_path": "...", "tolerance_px": 2
  }
}
```

---

### 4.6 缓存策略示意

```
SegMetricEvaluator 内部缓存生命周期：

_precompute_all_metrics() 首次调用
  │
  ├── 遍历所有样本，一次 IO 读取 (gt, pred)
  ├── 对每对 mask 计算 6 个指标值
  └── 写入 self._cache[key]:
        ├── "ious"           → np.array([0.5, 0.8, 0.3, ...])
        ├── "dices"          → np.array([0.6, 0.9, 0.4, ...])
        ├── "cldices"        → np.array([0.4, 0.7, 0.2, ...])
        ├── "boundary_fs@tol=2" → np.array([0.3, 0.5, 0.1, ...])
        ├── "skel_recalls"   → np.array([...])
        └── "skel_precisions" → np.array([...])

后续 refacc() / miou() / dice() / cldice() ... 调用
  → _get_or_compute_*() 直接从缓存读取数组
  → 零 IO，仅做 .mean() / (>=thr).mean() 聚合
```

---

### 4.7 细粒度评估维度

除了 overall 全量评估外，`OSRS_Crack_Inference_Base.all_type_eval_json_create()` 按以下维度拆分评估子集，每个子集独立调用 `SegMetricEvaluator`：

| 拆分维度 | 子集 | 目的 |
|---------|------|------|
| 语义类型 | geometry / direction / position / extremal | 分析不同属性类型的难度 |
| 属性组合数 | single_attribute / two_attribute / three_attribute | 分析属性复杂度的影响 |
| 实例数 | single (1) / two (2) / multi (3+) | 分析多目标场景的表现 |
| Prompt 序号 | prompt_1 / prompt_2 / prompt_3 | 分析不同模板表述的稳定性 |

---

### 4.8 完整评估流程

```
1. 模型推理 → 保存 pred_mask PNG
2. 构建 inference_infos JSON (id, prompt, gt_mask, pred_mask)
3. SegMetricEvaluator().precompute_all_metrics_and_save()
   │
   ├── _load_samples()          → 解析 JSON → List[SampleItem]
   ├── for each sample:         → 一次遍历
   │     ├── _read_pair()       → 读取 + 对齐 (gt, pred) bool mask
   │     ├── _compute_iou()     → IoU
   │     ├── _compute_dice()    → Dice
   │     ├── _compute_cldice()  → CLDice (skeletonize)
   │     ├── _compute_boundary_fscore() → BoundaryF (seg2bmap + dilation)
   │     ├── _compute_skel_recall()     → SkelRecall
   │     └── _compute_skel_precision()  → SkelPrecision
   ├── 缓存 6 个 numpy 数组到 self._cache
   ├── evaluate_all() 聚合 → 标量指标 dict
   └── save_results() → 保存 JSON
4. 输出: mIoU, Dice, CLDice, BoundaryF, SkelRecall, SkelPrecision,
         RefAcc@0.3~0.9, SuccessIoU_AUC
```

---

## 5. LISA 模型架构适配

### 5.1 原始 LISA 架构回顾

```
输入图像 ──┬── CLIP ViT-L/14 ──→ image features ──→ LLM (LLaVA/LLaMA)
           │                                              │
           └── SAM ViT-H ─────→ image embeddings ────────→│
                                                          ↓
                                              LLM 自回归生成文本
                                                    │
                                              检测到 [SEG] token
                                                    │
                                          提取 [SEG] hidden state
                                                    │
                                          text_hidden_fcs (投影层)
                                          2× Linear + ReLU + Dropout
                                                    │
                                           SAM Prompt Encoder
                                                    │
                                           SAM Mask Decoder
                                                    │
                                              分割掩码输出
```

**关键设计点：**

- **LLM 部分**：通过 LoRA 高效微调（默认 r=8, alpha=16），仅训练 `q_proj` 和 `v_proj` 的低秩适配器
- **SAM 视觉编码器**：完全冻结，不参与训练
- **SAM Mask Decoder**：可训练（`--train_mask_decoder`），是 mask 质量的关键
- **text_hidden_fcs 投影层**：可训练，将 LLM hidden state (4096/5120 dim) 映射到 SAM prompt space (256 dim)
- **lm_head 和 embed_tokens**：可训练，因为新增了 `[SEG]` 特殊 token

### 5.2 数据集接入机制

**注册位置：** `utils/dataset.py` → `HybridDataset.__init__`

```python
elif dataset == "osrs_crack":
    self.all_datasets.append(
        OSRSCrackDataset(
            base_image_dir, tokenizer, vision_tower,
            samples_per_epoch, precision, image_size,
            num_classes_per_sample, exclude_val, osrs_crack_data,
        )
    )
```

**核心类：** `utils/osrs_crack_dataset.py` → `OSRSCrackDataset`

**关键设计：**

1. **flat_samples 索引**：将每个 (image, prompt) 对展平为独立样本
   ```python
   # 41,325 条裂缝 × 3 条 prompt = 123,975 个训练样本
   self.flat_samples = [(item_idx, prompt_idx) for each (image, prompt)]
   ```

2. **自然长度模式**：当 `samples_per_epoch <= 0` 时，一个 epoch = 完整遍历所有 (image, prompt) 对

3. **数据返回格式**（与 LISA 其他数据集对齐）：
   ```python
   return (
       image_path,        # str
       image,             # SAM 预处理后的 tensor [3, 1024, 1024]
       image_clip,        # CLIP 预处理后的 tensor [3, 224, 224]
       conversations,     # list[str] 对话格式文本
       masks,             # [1, H, W] 二值掩码
       label,             # 全 255 (ignore_label)
       resize,            # SAM 变换后的 (H, W)
       [question],        # 问题文本列表
       [text],            # 原始 prompt 文本（用于评估）
   )
   ```

### 5.3 训练配置调整

**单数据集训练（推荐，利用自然长度模式）：**

```bash
CUDA_VISIBLE_DEVICES=0,1,2 deepspeed --master_port=24999 train_ds.py \
  --version="/path/to/LISA_7B_V1" \
  --dataset_dir='./dataset' \
  --vision_pretrained="/path/to/sam_vit_h_4b8939.pth" \
  --dataset="osrs_crack" \
  --sample_rates="1" \
  --osrs_crack_data="osrs_crack/OSRS-Crack_train.json" \
  --exp_name="lisa-osrs-crack" \
  --epochs=10 \
  --samples_per_epoch=0 \
  --batch_size=2 \
  --grad_accumulation_steps=10 \
  --lr=0.0003 \
  --conv_type="llava_v1"
```

**关键参数说明：**

| 参数 | 说明 |
|------|------|
| `--dataset="osrs_crack"` | 使用 OSRS-Crack 数据集 |
| `--samples_per_epoch=0` | 自然长度模式，一个 epoch = 全量数据 |
| `--osrs_crack_data` | 标注 JSON 的相对或绝对路径 |
| `--benchmark_eval` | 启用 OSRS-Crack 专用 benchmark 验证 |
| `--osrs_dataset_root` | 数据集根目录（image/mask 路径的基础） |
| `--osrs_benchmark_json` | 用于验证的标注 JSON 路径 |

**混合训练（与其他数据集联合）：**

```bash
--dataset="sem_seg||refer_seg||osrs_crack"
--sample_rates="9,3,1"
--samples_per_epoch=80000  # 必须指定总数
```

### 5.4 Loss 函数组合

LISA 使用三个 loss 的组合，对 OSRS-Crack 均适用：

| Loss | 权重参数 | 默认值 | 公式 |
|------|---------|-------|------|
| CE Loss | `--ce_loss_weight` | 1.0 | 标准交叉熵（仅对 answer 部分计算） |
| BCE Loss | `--bce_loss_weight` | 2.0 | `F.binary_cross_entropy_with_logits` 逐像素 |
| Dice Loss | `--dice_loss_weight` | 0.5 | `1 - 2*\|P∩G\|/(\|P\|+\|G\|)`，加 sigmoid |

总 Loss：

$$\mathcal{L} = w_{ce} \cdot \mathcal{L}_{CE} + w_{bce} \cdot \mathcal{L}_{BCE} + w_{dice} \cdot \mathcal{L}_{Dice}$$

> **注意：** BCE 和 Dice 仅对包含 `[SEG]` 的样本计算，纯文本回答（VQA）样本仅计算 CE Loss。

### 5.5 Benchmark 评估集成

**评估入口：** `osrs_benchmark_eval.py` → `validate_osrs_benchmark()`

**核心适配器：** `LISAOSRSBenchmarkAdapter`
- 包装 DeepSpeed 训练中的 model_engine，暴露 `one_image_inference(image_path, prompt) → mask` 接口
- 自动处理 CLIP/SAM 双路图像预处理
- 将 LISA 的对话模板格式适配为 OSRS 评估所需的 prompt 格式

**训练中验证流程：**

```
每个 epoch 结束后：
  1. model_engine.eval()
  2. Rank 0 执行完整 benchmark 推理（所有测试样本 × 所有 prompt）
  3. 保存 pred_mask PNG
  4. 调用 SegMetricEvaluator 计算全部指标
  5. 以 RefAcc@0.5 为主指标选择最佳模型
  6. Rank 0 写入 TensorBoard
  7. dist.barrier() 同步所有 rank
```

**仅评估模式：**

```bash
deepspeed train_ds.py \
  --version="/path/to/trained_model" \
  --dataset="osrs_crack" --sample_rates="1" \
  --osrs_crack_data="osrs_crack/OSRS-Crack_test.json" \
  --benchmark_eval --eval_only \
  --osrs_dataset_root="./dataset/osrs_crack" \
  --osrs_benchmark_json="./dataset/osrs_crack/OSRS-Crack_test.json"
```

---

## 6. 对细线结构的适配性分析

### 6.1 裂缝 vs 常规分割目标的本质差异

| 维度 | 常规物体 | 裂缝（曲线结构） | 对 LISA 的挑战 |
|------|---------|----------------|---------------|
| 像素占比 | 通常 5%~50% | 通常 <1% | 正负样本极度不均衡 |
| 形态 | 区域（area） | 线状（curve） | SAM 以区域分割见长，细线可能被膨胀 |
| 拓扑 | 不重要 | 核心（连续、不中断） | BCE/Dice loss 对拓扑不敏感 |
| 边界 | 清晰 | 模糊渐变 | 边界定义困难，需容差评估 |
| 语义区分 | 类别名足够 | 需多属性组合 | 要求 LLM 理解更复杂的空间/几何描述 |

### 6.2 SAM 对细线结构的原生能力

SAM 在设计上主要面向常规物体（COCO、SA-1B 等区域型数据），对裂缝类极细结构存在以下局限：

1. **Mask 膨胀**：SAM 倾向于生成比实际裂缝更宽的区域
2. **断裂**：细线可能在薄弱处断裂
3. **低分辨率瓶颈**：SAM mask decoder 输出的低分辨率 mask（256×256）上采样回原图时，细线信息可能丢失

**LISA 的投影层是否加重了这些问题？**
- `text_hidden_fcs` 将 LLM hidden state 映射到 SAM prompt embedding
- 如果 LLM 无法充分编码裂缝的精细语义（如 "thin" vs "thick"），投影后的 prompt 可能无法引导 SAM 做出精确区分
- 多 Prompt 同义改写策略可以部分缓解这个问题

### 6.3 各指标的指导意义

| 指标 | 对裂缝的意义 | 局限性 |
|------|------------|--------|
| **IoU / Dice** | 基础重叠度 | 对细线极敏感，微小偏移即可导致大幅下降 |
| **CLDice** | 衡量拓扑连续性 | 依赖骨架化质量，裂缝宽度变化会影响结果 |
| **BoundaryF (tol=2)** | 边界对齐 + 容差 | 容差可缓解标注偏差，但 2px 对极细裂缝可能偏大 |
| **SkelRecall** | 是否"覆盖了裂缝走向" | 仅关注骨架覆盖，不惩罚膨胀 |
| **SkelPrecision** | 是否"不过度膨胀" | 仅关注骨架精度，不惩罚断裂 |
| **RefAcc@k** | 严格度可控的综合指标 | 单一阈值可能丢失信息，需配合 AUC |

**推荐关注优先级：** CLDice > BoundaryF > RefAcc@0.5 > Dice > mIoU

### 6.4 可能的改进方向

1. **Loss 层面**：引入 CLDice loss 或拓扑感知 loss 作为辅助损失
2. **后处理层面**：对 SAM 输出做骨架化 + 膨胀恢复，保证拓扑连续性
3. **数据增强**：针对裂缝形态的特定增强（弹性变形、随机擦除等）
4. **Mask 分辨率**：考虑提高 SAM decoder 输出分辨率或使用 refinement 模块
5. **Prompt 工程**：在训练 prompt 中加入更精确的几何约束（如 "segment the exact width"）

---

## 7. 代码运行指南

### 7.1 环境依赖

关键依赖（完整列表见 `requirements.txt`）：

```
torch>=1.13.1
transformers==4.31.0
deepspeed>=0.9.0
peft==0.4.0
bitsandbytes==0.41.1
gradio==3.39.0
opencv-python
scikit-image          # 骨架化（skeletonize）、形态学操作
numpy
Pillow
```

### 7.2 训练启动命令

**完整训练示例（OSRS-Crack 单数据集）：**

```bash
cd /home/chenli/ssd2/csa/LISA

CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed --master_port=24999 train_ds.py \
  --version="/home/chenli/ssd2/csa/LISA/weights/Lisa/LISA_7B_V1" \
  --dataset_dir='./dataset' \
  --vision_pretrained="/home/chenli/ssd2/csa/LISA/weights/Lisa/sam/sam_vit_h_4b8939.pth" \
  --dataset="osrs_crack" \
  --sample_rates="1" \
  --osrs_crack_data="osrs_crack/OSRS-Crack_train.json" \
  --exp_name="lisa-osrs-crack-v1" \
  --epochs=10 \
  --samples_per_epoch=0 \
  --batch_size=2 \
  --grad_accumulation_steps=10 \
  --lr=0.0003 \
  --conv_type="llava_v1" \
  --image_size=1024 \
  --model_max_length=512 \
  --precision="bf16" \
  --lora_r=8 \
  --lora_alpha=16 \
  --lora_dropout=0.05 \
  --ce_loss_weight=1.0 \
  --dice_loss_weight=0.5 \
  --bce_loss_weight=2.0 \
  --benchmark_eval \
  --osrs_dataset_root="./dataset/osrs_crack" \
  --osrs_benchmark_json="./dataset/osrs_crack/OSRS-Crack_test.json"
```

**参数解释：**

| 参数 | 含义 | 建议值 |
|------|------|--------|
| `--batch_size` | 每卡 batch size | 2（根据显存调整） |
| `--grad_accumulation_steps` | 梯度累积步数 | 10（有效 batch = 2×10×N_gpus） |
| `--lr` | 学习率 | 3e-4（LoRA 微调推荐范围） |
| `--epochs` | 训练轮数 | 5~10（取决于数据量和收敛情况） |
| `--samples_per_epoch` | 0=完整遍历数据集 | 0（推荐，利用自然长度） |
| `--precision` | 混合精度 | bf16（A100/3090 推荐） |
| `--lora_r` | LoRA 秩 | 8（默认，增大可提升容量但增加显存） |

### 7.3 训练迭代次数计算

当 `samples_per_epoch=0` 时：
```
一个 epoch 的优化步数 = ceil( len(dataset) / (batch_size × grad_accumulation_steps × world_size) )
总优化步数 = steps_per_epoch × epochs
总训练样本数 = len(dataset) × epochs
```

对于 OSRS-Crack（123,975 个训练对），4 卡、batch_size=2、grad_accum=10：
```
steps_per_epoch ≈ 123975 / (2 × 10 × 4) ≈ 1550 步
总步数 ≈ 1550 × 10 = 15500 步
```

### 7.4 仅评估模式

```bash
CUDA_VISIBLE_DEVICES=0 deepspeed --master_port=24999 train_ds.py \
  --version="/path/to/merged_model" \
  --dataset_dir='./dataset' \
  --vision_pretrained="/path/to/sam_vit_h_4b8939.pth" \
  --dataset="osrs_crack" --sample_rates="1" \
  --osrs_crack_data="osrs_crack/OSRS-Crack_test.json" \
  --exp_name="eval-only" \
  --benchmark_eval --eval_only \
  --osrs_dataset_root="./dataset/osrs_crack" \
  --osrs_benchmark_json="./dataset/osrs_crack/OSRS-Crack_test.json"
```

### 7.5 权重保存与合并

**DeepSpeed Checkpoint → pytorch_model.bin：**

```bash
cd ./runs/lisa-osrs-crack-v1/ckpt_model
python zero_to_fp32.py . ../pytorch_model.bin
```

**合并 LoRA 权重到基座模型：**

```bash
CUDA_VISIBLE_DEVICES=0 python merge_lora_weights_and_save_hf_model.py \
  --version="/home/chenli/ssd2/csa/LISA/weights/Lisa/LISA_7B_V1" \
  --weight="/home/chenli/ssd2/csa/LISA/runs/lisa-osrs-crack-v1/pytorch_model.bin" \
  --save_path="/home/chenli/ssd2/csa/LISA/weights/lisa-osrs-crack-v1-merged"
```

### 7.6 关键代码文件索引

| 文件 | 作用 |
|------|------|
| `train_ds.py` | 训练主入口，DeepSpeed 配置，训练循环 |
| `model/LISA.py` | LISA 模型定义，forward 逻辑，loss 计算 |
| `model/llava/` | LLaVA 多模态 LLM 框架 |
| `model/segment_anything/` | SAM 模型（ViT-H 编码器 + Mask Decoder） |
| `utils/dataset.py` | HybridDataset、collate_fn |
| `utils/osrs_crack_dataset.py` | OSRS-Crack 数据集加载类 |
| `osrs_benchmark_eval.py` | LISA 与 OSRS benchmark 评估的桥接 |
| `osrs_crack/Metric.py` | 评估指标计算（SegMetricEvaluator） |
| `osrs_crack/model_eval_base.py` | 评估基类、JSON 构建、分维度评估 |
| `merge_lora_weights_and_save_hf_model.py` | LoRA 权重合并工具 |

---

## 8. 踩坑记录与注意事项

### 8.1 训练相关

1. **`samples_per_epoch=0` 必须配合单数据集使用**
   - 多数据集（如 `--dataset="sem_seg||osrs_crack"`）时必须指定 `samples_per_epoch > 0`
   - 否则 `HybridDataset.__init__` 会抛出 `ValueError`

2. **`explanatory` 参数的处理**
   - 该参数控制 ReasonSeg 数据集的解释性文本比例
   - 使用 OSRS-Crack 单数据集时会被忽略，但设置不当可能导致 ReasonSeg 加载报错
   - 如遇到 ReasonSeg 数据集路径找不到的问题，可设 `--explanatory=-1` 跳过

3. **`steps_per_epoch` 的自动修正**
   - 代码会对比预估值和实际 DataLoader 长度
   - 不一致时自动修正，以实际值为准

4. **可训练参数确认**
   - 模型初始化后，仅以下模块 `requires_grad=True`：
     - `mask_decoder`（SAM 解码器）
     - `text_hidden_fcs`（投影层）
     - `lm_head` 和 `embed_tokens`（因新增 `[SEG]` token）
     - LoRA 适配器（`q_proj`、`v_proj` 的低秩矩阵）
   - SAM 图像编码器和 CLIP 视觉塔始终冻结

### 8.2 评估相关

5. **分布式验证的 barrier 同步**
   - `validate_osrs_benchmark` 中，仅 Rank 0 执行推理和评估
   - 其他 rank 在 barrier 处等待，确保不会 OOM（推理需要额外显存）

6. **gt/pred mask 尺寸对齐**
   - `SegMetricEvaluator._read_pair()` 会自动将 pred mask resize 到 gt mask 尺寸
   - 使用 NEAREST 插值保持二值性质

7. **mask 为空的边界情况**
   - IoU/Dice：两者均空 → 1.0（完全一致）
   - CLDice：分母为 0 → 0.0
   - BoundaryF：两者均无边界 → Precision=1.0, Recall=1.0
   - SkelRecall：GT 无骨架 → pred 为空则 1.0，否则 0.0

### 8.3 显存管理

8. **推理时显存峰值**
   - Benchmark 评估时 `LISAOSRSBenchmarkAdapter` 会加载完整模型进行推理
   - 推理时 SAM 图像编码器的中间激活较大（1024×1024 输入）
   - 建议在评估时仅使用 1 张卡（`CUDA_VISIBLE_DEVICES=0`）

9. **batch_size 调整策略**
   - 裂缝 mask 稀疏，但 SAM encoder 的显存占用与图像分辨率相关，与 mask 复杂度无关
   - 建议从 `batch_size=1` 开始，逐步增加

### 8.4 数据相关

10. **多 Prompt 的评估意义**
    - 评估时对每条裂缝的 3 条 prompt 分别推理
    - 可以通过 `prompt_1/2/3` 子集评估不同模板的稳定性
    - 3 条 prompt 的结果均计入 overall 指标，相当于 3 倍测试样本

11. **数据不平衡**
    - `two_attribute` 和 `three_attribute` 占比超过 50%
    - 模型可能在单属性（geometry/direction）上表现更好
    - 建议通过细粒度评估维度分析各类别的表现差异

---

## 9. 附录

### 9.1 完整训练命令参考

```bash
cd /home/chenli/ssd2/csa/LISA

CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed --master_port=24999 train_ds.py \
  --version="/home/chenli/ssd2/csa/LISA/weights/Lisa/LISA_7B_V1" \
  --dataset_dir='./dataset' \
  --vision_pretrained="/home/chenli/ssd2/csa/LISA/weights/Lisa/sam/sam_vit_h_4b8939.pth" \
  --dataset="osrs_crack" \
  --sample_rates="1" \
  --osrs_crack_data="osrs_crack/OSRS-Crack_train.json" \
  --exp_name="lisa-osrs-crack" \
  --epochs=10 \
  --samples_per_epoch=0 \
  --batch_size=2 \
  --grad_accumulation_steps=10 \
  --lr=0.0003 \
  --conv_type="llava_v1" \
  --image_size=1024 \
  --model_max_length=512 \
  --precision="bf16" \
  --lora_r=8 \
  --lora_alpha=16 \
  --lora_dropout=0.05 \
  --ce_loss_weight=1.0 \
  --dice_loss_weight=0.5 \
  --bce_loss_weight=2.0 \
  --benchmark_eval \
  --osrs_dataset_root="./dataset/osrs_crack" \
  --osrs_benchmark_json="./dataset/osrs_crack/OSRS-Crack_test.json"
```

### 9.2 权重文件路径速查

| 用途 | 路径 |
|------|------|
| LISA 基座模型 (7B) | `/home/chenli/ssd2/csa/LISA/weights/Lisa/LISA_7B_V1` |
| LLaVA 基座 (7B) | `/home/chenli/ssd2/csa/LISA/weights/Lisa/llava-v15-7B` |
| SAM ViT-H 权重 | `/home/chenli/ssd2/csa/LISA/weights/Lisa/sam/sam_vit_h_4b8939.pth` |
| OSRS-Crack 训练标注 | `./dataset/osrs_crack/OSRS-Crack_train.json` |
| OSRS-Crack 测试标注 | `./dataset/osrs_crack/OSRS-Crack_test.json` |

### 9.3 关键代码文件索引

| 模块 | 文件 | 核心类/函数 |
|------|------|-----------|
| 训练入口 | `train_ds.py` | `main()`, `train()`, `validate_osrs_benchmark()` |
| 模型定义 | `model/LISA.py` | `LISAForCausalLM`, `LisaModel`, `dice_loss()`, `sigmoid_ce_loss()` |
| 数据集加载 | `utils/osrs_crack_dataset.py` | `OSRSCrackDataset` |
| 混合数据集 | `utils/dataset.py` | `HybridDataset`, `collate_fn()` |
| 评估桥接 | `osrs_benchmark_eval.py` | `LISAOSRSBenchmarkAdapter`, `validate_osrs_benchmark()` |
| 评估指标 | `osrs_crack/Metric.py` | `SegMetricEvaluator` |
| 评估基类 | `osrs_crack/model_eval_base.py` | `OSRS_Crack_Inference_Base`, `all_type_eval_json_create()` |
| 权重合并 | `merge_lora_weights_and_save_hf_model.py` | - |
