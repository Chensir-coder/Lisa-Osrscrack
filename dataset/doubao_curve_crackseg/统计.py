"""统计 crack_seg_doubao.json 数据集基本信息 & 图像-正负样本关系"""
import json
from pathlib import Path
from collections import Counter, defaultdict

SRC_JSON = Path(__file__).parent / "crack_seg_doubao.json"

with open(SRC_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

# 按 image_id 去重
unique_image_ids = set(item["image_id"] for item in data)

# 按 type 统计
type_counts = Counter(item.get("type", "unknown") for item in data)

# 每个图像的 prompt 数量
image_prompt_counts = Counter(item["image_id"] for item in data)

print("=" * 60)
print("数据集统计 — crack_seg_doubao.json")
print("=" * 60)
print(f"  总记录数（条目）        : {len(data)}")
print(f"  唯一图像数（image_id 去重）: {len(unique_image_ids)}")
print()
print("按 type 分布：")
for t, c in sorted(type_counts.items()):
    print(f"  {t:<12s}: {c}")
print()
print(f"  平均每张图像 prompt 数: {len(data) / len(unique_image_ids):.1f}")
print(f"  最少 prompt 数/图     : {min(image_prompt_counts.values())}")
print(f"  最多 prompt 数/图     : {max(image_prompt_counts.values())}")

# ------ 图像与正/负样本关系分析 ------
print()
print("=" * 60)
print("图像 vs 正/负样本关系分析")
print("=" * 60)

# 统计每张图像的正样本数和负样本数
img_pos_count = Counter()
img_neg_count = Counter()
for item in data:
    img_id = item["image_id"]
    if item.get("type") == "positive":
        img_pos_count[img_id] += 1
    elif item.get("type") == "negative":
        img_neg_count[img_id] += 1

# 分类图像：纯正样本、纯负样本、混合
pure_positive = 0   # 只有正样本
pure_negative = 0   # 只有负样本
mixed = 0           # 既有正又有负
pos_neg_pairs = []  # 混合图像的 (正,负) 对

for img_id in sorted(unique_image_ids):
    pos = img_pos_count.get(img_id, 0)
    neg = img_neg_count.get(img_id, 0)
    if pos > 0 and neg == 0:
        pure_positive += 1
    elif pos == 0 and neg > 0:
        pure_negative += 1
    else:
        mixed += 1
        pos_neg_pairs.append((img_id, pos, neg))

print(f"\n  纯正样本图像（只有 positive）: {pure_positive}")
print(f"  纯负样本图像（只有 negative）: {pure_negative}")
print(f"  混合图像   （既有 positive 又有 negative）: {mixed}")
print(f"  ─────────────────────────────")
print(f"  总图像数校验: {pure_positive + pure_negative + mixed}")

# 正样本数量分布（每张图）
pos_dist = Counter(img_pos_count.values())
print(f"\n  每图正样本数量分布（共 {len(img_pos_count)} 张图有正样本）：")
for k in sorted(pos_dist):
    bar = "█" * k
    print(f"    {k:2d} 个正样本: {pos_dist[k]:3d} 张图  {bar}")

# 负样本数量分布（每张图）
neg_dist = Counter(img_neg_count.values())
print(f"\n  每图负样本数量分布（共 {len(img_neg_count)} 张图有负样本）：")
for k in sorted(neg_dist):
    bar = "█" * k
    print(f"    {k:2d} 个负样本: {neg_dist[k]:3d} 张图  {bar}")

print()
print("=" * 60)
