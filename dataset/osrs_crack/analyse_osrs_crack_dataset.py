import json
import os
from collections import defaultdict
from tqdm import tqdm


def analyze_dataset(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"Total annotations (entries): {len(data)}")

    image_set = set()
    mask_set = set()

    total_prompts = 0
    prompt_lengths = []

    semantic_type_counter = defaultdict(int)
    semantic_attr_counter = defaultdict(lambda: defaultdict(int))

    for item in tqdm(data):
        # 基本字段
        image_path = item.get("image_path")
        mask_path = item.get("mask_path")
        prompts = item.get("prompts", [])

        # 去重统计
        if image_path:
            image_set.add(image_path)
        if mask_path:
            mask_set.add(mask_path)

        # prompt 统计
        total_prompts += len(prompts)

        for p in prompts:
            prompt_lengths.append(len(p.split()))

        # semantic_type
        semantic_type = item.get("semantic_type", "unknown")
        semantic_type_counter[semantic_type] += 1

        # semantic_attribute
        semantic_attr = item.get("semantic_attribute", {})
        for k, v in semantic_attr.items():
            semantic_attr_counter[k][v] += 1

    # ===== 输出统计结果 =====
    print("\n========== BASIC STATS ==========")
    print(f"Unique images: {len(image_set)}")
    print(f"Unique masks: {len(mask_set)}")
    print(f"Total queries (annotations): {len(data)}")

    print("\n========== PROMPT STATS ==========")
    print(f"Total prompts: {total_prompts}")
    print(f"Avg prompts per query: {total_prompts / len(data):.2f}")

    if prompt_lengths:
        print(f"Avg prompt length (words): {sum(prompt_lengths)/len(prompt_lengths):.2f}")
        print(f"Max prompt length: {max(prompt_lengths)}")
        print(f"Min prompt length: {min(prompt_lengths)}")

    print("\n========== SEMANTIC TYPE ==========")
    for k, v in semantic_type_counter.items():
        print(f"{k}: {v}")

    print("\n========== SEMANTIC ATTRIBUTE ==========")
    for attr, values in semantic_attr_counter.items():
        print(f"\n[{attr}]")
        for v, cnt in values.items():
            print(f"  {v}: {cnt}")


if __name__ == "__main__":


    json_path = "/home/chenli/ssd2/csa/LISA/dataset/osrs_crack/OSRS-Crack_train.json"

    analyze_dataset(json_path)
