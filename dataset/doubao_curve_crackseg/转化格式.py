import json
import random
from pathlib import Path


def convert_dataset(src_json_path, train_json_path, test_json_path, test_size=100, seed=42):
    # 固定随机种子，保证可复现
    random.seed(seed)

    with open(src_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted = []
    for item in data:
        image_id = str(item["image_id"])
        mask_id = str(item["mask_id"])
        prompt = item["prompt"]

        type_ = item["type"]
        if type_ == "negative":
            continue
        new_item = {
            "id": f"{image_id}_{prompt}",
            "image_path": f"images/{image_id}.png",
            "mask_path": f"submasks/{mask_id}.png",
            "prompts": [prompt]
        }

        converted.append(new_item)

    # 打乱数据
    random.shuffle(converted)

    # 划分测试集
    test_data = converted[:test_size]
    train_data = converted[test_size:]

    # 保存
    with open(dst_json, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=4)

    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)

    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=4)

    print(f"Train set: {len(train_data)}")
    print(f"Test set: {len(test_data)}")


if __name__ == "__main__":
    src_json = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/crack_seg_doubao.json"
    dst_json = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/crack_seg_doubao_all_positive.json"
    train_json = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/crack_seg_doubao_train_positive.json"
    test_json = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/crack_seg_doubao_test_positive.json"

    convert_dataset(src_json, train_json, test_json, test_size=100)
