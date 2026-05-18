import os
import json
from PIL import Image, ImageDraw, ImageFont

def load_font(size=28):
    """
    自动匹配系统中文字体，优先加载你 Linux 机器上的黑体
    100% 解决中文乱码
    """
    # 你的 Linux 服务器常用中文字体（优先这个）
    font_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "simhei.ttf",  # 备用
    ]
    
    for p in font_paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except:
                continue
    
    # 终极兜底：加载一个通用字体
    return ImageFont.load_default(size=size)

def visualize_sample(item, dataset_root, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    image_path = os.path.join(dataset_root, item.get("image_path", ""))
    mask_path = os.path.join(dataset_root, item.get("mask_path", ""))

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    if mask.size != image.size:
        mask = mask.resize(image.size)

    # 红色遮罩
    overlay = Image.new("RGB", image.size, (255, 0, 0))
    blended = Image.composite(
        Image.blend(image, overlay, 0.45),
        image,
        mask
    )

    w, h = image.size
    gap = 20
    title_h = 120

    canvas_w = w * 3 + gap * 4
    canvas_h = h + title_h + gap * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    # ========== 关键修复：强制加载中文字体 ==========
    font_title = load_font(30)
    font_label = load_font(24)

    title = f'ID: {item["id"]}'
    prompt = f'Prompt: {item["prompts"][0]}'

    draw.text((gap, 20), title, fill=(0, 0, 0), font=font_title)
    draw.text((gap, 65), prompt, fill=(0, 0, 0), font=font_title)

    y0 = title_h
    x1 = gap
    x2 = x1 + w + gap
    x3 = x2 + w + gap

    canvas.paste(image, (x1, y0))
    canvas.paste(mask.convert("RGB"), (x2, y0))
    canvas.paste(blended, (x3, y0))

    draw.text((x1, y0 + h + 5), "原图", fill=(0, 0, 0), font=font_label)
    draw.text((x2, y0 + h + 5), "Mask", fill=(0, 0, 0), font=font_label)
    draw.text((x3, y0 + h + 5), "Mask叠加", fill=(0, 0, 0), font=font_label)

    safe_id = item["id"].replace("/", "_").replace(" ", "_")
    save_path = os.path.join(save_dir, f"{safe_id}.png")

    canvas.save(save_path)
    print(f"Saved: {save_path}")

def visualize_all(data_list, dataset_root, save_dir):
    for item in data_list:
        try:
            visualize_sample(item, dataset_root, save_dir)
        except Exception as e:
            print(f"Error processing {item.get('id', 'unknown')}: {e}")

# ===== 主程序 =====
if __name__ == "__main__":
    save_dir = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/visualization"
    json_path = "/home/chenli/ssd2/csa/LISA/dataset/doubao_curve_crackseg/crack_seg_doubao_train_positive.json"
    dataset_root = "/home/chenli/ssd2/csa/open_voca_curve_dataset/dataset_root"

    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)

    visualize_all(data_list, dataset_root, save_dir)