import os
import json
import csv

def main():
    # -------------------------- 【这里可以修改你的参数】 --------------------------
    # ---------------------------------------------------------------------------

    # 拼接完整的metric文件夹路径
    metric_dir = os.path.join(exp_dir, metric_dir_name)
    
    # 检查文件夹是否存在
    if not os.path.isdir(metric_dir):
        print(f"❌ 错误：找不到metric目录，路径是：{metric_dir}")
        print("💡 请检查你的exp_dir路径是否正确，或者修改上面的参数。")
        return

    all_metrics = []
    metric_names = None

    # 遍历metric文件夹里的所有文件
    for filename in os.listdir(metric_dir):
        # 只处理以_inference_infos.json结尾的文件
        if filename.endswith("_inference_infos.json"):
            filepath = os.path.join(metric_dir, filename)
            
            # 读取JSON文件
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 从文件名里提取epoch序号（比如epoch_0_inference_infos.json → 0）
            epoch_str = filename.split("_")[1]
            epoch_index = int(epoch_str)
            
            # 提取metrics部分
            metrics = data.get("metrics", {})
            
            if not metrics:
                print(f"⚠️ 警告：{filename}里没有metrics数据，跳过这个文件。")
                continue
            
            # 把指标转换成百分比格式（保留两位小数，比如0.523 → 52.30）
            row = {"epoch": epoch_index}
            for k, v in metrics.items():
                row[k] = round(v * 100, 2)
            
            all_metrics.append(row)
            
            # 记录一下所有指标的名称，作为CSV的表头
            if metric_names is None:
                metric_names = list(metrics.keys())

    # 按epoch序号排序，让CSV里的数据按顺序排列
    all_metrics.sort(key=lambda x: x["epoch"])

    # 写入CSV文件
    if all_metrics and metric_names:
        headers = ["epoch"] + metric_names
        with open(out_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            for row in all_metrics:
                writer.writerow(row)
        
        print(f"✅ 成功！指标统计已保存到：{out_csv}")
        print(f"📊 共处理了 {len(all_metrics)} 个epoch的数据。")
    else:
        print("❌ 没有找到有效的metrics数据，无法生成CSV。")

if __name__ == "__main__":

    # 1. 你的实验目录（替换成你自己的实验路径）
    #    示例: "benchmark_output/osrs-crack-lisa7b-exp1"
    exp_dir = "/home/chenli/ssd2/csa/LISA/benchmark_output/osrs-crack-lisa7b-doubao600-positive-exp1"
    # 2. 输出的CSV文件路径
    out_csv = f"{exp_dir}/metrics_summary.csv"
    # 3. metric文件夹的名称（如果你的文件夹名不一样可以改）
    metric_dir_name = "metric"

    main()