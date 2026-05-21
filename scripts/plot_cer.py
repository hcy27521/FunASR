import json
from jiwer import cer
import matplotlib.pyplot as plt

# 文件路径
GROUND_TRUTH = "../result/ground_truth.txt"
RESULT_JSON = "../result/result.json"

# 读取 ground truth
ground_truth = {}

with open(GROUND_TRUTH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()

        if not line:
            continue

        audio_name, text = line.split("|", 1)
        ground_truth[audio_name] = text

# 读取识别结果
with open(RESULT_JSON, "r", encoding="utf-8") as f:
    pred_results = json.load(f)

# 保存数据
audio_list = []
cer_list = []

# 计算 CER
for item in pred_results:

    audio_name = item["audio"]
    pred_text = item["text"]

    gt_text = ground_truth.get(audio_name)

    if gt_text is None:
        continue

    error = cer(gt_text, pred_text)

    audio_list.append(audio_name)
    cer_list.append(error * 100)

# 绘图
plt.figure(figsize=(12, 6))

bars = plt.bar(audio_list, cer_list)

# 添加数值标签
for bar, value in zip(bars, cer_list):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{value:.2f}%",
        ha='center',
        va='bottom'
    )

# 图表设置
plt.xlabel("Audio File")
plt.ylabel("CER (%)")
plt.title("CER Results of Different Audio Files")

plt.xticks(rotation=30)

plt.tight_layout()

# 保存图像
plt.savefig("../result/cer_result.png", dpi=300)

print("CER图表已保存到:")
print("../result/cer_result.png")

# 显示图像
plt.show()