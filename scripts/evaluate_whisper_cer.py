import json
from jiwer import cer

# 文件路径
GROUND_TRUTH = "../result/ground_truth.txt"
RESULT_JSON = "../result/whisper_result.json"

# 读取真实文本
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

# 统计
total_cer = 0
count = 0

print("\n========== CER评估结果 ==========\n")

for item in pred_results:

    audio_name = item["audio"]
    pred_text = item["text"]

    # ground truth
    gt_text = ground_truth.get(audio_name)

    if gt_text is None:
        print(f"{audio_name} 没有对应标准答案")
        continue

    # CER计算
    error = cer(gt_text, pred_text)

    total_cer += error
    count += 1

    print(f"音频: {audio_name}")
    print(f"真实文本: {gt_text}")
    print(f"识别文本: {pred_text}")
    print(f"CER: {error:.4f}")
    print("-" * 60)

# 平均CER
if count > 0:
    avg_cer = total_cer / count

    print("\n========== 总体结果 ==========")
    print(f"平均CER: {avg_cer:.4f}")