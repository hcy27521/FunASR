import json
from jiwer import cer

# 文件路径
GROUND_TRUTH = "../result/ground_truth.txt"
RESULT_JSON = "../result/whisper_result.json"

# 输出结果文件
OUTPUT_TXT = "../result/cer_whisper.txt"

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

# 保存输出内容
output_lines = []

title = "\n========== CER评估结果 ==========\n"

print(title)
output_lines.append(title)

for item in pred_results:

    audio_name = item["audio"]
    pred_text = item["text"]

    # ground truth
    gt_text = ground_truth.get(audio_name)

    if gt_text is None:
        msg = f"{audio_name} 没有对应标准答案"
        print(msg)
        output_lines.append(msg + "\n")
        continue

    # CER计算
    error = cer(gt_text, pred_text)

    total_cer += error
    count += 1

    result_text = (
        f"音频: {audio_name}\n"
        f"真实文本: {gt_text}\n"
        f"识别文本: {pred_text}\n"
        f"CER: {error:.4f}\n"
        + "-" * 60
    )

    print(result_text)

    output_lines.append(result_text + "\n")

# 平均CER
if count > 0:

    avg_cer = total_cer / count

    summary = (
        "\n========== 总体结果 ==========\n"
        f"平均CER: {avg_cer:.4f}"
    )

    print(summary)

    output_lines.append(summary)

# 保存到txt文件
with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"\nCER结果已保存到: {OUTPUT_TXT}")