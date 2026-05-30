# 支持批量读入语音文件
from funasr import AutoModel
import os
import json
import time

# 音频目录
AUDIO_DIR = "../audio"

# 结果保存
RESULT_JSON = "../result/result.json"
RESULT_TXT = "../result/result.txt"

# 加载模型
model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    device="cuda:0"
)

all_results = []

# 遍历音频文件
for file_name in os.listdir(AUDIO_DIR):

    if not file_name.endswith(".wav"):
        continue

    file_path = os.path.join(AUDIO_DIR, file_name)

    print(f"\n正在识别: {file_name}")

    try:
        # 开始计时
        start_time = time.time()

        # 模型推理
        res = model.generate(
            input=file_path,
            batch_size_s=300
        )

        # 结束计时
        end_time = time.time()

        # 计算耗时
        cost_time = round(end_time - start_time, 2)

        text = res[0]["text"]

        print(f"识别结果: {text}")
        print(f"耗时: {cost_time} 秒")

        # 保存结果
        item = {
            "audio": file_name,
            "text": text,
            "time": cost_time
        }

        all_results.append(item)

    except Exception as e:
        print(f"识别失败: {e}")

# 保存 JSON
with open(RESULT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

# 保存 TXT
with open(RESULT_TXT, "w", encoding="utf-8") as f:

    for item in all_results:

        f.write(f"音频文件: {item['audio']}\n")
        f.write(f"识别结果: {item['text']}\n")
        f.write(f"识别耗时: {item['time']} 秒\n")
        f.write("-" * 50 + "\n")

print("\n全部识别完成！")
print(f"JSON结果保存到: {RESULT_JSON}")
print(f"TXT结果保存到: {RESULT_TXT}")