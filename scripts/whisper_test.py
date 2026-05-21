from faster_whisper import WhisperModel
import os
import time
import json

print("正在加载 Whisper 模型...")

model = WhisperModel(
    "/home/wyl/FunASR/models/faster-whisper-base",
    device="cuda",
    compute_type="float16"
)

print("模型加载完成")

audio_dir = "../audio"

results = []

for audio_file in os.listdir(audio_dir):

    if not audio_file.endswith(".wav"):
        continue

    audio_path = os.path.join(audio_dir, audio_file)

    print("\n========================")
    print("正在识别:", audio_file)

    start = time.time()

    segments, info = model.transcribe(
        audio_path,
        language="zh"
    )

    text = ""

    for segment in segments:
        text += segment.text

    end = time.time()

    print("识别结果:")
    print(text)

    print(f"耗时: {end-start:.2f} 秒")

    # 保存结果
    results.append({
        "audio": audio_file,
        "text": text,
        "time": round(end-start, 2)
    })

# 保存JSON
save_path = "../result/whisper_result.json"

with open(save_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=4)

print("\n全部完成！")
print("结果保存到:", save_path)