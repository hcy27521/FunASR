import whisper
import time
import os

# 加载模型
print("正在加载 Whisper 模型...")

model = whisper.load_model("base")

print("模型加载完成")

# 音频目录
audio_dir = "../audio"

# 遍历音频
for audio_file in os.listdir(audio_dir):

    if not audio_file.endswith(".wav"):
        continue

    audio_path = os.path.join(audio_dir, audio_file)

    print("\n========================")
    print("正在识别:", audio_file)

    start = time.time()

    # 识别
    result = model.transcribe(
        audio_path,
        language="zh"
    )

    end = time.time()

    print("识别结果:")
    print(result["text"])

    print(f"耗时: {end-start:.2f} 秒")