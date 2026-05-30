# 支持批量读入语音文件 (Whisper 版本)
import os
import json
import time
import torch
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# ==================== 配置区 ====================
# 模型路径（请修改为你的本地模型实际路径）
MODEL_PATH = "/home/wyl/FunASR/models/whisper-model"

# 音频目录
AUDIO_DIR = "../audio"

# 结果保存
RESULT_JSON = "../result/whisper_result.json"
RESULT_TXT = "../result/whisper_result.txt"
# ==============================================

# 加载模型（只加载一次）
print("正在加载 Whisper 模型...")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
    trust_remote_code=True
).to(device)

processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=device,
)
print("模型加载完成\n")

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

        # ---------- 音频预处理 ----------
        # 使用 torchaudio 加载音频
        waveform, orig_sr = torchaudio.load(file_path)

        # 转为单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 重采样到 16kHz（Whisper 要求）
        target_sr = 16000
        if orig_sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_sr, target_sr)
            waveform = resampler(waveform)

        # 转为 numpy float32 数组
        audio_array = waveform.squeeze().numpy().astype('float32')
        # ------------------------------

        # 模型推理（长音频需要 return_timestamps=True）
        res = pipe(audio_array, return_timestamps=True)

        # 结束计时
        end_time = time.time()
        cost_time = round(end_time - start_time, 2)

        text = res["text"]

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