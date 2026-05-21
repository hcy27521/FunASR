from funasr import AutoModel
import json

# 加载模型
model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    device="cuda:0"
)

# 识别
res = model.generate(
    input="../audio/test.wav",
    batch_size_s=300
)

# 输出结果
print("\n识别结果：")
print(res)

# 保存结果
with open("../result/result.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)

print("\n结果已保存到 result/result.json")