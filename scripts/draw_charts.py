import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.size'] = 12

# =========================
# 图1：CER对比
# =========================

models = ["FunASR", "Whisper-base"]
cers = [0.0226, 0.3698]

plt.figure(figsize=(7, 5))

bars = plt.bar(models, cers)

plt.ylabel("CER")
plt.title("Character Error Rate Comparison")
plt.grid(axis='y', linestyle='--', alpha=0.5)

for bar, v in zip(bars, cers):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        v + 0.01,
        f"{v:.4f}",
        ha='center',
        fontsize=11
    )

plt.tight_layout()
plt.savefig("../result/cer_compare.png", dpi=300)
plt.close()

# =========================
# 图2：推理速度
# =========================

times = [0.8, 1.3]

plt.figure(figsize=(7, 5))

bars = plt.bar(models, times)

plt.ylabel("Inference Time (s)")
plt.title("Inference Speed Comparison")
plt.grid(axis='y', linestyle='--', alpha=0.5)

for bar, v in zip(bars, times):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        v + 0.03,
        f"{v:.2f}s",
        ha='center',
        fontsize=11
    )

plt.tight_layout()
plt.savefig("../result/speed_compare.png", dpi=300)
plt.close()

# =========================
# 图3：语速实验
# =========================

speeds = ["Slow", "Normal", "Fast"]
speed_cer = [0.0, 0.0, 0.0]

plt.figure(figsize=(7, 5))

plt.plot(
    speeds,
    speed_cer,
    marker='o',
    linewidth=2
)

plt.ylabel("CER")
plt.title("Speech Rate Robustness")
plt.grid(True, linestyle='--', alpha=0.5)

for i, v in enumerate(speed_cer):
    plt.text(i, v + 0.002, f"{v:.2f}", ha='center')

plt.tight_layout()
plt.savefig("../result/speech_rate_test.png", dpi=300)
plt.close()

print("高质量图表生成完成！")