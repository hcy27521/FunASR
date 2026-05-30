#用于下载whisper-large-v3模型
import os
from huggingface_hub import snapshot_download

# 显式指定 endpoint
snapshot_download(
    repo_id="openai/whisper-large-v3",
    local_dir="./whisper-model",
    endpoint="https://hf-mirror.com",
    resume_download=True
)
print("下载完成！")