import gradio as gr
from funasr import AutoModel

# 加载模型
model = AutoModel(
    model="paraformer-zh",
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    device="cuda:0"
)

# 识别函数
def recognize(audio_path):

    try:

        result = model.generate(
            input=audio_path,
            batch_size_s=300
        )

        text = result[0]["text"]

        return text

    except Exception as e:

        return f"识别失败：{str(e)}"

# Gradio界面
demo = gr.Interface(
    fn=recognize,

    inputs=gr.Audio(
        type="filepath",
        format="wav"
    ),

    outputs="text",

    title="中文语音识别系统",

    description="基于 FunASR + Paraformer 的中文ASR系统"
)

# 启动
demo.launch(server_name="0.0.0.0", server_port=7860)