# mai-sakurajima-14b-qwen3-14b/Qwen3-14B · 樱岛麻衣中文本地部署小模型人机恋小说对话版

基于 **Qwen3-14B** 的 LoRA 微调项目，附带一个仿微信的多气泡网页聊天前端，支持流式输出、图片输入、本地语音转写、长期记忆。

## 下载即用

不想训练的话，权重在 Hugging Face：**https://huggingface.co/qiaoyichen7/mai-sakurajima-14b-qwen3-14b**

```powershell
git clone https://github.com/qiaoyichen7/mai-sakurajima-14b-qwen3-14b
pwsh -File mai-sakurajima-14b-qwen3-14b\scripts\get_q8.ps1
ollama run mai-14b
```

脚本会下 14.62GB 的 Q8_0（断了重跑会续传）、校验字节数、再生成带麻衣人设的 Modelfile 建模型
也可以让 ollama 自己拉，要求 `hf.co` 能直连

```powershell
ollama run hf.co/qiaoyichen7/mai-sakurajima-14b-qwen3-14b:Q8_0
```
