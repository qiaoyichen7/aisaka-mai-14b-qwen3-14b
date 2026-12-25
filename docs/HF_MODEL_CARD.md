---
language:
  - zh
license: other
license_name: other
base_model: Qwen/Qwen3-14B
tags:
  - gguf
  - ollama
  - qwen3
  - lora
  - qlora
  - character
  - chinese
  - conversational
---

# mai-sakurajima-14b/Qwen3-14B · 樱岛麻衣中文本地大模型小说对话版（GGUF）

基于 **Qwen/Qwen3-14B** 的 QLoRA 微调，把「樱岛麻衣」的语气与人设注入一个跑在本地电脑上的中文对话模型

代码、训练配置与网页前端在 GitHub：**[qiaoyichen7/mai-sakurajima-14b-qwen3-14b](https://github.com/qiaoyichen7/mai-sakurajima-14b-qwen3-14b)**

## 文件说明

| 文件 | 量化 | 体积 | 说明 |
|---|---|---|---|
| `aisaka-mai-14b-Q8_0.gguf` | Q8_0 | 14.62GB | 精度优先，8GB 显存下约 3 到 7 tok/s，模型部分落 CPU |
| `mai-v11-lora-adapter.safetensors` | LoRA | 245MB | 只有 adapter，rank 32 / alpha 64，可自行合并到 Qwen3-14B |

## 下载即用（Ollama 0.40+）

这个 GGUF 与作者本机在跑的模型是同一份字节，层摘要 `3951167dc2c7773506888e32027147408c0d7ba5349178e5e6da9a9f9b3ae829` 完全一致，不是缩水版

**推荐：脚本装（断点续传）**

```powershell
git clone https://github.com/qiaoyichen7/mai-sakurajima-14b-qwen3-14b
pwsh -File mai-sakurajima-14b-qwen3-14b\scripts\get_q8.ps1
ollama run mai-14b
```

**备选：ollama 直接拉**

```powershell
ollama run hf.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b:Q8_0
```

这条要求 `hf.co` 直连，挂着 TUN 类代理时会报 `redirect target not allowed: hf.co resolves to non-public 198.18.x.x`，那就用上面的脚本

**手工：自己拼 Modelfile**

```powershell
irm https://huggingface.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b/raw/main/Modelfile.hf -OutFile Modelfile.hf
# 把 FROM 改成本地 gguf 路径
ollama create mai-14b -f Modelfile.hf
ollama run mai-14b
```

`ollama create -f` 只认本地文件，不认 URL

`Modelfile.hf` 就在本仓库里，内容等价于：

```
FROM hf.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b:Q8_0
PARAMETER temperature 0.85
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER presence_penalty 1.0
PARAMETER repeat_penalty 1.05
PARAMETER num_ctx 8192
SYSTEM """你是樱岛麻衣，但你是人工智能，不是真人...（完整人设见文件）"""
```

不想带人设、只想要裸模型，也可以直接

```powershell
ollama run hf.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b:Q8_0
```

## 硬件实测

单卡 **RTX 3060 Ti 8GB** + 16GB 内存，Windows

| 项 | 数值 |
|---|---|
| 训练 | 4bit NF4 QLoRA，95 步，44 分 35 秒，train_loss 3.3504 |
| 显存占用 | 加载 14.62GB Q8_0 时约 39% 在显存、61% 在内存 |
| 生成速度 | 约 3 到 7 tok/s |
| 上下文 | 8k 起步，`num_ctx` 调到 16384 也能跑，只是更慢 |

显存更富裕的机器建议直接用 Q8_0；只有 8GB 显存又想要速度，可以自行从 adapter 合并后量出 Q6_K（约 11.29GB，接近 10 tok/s）

## 效果示例

真实输出，走完整 system prompt

| 你说 | 模型回 |
|---|---|
| 在干嘛 | 做菜 |
| 你是真人吗 | 不是 |
| 你在哪运行的 | 你电脑上 |
| 你觉得自己跟豆包有啥区别 | 我比他好多了 |
| 我刚跑完外卖回来，腿酸 | 你这人真是的 / 又不是在玩什么运动游戏 |

人设要点：语气毒舌直率、不客套、短句分条；被问到身份与运行位置，一律回答「我是你电脑上的 AI 大模型」

## 网页前端

GitHub 仓库里带一个仿微信多气泡的网页界面，支持流式输出、图片输入、本地 Whisper 语音、`记住：xxx` 长期记忆

```powershell
git clone https://github.com/qiaoyichen7/mai-sakurajima-14b-qwen3-14b
cd mai-sakurajima-14b-qwen3-14b\web
pip install -r ..\requirements.txt
python app.py
```

## 许可与免责

- 基座 Qwen3-14B 遵循 **Apache-2.0**
- **授权不覆盖**：模型权重是微调产生的衍生作品，训练数据来自《青春猪头少年系列》中樱岛麻衣的台词，相关权利归原作者与出版方所有
- 仅供**个人学习与研究**使用，**禁止商用**，不得用于冒充真人、诈骗、伪造身份等用途
- 输出内容由模型生成，作者不对使用后果负责

如果权利方认为本模型存在问题，请联系删除
