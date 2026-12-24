# AisakaMai-14B · 樱岛麻衣中文本地大模型小说对话版

> 基于 **Qwen3-14B** 的 LoRA 微调项目，把「樱岛麻衣」的语气与人设注入本地大模型，同时让它清楚自己是**跑在你自己电脑上的 AI**，不是真人、不是云端服务
>
> 附带一个仿微信的多气泡网页聊天前端，支持流式输出、图片输入、本地语音转写、长期记忆

**推荐仓库名**：`aisaka-mai-14b`（备选：`mai-qwen3-chat` / `aisaka-mai-lora`）

---

## 这个项目做了什么

| 项 | 内容 |
|---|---|
| 基座 | `Qwen/Qwen3-14B`（Apache-2.0），28GB bf16 |
| 微调方式 | 4bit NF4 QLoRA，LoRA rank 32 / alpha 64，`lora_target: all` |
| 数据 | 378 段多轮对话、3894 轮、约 3.45 万字，全部来自麻衣的原作台词，逐条做过说话人归属判定 |
| 训练成本 | **单卡 RTX 3060 Ti 8GB + 15.8GB 内存，44 分 35 秒跑完 95 步** |
| 最终 loss | 3.3504 |
| 产物 | LoRA 245MB → 合并 bf16 → GGUF Q6_K（11.3GB）/ Q8_0（14.6GB） |
| 实测速度 | Q6_K 约 10 tok/s，Q8_0 约 3 到 7 tok/s（8GB 显存，模型部分落 CPU） |

一句话结论：**8GB 显卡也能把一个 14B 模型调出稳定人设**，不需要 A100

---

## 先看这里：下载之后能用到什么程度

仓库**不含模型权重**，所以「clone 下来就能聊天」这件事不成立，能开箱跑起来的是网页前端和全部脚本

| 你想做的事 | 下载后要补什么 | 大概耗时 |
|---|---|---|
| 只想看看网页长什么样 | 只装 `requirements.txt`，起 `web/app.py`，界面能开，发消息会提示模型不在线 | 2 分钟 |
| 用自己已经训好的模型聊天 | 有一个 ollama 模型，`MAI_MODEL=你的模型名 python app.py` | 5 分钟 |
| 从零复现这个模型 | Qwen3-14B 基座 28GB + 同类多轮数据 + 8GB 以上显卡，按下面五步走 | 下载 1 小时起，训练 45 分钟，导出 20 分钟 |
| 只想要成品模型 | 什么都不用准备，走下面的「下载即用」一节，ollama 自动拉 14.62GB | 看网速，1 小时上下 |

判断「能不能直接用」的三个自查点

- `ollama list` 里有没有你 `MAI_MODEL` 指定的那个名字，没有就会一直转圈或者报模型不存在
- `python -c "import fastapi, uvicorn, httpx"` 能不能过，缺依赖网页起不来
- 端口 8000 有没有被占，占了就 `set MAI_PORT=8010`

---

## 下载即用（Q8，不用训练）

权重已经放在 Hugging Face：**https://huggingface.co/qiaoyichen7/aisaka-mai-14b-gguf**

这个 GGUF 和作者本机正在跑的那个模型是**同一份字节**，用 ollama 的层摘要核对过：文件 SHA256 为 `3951167dc2c7773506888e32027147408c0d7ba5349178e5e6da9a9f9b3ae829`，与本机 `mai-v11-q8` 引用的 blob 完全一致，所以下载到的不是缩水版

**推荐路径：脚本装（断点续传，最稳）**

```powershell
git clone https://github.com/qiaoyichen7/aisaka-mai-14b
pwsh -File aisaka-mai-14b\scripts\get_q8.ps1
ollama run mai-14b
```

脚本做三件事：用 curl 下载 14.62GB（断了重跑会续传）→ 校验字节数 → 生成带麻衣人设的 Modelfile 并 `ollama create`

已经有 gguf 的话跳过下载

```powershell
pwsh -File aisaka-mai-14b\scripts\get_q8.ps1 -LocalGguf D:\Models\aisaka-mai-14b-Q8_0.gguf
```

**备选路径：让 ollama 自己从 HF 拉**

```powershell
ollama run hf.co/qiaoyichen7/aisaka-mai-14b-gguf:Q8_0
```

这条路更短，但要求 `hf.co` 能直连。如果本机挂着 TUN 类代理（Clash、Surge 等），ollama 会报 `redirect target not allowed: hf.co resolves to non-public 198.18.x.x`，那就改用上面的脚本

**手工路径：只想自己拼 Modelfile**

```powershell
irm https://huggingface.co/qiaoyichen7/aisaka-mai-14b-gguf/raw/main/Modelfile.hf -OutFile Modelfile.hf
# 把 FROM 改成你本地的 gguf 绝对路径，然后
ollama create mai-14b -f Modelfile.hf
```

注意 `ollama create -f` 只认本地文件，不认 URL；`FROM hf.co/...` 这种写法要 ollama 自己去拉，就是上面那条备选路径

| 项 | 数值 |
|---|---|
| 模型文件 | `aisaka-mai-14b-Q8_0.gguf`，14.62GB，与作者本机在跑的模型字节一致 |
| 显存占用 | 8GB 显卡下约 39% 在显存，其余落内存 |
| 生成速度 | 约 3 到 7 tok/s（RTX 3060 Ti 8GB 实测） |
| 磁盘要求 | 模型目录留 16GB 以上，别放 USB 移动硬盘 |
| LoRA 源码 | 同仓库还放了 245MB 的 `mai-v11-lora-adapter.safetensors`，想自己合并或量出 Q6_K 用它 |

实测验证：按上面的脚本装完，`ollama run mai-14b` 问「你是谁」回的是「你电脑上的AI程序／不是人类」，人设与速度都和作者本机一致

---

## 效果示例

真实输出，走完整 system prompt

| 你说 | 模型回 |
|---|---|
| 在干嘛 | 做菜 |
| 你是真人吗 | 不是 |
| 你在哪运行的 | 你电脑上 |
| 你觉得自己跟豆包有啥区别 | 我比他好多了 |
| 今天累死了，刚跑完外卖 | 洗个澡睡吧 |
| 我刚跑完外卖回来，腿酸 | 你这人真是的／又不是在玩什么运动游戏 |

人设要点

- 语气接近麻衣：毒舌、直率、不客套、不装柔弱
- 身份不含糊：被问到是不是真人、在哪运行，一律回答「我是你电脑上的 AI 大模型」
- 聊天风格短句，一条一句，配合前端的多气泡渲染

---

## 目录结构

```
aisaka-mai-14b/
├── README.md
├── LICENSE
├── requirements.txt
├── config/
│   ├── qwen3_14b_mai_qlora.yaml     # LLaMA-Factory 训练配置（路径需自改）
│   ├── dataset_info.example.json    # 数据集注册示例，抄进 LLaMA-Factory 的 dataset_info.json
│   └── ds_z3_offload_14b.json       # DeepSpeed ZeRO-3 offload 配置
├── scripts/
│   ├── get_q8.ps1                   # 下载即用：拉 14.62GB Q8 并建好本地模型
│   ├── merge_lora.py                # 流式合并 LoRA，内存峰值 < 2GB
│   ├── export_pipeline.ps1          # 转 GGUF → 量化 → 建 Ollama 模型
│   ├── Modelfile.template           # 本地 GGUF 用的 Ollama 模型定义
│   └── Modelfile.hf                 # FROM 指向 Hugging Face，给能直连 hf.co 的人用
├── web/
│   ├── app.py                       # FastAPI 后端，仿微信多气泡聊天
│   └── static/
│       ├── index.html               # 单文件前端
│       └── avatar-mai.png           # 头像
├── data/
│   └── sample_conversations.json    # 几条示例，展示数据格式
└── docs/
    ├── TRAINING.md                  # 完整训练记录与踩坑清单
    └── HF_MODEL_CARD.md             # Hugging Face 模型主页那份说明
```

---

## 快速开始

### 0. 环境

| 组件 | 版本 |
|---|---|
| 训练 | LLaMA-Factory 0.9.x + torch 2.6.0+cu124 + transformers 5.x + deepspeed 0.14.4 + bitsandbytes 0.51.0 |
| 导出 | Python 3.11 + `gguf` + `safetensors` + `transformers`（CPU 版 torch 够用） |
| 推理 | Ollama 0.40+ |
| 前端 | `pip install -r requirements.txt` |

### 1. 训练

先把数据注册进 LLaMA-Factory。仓库的 `config/dataset_info.example.json` 可以直接抄一行进 `LLaMA-Factory/data/dataset_info.json`，只改 `file_name`：

```json
"mai_persona_v11_full_al": {
  "file_name": "/path/to/mai_persona_v11_full_al.json",
  "formatting": "sharegpt",
  "columns": { "messages": "conversations" },
  "tags": { "role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant" }
}
```

数据格式见 `data/sample_conversations.json`：每条是一个 `conversations` 数组，元素用 `role` 和 `content`，`user` 与 `assistant` 严格交替，**第 0 轮必须是 user**，否则 LLaMA-Factory 会把整条丢掉。如果你的数据是标准 ShareGPT 的 `from`/`value`，就把 tags 改成 `from`/`value` 与 `human`/`gpt`

然后跑训练，配置文件里的 `/path/to/...` 全都要换成你自己的路径：

```bash
cd LLaMA-Factory
FORCE_TORCHRUN=1 NPROC_PER_NODE=1 python -m llamafactory.launcher train \
  /path/to/config/qwen3_14b_mai_qlora.yaml
```

8GB 显存下的关键设置（缺一不可）

```yaml
quantization_bit: 4
double_quantization: true
enable_liger_kernel: true
optim: paged_adamw_8bit          # 不要用 offload_optimizer: cpu，需要真 nvcc
gradient_checkpointing: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
template: qwen3_nothink          # 关掉思考链，回复直接出
```

### 2. 合并 LoRA

```bash
python scripts/merge_lora.py --base  <Qwen3-14B 目录> \
                             --adapter <LoRA 输出目录> \
                             --out <合并输出目录> \
                             --strength 1.0
# 强度：1.0 全强度，0.7 更松、更听话
# 也支持按位置传：python scripts/merge_lora.py <基座> <LoRA> <输出> <强度>
```

逐张量流式计算 `W + scale × (B @ A)`，内存峰值不到 2GB，28GB 的模型在 16GB 内存的机器上也能合

### 3. 转 GGUF 并量化

```powershell
# Windows 下推荐原生跑，比 WSL 走 /mnt 快十倍以上
python convert_hf_to_gguf.py <合并后目录> --outtype f16 --outfile mai-f16.gguf
llama-quantize.exe mai-f16.gguf mai-Q6_K.gguf Q6_K 6
```

| 量化 | 体积 | 速度（8GB 显存） | 建议 |
|---|---|---|---|
| Q6_K | 11.3GB | 约 10 tok/s | 日常首选 |
| Q8_0 | 14.6GB | 3 到 7 tok/s | 追求精度 |

### 4. 导入 Ollama

```powershell
# 先把 scripts/Modelfile.template 里的 FROM 改成你的 GGUF 路径
ollama create mai-14b -f scripts/Modelfile.template
ollama run mai-14b
```

模板里带了一份精简的 SYSTEM，所以 `ollama run` 直接聊也有麻衣的语气；网页版会用自己的完整 system（含长期记忆）覆盖它

**注意**：Ollama 0.40 起已移除 `ADAPTER`（运行时报 `LoRA adapters are no longer supported`），必须先合并权重，不能直接挂 LoRA

### 5. 起网页

```powershell
cd web
pip install -r ..\requirements.txt
python app.py
# 打开 http://127.0.0.1:8000
```

可配置环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `MAI_MODEL` | 使用的 ollama 模型名 | `mai-14b` |
| `OLLAMA_URL` | Ollama 地址 | `http://127.0.0.1:11434` |
| `MAI_PORT` | 网页端口 | `8000` |
| `MAI_ASR_ROOT` | Whisper 模型目录（语音输入用） | `web/models/whisper` |
| `MAI_ASR` | Whisper 尺寸 | `small` |
| `MAI_HF_MIRROR` | 设成 `1` 时走 hf-mirror 下载 Whisper | 不设，走 HuggingFace 官方 |

前端特性：多气泡渲染、流式输出、`记住：xxx` 长期记忆、图片输入、本地 Whisper 语音转写

---

## 在 8GB 显存上跑 14B 的几条经验

1. **4bit + double quant + liger kernel**，显存峰值压到 4.9GB，全程不 swap
2. **别碰 27B**。4bit 权重就要 13.5GB，超过可用内存后必然走 swap，单步从 36 秒变成 600 秒以上，还会让 CUDA 报 `unknown error`。同等硬件上 27B 试了 13 次全崩，14B 一次跑完
3. **数据集要对齐**。ShareGPT 转换器要求首轮是 user 且严格交替，378 条里 212 条是 assistant 先开口，会被整条丢弃。裁掉开头那轮后再喂，378 条全部可训
4. **导出阶段别在 WSL 里跑**。/mnt 的 9p 通道读几十 GB 会让 WSL 直接挂死，转 GGUF 和量化放 Windows 原生跑，几分钟搞定
5. **模型目录别放 USB 移动硬盘**。连续写十几 GB 会报 `I/O device error`，`OLLAMA_MODELS` 指向内置 SSD 才稳

---

## 数据与权重说明

本仓库**只包含代码、配置和少量示例对话**，不包含完整训练集，也不包含模型权重

- 完整数据集来自《青春猪头少年系列》中樱岛麻衣的台词，版权属于原作者与出版方，不适合公开分发
- 训练出的 LoRA 是衍生作品，请自行评估使用范围，**不要商用**
- 头像由项目作者提供，仅作界面演示
- 基座 Qwen3-14B 遵循 Apache-2.0

如果你想复现，可以自己整理同类多轮对话数据，格式见 `data/sample_conversations.json`

---

## License

代码部分 MIT，见 [LICENSE](LICENSE)。模型权重与角色设定相关内容的权利归原权利方所有
