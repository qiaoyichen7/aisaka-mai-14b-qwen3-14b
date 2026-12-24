# aisaka-mai-14b/Qwen3-14B · 樱岛麻衣中文本地部署大模型小说对话版

> 基于 **Qwen3-14B** 的 LoRA 微调项目
> 附带一个仿微信的多气泡网页聊天前端，支持流式输出、图片输入、本地语音转写、长期记忆

## 下载即用

不想训练的话，权重在 Hugging Face：**https://huggingface.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b**

```powershell
git clone https://github.com/qiaoyichen7/aisaka-mai-14b-qwen3-14b
pwsh -File aisaka-mai-14b-qwen3-14b\scripts\get_q8.ps1
ollama run mai-14b
```

脚本会下 14.62GB 的 Q8_0（断了重跑会续传）、校验字节数、再生成带麻衣人设的 Modelfile 建模型

这份 GGUF 与作者本机在跑的那份是同一批字节，SHA256 都是 `3951167dc2c7773506888e32027147408c0d7ba5349178e5e6da9a9f9b3ae829`，不是缩水版

也可以让 ollama 自己拉，要求 `hf.co` 能直连

```powershell
ollama run hf.co/qiaoyichen7/aisaka-mai-14b-qwen3-14b:Q8_0
```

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

如果你使用的是8GB 显存，需要设置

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

逐张量流式计算 `W + scale × (B @ A)`，内存峰值不到 2GB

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
