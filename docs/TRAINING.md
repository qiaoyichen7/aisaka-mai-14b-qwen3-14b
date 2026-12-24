# 训练记录：8GB 显存上微调 Qwen3-14B

这份文档记录了一次真实的端到端训练，包括每一步耗时、显存占用和踩过的坑，供复现参考

## 硬件

| 项 | 规格 |
|---|---|
| CPU | i5-14400F（6 线程分给 WSL） |
| 内存 | 15.8GB（DDR4-3200 8GB × 2） |
| 显卡 | RTX 3060 Ti，8GB 显存 |
| 磁盘 | NVMe 系统盘 + 内置数据盘（模型与产物全部放数据盘） |
| 系统 | Windows 10 22H2 + WSL2 Ubuntu 22.04 |

## 先走错的岔路：Qwen3.8-27B

27B 的 4bit 权重约 13.5GB，而 WSL 只有 12.9GB 可用内存，权重装不满必然走 swap

| 现象 | 数据 |
|---|---|
| 单步耗时 | 594 到 1164 秒（14B 只要 36 秒） |
| 崩溃点 | `partition_parameters.py` 的 `param.ds_tensor.data.to(device=...)` |
| 报错 | `CUDA driver error: unknown error` |
| 通宵重试 | 13 次全部失败，零检查点，白耗 10.8 小时 |

**结论：显存 + 内存的总和装不下 4bit 权重时，换什么 optimizer、offload 策略都救不回来**

## 14B 的三步走

### 1. 数据对齐（这一步最容易被忽略）

ShareGPT 转换器硬性要求首轮是 `user` 且 user/assistant 严格交替。原始 378 条里有 **212 条是 assistant 先开口**，会被整条丢弃，实际只有 166 条进训练

处理：把这些片段的开头 1 轮裁掉（共 3003 字，占 8.7%），其余一字不动，得到 378 条全部可训的版本

```python
# 思路示意：assistant 开头就把第一条挪走
if conv[0]["role"] == "assistant":
    conv = conv[1:]
```

### 2. 三步测速（正式训练前必做）

| 配置 | 单步耗时 | 显存峰值 |
|---|---|---|
| cutoff 768 / accum 1 / max_steps 3 | 26.47 秒 | 3146 MiB |
| 正式配置 cutoff 1024 / accum 4 | 36 秒 | 4877 MiB |

测速的意义在于把「会不会崩」变成「跑得快不快」。显存留出 3GB 余量之后，正式训练才有意义

### 3. 正式训练

| 项 | 值 |
|---|---|
| 数据 | 378 条 / 3894 轮 |
| 步数 | 95 / 95，epoch 1.0 |
| train_loss | 3.3504 |
| train_runtime | 2675 秒 = 44 分 35 秒 |
| 显存峰值 | 4877 MiB / 8192 MiB |
| swap 使用 | 几乎为零 |

## 导出链路

| 步骤 | 工具 | 耗时 | 产物 |
|---|---|---|---|
| LoRA → GGUF | `convert_lora_to_gguf.py` | 5 秒 | 246MB |
| 合并（流式） | `scripts/merge_lora.py` | 1.9 分钟 | 27.51GB bf16 |
| 转 f16 GGUF | `convert_hf_to_gguf.py` | 3 分 10 秒 | 27.51GB |
| 量化 Q6_K | `llama-quantize.exe` | 3 分 11 秒 | 11.29GB |
| 量化 Q8_0 | 同上 | 2 分 56 秒 | 14.62GB |

## 踩坑清单

| 坑 | 现象 | 解法 |
|---|---|---|
| Ollama 新版删了 ADAPTER | `Error: LoRA adapters are no longer supported` | 先把 LoRA 合并进权重，不能再运行时挂载 |
| 合并脚本分片命名 | 按张量累计数编号，收尾改名 FileNotFoundError | 编号用分片序号，或事后读 safetensors 头部重建索引 |
| WSL 读大文件挂死 | `LxssManager` 进 Stop Pending，所有 wsl 命令卡住 | 强杀 LxssManager 进程让服务自愈，重活挪到 Windows 原生 |
| E 盘是 USB 移动盘 | 拷 11GB blob 到 7% 报 `I/O device error` | `OLLAMA_MODELS` 指向内置 SSD |
| Modelfile 模板多写空行 | 模型只回两三个字 | 生成前缀 `<|im_start|>assistant\n` 后面只能有一个换行 |
| `RENDERER qwen3` | `unknown renderer "qwen3"` | 新版本只有 `qwen3.5`；Qwen3 直接用 GGUF 自带的 chat 模板 |
| `offload_optimizer: cpu` | `Error building extension 'cpu_adam'` | 需要真 nvcc，改用 `paged_adamw_8bit` |
| `bnb_4bit_compute_dtype` 写进 yaml | `Some keys are not used by the HfArgumentParser` | 不是 LLaMA-Factory 的合法键，去掉 |

## 强度调节：想让它更「听话」就降 LoRA 强度

同一个 adapter，用不同强度合并，效果差别很明显

| 强度 | 实际系数 | 表现 |
|---|---|---|
| 1.0 | alpha/r = 2.0 | 语气最像，但偶尔不听指令，回复很短 |
| 0.7 | 1.4 | 语气仍然在，吐槽更自然，跟着 system 走的比例更高 |

```bash
python scripts/merge_lora.py out_dir 0.7
```

## 关于「多气泡」

模型本身输出的是一段文本，前端按换行拆气泡。想让回复变成 2 到 3 条，取决于训练数据的形态

- 小说对话体（本项目）：麻衣原句就是一短段，通常只出一条
- 微信风格数据（每条 5 到 15 字，一段对话拆多条）：模型会自己输出多行，前端自然渲染成多个气泡

如果目标就是多气泡，应该在数据层面按消息拆开发，而不是靠 prompt 硬拉
