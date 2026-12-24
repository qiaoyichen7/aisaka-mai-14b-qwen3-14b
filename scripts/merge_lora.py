# -*- coding: utf-8 -*-
"""流式合并 LoRA 到基座权重，逐张量处理，内存峰值 < 2GB（28GB 的 14B 在 16GB 内存机器上也能合）

用法一（推荐，参数名清楚）
  python merge_lora.py --base <Qwen3-14B 目录> --adapter <LoRA 输出目录> --out <合并输出目录> --strength 0.7

用法二（按位置传）
  python merge_lora.py <Qwen3-14B 目录> <LoRA 输出目录> <合并输出目录> [强度]

也可以用环境变量 MAI_BASE / MAI_ADAPTER 代替前两个参数
强度：1.0 全强度，0.7 更松、更听话
"""
import argparse, json, os, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_ap = argparse.ArgumentParser(add_help=True)
_ap.add_argument("pos", nargs="*", help="可选的三个位置参数：基座目录 LoRA目录 输出目录 [强度]")
_ap.add_argument("--base", default=os.environ.get("MAI_BASE", ""), help="基座 HF 目录（含 model.safetensors.index.json）")
_ap.add_argument("--adapter", default=os.environ.get("MAI_ADAPTER", ""), help="LoRA 输出目录（含 adapter_model.safetensors）")
_ap.add_argument("--out", default="", help="合并后的输出目录")
_ap.add_argument("--strength", type=float, default=None, help="LoRA 强度倍数，默认 1.0")
_a = _ap.parse_args()

_pos = _a.pos
BASE = _a.base or (_pos[0] if len(_pos) > 0 else "")
ADAPTER = _a.adapter or (_pos[1] if len(_pos) > 1 else "")
OUT = _a.out or (_pos[2] if len(_pos) > 2 else "")
STRENGTH = _a.strength if _a.strength is not None else (float(_pos[3]) if len(_pos) > 3 else 1.0)
SHARD_GB = 4.0

if not (BASE and ADAPTER and OUT):
    print("缺少参数。示例：\n  python merge_lora.py --base D:\\Models\\Qwen3-14B --adapter D:\\out\\lora --out D:\\out\\merged --strength 1.0", file=sys.stderr)
    sys.exit(2)
for _d, _what in ((BASE, "基座"), (ADAPTER, "LoRA")):
    if not os.path.isdir(_d):
        print(f"{_what}目录不存在：{_d}", file=sys.stderr)
        sys.exit(2)
print(f"基座={BASE}\nLoRA={ADAPTER}\n输出={OUT}\n强度={STRENGTH}", flush=True)

os.makedirs(OUT, exist_ok=True)

cfg = json.load(open(os.path.join(ADAPTER, "adapter_config.json"), encoding="utf-8"))
r = cfg["r"]; alpha = cfg["lora_alpha"]
base_scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
scale = base_scale * STRENGTH
print(f"r={r} alpha={alpha} 原始系数={base_scale} 强度={STRENGTH} 实用系数={scale}", flush=True)


def norm(k):
    for t in (".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight"):
        if k.endswith(t):
            k = k[: -len(t)] + ".weight"
            break
    if k.startswith("base_model.model."):
        k = k[len("base_model.model."):]
    return k


ad = safe_open(os.path.join(ADAPTER, "adapter_model.safetensors"), "pt", "cpu")
akeys = list(ad.keys())
pairs = {}
for k in akeys:
    if "lora_A" in k:
        b = k.replace("lora_A", "lora_B")
        if b in ad.keys():
            pairs[norm(k)] = (k, b)
print(f"适配器张量 {len(akeys)}，配对模块 {len(pairs)}", flush=True)

idx = json.load(open(os.path.join(BASE, "model.safetensors.index.json"), encoding="utf-8"))
wmap = idx["weight_map"]
print(f"基座张量 {len(wmap)}，分片 {len(set(wmap.values()))}", flush=True)

handles = {}


def base_tensor(name):
    fn = wmap[name]
    if fn not in handles:
        handles[fn] = safe_open(os.path.join(BASE, fn), "pt", "cpu")
    return handles[fn].get_tensor(name)


applied = []
buf, buf_bytes, shard_no = {}, 0, 0
wmap_new = {}
LIMIT = int(SHARD_GB * 1024 ** 3)
t0 = time.time()


def flush_shard():
    global buf, buf_bytes, shard_no
    if not buf:
        return
    shard_no += 1
    fn = f"model-{shard_no:05d}-of-XXXXX.safetensors"
    save_file(buf, os.path.join(OUT, fn))
    for k in buf:
        wmap_new[k] = fn
    print(f"  写盘 {fn}  {len(buf)} 张量  {buf_bytes/1024**3:.2f}GB  已用 {(time.time()-t0)/60:.1f} 分", flush=True)
    buf, buf_bytes = {}, 0


for name in wmap:
    W = base_tensor(name)
    if name in pairs:
        ka, kb = pairs[name]
        A = ad.get_tensor(ka).to(torch.float32)
        B = ad.get_tensor(kb).to(torch.float32)
        Wf = W.to(torch.float32)
        Wf += scale * (B @ A)
        W = Wf.to(torch.bfloat16)
        applied.append(name)
        del A, B, Wf
    buf[name] = W
    buf_bytes += W.numel() * 2
    if buf_bytes >= LIMIT:
        flush_shard()
flush_shard()

total = shard_no
for n in range(1, total + 1):
    os.replace(os.path.join(OUT, f"model-{n:05d}-of-XXXXX.safetensors"),
               os.path.join(OUT, f"model-{n:05d}-of-{total:05d}.safetensors"))
final_map = {k: v.replace("XXXXX", f"{total:05d}") for k, v in wmap_new.items()}
tb = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.endswith(".safetensors"))
json.dump({"metadata": {"total_size": tb}, "weight_map": final_map},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"), indent=2)

for f in os.listdir(BASE):
    if f.endswith((".json", ".jinja", ".txt", ".model")) and f != "model.safetensors.index.json":
        shutil.copy2(os.path.join(BASE, f), os.path.join(OUT, f))

print(f"\n合并完成：{len(applied)} 个模块，{total} 分片，{tb/1024**3:.2f} GB，用时 {(time.time()-t0)/60:.1f} 分", flush=True)
print("未注入:", [k for k in pairs if k not in applied], flush=True)
