# 用法: pwsh -File export_pipeline.ps1 -ModelDir D:\Models\Qwen3-14B-mai -OutDir D:\Models\gguf -Quant Q6_K -Name mai-14b
param(
    [Parameter(Mandatory = $true)][string]$ModelDir,   # 合并后的 HF 目录（含 config.json 与 safetensors 分片）
    [Parameter(Mandatory = $true)][string]$OutDir,     # GGUF 输出目录
    [string]$Quant = "Q6_K",                           # Q6_K / Q8_0 / Q5_K_M
    [string]$Name  = "mai-14b",                        # ollama 模型名
    [string]$ConvertScript = "convert_hf_to_gguf.py",  # llama.cpp 里的转换脚本
    [string]$QuantizeExe   = "llama-quantize.exe"      # llama.cpp 的量化工具
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$f16 = Join-Path $OutDir "mai-f16.gguf"
$qnt = Join-Path $OutDir "$Name-$Quant.gguf"

Write-Host "[1/3] 转 f16 GGUF ..."
python $ConvertScript $ModelDir --outtype f16 --outfile $f16
if (-not (Test-Path $f16)) { throw "f16 转换失败" }

Write-Host "[2/3] 量化到 $Quant ..."
& $QuantizeExe $f16 $qnt $Quant 6
if (-not (Test-Path $qnt)) { throw "量化失败" }

Write-Host "[3/3] 建 ollama 模型 $Name ..."
$mf = Join-Path $OutDir "Modelfile.$Name"
@"
FROM $qnt

PARAMETER temperature 0.85
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER presence_penalty 1.0
PARAMETER repeat_penalty 1.05
PARAMETER num_ctx 8192
"@ | Set-Content -LiteralPath $mf -Encoding UTF8
ollama create $Name -f $mf

Write-Host "完成：$Name（$qnt），f16 中间文件可以删了"
Write-Host "提示：Ollama 的模型目录别放在 USB 移动硬盘上，连续写十几 GB 会报 I/O device error"
