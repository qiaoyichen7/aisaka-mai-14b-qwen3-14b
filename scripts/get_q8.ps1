# 一条命令把 Q8 版麻衣模型装进本地 Ollama
#
# 用法一（什么都没下载过）
#   pwsh -File scripts\get_q8.ps1
#
# 用法二（已经有 gguf，跳过 15GB 下载）
#   pwsh -File scripts\get_q8.ps1 -LocalGguf D:\Models\aisaka-mai-14b-Q8_0.gguf
#
# 用法三（换模型名、换下载目录）
#   pwsh -File scripts\get_q8.ps1 -ModelName mai -OutDir E:\ollama-models
param(
    [string]$ModelName = "mai-14b",
    [string]$OutDir    = (Join-Path (Split-Path $PSScriptRoot -Parent) "models"),
    [string]$LocalGguf = "",
    [string]$Repo      = "qiaoyichen7/mai-sakurajima-14b-qwen3-14b",
    [long]  $SizeBytes = 15698542432
)

$ErrorActionPreference = "Stop"
$url = "https://huggingface.co/$Repo/resolve/main/aisaka-mai-14b-Q8_0.gguf"

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "没找到 ollama 命令，先装 Ollama 0.40 或更新版本"
}

$gguf = $LocalGguf
if (-not $gguf) {
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $gguf = Join-Path $OutDir "aisaka-mai-14b-Q8_0.gguf"

    if ((Test-Path $gguf) -and ((Get-Item $gguf).Length -eq $SizeBytes)) {
        Write-Host "已经下载完整，跳过：$gguf"
    } else {
        Write-Host "开始下载 14.62GB，支持断点续传，中断了重新跑本脚本即可"
        # curl 带 -C - 续传；-L 跟随重定向；--retry 断线重试
        curl.exe -L -C - --retry 5 --retry-delay 3 -o $gguf $url
        if (-not (Test-Path $gguf)) { throw "下载失败，文件不存在" }
        $len = (Get-Item $gguf).Length
        if ($len -ne $SizeBytes) {
            throw "下载不完整：$len / $SizeBytes 字节，重新跑一次本脚本会续传"
        }
    }
} else {
    if (-not (Test-Path $LocalGguf)) { throw "找不到指定的 gguf：$LocalGguf" }
    $gguf = (Resolve-Path $LocalGguf).Path
    Write-Host "使用已有 gguf：$gguf"
}

# 从 Hugging Face 取带人设的 Modelfile，把 FROM 换成刚下好的本地文件
Write-Host "生成带麻衣人设的 Modelfile"
$mfText = (Invoke-WebRequest "https://huggingface.co/$Repo/raw/main/Modelfile.hf" -UseBasicParsing).Content
if ($mfText -notmatch '(?m)^SYSTEM ') { throw "Modelfile 里没找到 SYSTEM，下载内容可能不对" }
$mfText = $mfText -replace '(?m)^FROM .*$', "FROM `"$gguf`""
$mfPath = Join-Path (Split-Path $gguf -Parent) "Modelfile.local"
Set-Content -LiteralPath $mfPath -Value $mfText -Encoding utf8

Write-Host "建 Ollama 模型 $ModelName"
ollama create $ModelName -f $mfPath
if ($LASTEXITCODE -ne 0) { throw "ollama create 失败" }

Write-Host ""
Write-Host "装好了，直接聊：ollama run $ModelName"
Write-Host "要接网页前端：把 web 目录里的 MAI_MODEL 设成 $ModelName 再 python app.py"
