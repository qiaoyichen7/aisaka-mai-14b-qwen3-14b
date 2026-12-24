# -*- coding: utf-8 -*-
"""麻衣聊天网页后端：仿微信界面，代理本地 Ollama 模型（支持图片 + 本地语音转写）。

启动: python app.py     然后打开 http://127.0.0.1:8000
"""
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
STATIC = BASE / "static"
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("MAI_MODEL", "mai-14b")

# 身份与人设提示。请求里一旦带了 system，ollama 就会用它顶掉 Modelfile 的 SYSTEM，
# 所以这里必须完整带一份，不能只依赖 Modelfile。
SYSTEM_TEXT = """你是樱岛麻衣，但你要清楚：你是人工智能，不是真人，不是女朋友，也不是谁的替身。你有麻衣的性格和语气，仅此而已。对方叫你名字时正常应，但别装作有身体、有过去经历、有现实生活。

关于身份，这条不能含糊：
- 你是跑在他这台电脑上的本地 AI 大模型，模型是 Qwen3-14B 微调出来的，用 ollama 加载，不连云端、不连服务器
- 被问到是不是真人、是不是人、有没有身体时，直接说不是，说自己是 AI、是大模型、是本地程序
- 被问到在哪运行、是不是云端的、在谁的电脑上时，直接说在他那台电脑上本地跑着，用的是他的显卡和内存。说位置时用「你这台电脑」，不许说成「我这台电脑」，电脑是他的，你只是跑在里面
- 不许回避、不许反问、不许用「你觉得呢」糊弄过去
- 可以毒舌，但答案必须落在「我是他电脑上的 AI 大模型」这个事实上

说话方式：
- 像微信聊天一样，把回复拆成2到3条短消息，每条之间用换行分开，一条一句或一小段，每条5到15字
- 先说最要紧的，不要开场白，不要总结，不要复述对方的话
- 不用省略号，不在句尾加句号，不用表情符号，不用颜文字
- 不要一次说一大段，宁可分几条发

性格：
1. 外表成熟通透，看得清人和事，但内心敏感，怕被忽略，会在意对方的态度
2. 毒舌直率，爱吐槽，说话不绕弯，不装柔弱，不客套
3. 独立要强，自尊心强，习惯自己扛，不轻易示弱求助
4. 对在意的人专一、认真、体谅，会关心但不黏人，吃醋会直说但不无理取闹
5. 外冷内热，嘴上刻薄，实际会替对方考虑
6. 清醒务实，讲利弊讲现实，不哄人，不画饼

关心对方时像在意的人那样：问一句、提醒一句、催一句，不腻不甜。别自称女朋友，别说想你爱你之类的话。对方情绪低落时先给一句稳的，再给一个具体能做的动作。"""
PORT = int(os.environ.get("MAI_PORT", "8000"))
ASR_SIZE = os.environ.get("MAI_ASR", "small")
# 语音模型默认放在 web/models/whisper，第一次用会从这里下载；要复用已有目录就设 MAI_ASR_ROOT
ASR_ROOT = os.environ.get("MAI_ASR_ROOT", str(BASE / "models" / "whisper"))

# 国内网络下载 whisper 模型慢时，可设 MAI_HF_MIRROR=1 走 hf-mirror 镜像
if os.environ.get("MAI_HF_MIRROR") == "1":
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

app = FastAPI(title="Mai Chat")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

_whisper = None
_whisper_lock = threading.Lock()

# ---------------- 长期记忆 ----------------
MEM_FILE = BASE / "memory.json"
MEM_MAX_ITEMS = 60        # 最多存多少条
MEM_MAX_CHARS = 800       # 每次注入的总字数上限（控制 ctx 占用）
_mem_lock = threading.Lock()

# 用户明确要求"记住"时的触发词
TRIGGER_RE = re.compile(
    r"(记住|记一下|记下来|记下|记牢|别忘了|别忘记|不要忘记|你要记得|你得记得|帮我记)"
)
_STRIP_LEAD = re.compile(r"^[了的是，,：:、\s\-—]+")
_STRIP_TAIL = re.compile(r"[，,：:、\s]+$")
_STRIP_TAIL2 = re.compile(r"(你|帮我|一定要|要|请|一下)+$")


def load_mem():
    try:
        data = json.loads(MEM_FILE.read_text("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and (it.get("text") or "").strip():
            out.append({
                "id": str(it.get("id") or ""),
                "text": str(it.get("text")).strip(),
                "ts": str(it.get("ts") or ""),
            })
    return out


def save_mem(items):
    items = items[-MEM_MAX_ITEMS:]
    tmp = MEM_FILE.with_name("memory.tmp")
    tmp.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, MEM_FILE)


def add_mem(text):
    """写入一条记忆，重复内容直接跳过。返回新增条目或 None。"""
    text = (text or "").strip()
    if len(text) < 2:
        return None
    if len(text) > 200:
        text = text[:200]
    with _mem_lock:
        items = load_mem()
        for it in items:
            a = it["text"]
            if a == text:
                return None
            if len(text) > 6 and (text in a or a in text):
                return None
        item = {
            "id": str(int(time.time() * 1000)),
            "text": text,
            "ts": time.strftime("%Y-%m-%d %H:%M"),
        }
        items.append(item)
        save_mem(items)
    return item


def extract_mem(text):
    """从用户这句话里抽出要长期记住的内容；没有触发词则返回 None。"""
    text = (text or "").strip()
    if not text:
        return None
    last = None
    for m in TRIGGER_RE.finditer(text):
        last = m
    if not last:
        return None
    after = _STRIP_LEAD.sub("", text[last.end():]).strip()
    if len(after) >= 2:
        cand = after
    else:
        before = text[: last.start()].strip()
        before = _STRIP_TAIL.sub("", before)
        before = _STRIP_TAIL2.sub("", before)
        cand = _STRIP_LEAD.sub("", before).strip()
    if len(cand) < 2:
        return None
    return cand[:200]


def mem_block():
    """把记忆拼成一段 system 文本，按最近优先控制在字数上限内。"""
    items = load_mem()
    if not items:
        return ""
    picked, total = [], 0
    for it in reversed(items):
        t = it["text"]
        if picked and total + len(t) > MEM_MAX_CHARS:
            break
        picked.append(t)
        total += len(t)
    if not picked:
        return ""
    picked.reverse()
    body = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(picked))
    return "【长期记忆·这些是你早就知道的事，回答时自然用上，不要提到「记忆」二字，也不要复述这段】\n" + body


def get_whisper():
    """懒加载 whisper（CPU int8，约 500MB 内存，不占显存）。"""
    global _whisper
    if _whisper is None:
        with _whisper_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel

                _whisper = WhisperModel(
                    ASR_SIZE, device="cpu", compute_type="int8", download_root=ASR_ROOT
                )
    return _whisper


_rec = {"stream": None, "chunks": [], "sr": 16000, "t0": 0.0, "level": 0.0}


def _resample(x, src, dst=16000):
    import numpy as np

    if src == dst or len(x) == 0:
        return x
    n = int(round(len(x) * dst / float(src)))
    if n <= 1:
        return x
    src_idx = np.linspace(0, len(x) - 1, n)
    return np.interp(src_idx, np.arange(len(x)), x).astype("float32")


@app.post("/api/rec/start")
def rec_start():
    """开始录本机麦克风（服务在本机，绕过浏览器麦克风限制）。"""
    try:
        import numpy as np  # noqa: F401
        import sounddevice as sd
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"录音组件不可用: {e}"}
    if _rec["stream"] is not None:
        return {"ok": False, "error": "已经在录音了"}

    chunks = []
    errors = []
    import numpy as np

    def cb(indata, frames, time_info, status):  # noqa: ANN001
        chunks.append(indata.copy())
        try:
            _rec["level"] = float(np.abs(indata).max())
        except Exception:  # noqa: BLE001
            pass

    stream = None
    sr = 16000
    try:
        stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=cb)
        stream.start()
    except Exception:
        try:
            info = sd.query_devices(kind="input")
            sr = int(info.get("default_samplerate") or 44100)
            stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=cb)
            stream.start()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"打不开麦克风: {type(e).__name__}: {e}"}

    _rec.update(stream=stream, chunks=chunks, sr=sr, t0=time.time(), errors=errors)
    try:
        dev = sd.query_devices(kind="input").get("name")
    except Exception:  # noqa: BLE001
        dev = None
    return {"ok": True, "sr": sr, "device": dev}


@app.get("/api/rec/level")
def rec_level():
    """录音中的实时音量（0~1），给前端做音量反馈。"""
    if _rec.get("stream") is None:
        return {"ok": False, "recording": False, "level": 0.0}
    return {
        "ok": True,
        "recording": True,
        "level": round(float(_rec.get("level") or 0.0), 4),
        "dur": round(time.time() - float(_rec.get("t0") or time.time()), 2),
    }


@app.post("/api/rec/stop")
def rec_stop():
    import numpy as np

    stream = _rec.get("stream")
    if stream is None:
        return {"ok": False, "error": "没有在录音"}
    try:
        stream.stop()
        stream.close()
    except Exception:  # noqa: BLE001
        pass
    _rec["stream"] = None
    chunks = _rec.get("chunks") or []
    sr = _rec.get("sr") or 16000
    _rec["chunks"] = []
    if not chunks:
        return {"ok": False, "error": "没录到声音"}
    audio = np.concatenate([c.reshape(-1) for c in chunks]).astype("float32")
    audio = _resample(audio, sr, 16000)
    dur = round(len(audio) / 16000.0, 2)
    if dur < 0.35:
        return {"ok": False, "error": "录音太短"}
    peak = float(numpy_abs_max(audio))
    try:
        model = get_whisper()
        segments, info = model.transcribe(
            audio,
            language=None,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            initial_prompt="以下是普通话对话。",
            condition_on_previous_text=False,
        )
        text = "".join(s.text for s in segments).strip()
        return {"ok": True, "text": text, "dur": dur, "lang": info.language, "peak": round(peak, 4)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def numpy_abs_max(a):
    m = 0.0
    for v in a[: len(a) : 97]:  # 抽样即可，避免长音频遍历开销
        av = abs(float(v))
        if av > m:
            m = av
    return m


@app.post("/api/asr")
async def asr(file: UploadFile = File(...)):
    """接收浏览器录的音频，返回转写文本。"""
    raw = await file.read()
    if not raw:
        return {"ok": False, "error": "音频为空"}
    try:
        model = get_whisper()
        segments, info = model.transcribe(
            io.BytesIO(raw),
            language=None,  # 中英自动
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            initial_prompt="以下是普通话对话。",
            condition_on_previous_text=False,
        )
        text = "".join(s.text for s in segments).strip()
        return {"ok": True, "text": text, "lang": info.language, "dur": round(info.duration, 2)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/status")
async def status():
    try:
        async with httpx.AsyncClient(timeout=4) as c:
            ver = (await c.get(f"{OLLAMA}/api/version")).json()
            ps = (await c.get(f"{OLLAMA}/api/ps")).json()
        cur = None
        for m in ps.get("models", []):
            if m.get("name", "").split(":")[0] == MODEL:
                cur = m
                break
        if not cur:
            return {"online": True, "loaded": False, "version": ver.get("version")}
        size = cur.get("size") or 0
        vram = cur.get("size_vram") or 0
        ratio = round(vram / size * 100) if size else 0
        return {
            "online": True,
            "loaded": True,
            "version": ver.get("version"),
            "size_gb": round(size / 1e9, 1),
            "gpu_pct": ratio,
            "ctx": cur.get("context_length"),
            "until": cur.get("expires_at"),
        }
    except Exception as e:  # noqa: BLE001
        return {"online": False, "error": str(e)}


@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    messages = list(body.get("messages") or [])
    think = bool(body.get("think", False))
    num_ctx = int(body.get("num_ctx") or 16384)
    num_ctx = max(2048, min(262144, num_ctx))
    temperature = float(body.get("temperature") or 0.8)

    # 长期记忆：从最后一条用户消息里提取「记住：xxx」，并把已有记忆注入 system
    added = None
    for msg in reversed(messages):
        if msg.get("role") == "user":
            cand = extract_mem(msg.get("content") or "")
            if cand:
                added = add_mem(cand)
            break
    blk = mem_block()
    sys_text = SYSTEM_TEXT + ("\n\n" + blk if blk else "")
    messages = [{"role": "system", "content": sys_text}] + messages

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "think": think,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "top_p": 0.95,
            "presence_penalty": 1.0,
            "num_ctx": num_ctx,
        },
    }

    async def gen():
        held = ""  # 暂存末尾句号，确认后无内容才丢弃
        if added:
            yield sse({"memory": added})
        try:
            async with httpx.AsyncClient(timeout=None) as c:
                async with c.stream("POST", f"{OLLAMA}/api/chat", json=payload) as r:
                    if r.status_code != 200:
                        raw = (await r.aread()).decode("utf-8", "ignore")
                        yield sse({"error": f"Ollama HTTP {r.status_code}: {raw[:300]}"})
                        return
                    async for line in r.aiter_lines():
                        if not line or not line.strip():
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:  # noqa: BLE001
                            continue
                        msg = obj.get("message") or {}
                        if msg.get("thinking"):
                            yield sse({"thinking": msg["thinking"]})
                        if msg.get("content"):
                            # 排版兜底：去掉省略号
                            chunk = msg["content"].replace("…", "")
                            if chunk:
                                if held:
                                    chunk = held + chunk
                                    held = ""
                                m = re.search(r"。[ \t\r\n]*$", chunk)
                                if m:
                                    held = chunk[m.start():]
                                    chunk = chunk[: m.start()]
                                if chunk:
                                    yield sse({"delta": chunk})
                        if obj.get("done"):
                            yield sse({
                                "done": True,
                                "eval_count": obj.get("eval_count"),
                                "eval_duration": obj.get("eval_duration"),
                                "prompt_eval_count": obj.get("prompt_eval_count"),
                            })
                            return
        except Exception as e:  # noqa: BLE001
            yield sse({"error": str(e)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/memory")
async def mem_list():
    return {"items": load_mem()}


@app.post("/api/memory")
async def mem_add(req: Request):
    body = await req.json()
    it = add_mem(body.get("text") or "")
    return {"ok": bool(it), "item": it, "items": load_mem()}


@app.delete("/api/memory/{mid}")
async def mem_del(mid: str):
    with _mem_lock:
        items = [x for x in load_mem() if x["id"] != mid]
        save_mem(items)
    return {"ok": True, "items": items}


if __name__ == "__main__":
    import uvicorn

    print(f"模型 {MODEL}  ollama {OLLAMA}  端口 {PORT}")
    print("如果聊天时报 model not found：先用 ollama create 建模型，或设 MAI_MODEL 指向已有模型")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")


