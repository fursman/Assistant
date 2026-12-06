import base64, json, struct, time, urllib.request, zlib
import sys
URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8081") + "/v1/chat/completions"
def chat(**body):
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    return r, time.time() - t
# 1. thinking on (server default)
r, w = chat(messages=[{"role": "user", "content": "Spell 'strawberry' backwards. Just the letters, no spaces."}], max_tokens=2000)
m = r["choices"][0]["message"]; t = r["timings"]
print(f"THINK  answer={m['content'].strip()!r} reasoning_chars={len(m.get('reasoning_content') or '')} gen={t['predicted_n']} tok @ {t['predicted_per_second']:.1f} t/s wall={w:.1f}s")
# 2. vision: 256x256 PNG, blue background, red square top-left, green bottom-right
W = 256; rows = b""
for y in range(W):
    row = b"\x00"
    for x in range(W):
        row += b"\xe0\x10\x10" if x < 110 and y < 110 else b"\x10\xb0\x30" if x > 150 and y > 150 else b"\x10\x30\xd0"
    rows += row
def chunk(k, d): return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, W, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
uri = "data:image/png;base64," + base64.b64encode(png).decode()
r, w = chat(messages=[{"role": "user", "content": [{"type": "text", "text": "Describe the shapes, their colors and where they sit in this image, in one sentence."}, {"type": "image_url", "image_url": {"url": uri}}]}], max_tokens=120, chat_template_kwargs={"enable_thinking": False})
print(f"VISION {r['choices'][0]['message']['content'].strip()!r} prompt_tok={r['timings']['prompt_n']} wall={w:.1f}s")
# 3. tool call
tools = [{"type": "function", "function": {"name": "get_tank_level", "description": "Read a water tank level in percent", "parameters": {"type": "object", "properties": {"tank": {"type": "string", "enum": ["storage", "irrigation"]}}, "required": ["tank"]}}}]
r, w = chat(messages=[{"role": "user", "content": "How full is the irrigation tank?"}], tools=tools, max_tokens=300, chat_template_kwargs={"enable_thinking": False})
print("TOOL  ", json.dumps(r["choices"][0]["message"].get("tool_calls")), f"finish={r['choices'][0]['finish_reason']} wall={w:.1f}s")
# 4. model name the voice assistant is configured with still gets an answer
r, w = chat(model="qwen3.8-27b", messages=[{"role": "user", "content": "Say hi in three words."}], max_tokens=30, chat_template_kwargs={"enable_thinking": False})
print("ALIAS ", r.get("model"), repr(r["choices"][0]["message"]["content"].strip()), f"wall={w:.1f}s")
