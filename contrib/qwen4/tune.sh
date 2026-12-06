#!/bin/bash
# tune.sh "<label>" [bench args...] -- <llama-server args...>
# Starts a test llama-server for Qwen4-35B-A3B on 127.0.0.1:8090 and benches it. Blade17 port of the r740 tune.sh.
cd "$(dirname "$0")"
M=~/models/unsloth/Qwen4-35B-A3B-GGUF
label=$1; shift; bargs=(); while [ "$1" != "--" ]; do bargs+=("$1"); shift; done; shift
systemctl --user stop q4tune 2>/dev/null; systemctl --user reset-failed q4tune 2>/dev/null
while pgrep -f 'llama-server.*--port 8090' >/dev/null; do sleep 1; done
printf "%q " ~/llama.cpp-qwen4/build/bin/llama-server -m $M/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ple $M/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --host 127.0.0.1 --port 8090 "$@" > tune.cmd
systemd-run --user --unit=q4tune --collect -p WorkingDirectory="$PWD" --setenv=LLAMA_JUDGE_SYS_CKPT=0 --setenv=LLAMA_JUDGE_TRIE=0 --setenv=LLAMA_JUDGE_PAD=full /bin/bash -c "exec $(cat tune.cmd) > $PWD/tune.log 2>&1" >/dev/null
t0=$(date +%s)
until curl -sf -m 2 http://127.0.0.1:8090/health >/dev/null; do
  sleep 2; pgrep -f 'llama-server.*--port 8090' >/dev/null || { echo "== $label: SERVER DIED"; grep -iE "error| E |out of memory" tune.log | head -5; exit 1; }
done
pid=$(pgrep -f 'llama-server.*--port 8090' | head -1)
echo "== $label  (load $(( $(date +%s) - t0 ))s)  rss $(( $(ps -o rss= -p $pid) / 1048576 ))G  vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
[ -n "$NOBENCH" ] || python3 -I bench.py --url http://127.0.0.1:8090 "${bargs[@]}"
