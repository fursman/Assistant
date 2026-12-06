#!/bin/bash
# sweep.sh <file of "label | server args" lines>: load each config, warm it, bench it. Results -> sweep.out
cd "$(dirname "$0")"
COMMON="-ngl 99 -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on -fa on -c 32768 -np 1 --jinja --reasoning off"
while IFS='|' read -r label args; do
  label=$(echo $label); [ -z "$label" ] && continue; [[ "$label" == \#* ]] && continue
  NOBENCH=1 ./tune.sh "$label" -- $COMMON $args >> sweep.out 2>&1 || continue
  python3 -I bench.py --url http://127.0.0.1:8090 --quick > /dev/null 2>&1   # warm the expert cache
  python3 -I bench.py --url http://127.0.0.1:8090 $BENCH_ARGS 2>&1 | sed "s/^/   /" >> sweep.out
  echo "   vram after bench: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> sweep.out
done < "$1"
systemctl --user stop q4tune
echo SWEEP_DONE >> sweep.out
