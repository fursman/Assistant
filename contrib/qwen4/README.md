# Qwen4-35B-A3B on Blade17 (RTX 3080 Laptop 16 GB, 61 GB RAM)

The alternative local model to Qwen3.8-27B: `voice-llm model qwen4` / `voice-llm model qwen38`
(same port, the units Conflict, ~8 s to switch). `qwen4.service` documents every flag and the
measurement behind it; `round*.txt/.out` are the four tuning sweeps (2026-12-05).

Weights: Unsloth UD-Q4_K_XL main file + the Q8_0 engram (`--ple`), in
`~/models/unsloth/Qwen4-35B-A3B-GGUF`. Server: `~/llama.cpp-qwen4` (ggml-org master e339c7d3, the
r740's commit, plus the /judge patch rebased onto it, committed locally on branch `judge`).

| | Qwen3.8-27B (dense, all GPU) | Qwen4-35B-A3B (MoE, experts cached) |
|---|---|---|
| generation | ~35 tok/s | ~55 tok/s warm (cold cache / hot CPU: ~25) |
| judge latency | ~0.8 s | ~2.2 s (short prompts hit RAM experts) |
| judge AUROC on 391 labelled turns: addressed / intelligible / web / shell / risky / simple | .97 / .94 / .98 / .96 / .97 / .95 | .87 / .87 / .97 / .91 / .79 / .89 |
| vision | on GPU | on CPU (256 px image 5.4 s) |

So Qwen3.8 stays the default: it is the better and faster judge, and the router's calibration
was fitted on it. Qwen4 is the faster talker. `voice-llm model qwen4` gives the router a 4 s
limit so the judge alarm does not call the slower judge dead.

Re-tune: `sweep.sh roundN.txt` (configs as `label | server args`), `judge_compare.py <url> <tag>`
(needs the label files from the router review), `verify.py <url>`.
