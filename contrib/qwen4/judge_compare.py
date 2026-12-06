#!/usr/bin/env python3
"""judge_compare.py <judge url> <tag>: ask a /judge server the router rubric on every labelled turn
(labels from the garage review, contexts from router.jsonl of both machines), and report how well
its raw P(yes) ranks each question against the labels (AUROC), plus latency. Raw, so models with
different calibrations compare fairly. Results -> judge-<tag>.jsonl next to this script."""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user/voice-assistant")
import requests  # noqa: E402
from turn_router import ROUTER_SYSTEM, TurnRouter  # noqa: E402

url, tag = sys.argv[1], sys.argv[2]
HERE = Path(__file__).resolve().parent
ctx = {}
for p in ("/home/user/.local/share/voice-assistant-reviews/2026-12-05-router-labels/router-garage.jsonl", "/home/user/.local/state/voice-assistant/router.jsonl"):
    for line in open(p):
        r = json.loads(line)
        # The watch's "[context: ...]" line made every such turn look addressed; today's code strips it.
        ctx[r["id"]] = re.sub(r"\[context: [^\]]*\]\s*", "", r["context"])
labels = [json.loads(l) for p in ("/home/user/.local/share/voice-assistant-reviews/2026-12-05-router-labels/router-labels-garage.jsonl", "/home/user/.local/share/voice-assistant-reviews/2026-12-05-router-labels/router-labels-blade17.jsonl")
          for l in open(p)]
labels = [l for l in labels if l["id"] in ctx]
router = TurnRouter(url)
questions = router._questions
out, lat = [], []
for l in labels:
    body = {"mode": "chat", "system": ROUTER_SYSTEM, "context": ctx[l["id"]], "separator": "\n\n",
            "enable_thinking": False, "top_k": 0, "questions": questions}
    t = time.monotonic()
    d = requests.post(router.url, json=body, timeout=30).json()
    lat.append(time.monotonic() - t)
    raw = {}
    for q in d["questions"]:
        o = {x["text"]: x for x in q["options"]}
        import math
        ly, ln = o["yes"]["logprob"], o["no"]["logprob"]
        raw[q["id"]] = math.exp(ly) / (math.exp(ly) + math.exp(ln))
    out.append({"id": l["id"], "raw": raw})
(HERE / f"judge-{tag}.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")


def auroc(scores, ys):
    pos = [s for s, y in zip(scores, ys) if y]
    neg = [s for s, y in zip(scores, ys) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


by = {o["id"]: o["raw"] for o in out}
print(f"{tag}: {len(out)} turns, judge latency median {sorted(lat)[len(lat)//2]*1000:.0f} ms, "
      f"p90 {sorted(lat)[int(len(lat)*0.9)]*1000:.0f} ms")
for q in ("addressed", "intelligible", "needs_web", "needs_shell", "risky", "simple"):
    rows = [(by[l["id"]][q], bool(l[f"label_{q}"])) for l in labels
            if q in by[l["id"]] and l.get(f"label_{q}") is not None
            and (q in ("addressed", "intelligible") or l["label_addressed"])
            and (q not in ("addressed", "intelligible") or not l.get("typed"))]
    n_pos = sum(y for _, y in rows)
    print(f"  {q:<13} AUROC {auroc([s for s, _ in rows], [y for _, y in rows]):.3f}   (n={len(rows)}, yes={n_pos})")
