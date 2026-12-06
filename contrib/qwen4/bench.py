#!/usr/bin/env python3
"""Speed + sanity bench for a llama-server OpenAI endpoint.
usage: bench.py [--url http://host:port] [--quick] [--checks] [--long]
Speeds come from llama-server's own `timings` block."""
import argparse, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://192.168.1.244:8080")
ap.add_argument("--quick", action="store_true", help="one generation only")
ap.add_argument("--checks", action="store_true", help="run accuracy checks")
ap.add_argument("--long", action="store_true", help="add an ~8k-token prompt read test")
ap.add_argument("--deep", action="store_true", help="generate 250 tokens after a ~10k-token prompt")
ap.add_argument("--think", action="store_true", help="leave reasoning to the server default instead of off")
a = ap.parse_args()


def chat(messages, max_tokens=256, **kw):
    body = {"messages": messages, "max_tokens": max_tokens, "cache_prompt": False, **kw}
    if not a.think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    r["wall"] = time.time() - t
    return r


def show(tag, r):
    t = r.get("timings", {})
    print(f"{tag:<14} prompt {t.get('prompt_n', 0):>6} tok @ {t.get('prompt_per_second', 0):7.1f} t/s | "
          f"gen {t.get('predicted_n', 0):>5} tok @ {t.get('predicted_per_second', 0):6.2f} t/s | wall {r['wall']:6.1f}s"
          + (f" | draft acc {t['draft_n_accepted']}/{t['draft_n']}" if t.get("draft_n") else ""), flush=True)
    return t.get("predicted_per_second", 0)


GEN = [
    ("prose", "Explain how a heat pump water heater works and when it saves money, in about 300 words."),
    ("code", "Write a Python function that merges overlapping intervals, with a docstring and three tests."),
    ("voice", "What's a good way to keep sourdough starter alive if I'm away for two weeks? Keep it short."),
]
speeds = []
for tag, p in GEN[:1] if a.quick else GEN:
    r = chat([{"role": "user", "content": p}], max_tokens=300, temperature=0)
    speeds.append(show(tag, r))
print(f"mean gen: {sum(speeds) / len(speeds):.2f} t/s")

if a.long:
    filler = " ".join(f"Entry {i}: tank {i % 7} read {(i * 37) % 100} percent at hour {i % 24}." for i in range(520))
    r = chat([{"role": "user", "content": filler + "\n\nWhat percent did Entry 311 read? Answer with the number only."}],
             max_tokens=20, temperature=0)
    show("read-long", r)
    print("   answer:", r["choices"][0]["message"]["content"].strip()[:60], "(expected 7)")

if a.deep:
    filler = " ".join(f"Log {i}: pump {i % 5} drew {(i * 53) % 900} watts at minute {i % 60}." for i in range(520))
    r = chat([{"role": "user", "content": filler + "\n\nDescribe in about 200 words what kind of data this is and how you would chart it."}], max_tokens=250, temperature=0)
    show("gen-at-10k", r)

if a.checks:
    CHECKS = [
        ("What is 17 * 23? Number only.", "391"),
        ("What is the capital of Australia? One word.", "canberra"),
        ("Spell 'strawberry' backwards. Just the letters, no spaces.", "yrrebwarts"),
        ("How many r's are in 'strawberry'? Digit only.", "3"),
        ("If a train leaves at 14:40 and the trip takes 95 minutes, when does it arrive? HH:MM only.", "16:15"),
        ("Give the JSON object {\"ok\": true} and nothing else.", '"ok"'),
        ("Translate 'good morning' to French. Two words only.", "bonjour"),
        ("What is the derivative of x^3 * sin(x)? One line.", "cos"),
        ("Which is larger, 9.11 or 9.9? Number only.", "9.9"),
        ("Sort these ascending and give them comma-separated: 42, 7, 19, 3.", "3, 7, 19, 42"),
        ("A farmer has 3 fields of 12 acres and sells 2 fifths of the total. How many acres are left? Number only.", "21.6"),
        ("What is the chemical symbol for tungsten? Symbol only.", "w"),
    ]
    ok = 0
    for q, want in CHECKS:
        out = chat([{"role": "user", "content": q}], max_tokens=120, temperature=0)["choices"][0]["message"]["content"]
        good = want.lower() in out.lower().replace("bonjour", "bonjour")
        ok += good
        print(("PASS " if good else "FAIL ") + q[:50] + " -> " + out.strip().replace("\n", " ")[:70])
    print(f"checks: {ok}/{len(CHECKS)}")
