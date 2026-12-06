import json, sys, time
sys.path.insert(0, "/home/user/voice-assistant")
import requests
from turn_router import TurnRouter
r = TurnRouter(sys.argv[1])
rows = [json.loads(l) for l in open("/home/user/.local/state/voice-assistant/router.jsonl")][-12:]
for row in rows:
    r.judge(row['text'], typed=row['typed'], timeout=30)   # warm the expert cache
lat = []
for row in rows:
    t = time.monotonic(); v = r.judge(row["text"], typed=row["typed"], timeout=30); lat.append(time.monotonic() - t)
lat.sort(); print(f"judge latency median {lat[len(lat)//2]*1000:.0f} ms  min {lat[0]*1000:.0f}  max {lat[-1]*1000:.0f}  server_ms {v.server_ms if v else None}")
