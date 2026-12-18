"""Runs nano/tasks.py on Qwen4 through paddock's OpenAI API (127.0.0.1:8080), reasoning on."""
import json, os, sys, time, urllib.request
import tasks
HARD = os.environ.get("HARD") == "1"
OUT = "res_qwen_hard.json" if HARD else "res_qwen.json"
res = {}
for t in (tasks.TASKS_HARD if HARD else tasks.TASKS):
    body = {"model": "q", "messages": [{"role": "user", "content": t["q"]}], "max_tokens": 12000,
            "reasoning_effort": "high", "stream": False}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=7200))
    m = r["choices"][0]["message"]
    ok, got = tasks.check(t, m.get("content") or "")
    res[t["id"]] = dict(ok=ok, got=got, s=round(time.time() - t0), tokens=r["usage"]["completion_tokens"],
                        finish=r["choices"][0]["finish_reason"], content=m.get("content"), reasoning=m.get("reasoning_content"))
    print(f"{t['id']:13s} {'OK ' if ok else 'NO '} {got!r:42s} {res[t['id']]['tokens']:6d} token {res[t['id']]['s']:5d} s", flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Qwen4:", sum(v["ok"] for v in res.values()), "/", len(res))
