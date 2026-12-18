"""Runs nano/tasks.py on Mistral 5 Nano (reference weights, nano_gen.Gen), reasoning_effort high, Mistral's sampling."""
import json, os, sys, time, torch
import nano_ref as R, nano_gen as G, tasks
D = r"C:\Users\silve\models\nemochonk\nano"
HARD = os.environ.get("HARD") == "1"
OUT = "res_nano_hard.json" if HARD else "res_nano.json"
MAX = int(os.environ.get("NANO_MAX", 12000))
only = sys.argv[1:]
tok = R.Tekken(os.path.join(D, "tekken.json"))
g = G.Gen(D)
res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
for t in (tasks.TASKS_HARD if HARD else tasks.TASKS):
    if (only and t["id"] not in only) or (not only and t["id"] in res):
        continue
    g.reset()
    gen = torch.Generator().manual_seed(1234)
    ids = G.chat_ids(tok, t["q"])
    t0 = time.time()
    lg = g.feed(ids)
    out = []
    finish = "length"
    for n in range(MAX):
        nx = G.sample(lg, gen)
        if nx == tok.eos:
            finish = "stop"
            break
        out.append(nx)
        lg = g.step([nx])
        if n % 200 == 199:
            print(f"  {t['id']}: {n + 1} token, {(n + 1) / (time.time() - t0):.2f} tok/s, cache expert {g.hits}/{g.hits + g.miss}", flush=True)
    text = tok.decode(out)
    ok, got = tasks.check(t, text)
    res[t["id"]] = dict(ok=ok, got=got, s=round(time.time() - t0), tokens=len(out), finish=finish, text=text)
    print(f"{t['id']:13s} {'OK ' if ok else 'NO '} {got!r:42s} {len(out):6d} token {res[t['id']]['s']:6d} s", flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Nano:", sum(v["ok"] for v in res.values()), "/", len(res))
