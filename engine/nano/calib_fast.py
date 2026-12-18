"""Routing weight mass with the fast engine on calib.txt + Qwen's reasoning traces of the tasks (not the heldout
text): calib_stats.json for convert.py. Stops after LIMIT seconds."""
import collections, json, os, sys, time, nano_ref as R, nano_fast as NF
LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 240
tok = R.Tekken(NF.D + r"\tekken.json")
g = NF.Fast(max_tokens=1024); g.mass = collections.Counter()
texts = open("calib.txt", encoding="utf-8").read().split("\n=====\n")
for f in ("res_qwen.json", "res_qwen_hard.json"):
    if os.path.exists(f):
        texts += [v.get("reasoning") or "" for v in json.load(open(f, encoding="utf-8")).values()]
t0 = time.time(); n = 0
for t in texts:
    if time.time() - t0 > LIMIT:
        break
    ids = tok.encode(t[:3000]); g.reset(); t1 = time.time(); g.feed(ids, 1024); n += len(ids)
    print(f"{len(ids)} token, {len(ids) / (time.time() - t1):.1f} tok/s, dal disco {g.n_ssd}", flush=True)
    json.dump({"mass": {f"{L}:{e}": v for (L, e), v in g.mass.items()}, "tokens": n}, open("calib_stats_fast.json", "w"))
json.dump({"mass": {f"{L}:{e}": v for (L, e), v in g.mass.items()}, "tokens": n}, open("calib_stats_fast.json", "w"))
print("FINE", n, "token")
