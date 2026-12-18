"""Routing weight mass and counts of Nano on calib.txt (not the heldout text) -> calib_stats.json."""
import collections, json, time, nano_ref as R, nano_gen as G
D = r"C:\Users\silve\models\nemochonk\nano"
tok = R.Tekken(D + r"\tekken.json")
g = G.Gen(D)
g.stats, g.mass = collections.Counter(), collections.Counter()
n = 0
for w in [x[:800] for x in open("calib.txt", encoding="utf-8").read().split("\n=====\n")][:4]:
    g.reset(); ids = tok.encode(w); t0 = time.time(); g.feed(ids, 256); n += len(ids)
    print(f"{len(ids)} token, {len(ids) / (time.time() - t0):.1f} tok/s", flush=True)
json.dump({"count": {f"{L}:{e}": c for (L, e), c in g.stats.items()},
           "mass": {f"{L}:{e}": c for (L, e), c in g.mass.items()}, "tokens": n}, open("calib_stats.json", "w"))
print("FINE", n)
