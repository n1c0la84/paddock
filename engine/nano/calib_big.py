"""Routing weight mass with the engine's fast prefill on varied text that is not the heldout text: Qwen's reasoning
traces (maths, code), calib.txt, paddock's C sources and docs. Interleaved; stops after LIMIT s; saves as it goes."""
import collections, glob, json, os, sys, time, nano_ref as R, nano_fast as NF, nano_graph as NG
LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 240
tok = R.Tekken(NF.D + r"\tekken.json")
src = {"reason": [], "calib": [], "code": [], "doc": []}
for f in ("res_qwen.json", "res_qwen_hard.json"):
    for v in json.load(open(f, encoding="utf-8")).values():
        r = (v.get("reasoning") or "") + "\n" + (v.get("answer") or v.get("text") or "")
        src["reason"] += [r[i:i + 1600] for i in range(0, len(r), 1600)]
src["calib"] = open("calib.txt", encoding="utf-8").read().split("\n=====\n")
for f in sorted(glob.glob(r"..\src\*.c")):
    t = open(f, encoding="utf-8", errors="ignore").read(); src["code"] += [t[i:i + 1600] for i in range(0, min(len(t), 8000), 1600)]
for f in (r"..\..\README.md", r"..\..\analisi-motore-qwen4.md", "ORGANIZZAZIONE.md"):
    if os.path.exists(f):
        t = open(f, encoding="utf-8").read(); src["doc"] += [t[i:i + 1600] for i in range(0, len(t), 1600)]
order = []
its = {k: iter(v) for k, v in src.items()}
while its:
    for k in list(its):
        x = next(its[k], None)
        if x is None: del its[k]
        else: order.append(x)
g = NG.Graphed(); g.head_fp8 = True; g.feed([1, 1784]); g.reset()
g.mass = collections.Counter()
t0 = time.time(); n = 0
for t in order:
    if time.time() - t0 > LIMIT: break
    ids = tok.encode(t)[:400]; g.reset(); g.feed(ids); n += len(ids)
    if n % 2000 < 400:
        print(f"{n} token, {n / (time.time() - t0):.0f} tok/s", flush=True)
        json.dump({"mass": {f"{L}:{e}": v for (L, e), v in g.mass.items()}, "tokens": n}, open("calib_stats_big.json", "w"))
json.dump({"mass": {f"{L}:{e}": v for (L, e), v in g.mass.items()}, "tokens": n}, open("calib_stats_big.json", "w"))
print("FINE", n, "token")
