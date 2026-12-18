"""Expert usage of Nano on mixed text (heldout windows + a generated answer) -> route_stats.json; decode speed."""
import collections, json, time, torch, nano_ref as R, nano_gen as G
D = r"C:\Users\silve\models\nemochonk\nano"
tok = R.Tekken(D + r"\tekken.json")
g = G.Gen(D)
g.stats = collections.Counter()
text = open(r"C:\Users\silve\Documents\ChatGPT\paddock\engine\bench\eval\heldout_v1.txt", encoding="utf-8").read().split("\n=====\n")
n = 0
for w in text[:6]:
    g.reset(); ids = tok.encode(w[:3000]); t0 = time.time(); g.feed(ids, 256); n += len(ids)
    print(f"prefill {len(ids)} token: {len(ids) / (time.time() - t0):.1f} tok/s", flush=True)
g.reset()
lg = g.feed(G.chat_ids(tok, "Scrivi una funzione Python che verifica se un numero è primo e spiega la complessità."))
gen = torch.Generator().manual_seed(1)
t0 = time.time(); out = []
for i in range(60):
    x = G.sample(lg, gen); out.append(x); lg = g.step([x])
print(f"decodifica: {60 / (time.time() - t0):.2f} tok/s, cache VRAM {g.hits}/{g.hits + g.miss}")
print(repr(tok.decode(out)))
json.dump({f"{L}:{e}": c for (L, e), c in g.stats.items()}, open("route_stats.json", "w"))
print("token totali", n + 60)
