import json, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_graph as NG
tok = R.Tekken(NF.D + r"\tekken.json")
g = NG.Graphed(ssd_cache_mb=1000); print(g.prepare(), flush=True)
out = {}
for name, p in (("codice", "Scrivi in Python una classe LRUCache con get e put in O(1) e spiega le scelte."),
                ("mate", "Quanti sono i numeri da 1 a 1000 divisibili per 3 o per 5 ma non per 15? Ragiona."),
                ("chat", "Consigliami un itinerario di tre giorni a Napoli, con cosa mangiare.")):
    g.trace = []; g.reset(); lg = g.feed(G.chat_ids(tok, p)); gen = torch.Generator().manual_seed(1); t0 = time.time()
    for n in range(110):
        lg = g.step([G.sample(lg, gen)])
    out[name] = g.trace; print(name, f"{110 / (time.time() - t0):.2f} tok/s", flush=True)
g.trace = None
json.dump(out, open("decode_traces.json", "w"))
json.dump({"ram": [f"{L}:{e}" for (L, e), v in g.tab.items() if v is not None and e not in g.gpu_set.get(L, ())],
           "gpu": [f"{L}:{e}" for L, s in g.gpu_set.items() for e in s]}, open("decode_tiers.json", "w"))
