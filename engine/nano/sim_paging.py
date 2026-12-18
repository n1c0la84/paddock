"""Disk reads per decoded token under expert paging policies, replayed on real decode traces (decode_traces.json)."""
import json, collections, numpy as np
tr = json.load(open("decode_traces.json")); tiers = json.load(open("decode_tiers.json"))
gpu = set(tuple(map(int, k.split(":"))) for k in tiers["gpu"])
ram_static = set(tuple(map(int, k.split(":"))) for k in tiers["ram"])
d = json.load(open("calib_stats_big.json"))["mass"]
mass = {tuple(map(int, k.split(":"))): v for k, v in d.items()}
rank = sorted(mass, key=lambda k: -mass[k])
stream = [(L, e) for name in ("codice", "mate", "chat") for L, ids in tr[name] for e in ids]
ntok = sum(len(tr[n]) for n in tr) / 28
MX, Q2 = 3342336, 2 * 1032192 + 64
budget = 16.5 * 2**30 + 1000 * 2**20

def static_plus_lru(cache_slots):
    lru = collections.OrderedDict(); miss = 0
    for k in stream:
        if k in gpu or k in ram_static: continue
        if k in lru: lru.move_to_end(k); continue
        miss += 1; lru[k] = 1
        if len(lru) > cache_slots: lru.popitem(last=False)
    return miss

def lru_unified(slots, warm=True):
    lru = collections.OrderedDict()
    if warm:
        for k in reversed([k for k in rank if k not in gpu][:slots]): lru[k] = 1
    miss = 0
    for k in stream:
        if k in gpu: continue
        if k in lru: lru.move_to_end(k); continue
        miss += 1; lru[k] = 1
        if len(lru) > slots: lru.popitem(last=False)
    return miss

def lfu_decay(slots, half=2000, prior=1.0):
    """score = calibration prior + exponentially decayed use count; evict the lowest score."""
    import heapq
    score = {k: prior * mass.get(k, 0) / max(mass.values()) for k in mass}
    t = 0; held = set([k for k in rank if k not in gpu][:slots]); miss = 0
    last = {}; cnt = collections.defaultdict(float)
    def s(k):
        return score.get(k, 0) + cnt[k] * 0.5 ** ((t - last.get(k, t)) / half)
    for k in stream:
        t += 1
        if k in gpu: continue
        cnt[k] = cnt[k] * 0.5 ** ((t - last.get(k, t)) / half) + 1; last[k] = t
        if k in held: continue
        miss += 1
        if len(held) >= slots:
            v = min(held, key=s); held.remove(v)
        held.add(k)
    return miss

print(f"{ntok:.0f} token decodificati, {len(stream) / ntok:.0f} scelte per token")
print(f"oggi (RAM fissa {len(ram_static)} expert + LRU 300): {static_plus_lru(300) / ntok:.1f} letture/token")
n_mx = int(budget / MX); n_q2 = int(budget / Q2)
print(f"cache unica LRU, MXFP4 esatti ({n_mx} slot): {lru_unified(n_mx) / ntok:.1f} letture/token")
print(f"cache unica LRU, tutti a 2,6 bit ({n_q2} slot): {lru_unified(n_q2) / ntok:.1f} letture/token")
print(f"cache unica frequenza+calibrazione, MXFP4 ({n_mx} slot): {lfu_decay(n_mx) / ntok:.1f} letture/token")
print(f"cache unica frequenza+calibrazione, 2,6 bit ({n_q2} slot): {lfu_decay(n_q2) / ntok:.1f} letture/token")
