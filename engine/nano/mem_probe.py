"""Where Nano's process memory goes: private bytes and working set after each stage (Fused init, prepare, a long
prefill, some decode). Usage: mem_probe.py ram_gb"""
import ctypes, ctypes.wintypes as W, os, sys, time, torch, nano_ref as R, nano_gen as G, nano_fast as NF, nano_one as NO

class PMC(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD)] + [(n, ctypes.c_size_t) for n in (
        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
def mem(tag):
    p = PMC(); p.cb = ctypes.sizeof(p)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = W.HANDLE; k.K32GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    print(f"{tag:28s} privata {p.PrivateUsage / 2**30:6.2f} GB, working set {p.WorkingSetSize / 2**30:6.2f} GB", flush=True)
torch.set_num_threads(1)
mem("avvio")
tok = R.Tekken(NF.D + r"\tekken.json")
g = NO.Fused(threads=12, mexp=os.environ.get("MEXP"), max_pos=32768)
mem("Fused()")
def wrap(obj, name):
    f = getattr(obj, name)
    def w(*a, **k):
        r = f(*a, **k); mem("  dopo " + name); return r
    setattr(obj, name, w)
for n in ("_head_split", "feed", "load_gpu_experts", "_io_setup", "step"):
    wrap(g, n)
print(g.prepare(gpu_experts=32, ram_gb=float(sys.argv[1])), flush=True)
mem("prepare()")
for n in ("_head_split", "feed", "load_gpu_experts", "_io_setup", "step"): g.__dict__.pop(n, None)
if len(sys.argv) > 2: sys.exit()
txt = open(os.path.join(os.path.dirname(__file__), "nano_fast.py"), encoding="utf-8").read()[:9000]
ids = G.chat_ids(tok, "Riassumi questo codice:\n" + txt)
t0 = time.time(); lg = g.feed(ids); print(f"prefill {len(ids)} token in {time.time() - t0:.1f} s", flush=True)
mem("dopo prefill")
t = int(lg.argmax())
for _ in range(16): lg = g.step([t]); t = G.argmax(lg)
st = (ctypes.c_int64 * 5)(); g.lib.nano_io_stats(st); s0 = list(st); t0 = time.time()
for _ in range(96): lg = g.step([t]); t = G.argmax(lg)
print(f"decode {96 / (time.time() - t0):.1f} tok/s (96 token dopo 16 di riscaldamento)", flush=True)
g.lib.nano_io_stats(st); d = [a - b for a, b in zip(st, s0)]
print(f"per token: {d[0] / 96:.1f} letture SSD, {d[1] / 96:.1f} hit in RAM, prefetch {d[3] / 96:.1f} (usati {d[4] / 96:.1f})", flush=True)
mem("dopo decode")
