import ctypes, json, os, random, time, concurrent.futures as cf, numpy as np, nano_ref as R
from ctypes import wintypes as W
D = r"C:\Users\silve\models\nemochonk\nano"
w = R.Weights(D)
ix = json.load(open(r"C:\Users\silve\models\nemochonk\nano_paddock\experts.json"))["experts"]
names = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
contig = 0; cold = []
for k, v in ix.items():
    L, e = map(int, k.split(":"))
    m = [w.map[f"layers.{L}.experts.{e}.{n}"] for n in names]
    if all(m[i][0] == m[0][0] and m[i][2] == m[i + 1][1] for i in range(3)): contig += 1
    if v[0] == 2: cold.append((m[0][0], m[0][1], m[3][2]))
print(f"expert con i 4 tensori contigui: {contig} su {len(ix)}")
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = W.HANDLE
k32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, ctypes.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, W.DWORD, W.DWORD]
k32.ReadFile.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD), ctypes.c_void_p]
k32.SetFilePointerEx.argtypes = [W.HANDLE, ctypes.c_longlong, ctypes.c_void_p, W.DWORD]
import threading
tl = threading.local()
def rd_unbuf(item):
    fn, a, b = item
    hs = getattr(tl, "h", None)
    if hs is None: hs = tl.h = {}; tl.buf = k32.VirtualAlloc(None, 8 << 20, 0x3000, 4)
    if fn not in hs: hs[fn] = k32.CreateFileW(os.path.join(D, fn), 0x80000000, 1, None, 3, 0x20000000, None)
    a0 = a & ~4095; n = ((b - a0) + 4095) & ~4095
    k32.SetFilePointerEx(hs[fn], a0, None, 0); got = W.DWORD()
    if not k32.ReadFile(hs[fn], tl.buf, n, ctypes.byref(got), None): raise OSError(ctypes.get_last_error())
    return got.value
def rd_buf(item):
    fn, a, b = item
    hs = getattr(tl, "f", None)
    if hs is None: hs = tl.f = {}
    if fn not in hs: hs[fn] = open(os.path.join(D, fn), "rb", buffering=0)
    buf = bytearray(b - a); hs[fn].seek(a); hs[fn].readinto(buf); return len(buf)
random.seed(11); pick = random.sample(cold, 480)
for name, f, sub in (("con cache di Windows", rd_buf, pick[:160]), ("senza cache", rd_unbuf, pick[160:320]), ("senza cache, 32 thread", rd_unbuf, pick[320:])):
    nt = 32 if "32" in name else 16
    t0 = time.time()
    with cf.ThreadPoolExecutor(nt) as p: n = sum(p.map(f, sub))
    print(f"{name}: {n / 1e9 / (time.time() - t0):.2f} GB/s")
