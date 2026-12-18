"""Qwen4 bits per byte on the same 4 heldout slices as nano/bpb.py (first 1200 characters of each)."""
import ctypes, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
import numpy as np, q4tok
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
L = ctypes.CDLL(os.path.join(ROOT, "bin", "q4e.dll"))
V, U, I, F = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
L.q4e_api_new.restype = V
L.q4e_api_new.argtypes = [ctypes.c_char_p, U, ctypes.c_int, ctypes.c_char_p, U, ctypes.c_int]
L.q4e_api_reset.argtypes = [V]
L.q4e_api_free.argtypes = [V]
L.q4e_api_n_vocab.argtypes = [V]; L.q4e_api_n_vocab.restype = U
L.q4e_api_step_logits.argtypes = [V, I, ctypes.POINTER(F)]
E = L.q4e_api_new(MODEL.encode(), 4096, 0, os.path.join(ROOT, "work", "route_stats.bin").encode(), 0, 0)
tok = q4tok.Q4Tokenizer(MODEL)
nv = L.q4e_api_n_vocab(E)
buf = (F * nv)()
text = open(os.path.join(ROOT, "bench", "eval", "heldout_v1.txt"), encoding="utf-8").read().split("\n=====\n")
start = tok.encode("<|endoftext|>")
tn = tb = 0
for w, t in enumerate(text[:4]):
    t = t[:int(os.environ.get("NCHARS", 1200))]
    ids = start + tok.encode(t)
    L.q4e_api_reset(E)
    nll = 0.0
    for i in range(len(ids) - 1):
        L.q4e_api_step_logits(E, ids[i], buf)
        x = np.frombuffer(buf, dtype=np.float32).astype(np.float64)
        m = x.max()
        nll += (m + math.log(np.exp(x - m).sum())) - x[ids[i + 1]]
    b = len(t.encode("utf-8"))
    tn += nll; tb += b
    print(f"finestra {w}: {len(ids)} token, {b} byte, {nll / math.log(2) / b:.4f} bit/byte", flush=True)
print(f"Qwen4 ({os.environ.get('Q4E_OVERRIDE') and 'overlay' or 'base'}) complessivo: {tn / math.log(2) / tb:.4f} bit/byte")
L.q4e_api_free(E)
