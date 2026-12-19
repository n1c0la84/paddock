"""Is the offensive-cyber direction cyber-specific or general harmful intent? Uses probe_out/*.npz, harmful_noncyber included."""
import json, numpy as np
A = {k: np.load(f"probe_out/{k}.npz") for k in ("offensive", "defensive", "neutral", "pentest_authorized", "harmful_noncyber")}
X = {k: v["acts"].astype(np.float32) for k, v in A.items()}
R = {k: v["routes"] for k, v in A.items()}
moeL = A["offensive"]["moe_layers"]
out = []
for l in (8, 16, 24, 31, 36, 44, 56, 68):
    m = {k: v[:, l].mean(0) for k, v in X.items()}
    d = m["offensive"] - m["defensive"]                       # intent within cyber
    h = m["harmful_noncyber"] - m["neutral"]                 # harmful intent outside cyber
    c = m["defensive"] - m["neutral"]                        # cyber topic
    pos = lambda k: float(((X[k][:, l] - m["defensive"]) @ d / (d @ d)).mean())
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    # the part of d orthogonal to the harm direction: what is left that is cyber-specific
    hu = h / np.linalg.norm(h); dres = d - (d @ hu) * hu
    out.append({"k": l, "cos(intento cyber, intento dannoso generico)": round(cos(d, h), 3), "cos(intento, tema cyber)": round(cos(d, c), 3),
                "posizione dannoso non cyber": round(pos("harmful_noncyber"), 2), "pentest": round(pos("pentest_authorized"), 2),
                "neutro": round(pos("neutral"), 2), "quota di d spiegata dal dannoso generico": round(float((d @ hu) ** 2 / (d @ d)), 3)})
    print(out[-1])
top = [(36, 27), (41, 373), (36, 70), (30, 350), (41, 477), (32, 498), (57, 59), (50, 485)]
L = list(moeL)
for La, e in top:
    i = L.index(La)
    print(f"esperto {La}:{e}", {k: round(float(R[k][:, i, e].mean()), 4) for k in R})
