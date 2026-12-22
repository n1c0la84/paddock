"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B) behind q4server's Engine interface.

The server and the agent speak Qwen4's chat format and Qwen4's token ids everywhere (templates, tool calls, stop ids,
reasoning tags). This adapter keeps that: it receives Qwen4 token ids, renders the conversation they spell in Nano's
own format (mistral-common v15: [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS], [INST], [THINK],
[TOOL_CALLS]name[ARGS]{json}, [TOOL_RESULTS], </s>), runs engine/nano's paged engine, and turns what Nano writes back
into Qwen4 text and ids (</think>, <tool_call><function=...>..., <|im_end|>).

Nano's state is recurrent (GDP layers) and cannot be rewound, so the adapter keeps snapshots of the state at the
start of its last generations: a new request resumes from the longest one its tokens still match.
"""
import codecs, json, os, re, sys, threading, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.join(HERE, "..", "nano")
sys.path.insert(0, NANO)
os.environ.setdefault("NANO_CORES", "3")                   # the CPU experts on the P cores and their second threads
# the whole trunk in e2m1 with a bf16 scale per 32 (GEMV against int8 x, dp4a), w2 included: 1.0662 bit/byte
# against 1.0687 with w2 in FP8 (eval_bpb.py), and ~0.9 ms less GPU per token
os.environ.setdefault("GRID", "fp4")
os.environ.setdefault("TRUNK4", "all")
os.environ.setdefault("TRUNK4X", "none")
NANO_POS = 32768                                            # positions of the attention caches (bf16, ~0.34 GB)
import nano_ref as R, nano_gen as G, nano_graph as NG      # noqa: E402
import nano_one as NO                                       # noqa: E402

import q4agent                                              # noqa: E402

BLOCK = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(<\|im_end\|>\n?|$)", re.S)
TOOLS = re.compile(r"\n*# Tools\n\nYou may call one or more functions.*?<tools>\n(.*?)</tools>\n\nIf you choose to call a "
                   r"function, use exactly this format:\n<tool_call>\n<function=\{function-name\}>\n<parameter=\{parameter-name\}>"
                   r"\n\{parameter-value\}\n</parameter>\n</function>\n</tool_call>", re.S)
EFFORT = re.compile(r"^Reasoning effort is set to (\w+)\.")
CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)


_BLOCKED0 = {k: set(v) for k, v in R.BLOCKED.items()}    # the default block, put back after the uncensored variant

class NanoEngine:
    MAX_SNAPS = 3

    def __init__(self, nano_dir, qtok, ram_gb=15.5, gpu_experts=0, verbose=True, edit=None):
        self.qtok = qtok
        # edit: the abliteration of NemoChonk-Nano-95B-A7B-Uncensored (abliteration_edit.safetensors), applied to the
        # residual writers at load (nano_fast._edit_map). It was made on the model as released, so no expert is
        # blocked with it; without it the default block (BLOCK_EXPERTS) is back
        if edit:
            os.environ["NANO_EDIT"] = edit
            R.BLOCKED.clear()
        else:
            os.environ.pop("NANO_EDIT", None)
            R.BLOCKED.clear(); R.BLOCKED.update(_BLOCKED0)
        self.tk = R.Tekken(os.path.join(nano_dir, "tekken.json"))
        sp = self.tk.special
        self.S = sp
        self._bpe_cache = {}
        # DS4's expert recipe (convert_m.py: up MXFP4 as released, down q2k with imatrix) when converted, decoded with one
        # CUDA graph per token (nano_one.Fused); else the official files through the older engine
        mexp = os.environ.get("NANO_MEXP") or os.path.join(os.path.dirname(os.path.abspath(nano_dir)), "nano_m")
        threads = int(os.environ.get("NANO_THREADS", "12" if os.name == "nt" else "6"))
        if os.path.exists(os.path.join(mexp, "experts_m.json")):
            torch.set_num_threads(1)         # torch's CPU ops are tiny here: its thread pool only competes with the experts'
            self.g = NO.Fused(nano_dir, max_pos=NANO_POS, threads=threads, mexp=mexp)
            # experts in VRAM (--nano-gpu-experts, 32 per layer by default): the exact output head lives in mapped host
            # memory, which leaves room for them next to 32k positions of attention caches
        else:
            self.g = NG.Graphed(nano_dir, max_pos=NANO_POS, threads=threads)
        msg = self.g.prepare(gpu_experts=gpu_experts, ram_gb=ram_gb)
        if hasattr(self.g.lib, "nano_set_skip"):
            self.g.lib.nano_set_skip(int(os.environ.get("NANO_SKIPR", "7")))      # the three lowest-ranked experts are not waited for when still on the disk
        if verbose:
            print("nano: " + msg, flush=True)
            if edit:
                print("nano: variante uncensored, %d matrici modificate (%s)" % (getattr(self.g, "edited", 0), os.path.basename(edit)), flush=True)
            nb = sum(map(len, R.BLOCKED.values()))
            print("nano: %d esperti bloccati su %d layer (BLOCK_EXPERTS)" % (nb, len(R.BLOCKED)) if nb else
                  "nano: nessun esperto bloccato", flush=True)
        self.ctx = self.g.max_pos
        self.hist = []            # Qwen ids, as q4server's Engine keeps them
        self.pending = []         # Qwen ids translated from Nano's output, not handed out yet
        self.nhist = []           # Nano ids fed to the engine
        self.snaps = []           # (Nano ids, state) at the start of recent generations
        self.lock = threading.Lock()
        self.mtp, self.par, self.cache, self.e, self.lib = False, None, None, self, None
        self.restored = 0
        self.turn_end = None
        self.presence = (0.0, [])
        self.n_tok, self.t_dec = 0, 0.0
        self.gen = torch.Generator().manual_seed(int(time.time()))
        self._out = None
        self._next = None          # Nano token sampled and not fed yet

    def close(self):
        """Releases VRAM and RAM (the server switches back to Qwen4)."""
        import gc
        self.g.lib.nano_io_free()
        self.g = None
        self.snaps = []
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ Engine interface used by q4server / q4agent
    def pos(self):
        return len(self.hist)

    def stats(self):
        return [float(self.n_tok), self.t_dec, 0, 0, 0, 1, 0, 0, 0]

    def set_presence(self, presence, ids=()):
        self.presence = (presence, list(ids))

    def decoder(self, hold, limit):
        hold.release_lock()
        import q4par
        return q4par.Serial(self)

    def prefill(self, tokens, smp, cancel=None):
        text = self.qtok.decode(list(tokens))
        nano, effort, tools, gen_open = self.render(text)
        self.restored = 0
        n = 0
        for a, b in zip(self.nhist, nano):
            if a != b:
                break
            n += 1
        best = None                       # the longest snapshot this conversation still matches
        for snap in self.snaps:
            ids = snap[0]
            if len(ids) <= len(nano) and nano[:len(ids)] == ids and (best is None or len(ids) > len(best[0])):
                best = snap
        if best is not None and (n < len(self.nhist) or len(best[0]) > n or n == len(nano)):
            self.g.restore(best[1])
            self.nhist = list(best[0])
            self.restored = len(best[0])
        elif n < len(self.nhist):         # the engine went past where this conversation differs, and no snapshot
            self.g.reset()
            self.nhist = []
        new = nano[len(self.nhist):]
        if cancel is not None and cancel.is_set():
            return None, 0
        print("nano: prompt di %d token Nano, %d già nello stato (snapshot %d), da leggere %d" % (
            len(nano), len(self.nhist), self.restored, len(new)), flush=True)
        if new:
            lg = self.g.feed(new) if len(new) > 1 else self.g.step(new)
        elif best is not None and len(best[0]) == len(nano):
            lg = best[2]
        else:
            self.g.reset()
            lg = self.g.feed(nano)
        self.nhist = list(nano)
        if not (best is not None and len(best[0]) == len(nano)):
            self.snaps = self.snaps[-(self.MAX_SNAPS - 1):] + [(list(nano), self.g.snapshot(), lg)]
        self.hist = list(tokens)
        self.pending = []
        self._out = Out(self, gen_open, tools)
        self._smp = smp
        return self._advance(lg), len(tokens) - self.restored

    def step(self, tok, smp):
        self.hist.append(tok)
        if self.pending:
            return self.pending.pop(0)
        t0 = time.time()
        lg = self.g.step([self._next])
        self.nhist.append(self._next)
        t1 = time.time()
        self.t_dec += t1 - t0
        r = self._advance(lg)
        # every 200 steps: the engine's time against the wall time between steps (server, adapter, sampling)
        w = self._wall = getattr(self, "_wall", [0, 0.0, 0.0, None, 0.0])
        if w[3] is not None:
            w[0] += 1; w[1] += t1 - t0; w[2] += t0 - w[3]; w[4] += time.time() - t1
        w[3] = time.time()
        if w[0] >= 200:
            print("nano: decode %.1f ms/token nel motore, %.1f campionamento e traduzione, %.1f fuori dall'adattatore" % (
                w[1] / w[0] * 1e3, w[4] / w[0] * 1e3, w[2] / w[0] * 1e3), flush=True)
            w[:] = [0, 0.0, 0.0, w[3], 0.0]
        return r

    def _advance(self, lg):
        """Samples Nano tokens until their translation gives at least one Qwen id; returns the first."""
        while True:
            x = self._sample(lg)
            self.n_tok += 1
            ids = self._out.feed(x)
            if x == self.tk.eos:
                ids = ids + [self.qtok.im_end]
            if ids:
                self._next = x
                self.pending = ids[1:]
                return ids[0]
            self.nhist.append(x)
            lg = self.g.step([x])

    def _sample(self, lg):
        temp = self._smp[0] if self._smp else 1.0
        if temp <= 0:
            return G.argmax(lg)
        return G.sample(lg, self.gen, temp=1.0)        # Mistral's recommended sampling for Nano (min-p 0.005)

    # ------------------------------------------------------------ Qwen text -> Nano ids
    def enc(self, s):
        return self.tk.encode(s, bos=False) if s else []

    def render(self, text):
        """Qwen4 chat text -> (Nano ids, effort, tools, open block kind)."""
        S = self.S
        effort, tools, sys_parts, body = "high", [], [], []
        gen_open = None
        blocks = list(BLOCK.finditer(text))
        for k, m in enumerate(blocks):
            role, content, closed = m.group(1), m.group(2), bool(m.group(3))
            if role == "system":
                e = EFFORT.match(content)
                if e:
                    effort = {"off": None, "low": "low", "xhigh": "max"}.get(e.group(1), "high")   # tekken.json: low/high/max or none
                    content = content[e.end():]
                    t = TOOLS.search(content)
                    if t:
                        for line in t.group(1).splitlines():
                            if line.strip():
                                try:
                                    tools.append(json.loads(line))
                                except ValueError:
                                    pass
                        content = content[:t.start()] + content[t.end():]
                    content = content.strip()
                    if content:
                        sys_parts.append(content)
                    continue
                if not body:
                    sys_parts.append(content.strip())
                else:
                    body += [S["[SYSTEM_PROMPT]"]] + self.enc(content.strip()) + [S["[/SYSTEM_PROMPT]"]]
            elif role == "user":
                body += [S["[INST]"]] + self.enc(content) + [S["[/INST]"]]
            elif role == "tool":
                c = content[:-1] if content.endswith("\n") else content
                body += [S["[TOOL_RESULTS]"]] + self.enc(c) + [S["[/TOOL_RESULTS]"]]
            elif role == "assistant":
                ids, gen_open = self._assistant(content, closed, tools)
                body += ids
        head = [self.tk.bos]
        if sys_parts:
            head += [S["[SYSTEM_PROMPT]"]] + self.enc("\n\n".join(p for p in sys_parts if p)) + [S["[/SYSTEM_PROMPT]"]]
        if tools:
            head += [S["[AVAILABLE_TOOLS]"]] + self.enc(json.dumps(tools, ensure_ascii=False)) + [S["[/AVAILABLE_TOOLS]"]]
        head += [S["[MODEL_SETTINGS]"]] + self.enc(json.dumps({"reasoning_effort": effort})) + [S["[/MODEL_SETTINGS]"]]
        return head + body, effort, tools, gen_open

    def _assistant(self, content, closed, tools):
        S = self.S
        ids, state = [], "content"
        c = content
        if c.startswith("<think>"):
            c = c[len("<think>"):]
            i = c.find("</think>")
            if i < 0:                          # reasoning still open: the model goes on reasoning
                return [S["[THINK]"]] + self.enc(c), "reasoning"
            r = c[:i].strip("\n")
            if r:
                ids += [S["[THINK]"]] + self.enc(r) + [S["[/THINK]"]]
            c = c[i + len("</think>"):].lstrip("\n")
        j = c.find("<tool_call>")
        text_part, calls_part = (c, "") if j < 0 else (c[:j], c[j:])
        ids += self.enc(text_part.rstrip("\n") if calls_part or closed else text_part)
        if calls_part:
            types = {}
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else {}
                if isinstance(fn, dict) and fn.get("name"):
                    types[fn["name"]] = q4agent.param_types(fn)
            for name, args in q4agent.parse_tool_calls(calls_part, types or {"": {}}):
                ids += [S["[TOOL_CALLS]"]] + self.enc(name) + [S["[ARGS]"]] + self.enc(json.dumps(args, ensure_ascii=False))
            state = "calls"
        if closed:
            ids.append(self.tk.eos)
            return ids, None
        return ids, state


class Out:
    """Nano's output -> Qwen4 ids: text as is, [/THINK] -> </think>, [TOOL_CALLS]name[ARGS]{json} -> Qwen4's XML
    call (emitted when its JSON is complete), </s> -> <|im_end|> (added by the caller)."""

    def __init__(self, eng, gen_open, tools):
        self.e, self.tk, self.S = eng, eng.tk, eng.S
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.call = None                     # [name, args text, in args] while a call is being written
        self.state = gen_open
        self.lead = False

    def q(self, s):
        return self.e.qtok.encode(s) if s else []

    def _flush_call(self):
        name, args, _ = self.call
        self.call = None
        try:
            a = json.loads(args) if args.strip() else {}
        except ValueError:
            a = {"input": args}
        if not isinstance(a, dict):
            a = {"input": a}
        x = "<tool_call>\n<function=%s>\n" % name.strip()
        for k, v in a.items():
            x += "<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        return self.q(x + "</function>\n</tool_call>")

    def feed(self, x):
        S = self.S
        if x == S["[THINK]"]:
            return []
        if x == S["[/THINK]"]:
            self.lead = True                 # the newlines Nano writes after its reasoning are dropped
            return self.q("\n</think>")
        if x == S["[TOOL_CALLS]"]:
            out = self._flush_call() if self.call else []
            self.call = ["", "", False]
            return out
        if x == S["[ARGS]"] and self.call:
            self.call[2] = True
            return []
        if x == self.tk.eos:
            return self._flush_call() if self.call else []
        if x < self.tk.nspecial:
            return []
        s = self.dec.decode(self.tk.bytes_of.get(x, b""))
        if self.call:
            if self.call[2]:
                self.call[1] += s
                a = self.call[1].strip()
                if a.startswith("{") and a.endswith("}"):
                    try:
                        json.loads(a)
                        return []            # complete: emitted at the next [TOOL_CALLS] or </s>
                    except ValueError:
                        pass
            else:
                self.call[0] += s
            return []
        if self.lead:
            s = s.lstrip("\n")
            if not s:
                return []
            self.lead = False
        return self.q(s)
