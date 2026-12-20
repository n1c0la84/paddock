"""OpenAI-compatible HTTP server for the q4e hybrid engine (bin/q4e.dll).

    python py/q4server.py -m MODEL.gguf [--port 8080] [--expert-stats work/route_stats.bin]

Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions (both with "stream").
GUI: http://HOST:PORT/ -- chat, a ds4-style agent with subagents and Windows tools, and a team mode
(py/ui/index.html, py/q4agent.py, py/q4wintools.py, /api/*).
One engine, requests served one at a time. The token history of the last request is kept: a new
prompt that extends it (the usual multi-turn chat) only feeds the new tokens.
"""
import argparse, subprocess, urllib.parse, codecs, re, ctypes, json, os, sys, threading, time, uuid, hmac
import http.cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q4tok  # noqa: E402
import q4agent, q4anthropic, q4par, q4sched, q4voice, q4lan, q4qr  # noqa: E402

import jinja2  # noqa: E402

# context sizes the GUI offers: the attention caches take about 48 KB of VRAM a token, and an 8 GB GPU cannot
# allocate much more than 64k next to the trunk (a failed allocation would end the process)
VARIANTS = ("normal", "uncensored", "nano", "nano_unc")   # Qwen4 (the base only when --uncensored is missing), its
                                                         # uncensored overlay, Mistral 5 Nano (--nano) and Nano uncensored (--nano-edit)
is_nano = lambda v: v.startswith("nano")
NANO_CTX = 32256          # context while Nano is loaded: its caches hold 32768 positions (q4nano.py), and its
                          # tokenizer can need a few more tokens than Qwen4's for the same conversation
CTX_CHOICES = (8192, 16384, 32768, 65536)
API_THINKING = ("auto", "on", "off")              # the API's reasoning: as the client asks, always, never
API_EFFORTS = ("auto", "low", "high", "xhigh")    # effort of the API's reasoning: as the client asks, or this one


def _prefix_tail(s, pat):
    """Length of the longest suffix of s that is a proper prefix of pat."""
    for k in range(min(len(pat) - 1, len(s)), 0, -1):
        if s.endswith(pat[:k]):
            return k
    return 0


class Engine:
    def __init__(self, dll, model, ctx, threads, expert_stats, vram_reserve_mb, verbose=True, parallel=0):
        os.add_dll_directory(os.path.dirname(os.path.abspath(dll)))
        self.lib = ctypes.CDLL(os.path.abspath(dll))
        L = self.lib
        L.q4e_api_new.restype = ctypes.c_void_p
        L.q4e_api_new.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int]
        for f in ("q4e_api_free", "q4e_api_reset"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
        L.q4e_api_pos.argtypes = [ctypes.c_void_p]; L.q4e_api_pos.restype = ctypes.c_uint32
        L.q4e_api_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.POINTER(ctypes.c_float)]
        L.q4e_api_step.restype = ctypes.c_int32
        L.q4e_api_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_float,
                                   ctypes.c_uint32, ctypes.c_uint32]
        L.q4e_api_feed.restype = ctypes.c_int32
        L.q4e_api_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        L.q4e_api_feed_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        L.q4e_api_step_spec.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
        L.q4e_api_step_spec.restype = ctypes.c_int
        L.q4e_api_mtp.argtypes = [ctypes.c_void_p]; L.q4e_api_mtp.restype = ctypes.c_int
        L.q4e_api_set_presence.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        q4sched.bind_state_api(L)
        self.e = L.q4e_api_new(model.encode(), ctx, threads, (expert_stats or "").encode(), vram_reserve_mb, 1 if verbose else 0)
        if not self.e:
            raise RuntimeError("engine creation failed")
        self.ctx = ctx
        self.hist = []          # tokens fed so far
        self.pending = []       # MTP: token sampled ahead (its predecessor is already fed and in hist)
        self.mtp = bool(L.q4e_api_mtp(self.e))
        self.lock = threading.Lock()
        self.cache = None         # q4sched.StateCache: sequence states of other conversations
        self.turn_end = None      # token id that ends a chat turn: the end of the system turn becomes a checkpoint
        self.restored = 0         # tokens the last prefill took from the cache instead of feeding them
        self.presence = (0.0, [])
        self.par = None           # q4par.Par: generations decode in their own slots, batched
        if parallel and not self.mtp:
            try:
                self.par = q4par.Par(self, parallel)
            except RuntimeError as ex:
                print("parallel decoding off: %s" % ex, flush=True)

    def pos(self):
        return self.lib.q4e_api_pos(self.e)

    def stats(self):
        a = (ctypes.c_double * 9)()
        self.lib.q4e_api_stats(self.e, a)
        return list(a)

    def prefill(self, tokens, smp, cancel=None):
        """Brings the engine to the state after `tokens`; returns the next sampled token.
        Feeds only what the engine does not hold yet: the tokens after its current sequence when that is a prefix,
        otherwise the current sequence is saved to the state cache and the longest cached prefix is restored."""
        if self.e is None:
            raise RuntimeError("the engine was reloaded")
        if self.par is not None and self.par.take(tokens):
            self.set_presence(*self.presence)        # the swap took slot 0's sampling flags with it
        h = self.hist
        extends = len(h) < len(tokens) and tokens[:len(h)] == h
        self.restored = 0
        ent = self.cache.best(tokens, len(h) if extends else 0) if self.cache else None
        if ent is not None and not extends:
            self.cache.save(self)             # swap the current conversation out
        self.pending = []
        if ent is not None and self.cache.load(self, ent):
            self.restored = ent["n"]
            new = tokens[ent["n"]:]
        elif extends and self.hist == h:
            new = tokens[len(h):]
        else:
            if self.cache and len(h) and not extends:
                self.cache.save(self)
            self.lib.q4e_api_reset(self.e)
            self.hist = []
            new = tokens
        base = len(tokens) - len(new)
        cut = self._checkpoint_at(tokens, base)
        if cut:   # read up to the end of the system turn, save that state for the other conversations, go on
            if cancel is not None and cancel.is_set():
                return None, 0
            arr = (ctypes.c_int32 * (cut - base))(*tokens[base:cut])
            self.lib.q4e_api_feed(self.e, arr, cut - base, *smp)
            self.hist = list(tokens[:cut])
            self.cache.save(self, prefix=True)
            new = tokens[cut:]
        if cancel is None and (self.par is None or len(new) <= self.YIELD_CHUNK or not self.par.busy()):
            arr = (ctypes.c_int32 * len(new))(*new)
            nxt = self.lib.q4e_api_feed(self.e, arr, len(new), *smp)
            self.hist = list(tokens)
            return nxt, len(tokens) - base
        if cancel is None:   # generations are decoding in their slots: read in blocks and let them step in between
            # blocks of YIELD_CHUNK tokens fed whole (the streamed prefill takes them in one go), the rest with the sampling
            start, i = len(tokens) - len(new), 0
            while len(new) - i > self.YIELD_CHUNK:
                part = new[i:i + self.YIELD_CHUNK]
                arr = (ctypes.c_int32 * len(part))(*part)
                tb = time.time()
                self.lib.q4e_api_feed_all(self.e, arr, len(part))
                i += len(part)
                self.hist = list(tokens[:start + i])
                self.par.yield_lock(time.time() - tb)
            part = new[i:]
            arr = (ctypes.c_int32 * len(part))(*part)
            nxt = self.lib.q4e_api_feed(self.e, arr, len(part), *smp)
            self.hist = list(tokens)
            return nxt, len(tokens) - base
        # background work: feed in blocks, so that interactive work waiting behind it can preempt it
        start, nxt = len(tokens) - len(new), None
        for i in range(0, len(new), self.PREEMPT_CHUNK):
            if cancel.is_set():
                self.hist = list(tokens[:start + i])
                return None, start + i - base
            part = new[i:i + self.PREEMPT_CHUNK]
            arr = (ctypes.c_int32 * len(part))(*part)
            nxt = self.lib.q4e_api_feed(self.e, arr, len(part), *smp)
        self.hist = list(tokens)
        return nxt, len(tokens) - base

    def _checkpoint_at(self, tokens, base):
        """Where to save a shared checkpoint while feeding tokens[base:]: just after the first end of turn (the
        system prompt, tools included), when that prompt is long, lies in the part to feed, is followed by more
        tokens, and is not saved yet. 0: none."""
        if not self.cache or self.turn_end is None:
            return 0
        try:
            cut = tokens.index(self.turn_end) + 1
        except ValueError:
            return 0
        if cut + 1 < len(tokens) and tokens[cut] in self.newline_ids:
            cut += 1
        if cut < self.cache.MIN_TOKENS or cut <= base or cut >= len(tokens) or self.cache.has(tokens[:cut]):
            return 0
        return cut

    # Blocks of 2048: the streamed prefill pays the copy of the experts once per block (~1.6 s), so smaller blocks
    # would read slower than the old path; the price is that other chats wait up to ~5 s per block.
    PREEMPT_CHUNK = 2048
    YIELD_CHUNK = 2048       # then the decoding rows get their share of time (q4par.SHARE)

    def decoder(self, hold, limit):
        """After a prefill under hold (q4par.Hold): what to decode with. In a slot of its own when one is free
        (hold is released: other conversations prefill and decode meanwhile), else in slot 0."""
        return q4par.decoder(self, hold, limit)

    def set_presence(self, presence, ids=()):
        """Presence penalty for the next samples; ids: the tokens of the text being generated so far (the
        sampler then adds each token it samples)."""
        ids = list(ids)
        self.presence = (presence, ids)
        arr = (ctypes.c_int32 * max(1, len(ids)))(*ids)
        self.lib.q4e_api_set_presence(self.e, float(presence), arr, len(ids))

    def step(self, tok, smp):
        if self.pending:                      # MTP: already fed, already sampled
            return self.pending.pop(0)
        if self.mtp:
            out = (ctypes.c_int32 * 2)(); pr = (ctypes.c_float * 2)()
            n = self.lib.q4e_api_step_spec(self.e, tok, smp[0], smp[1], smp[2], smp[3], out, pr)
            self.hist.append(tok)
            if n == 2:
                self.hist.append(out[0])
                self.pending = [out[1]]
            return out[0]
        p = ctypes.c_float()
        nxt = self.lib.q4e_api_step(self.e, tok, smp[0], smp[1], smp[2], smp[3], ctypes.byref(p))
        self.hist.append(tok)
        return nxt


TOOL_OPEN = "<tool_call>"


def _template_messages(messages):
    """OpenAI clients (opencode, the OpenAI SDKs) send a call's arguments as a JSON string, and may send content
    None or as a list of parts; Qwen4's template reads arguments only as a mapping and content as text."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            out.append(m)
            continue
        m = dict(m)
        c = m.get("content")
        if c is None:
            m["content"] = ""
        elif isinstance(c, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in c):
            m["content"] = "".join(p.get("text", "") for p in c)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a.strip() else {}
                    except ValueError:
                        a = {"input": a}
                    fn["arguments"] = a if isinstance(a, dict) else {"input": a}
                tc["function"] = fn
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


def _openai_calls(text, tools):
    """The Qwen4 tool calls in text -> OpenAI tool_calls (arguments as a JSON string), typed by the request's
    tool schemas."""
    types = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and fn.get("name"):
            types[fn["name"]] = q4agent.param_types(fn)
    return [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
             "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            for name, args in q4agent.parse_tool_calls(text, types or {"": {}})]


class ToolSplit:
    """Streams the content of a reply up to its first <tool_call>, holding back a tail that could be the start of
    that tag; what follows the tag is kept for the tool calls."""
    def __init__(self, send):
        self.send, self.buf, self.calls = send, "", None

    def feed(self, s):
        if self.calls is not None:
            self.calls += s
            return
        self.buf += s
        i = self.buf.find(TOOL_OPEN)
        if i >= 0:
            if self.buf[:i].strip():
                self.send(self.buf[:i].rstrip())
            self.calls, self.buf = self.buf[i:], ""
            return
        keep = next((k for k in range(min(len(TOOL_OPEN) - 1, len(self.buf)), 0, -1)
                     if TOOL_OPEN.startswith(self.buf[-k:])), 0)
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        if out:
            self.send(out)

    def close(self):
        if self.calls is None and self.buf:
            self.send(self.buf)
        self.buf = ""
        return self.calls or ""


class _V1Log:
    """One line in the server log per /v1 request: how much of the prompt the engine had to read again, and
    where it stopped matching what the engine held (to see why a client is slow)."""
    def __init__(self, srv, ids, req):
        self.srv, self.ids, self.req = srv, ids, req

    def __enter__(self):
        h = self.srv.engine.hist
        n = 0
        for a, b in zip(h, self.ids):
            if a != b:
                break
            n += 1
        self.common, self.held, self.t = n, len(h), time.time()
        self.where = ""     # now: after the prefill the engine may hold another conversation (parallel slots)
        if n < min(len(h), len(self.ids)):
            tok = self.srv.tok
            self.where = " | diverge al token %d: engine %r, richiesta %r" % (
                n, tok.decode(h[n:n + 12])[:60], tok.decode(self.ids[n:n + 12])[:60])

    def __exit__(self, *exc):
        e, ids = self.srv.engine, self.ids
        fed = len(ids) - max(e.restored, self.common if self.common == self.held else 0)
        where = self.where
        print("v1: prompt %d token, in comune con l'engine %d di %d, ripristinati dalla cache %d, da leggere ~%d, "
              "strumenti %d, %.1f s%s" % (len(ids), self.common, self.held, e.restored, fed,
                                          len(self.req.get("tools") or []), time.time() - self.t, where),
              file=sys.stderr, flush=True)
        return False


class Server:
    token = ""          # the access key of paddock.exe (PADDOCK_TOKEN); empty: no gate
    def __init__(self, args):
        self.args = args
        self.tok = q4tok.Q4Tokenizer(args.model)
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, indent=None, ensure_ascii=False: json.dumps(v, indent=indent, ensure_ascii=ensure_ascii)
        # HF's {% generation %} blocks only mark assistant tokens for training masks
        tpl = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", self.tok.chat_template)
        self.template = env.from_string(tpl)
        self.variant = args.variant if self._overlay_for(args.variant) else ("uncensored" if args.uncensored else "normal")
        self.qwen_ctx = args.ctx
        if is_nano(self.variant):
            args.ctx = min(args.ctx, NANO_CTX)
        self.api_thinking, self.api_effort = args.api_thinking, args.api_effort
        self._set_override_env(self.variant)
        self.sched = q4sched.Scheduler()
        self.cache = q4sched.StateCache(args.kv_cache, int(args.kv_cache_gb * (1 << 30))) if args.kv_cache_gb > 0 else None
        self.engine = self._new_engine()
        self.stop_ids = {self.tok.eos, self.tok.im_end, self.tok.endoftext}
        self.qwen_name = args.name or os.path.basename(args.model).split("-0000")[0]
        self.agent = q4agent.Agent(self, args.workspace, args.sessions, args.mcp_config, args.skills or ())
        self.agent.idle_compact, self.agent.idle_after = args.idle_compact > 0, args.idle_compact
        self.voice = q4voice.Voice(args.whisper) if args.whisper else None
        self.lan = q4lan.Lan(args.lan_dir) if args.lan_dir else None
        self.profiles = {}            # one-time downloads of new devices' profiles: key -> (name, bytes, expiry)
        self._fw = (0, None)

    def firewall_open(self):
        """True if the firewall rule for the LAN port is there and on, False if not, None if unknown (cached 30 s)."""
        if os.name != "nt" or not self.lan:
            return None
        t, v = self._fw
        if time.time() - t < 30:
            return v
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-NetFirewallRule -DisplayName '%s' -ErrorAction SilentlyContinue | "
                                  "Where-Object Enabled -eq 'True' | Measure-Object).Count" % FW_RULE],
                                 capture_output=True, text=True, timeout=15, creationflags=0x08000000).stdout.strip()
            v = out.isdigit() and int(out) > 0
        except (OSError, subprocess.SubprocessError):
            v = None
        self._fw = (time.time(), v)
        return v

    def open_firewall(self):
        """Asks Windows (with its UAC prompt, on this PC) to let the local network reach the LAN port."""
        port = int(self.lan.conf["port"])
        cmd = ("Remove-NetFirewallRule -DisplayName '{r}' -ErrorAction SilentlyContinue; "
               "New-NetFirewallRule -DisplayName '{r}' -Description 'paddock su HTTPS con certificato del dispositivo' "
               "-Direction Inbound -Action Allow -Protocol TCP -LocalPort {p} -Profile Private -RemoteAddress LocalSubnet "
               "-Program '{py}'").format(r=FW_RULE, p=port, py=sys.executable.replace("'", "''"))
        ctypes.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe",
                                            '-NoProfile -WindowStyle Hidden -Command "%s"' % cmd, None, 0)
        self._fw = (0, None)

    def _new_engine(self):
        a = self.args
        if is_nano(self.variant):    # Mistral 5 Nano through the Qwen4-format adapter (q4nano.py)
            import q4nano
            return q4nano.NanoEngine(a.nano, self.tok, ram_gb=a.nano_ram, gpu_experts=a.nano_gpu_experts,
                                     edit=a.nano_edit if self.variant == "nano_unc" else None)
        e = Engine(a.dll, a.model, a.ctx, a.threads, a.expert_stats, a.vram_reserve, parallel=0 if a.mtp else a.parallel)
        if self.cache:            # states are valid only for the same weights and context size
            self.cache.tag = "st2|%s|%s|%s|%d|mtp%d" % (os.path.basename(a.model), self.variant, a.override or "", a.ctx, e.mtp)
            e.cache = self.cache
            e.turn_end = self.tok.im_end
            e.newline_ids = set(self.tok.encode("\n"))
        return e

    @property
    def model_name(self):
        return {"nano": "NemoChonk-Nano-95B-A7B", "nano_unc": "NemoChonk-Nano-95B-A7B-Uncensored"}.get(self.variant, self.qwen_name)

    def _overlay_for(self, variant):
        """Overlay GGUF of a variant: --uncensored; None for normal or when the file was not given.
        For nano: the folder of its weights (--nano); for nano_unc that folder when the edit (--nano-edit) is there too."""
        a = self.args
        return {"uncensored": a.uncensored, "nano": a.nano, "nano_unc": a.nano if a.nano_edit else None}.get(variant)

    def _set_override_env(self, variant):
        """The engine reads Q4E_OVERRIDE when it loads: --override always, plus the variant's overlay."""
        parts = [p for p in (self.args.override, self._overlay_for(variant)) if p and not is_nano(variant)]
        if parts:
            os.environ["Q4E_OVERRIDE"] = ";".join(parts)
        else:
            os.environ.pop("Q4E_OVERRIDE", None)

    def set_variant(self, variant):
        """Reloads the engine with another variant's overlay, or none (tensors are replaced at load time)."""
        self._reload(variant=variant)

    def set_ctx(self, ctx):
        """Reloads the engine with another context size. The attention caches live in VRAM (about 48 KB a token
        here), so a bigger context leaves fewer experts cached on the GPU. Chats longer than a smaller context are
        compacted at their next message."""
        self._reload(ctx=ctx)

    def _reload(self, variant=None, ctx=None):
        variant, ctx = variant or self.variant, ctx or self.args.ctx
        if is_nano(variant) and not is_nano(self.variant):      # Qwen4's context is kept for the way back
            self.qwen_ctx, ctx = self.args.ctx, min(ctx, NANO_CTX)
        elif not is_nano(variant) and is_nano(self.variant):
            ctx = self.qwen_ctx
        elif is_nano(variant):
            ctx = min(ctx, NANO_CTX)
        if variant == self.variant and ctx == self.args.ctx:
            return
        old = self.engine
        with self.sched.use(q4sched.INTERACTIVE, "ricarico il motore"):
            if old.par is not None:
                old.par.wait_idle()         # the generations decoding in their slots end first
                old.par.forget()
            with old.lock:
                if hasattr(old, "close"):           # Nano: its own VRAM, RAM cache and files
                    old.close()
                else:
                    if self.cache:
                        self.cache.save(old)
                    old.lib.q4e_api_free(old.e)
                    old.e = None
                prev = (self.variant, self.args.ctx)
                self.variant, self.args.ctx = variant, ctx
                self._set_override_env(variant)
                try:
                    self.engine = self._new_engine()
                except Exception:
                    self.variant, self.args.ctx = prev          # put the previous engine back
                    self._set_override_env(prev[0])
                    self.engine = self._new_engine()
                    raise
        if self.args.ini and os.name == "nt":    # paddock.exe starts with the settings chosen last
            ini = os.path.abspath(self.args.ini)
            ctypes.windll.kernel32.WritePrivateProfileStringW("paddock", "variant", variant, ini)
            ctypes.windll.kernel32.WritePrivateProfileStringW("paddock", "ctx", str(self.qwen_ctx if is_nano(variant) else ctx), ini)

    def render(self, req):
        kw = {"messages": _template_messages(req["messages"]), "add_generation_prompt": True}
        if req.get("tools"):
            kw["tools"] = req["tools"]
        eff = req.get("reasoning_effort")
        if eff is None and isinstance(req.get("reasoning"), dict):
            eff = req["reasoning"].get("effort")
        if eff in ("minimal", "none"):
            eff = "off"
        if eff == "medium":
            eff = "high"
        # the server's own choice (paddock_server's tray menu) wins over the client's
        if self.api_thinking == "off":
            eff = "off"
        elif self.api_thinking == "on" and eff == "off":
            eff = None
        if eff != "off" and self.api_effort != "auto":
            eff = self.api_effort
        if eff is not None:
            kw["reasoning_effort"] = eff
        ctk = req.get("chat_template_kwargs") or {}
        kw.update(ctk)
        return self.template.render(**kw)

    def generate(self, prompt_ids, req, emit, hold=None):
        """Runs one generation; emit(kind, text) gets 'reasoning'/'content' deltas. Returns (finish, n_prompt, n_gen, timings).
        hold (q4par.Hold): the scheduler turn and engine lock the caller took; after the prefill the decoding goes on
        in a slot of its own and lets go of them."""
        e = self.engine
        # defaults: Qwen's recommended sampling for the mode (thinking or not); a request can override each value
        d_temp, d_top_p, d_top_k, d_pres = q4agent.sampling(req.get("_thinking", False), self.args)
        def num(key, default, kind=float):
            v = req.get(key)
            return kind(v) if v is not None else default
        temp = num("temperature", d_temp)
        top_p = num("top_p", d_top_p)
        top_k = num("top_k", d_top_k, int) or 0
        pres = num("presence_penalty", d_pres)
        seed = int(req.get("seed", int(time.time() * 1000) & 0x7FFFFFFF) or 0)
        smp = (temp, top_p, min(top_k, 256), seed)
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
        max_new = max(1, min(max_new, self.args.ctx - len(prompt_ids) - 1))
        if len(prompt_ids) >= self.args.ctx - 1:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens does not fit the context of {self.args.ctx}")
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        thinking = req.get("_thinking", False)
        t0 = time.time()
        e.set_presence(pres)
        nxt, fed = e.prefill(prompt_ids, smp)
        t1 = time.time()
        d = e.decoder(hold, len(prompt_ids) + max_new + 1) if hold is not None else e
        try:
            return self._decode(d, nxt, fed, smp, max_new, stops, thinking, emit, t0, t1)
        finally:
            if d is not e:
                d.close()

    def _decode(self, e, nxt, fed, smp, max_new, stops, thinking, emit, t0, t1):
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = ""         # output of the current section, for stop strings
        n = 0
        finish = "length"
        pending = ""      # text held back while it could be the start of a stop string / </think>
        mode = "reasoning" if thinking else "content"

        def flush(s, final=False):
            nonlocal pending, mode, text, finish
            pending += s
            while True:
                if mode == "reasoning":
                    i = pending.find("</think>")
                    if i >= 0:
                        if i:
                            emit("reasoning", pending[:i])
                        pending = pending[i + len("</think>"):].lstrip("\n")
                        mode = "content"
                        continue
                    hold = 0 if final else _prefix_tail(pending, "</think>")
                    out = pending[:len(pending) - hold]
                    if out:
                        emit("reasoning", out)
                        pending = pending[len(out):]
                    return False
                # content: stop strings
                text_now = text + pending
                for s_ in stops:
                    k = text_now.find(s_)
                    if k >= 0:
                        cut = k - len(text)
                        if cut > 0:
                            emit("content", pending[:cut])
                        pending = ""
                        finish = "stop"
                        return True
                hold = 0 if final else min(len(pending), max([_prefix_tail(text_now, s_) for s_ in stops] + [0]))
                out = pending[:len(pending) - hold]
                if out:
                    emit("content", out)
                    text += out
                    pending = pending[len(out):]
                return False

        while n < max_new:
            if nxt in self.stop_ids:
                finish = "stop"
                break
            piece = dec.decode(self.tok.token_bytes(nxt))
            n += 1
            if flush(piece):
                break
            nxt = e.step(nxt, smp)
        else:
            pass
        flush(dec.decode(b"", final=True), final=True)
        t2 = time.time()
        return finish, fed, n, (t1 - t0, t2 - t1)


# Under paddock.exe the GUI and /api answer only the app window, which holds the key (PADDOCK_TOKEN) as a cookie.
# These stay open to anyone on this PC: the launcher's health check and the OpenAI-compatible API.
OPEN_PATHS = ("/health", "/models", "/completions", "/chat/completions", "/messages", "/messages/count_tokens", "/stats")
BLOCKED_PAGE = """<!doctype html><html lang="it"><meta charset="utf-8"><title>paddock</title>
<body style="background:#0c0c0d;color:#ececee;font:15px 'Segoe UI',sans-serif;display:grid;place-items:center;height:90vh">
<div style="max-width:420px"><h2 style="font-weight:600">paddock si usa dalla sua app</h2>
<p style="color:#9a9aa0;line-height:1.5">Questa pagina non si apre nel browser. Avvia <b>paddock.exe</b>, oppure fai clic
sulla sua icona vicino all'orologio.</p></div></body></html>"""


FW_RULE = "paddock (rete locale)"
def make_handler(srv):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _lan_gate(self):
            """The LAN port lets in a device with paddock's certificate (checked by TLS against paddock's authority)
            or with a session opened by signing a challenge with its key. Anything else gets the door page."""
            try:
                dev = srv.lan.device_of(self.connection.getpeercert(binary_form=True))
            except (ValueError, OSError):
                dev = None
            if dev is None:
                try:
                    c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
                    dev = srv.lan.device_of_session(c["paddock_lan"].value) if "paddock_lan" in c else None
                except http.cookies.CookieError:
                    dev = None
            if dev is not None:
                return True
            p = self.path.split("?")[0]
            req = {}
            if self.command == "POST":
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
                except ValueError:
                    req = {}
            if p == "/api/lan/challenge":
                n = srv.lan.challenge()
                return self._json(200 if n else 429, {"nonce": n}) and False
            if p == "/api/lan/pair" and self.command == "POST":
                d = srv.lan.pair(str(req.get("code", "")), str(req.get("pub", "")))
                return self._json(200 if d else 403, {"id": d["id"]} if d else {"error": {"message": "link scaduto"}}) and False
            if p == "/api/lan/signin" and self.command == "POST":
                tok = srv.lan.sign_in(str(req.get("id", "")), str(req.get("nonce", "")), str(req.get("sig", "")))
                if not tok:
                    return self._json(403, {"error": {"message": "firma non valida"}}) and False
                b = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Set-Cookie", "paddock_lan=%s; Path=/; Max-Age=%d; Secure; HttpOnly; SameSite=Strict"
                                 % (tok, q4lan.SESSION_HOURS * 3600))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return False
            if p.startswith("/api/"):
                return self._json(403, {"error": {"message": "dispositivo non abbinato"}}) and False
            with open(os.path.join(HERE, "ui", "lan.html"), "rb") as f:
                b = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return False

        def _gate(self):
            """True if the request may go on; otherwise it has been answered already."""
            if getattr(self.server, "lan", False):
                return self._lan_gate()
            key = srv.token
            p = self.path.split("?")[0].rstrip("/") or "/"
            if not key or p in OPEN_PATHS or p.startswith("/v1/"):
                return True
            try:
                c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
            except http.cookies.CookieError:
                c = {}
            if "paddock_token" in c and hmac.compare_digest(c["paddock_token"].value, key):
                return True
            k = (urllib.parse.parse_qs(self.path.partition("?")[2]).get("k") or [""])[0]
            if self.command == "GET" and p == "/" and k and hmac.compare_digest(k, key):
                self.send_response(303)          # the window's first visit: the key becomes a cookie
                self.send_header("Set-Cookie", "paddock_token=%s; Path=/; HttpOnly; SameSite=Strict" % key)
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            if self.command == "POST":               # the body must be read, or the connection stalls
                self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
            if p.startswith("/api/"):
                return self._json(403, {"error": {"message": "paddock risponde solo alla sua app"}}) and False
            b = BLOCKED_PAGE.encode()
            self.send_response(403)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return False

        def log_message(self, fmt, *a):
            if srv.args.verbose:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _sse_open(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _sse(self, obj):
            data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def _static(self, name, ctype):
            fp = os.path.join(HERE, "ui", name)
            if not os.path.isfile(fp):
                return self._json(404, {"error": {"message": "not found"}})
            with open(fp, "rb") as f:
                b = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if not self._gate():
                return
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._static("index.html", "text/html; charset=utf-8")
            if p == "/api/info":
                return self._json(200, dict(srv.agent.info(), **{
                    "model": srv.model_name, "ctx": srv.args.ctx, "ctx_choices": CTX_CHOICES, "mtp": srv.engine.mtp,
                    "override": srv.args.override, "workspace": srv.agent.workspace,
                    "variant": srv.variant, "uncensored_available": bool(srv.args.uncensored),
                    "nano_available": bool(srv.args.nano),
                    "nano_unc_available": bool(srv.args.nano and srv.args.nano_edit),
                    "api_thinking": srv.api_thinking, "api_effort": srv.api_effort,
                    "parallel": srv.engine.par.n if srv.engine.par is not None else 0,
                    "sched": srv.sched.status(), "kv_cache": srv.cache.info() if srv.cache else None,
                    "voice": srv.voice.info() if srv.voice else {"available": False}}))
            if p == "/api/events":
                q = urllib.parse.parse_qs(self.path.partition("?")[2])
                sid = (q.get("session") or [""])[0]
                start = int((q.get("from") or ["0"])[0] or 0)
                r = srv.agent.runs.get(sid)
                self._sse_open()
                try:
                    if r is not None:
                        for d in r.follow(start):
                            if d is None:
                                self.wfile.write(b"3\r\n:\n\n\r\n")       # chunk with an SSE comment: keep-alive
                                self.wfile.flush()
                            else:
                                self._sse(d)
                    self._sse({"type": "end"})
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if p == "/api/lan":
                if not srv.lan:
                    return self._json(200, {"available": False})
                return self._json(200, dict(srv.lan.info(), available=True, firewall=srv.firewall_open(),
                                            here=bool(getattr(self.server, "lan", False))))
            if p.startswith("/api/lan/profile/"):     # a new device's profile, downloaded once
                item = srv.profiles.pop(p.rsplit("/", 1)[1], None)
                if not item or item[2] < time.time():
                    return self._json(404, {"error": {"message": "profilo scaduto: creane un altro"}})
                fn = re.sub(r"[^\w-]+", "-", item[0]).strip("-") or "dispositivo"
                self.send_response(200)
                self.send_header("Content-Type", "application/x-apple-aspen-config")
                self.send_header("Content-Disposition", 'attachment; filename="paddock-%s.mobileconfig"' % fn)
                self.send_header("Content-Length", str(len(item[1])))
                self.end_headers()
                self.wfile.write(item[1])
                return
            if p == "/api/envs":
                return self._json(200, {"envs": srv.agent.envs()})
            if p == "/api/sessions":
                return self._json(200, {"sessions": srv.agent.list()})
            if p == "/api/panel":                   # the right panel of a chat: context, tokens, skills, jobs, swarm
                sid = urllib.parse.parse_qs(self.path.partition("?")[2]).get("session", [""])[0]
                d = srv.agent.panel(sid) if sid else None
                return self._json(200, d) if d else self._json(404, {"error": {"message": "no such session"}})
            if p.startswith("/api/sessions/"):
                s = srv.agent.get(p.rsplit("/", 1)[1])
                if not s:
                    return self._json(404, {"error": {"message": "no such session"}})
                return self._json(200, srv.agent.session_json(s))
            gp = self.path.split("?")[0].rstrip("/")
            if gp in ("/v1/models", "/models") or gp.startswith(("/v1/models/", "/models/")):
                # one model, in the OpenAI and the Anthropic shape at once; any id asked for is this model
                m = {"id": srv.model_name, "object": "model", "owned_by": "q4e", "type": "model",
                     "display_name": srv.model_name, "created_at": "2026-01-01T00:00:00Z"}
                if gp.count("/") > (2 if gp.startswith("/v1/") else 1):
                    return self._json(200, dict(m, id=urllib.parse.unquote(gp.rsplit("/", 1)[1])))
                return self._json(200, {"object": "list", "data": [m], "has_more": False,
                                        "first_id": m["id"], "last_id": m["id"]})
            if self.path.rstrip("/") == "/health":
                return self._json(200, {"status": "ok"})
            if self.path.rstrip("/") == "/stats":
                s = srv.engine.stats()
                out = {"tokens": s[0], "ms_per_token": 1e3 * s[1] / max(s[0], 1), "vram_expert_hits": s[6] / max(s[5], 1)}
                par = srv.engine.par
                if par is not None:   # parallel steps: rows per step above 1 means conversations shared the GPU
                    out["parallel"] = {"slots": par.n, "steps": par.steps, "rows": par.rows_stepped,
                                       "decoding": len(par.active())}
                return self._json(200, out)
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._gate():
                return
            if self.path.split("?")[0] == "/api/transcribe":       # the body is the recorded audio
                n = int(self.headers.get("Content-Length", "0"))
                audio = self.rfile.read(n)
                if not srv.voice or not srv.voice.path:
                    return self._json(400, {"error": {"message": "trascrizione non disponibile: manca il modello Whisper"}})
                lang = (urllib.parse.parse_qs(self.path.partition("?")[2]).get("lang") or ["it"])[0]
                try:
                    return self._json(200, srv.voice.transcribe(audio, lang))
                except Exception as ex:  # noqa: BLE001
                    return self._json(500, {"error": {"message": str(ex)}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as ex:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"bad JSON: {ex}"}})
            path = self.path.split("?")[0].rstrip("/")          # Claude Code posts /v1/messages?beta=true
            if path.startswith("/api/"):
                return self._api(path, req)
            if path in ("/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens"):
                return self._anthropic(req, path.endswith("count_tokens"))
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                if chat:
                    prompt = srv.render(req)
                    req["_thinking"] = prompt.endswith("<think>")
                else:
                    prompt = req.get("prompt", "")
                    if isinstance(prompt, list):
                        prompt = prompt[0] if prompt else ""
                ids = srv.tok.encode(prompt)
            except Exception as ex:  # noqa: BLE001
                return self._json(400, {"error": {"message": str(ex)}})
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(req.get("stream"))
            with q4par.Hold(srv.sched.use(q4sched.INTERACTIVE, "API"), srv.engine.lock) as hold, _V1Log(srv, ids, req):
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def sse(obj):
                        data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n").encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                        self.wfile.flush()

                    def chunk(delta, finish=None):
                        if chat:
                            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": srv.model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        return {"id": rid, "object": "text_completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "text": delta.get("content", ""), "finish_reason": finish}]}
                    if chat:
                        sse(chunk({"role": "assistant", "content": ""}))
                    split = ToolSplit(lambda s: sse(chunk({"content": s}))) if chat and req.get("tools") else None

                    def emit(kind, s):
                        if kind == "reasoning":
                            sse(chunk({"reasoning_content": s}))
                        elif split:
                            split.feed(s)
                        else:
                            sse(chunk({"content": s}))
                    try:
                        finish, fed, ng, tm = srv.generate(ids, req, emit, hold)
                        if split:
                            calls = _openai_calls(split.close(), req.get("tools"))
                            for k, tc in enumerate(calls):
                                sse(chunk({"tool_calls": [dict(tc, index=k)]}))
                            if calls:
                                finish = "tool_calls"
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except ValueError as ex:
                        sse({"error": {"message": str(ex)}}); sse("[DONE]"); self.wfile.write(b"0\r\n\r\n"); return
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": ng, "total_tokens": len(ids) + ng}
                    sse(last)
                    sse("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    parts = {"reasoning": [], "content": []}
                    try:
                        finish, fed, ng, tm = srv.generate(ids, req, lambda k, s: parts[k].append(s), hold)
                    except ValueError as ex:
                        return self._json(400, {"error": {"message": str(ex)}})
                    content = "".join(parts["content"])
                    usage = {"prompt_tokens": len(ids), "completion_tokens": ng, "total_tokens": len(ids) + ng}
                    timing = {"prompt_fed": fed, "prompt_s": round(tm[0], 3), "gen_s": round(tm[1], 3),
                              "gen_tok_s": round(ng / tm[1], 2) if tm[1] > 0 else None}
                    calls = []
                    if chat and req.get("tools") and TOOL_OPEN in content:
                        i = content.find(TOOL_OPEN)
                        calls = _openai_calls(content[i:], req["tools"])
                        if calls:
                            content, finish = content[:i].rstrip(), "tool_calls"
                    if chat:
                        msg = {"role": "assistant", "content": content or (None if calls else "")}
                        if calls:
                            msg["tool_calls"] = calls
                        if parts["reasoning"]:
                            msg["reasoning_content"] = "".join(parts["reasoning"])
                        body = {"id": rid, "object": "chat.completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage, "timings": timing}
                    else:
                        body = {"id": rid, "object": "text_completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "text": content, "finish_reason": finish}], "usage": usage, "timings": timing}
                    self._json(200, body)
        def _anthropic(self, req, count_only):
            """The Anthropic Messages API (q4anthropic)."""
            dump = os.environ.get("Q4_ANTHROPIC_DUMP")      # a file: every request is appended to it, for debugging
            if dump:
                with open(dump, "a", encoding="utf-8") as f:
                    f.write(json.dumps(req, ensure_ascii=False) + "\n")
            try:
                oreq = q4anthropic.to_openai(req)
                prompt = srv.render(oreq)
                oreq["_thinking"] = prompt.endswith("<think>")
                ids = srv.tok.encode(prompt)
            except Exception as ex:  # noqa: BLE001
                return self._json(400, q4anthropic.error("invalid_request_error", "%s: %s" % (type(ex).__name__, ex)))
            if count_only:
                return self._json(200, {"input_tokens": len(ids)})
            if len(ids) >= srv.args.ctx - 1:
                # the words Anthropic's API uses: Claude Code then compacts the conversation and tries again
                return self._json(400, q4anthropic.error(
                    "invalid_request_error", "prompt is too long: %d tokens > %d maximum" % (len(ids), srv.args.ctx - 1)))
            mid = "msg_" + uuid.uuid4().hex[:24]
            model = str(req.get("model") or srv.model_name)
            with q4par.Hold(srv.sched.use(q4sched.INTERACTIVE, "API"), srv.engine.lock) as hold, _V1Log(srv, ids, oreq):
                if not oreq.get("stream"):
                    parts = {"reasoning": [], "content": []}
                    try:
                        finish, fed, ng, tm = srv.generate(ids, oreq, lambda k, x: parts[k].append(x), hold)
                    except ValueError as ex:
                        return self._json(400, q4anthropic.error("invalid_request_error", str(ex)))
                    content, calls = "".join(parts["content"]), []
                    if oreq.get("tools") and TOOL_OPEN in content:
                        i = content.find(TOOL_OPEN)
                        calls = q4anthropic.tool_uses(content[i:], oreq["tools"])
                        if calls:
                            content = content[:i].rstrip()
                    blocks = []
                    if parts["reasoning"]:
                        blocks.append({"type": "thinking", "thinking": "".join(parts["reasoning"]), "signature": ""})
                    if content:
                        blocks.append({"type": "text", "text": content})
                    blocks += calls
                    return self._json(200, q4anthropic.message(mid, model, blocks, finish, len(ids), ng))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send(event, obj):
                    data = ("event: %s\ndata: %s\n\n" % (event, json.dumps(obj, ensure_ascii=False))).encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                try:
                    w = q4anthropic.Stream(send, mid, model, len(ids))
                    split = ToolSplit(w.text) if oreq.get("tools") else None

                    def emit(kind, x):
                        if kind == "reasoning":
                            w.thinking(x)
                        elif split:
                            split.feed(x)
                        else:
                            w.text(x)
                    try:
                        finish, fed, ng, tm = srv.generate(ids, oreq, emit, hold)
                    except ValueError as ex:
                        w.error(str(ex))
                    else:
                        calls = q4anthropic.tool_uses(split.close(), oreq["tools"]) if split else []
                        for b in calls:
                            w.tool_use(b)
                        w.finish(finish, calls, ng)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        def _api(self, path, req):
            ag = srv.agent
            if path == "/api/approve":
                return self._json(200, {"ok": ag.approve(str(req.get("id", "")), req.get("allow"))})
            if path.startswith("/api/lan") and not srv.lan:
                return self._json(400, {"error": {"message": "accesso dalla rete locale non disponibile"}})
            if path == "/api/lan":                # on/off
                ok = srv.lan.set_enabled(bool(req.get("enabled")), srv.handler)
                return self._json(200 if ok else 500, dict(srv.lan.info(), firewall=srv.firewall_open()))
            if path == "/api/lan/pairing":        # a one-time link that pairs a new device (its browser makes the key)
                code, links = srv.lan.new_pairing(str(req.get("name", "")))
                return self._json(200, {"links": links, "qr": q4qr.svg(links[0]), "minutes": q4lan.PAIR_MINUTES})
            if path == "/api/lan/device":         # a new device: its profile can be downloaded once, for 10 minutes
                did, prof = srv.lan.add_device(str(req.get("name", "")))
                k = uuid.uuid4().hex
                srv.profiles[k] = (str(req.get("name", "")) or "dispositivo", prof, time.time() + 600)
                return self._json(200, {"id": did, "download": "/api/lan/profile/" + k})
            if path == "/api/lan/revoke":
                srv.lan.revoke(str(req.get("id", "")))
                return self._json(200, srv.lan.info())
            if path == "/api/lan/firewall":
                if getattr(self.server, "lan", False):
                    return self._json(400, {"error": {"message": "la porta del firewall si apre dal PC"}})
                srv.open_firewall()
                return self._json(200, {"ok": True})
            if path == "/api/voice/warm":         # the microphone started: load Whisper while the user speaks
                if srv.voice:
                    srv.voice.warm()
                return self._json(200, {"ok": bool(srv.voice and srv.voice.path)})
            if path == "/api/unqueue":
                return self._json(200, {"queued": ag.unqueue(str(req.get("session", "")), str(req.get("id", "")))})
            if path == "/api/job_stop":
                return self._json(200, {"ok": ag.job_stop(str(req.get("session", "")), str(req.get("id", "")))})
            if path == "/api/stop":
                return self._json(200, {"ok": ag.stop(str(req.get("session", "")))})
            if path == "/api/delete":
                ag.delete(str(req.get("id", "")))
                return self._json(200, {"ok": True})
            if path == "/api/variant":
                v = req.get("variant")
                if v not in VARIANTS:
                    return self._json(400, {"error": {"message": "variant must be one of " + ", ".join(VARIANTS)}})
                if (v != "normal" and not srv._overlay_for(v)) or (v == "normal" and srv.args.uncensored):
                    return self._json(400, {"error": {"message": "nessun overlay %s: avvia il server con --%s FILE" % (v, v)}})
                try:
                    t0 = time.time()
                    srv.set_variant(v)        # waits its turn in the scheduler queue
                    return self._json(200, {"ok": True, "variant": srv.variant, "seconds": round(time.time() - t0, 1)})
                except Exception as ex:  # noqa: BLE001
                    return self._json(500, {"error": {"message": "%s: %s" % (type(ex).__name__, ex)}})
            if path == "/api/defaults":         # reasoning of the API's answers (paddock_server's tray menu)
                th, ef = req.get("thinking", srv.api_thinking), req.get("effort", srv.api_effort)
                if th not in API_THINKING or ef not in API_EFFORTS:
                    return self._json(400, {"error": {"message": "thinking: %s; effort: %s" % (
                        ", ".join(API_THINKING), ", ".join(API_EFFORTS))}})
                srv.api_thinking, srv.api_effort = th, ef
                if srv.args.ini and os.name == "nt":
                    ini = os.path.abspath(srv.args.ini)
                    ctypes.windll.kernel32.WritePrivateProfileStringW("paddock", "api_thinking", th, ini)
                    ctypes.windll.kernel32.WritePrivateProfileStringW("paddock", "api_effort", ef, ini)
                return self._json(200, {"ok": True, "thinking": th, "effort": ef})
            if path == "/api/ctx":
                try:
                    n = int(req.get("ctx", 0))
                except (TypeError, ValueError):
                    n = 0
                if n not in CTX_CHOICES:
                    return self._json(400, {"error": {"message": "contesto non valido: scegli fra " + ", ".join(map(str, CTX_CHOICES))}})
                try:
                    t0 = time.time()
                    srv.set_ctx(n)            # waits its turn in the scheduler queue
                    return self._json(200, {"ok": True, "ctx": srv.args.ctx, "seconds": round(time.time() - t0, 1)})
                except Exception as ex:  # noqa: BLE001
                    return self._json(500, {"error": {"message": "%s: %s" % (type(ex).__name__, ex)}})
            if path == "/api/session":          # settings of an existing chat, also while it works
                s = ag.get(str(req.get("session", "")))
                if s is None:
                    return self._json(404, {"error": {"message": "no such session"}})
                ag.update_settings(s, effort=req.get("effort"), approval=req.get("approval"), env=req.get("env"))
                return self._json(200, ag.session_json(s))
            if path == "/api/envs/save":
                try:
                    return self._json(200, {"env": ag.env_save(req), "envs": ag.envs()})
                except ValueError as ex:
                    return self._json(400, {"error": {"message": str(ex)}})
            if path == "/api/envs/delete":
                try:
                    ag.env_delete(str(req.get("id", "")))
                except ValueError as ex:
                    return self._json(400, {"error": {"message": str(ex)}})
                return self._json(200, {"envs": ag.envs()})
            if path == "/api/pick_folder":       # the native folder dialog, on this PC
                return self._json(200, {"path": pick_folder(str(req.get("initial") or ""))})
            if path == "/api/shutdown":
                self._json(200, {"ok": True})
                threading.Timer(0.3, lambda: os._exit(0)).start()
                return None
            if path == "/api/idle_compact":
                ag.idle_compact = bool(req.get("on"))
                return self._json(200, {"ok": True, "on": ag.idle_compact})
            if path != "/api/send":
                return self._json(404, {"error": {"message": "not found"}})
            msg = str(req.get("message", "")).strip()
            if not msg:
                return self._json(400, {"error": {"message": "empty message"}})
            sid = req.get("session")
            s = ag.get(sid) if sid else None
            if s is None:
                mode = req.get("mode") if req.get("mode") in ("agent", "team") else "chat"
                effort = req.get("effort") if req.get("effort") in ("off", "low", "high", "xhigh") else "off"
                env = ag.env_get(str(req.get("env") or "default"))
                folders = [f for f in env["folders"] if os.path.isdir(f)]
                if req.get("workspace") and not req.get("env"):       # old clients: one folder
                    folders = [os.path.abspath(req["workspace"])]
                if not folders or not os.path.isdir(folders[0]):
                    return self._json(400, {"error": {"message": "la cartella del progetto non esiste: " + (folders[0] if folders else "?")}})
                s = q4agent.Session(mode, effort, folders[0])
                s.env, s.folders = env["id"], folders
                if req.get("approval") in ("ask", "edits", "auto"):
                    s.approval = req["approval"]
            if req.get("steer") and sid:       # into the chat's current run, which changes course at once
                st_ = ag.steer(s, msg)
                if st_ is not None:
                    return self._json(200, {"session": s.id, "steering": st_})
            if (req.get("queue") or req.get("steer")) and sid:   # behind the current run; at once if idle
                q = ag.enqueue(s, msg)
                if q is not None:
                    return self._json(200, {"session": s.id, "queued": q})
            try:
                ag.start(s, msg, auto_approve=(bool(req["auto_approve"]) if "auto_approve" in req else None),
                         temperature=(float(req["temperature"]) if req.get("temperature") is not None else None),
                         max_tokens=int(req.get("max_tokens", 4096)))
            except ValueError as ex:
                return self._json(409, {"error": {"message": str(ex)}})
            return self._json(200, {"session": s.id, "mode": s.mode, "effort": s.effort, "workspace": s.workspace,
                                    "title": s.title, "approval": s.approval, "env": s.env, "folders": s.folders})
    return H


def pick_folder(initial=""):
    """Shows the Windows folder dialog (in a child process, so that Tk stays out of the server's threads) and
    returns the chosen folder, or None."""
    code = ("import sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
            "p = filedialog.askdirectory(parent=r, title='paddock: cartella del progetto', initialdir=sys.argv[1] or None, mustexist=True)\n"
            "sys.stdout.write(p or '')\n")
    try:
        out = subprocess.run([sys.executable, "-c", code, initial], capture_output=True, timeout=600,
                             encoding="utf-8").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return os.path.normpath(out) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--dll", default=os.path.join(HERE, "..", "bin", "q4e.dll"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--presence-penalty", type=float, default=q4agent.PRESENCE_THINK,
                    help="presence penalty (Qwen: 0-2 against endless repetition; 1.5 without reasoning, but "
                         "it mixes languages in long code answers)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--expert-stats", default=os.path.join(HERE, "..", "work", "route_stats.bin"))
    ap.add_argument("--vram-reserve", type=int, default=0, help="MB of VRAM left free after the expert cache (0: 640)")
    ap.add_argument("--override", default=None, help="overlay GGUF(s) replacing same-named tensors (';'-separated), e.g. an uncensored variant from gguf_overlay.py")
    ap.add_argument("--experts", type=int, default=1100,
                    help="routed experts kept in VRAM, the most used first (-1: as many as fit). 1100 is the smallest cache "
                         "that measured (alternating A/B, 12 steady runs each) at least the decode speed of the old engine: "
                         "48.7 against 47.7 tok/s; 853 was ~1 tok/s slower. Each 100 experts cost ~170 MB of VRAM")
    ap.add_argument("--mtp", action="store_true", help="MTP speculative decoding (same output; faster only where drafts are cheap)")
    ap.add_argument("--parallel", type=int, default=3,
                    help="conversations that decode at the same time, each in its own sequence slot in VRAM and stepped "
                         "together in one GPU graph (0: one at a time; at most 4; off with --mtp). Measured on the "
                         "RTX 4060 Laptop: 37 tok/s for one, 52 in all for two, 62 for four")
    ap.add_argument("--name", default=None)
    ap.add_argument("--workspace", default=os.getcwd(), help="default folder of the GUI agent's tools")
    ap.add_argument("--sessions", default=os.path.join(os.path.expanduser("~"), ".paddock", "sessions"),
                    help="where GUI chats are saved")
    ap.add_argument("--uncensored", default=None,
                    help="overlay GGUF of the uncensored variant: Qwen4 as served (the base alone only without it)")
    ap.add_argument("--cyber", default=None, help=argparse.SUPPRESS)      # removed variant: still accepted, ignored
    ap.add_argument("--variant", choices=VARIANTS + ("cyber",), default="nano_unc",
                    help="variant loaded at start, when its overlay (or for nano its folder) is given")
    ap.add_argument("--mcp-config", default=os.path.join(os.path.expanduser("~"), ".paddock", "mcp.json"),
                    help="MCP servers for the agent, in Claude Desktop's format ({\"mcpServers\": {...}})")
    ap.add_argument("--skills", action="append",
                    help="extra folder of skills (folders with a SKILL.md); repeatable. Always read: "
                         "<workspace>/.paddock/skills and the list in ~/.paddock/skills.json")
    ap.add_argument("--kv-cache", default=os.path.join(os.path.expanduser("~"), ".paddock", "kv"),
                    help="folder of the engine state cache: conversations the engine switches away from are saved "
                         "here and restored instead of being read again")
    ap.add_argument("--kv-cache-gb", type=float, default=6.0, help="size limit of the state cache (0 turns it off)")
    ap.add_argument("--lan-dir", default=q4lan.DEFAULT_DIR,
                    help="folder of the LAN access (certificates, devices; '' turns it off): see q4lan.py")
    ap.add_argument("--ini", default=None, help="paddock.ini of the launcher: the server writes variant= there after a switch")
    ap.add_argument("--whisper",default=q4voice.DEFAULT_MODEL,
                    help="Whisper model for the GUI microphone: a folder or a Hugging Face id already downloaded ('' turns it off)")
    ap.add_argument("--idle-compact", type=float, default=120,
                    help="seconds without engine work after which big chats are compacted in the background (0: never)")
    ap.add_argument("--api-thinking", choices=API_THINKING, default="auto",
                    help="reasoning of /v1 answers: auto (as the request asks), on (always), off (never)")
    ap.add_argument("--api-effort", choices=API_EFFORTS, default="auto",
                    help="reasoning effort of /v1 answers: auto (as the request asks), low, high or xhigh")
    ap.add_argument("--nano", default=None,
                    help="folder of Mistral 5 Nano's official weights (NemoChonk-Nano-95B-A7B): serves Nano instead of "
                         "Qwen4 (-m still names the Qwen4 GGUF: its tokenizer is the server's internal format)")
    ap.add_argument("--nano-edit", default=None,
                    help="abliteration_edit.safetensors of NemoChonk-Nano-95B-A7B-Uncensored: the Nano uncensored variant "
                         "(default: uncensored_edit/ next to the --nano folder, when there)")
    ap.add_argument("--nano-ram", type=float, default=12.0, help="GB of RAM for Nano's paged expert cache (12: ~16 GB for the whole process, which leaves the other programs room on 32 GB; 17 made Windows trim the cache and the system lag)")
    ap.add_argument("--nano-gpu-experts", type=int, default=32, help="Nano experts per layer kept in VRAM (0: VRAM left free)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.variant == "cyber":
        args.variant = "uncensored"
    if args.nano and not args.nano_edit:
        p = os.path.join(os.path.dirname(os.path.abspath(args.nano)), "uncensored_edit", "abliteration_edit.safetensors")
        args.nano_edit = p if os.path.exists(p) else None
    if args.mtp:
        os.environ["Q4E_MTP"] = "1"
    if args.experts >= 0 and "Q4E_EXPERTS" not in os.environ:
        os.environ["Q4E_EXPERTS"] = str(args.experts)
    if args.expert_stats and not os.path.exists(args.expert_stats):
        args.expert_stats = None
    token = os.environ.pop("PADDOCK_TOKEN", "")     # popped: the agent's commands and MCP servers never see it
    srv = Server(args)
    srv.token = token
    srv.handler = make_handler(srv)
    httpd = ThreadingHTTPServer((args.host, args.port), srv.handler)
    if srv.lan and srv.lan.conf.get("enabled"):
        if srv.lan.start(srv.handler):
            print("q4server: LAN access on " + ", ".join(srv.lan.info()["addresses"]), flush=True)
        else:
            print("q4server: LAN access not started: " + str(srv.lan.error), flush=True)
    print(f"q4server: {srv.model_name} on http://{args.host}:{args.port}/v1", flush=True)
    print(f"q4server: GUI on http://{args.host}:{args.port}/  (agent workspace: {srv.agent.workspace})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
