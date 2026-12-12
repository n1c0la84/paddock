"""The Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens) over paddock's engine, so that Claude
Code, the Anthropic SDKs and other clients of that API can use the local model.

A request is turned into the OpenAI-style request q4server already renders with Qwen4's chat template: system
blocks become a system message, tool_use blocks the assistant's tool_calls, tool_result blocks tool messages,
thinking blocks the assistant's reasoning_content. The reply goes back as Anthropic content blocks (thinking, text,
tool_use), whole or as the API's server-sent events."""
import json
import uuid

import q4agent

THINK_LOW_BUDGET = 4096          # budget_tokens below this: Qwen's low reasoning effort


def error(kind, message):
    return {"type": "error", "error": {"type": kind, "message": message}}


def _text_of(content):
    """The text of a content field: a string or a list of blocks (other blocks become a short placeholder)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            out.append(b.get("text", ""))
        elif t in ("image", "document"):
            src = b.get("source") or {}
            if t == "document" and src.get("type") == "text":
                out.append(src.get("data", ""))
            else:
                out.append("[%s omitted: this model reads text only]" % t)
    return "\n".join(x for x in out if x)


def to_openai(req):
    """Anthropic request -> the OpenAI-style request q4server.render() and generate() take."""
    msgs = []
    system = _text_of(req.get("system"))
    if system:
        msgs.append({"role": "system", "content": system})
    for m in req.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text, think, calls = [], [], []
            for b in content or []:
                t = b.get("type")
                if t == "text":
                    text.append(b.get("text", ""))
                elif t == "thinking":
                    think.append(b.get("thinking", ""))
                elif t == "tool_use":
                    inp = b.get("input")
                    calls.append({"id": b.get("id") or "toolu_" + uuid.uuid4().hex[:24], "type": "function",
                                  "function": {"name": b.get("name", ""),
                                               "arguments": inp if isinstance(inp, dict) else {"input": inp}}})
            am = {"role": "assistant", "content": "".join(text)}
            if think:
                am["reasoning_content"] = "\n".join(think)
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
            continue
        # user: tool results first (each its own tool message), then the rest as one user message
        rest = []
        for b in content or []:
            if b.get("type") == "tool_result":
                out = _text_of(b.get("content"))
                if b.get("is_error"):
                    out = "Error: " + out
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": out})
            else:
                rest.append(b)
        text = _text_of(rest)
        if text or len(rest) == len(content or []):          # no tool results: always a user turn
            msgs.append({"role": "user", "content": text})
    out = {"messages": msgs, "max_tokens": req.get("max_tokens") or 4096, "stream": bool(req.get("stream"))}
    tools = [t for t in req.get("tools") or [] if isinstance(t, dict) and t.get("name") and "input_schema" in t]
    choice = (req.get("tool_choice") or {}).get("type") if isinstance(req.get("tool_choice"), dict) else None
    if tools and choice != "none":
        out["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                          "parameters": t.get("input_schema") or {"type": "object"}}}
                        for t in tools]
    th = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}
    if th.get("type") in ("enabled", "adaptive"):
        budget = th.get("budget_tokens") or 0
        out["reasoning_effort"] = "low" if budget and budget < THINK_LOW_BUDGET else "high"
    else:
        out["reasoning_effort"] = "off"
    for k in ("temperature", "top_p", "top_k"):
        if req.get(k) is not None:
            out[k] = req[k]
    if req.get("stop_sequences"):
        out["stop"] = list(req["stop_sequences"])
    return out


def tool_uses(text, otools):
    """The Qwen4 tool calls in text -> Anthropic tool_use blocks, typed by the tools' input schemas."""
    types = {}
    for t in otools or []:
        fn = t.get("function") or {}
        types[fn.get("name", "")] = q4agent.param_types(fn)
    return [{"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": name, "input": args}
            for name, args in q4agent.parse_tool_calls(text or "", types or {"": {}})]


def stop_reason(finish, calls):
    if calls:
        return "tool_use"
    return "max_tokens" if finish == "length" else "end_turn"


def message(mid, model, blocks, finish, n_in, n_out):
    return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks,
            "stop_reason": stop_reason(finish, [b for b in blocks if b["type"] == "tool_use"]),
            "stop_sequence": None, "usage": usage(n_in, n_out)}


def usage(n_in, n_out):
    return {"input_tokens": n_in, "output_tokens": n_out, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0}


class Stream:
    """Writes a reply as the Messages API's server-sent events through send(event, data)."""
    def __init__(self, send, mid, model, n_in):
        self.send, self.n_in = send, n_in
        self.index, self.open = -1, None       # the content block being written: its index and type
        send("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": usage(n_in, 1)}})
        send("ping", {"type": "ping"})

    def _block(self, kind, start):
        if self.open == kind:
            return
        self.close()
        self.index += 1
        self.open = kind
        self.send("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": start})

    def close(self):
        if self.open is None:
            return
        if self.open == "thinking":
            self.send("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                              "delta": {"type": "signature_delta", "signature": ""}})
        self.send("content_block_stop", {"type": "content_block_stop", "index": self.index})
        self.open = None

    def thinking(self, s):
        if not s:
            return
        self._block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
        self.send("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                          "delta": {"type": "thinking_delta", "thinking": s}})

    def text(self, s):
        if not s:
            return
        self._block("text", {"type": "text", "text": ""})
        self.send("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                          "delta": {"type": "text_delta", "text": s}})

    def tool_use(self, b):
        self.close()
        self.index += 1
        self.send("content_block_start", {"type": "content_block_start", "index": self.index,
                                          "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"],
                                                            "input": {}}})
        self.send("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                          "delta": {"type": "input_json_delta",
                                                    "partial_json": json.dumps(b["input"], ensure_ascii=False)}})
        self.send("content_block_stop", {"type": "content_block_stop", "index": self.index})

    def finish(self, finish, calls, n_out):
        self.close()
        self.send("message_delta", {"type": "message_delta",
                                    "delta": {"stop_reason": stop_reason(finish, calls), "stop_sequence": None},
                                    "usage": {"output_tokens": n_out}})
        self.send("message_stop", {"type": "message_stop"})

    def error(self, message):
        self.send("error", error("invalid_request_error", message))
