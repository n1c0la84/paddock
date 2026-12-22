"""Generate directly from Nano's Tekken tokenizer, without the Qwen server or GUI."""
import argparse
import ctypes
import os
from pathlib import Path
import time

import torch

# Same trunk settings as the Nano server adapter. Set before importing the engine.
os.environ.setdefault("GRID", "fp4")
os.environ.setdefault("TRUNK4", "all")
os.environ.setdefault("TRUNK4X", "none")

import nano_gen as gen
import nano_graph
import nano_one
import nano_ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="directory with the official Nano checkpoint")
    parser.add_argument("--experts", type=Path, help="converted nano_m directory (default: sibling of --dir if present)")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--ram-gib", type=float, default=12)
    parser.add_argument("--gpu-experts", type=int, default=0, help="number of experts per layer in VRAM")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--profile", action="store_true", help="show fused decode timings per step")
    parser.add_argument("--no-skip", action="store_true", help="compute all routed experts, including cache misses")
    parser.add_argument("prompt", nargs="+", help="one or more independent prompts")
    args = parser.parse_args()
    if args.threads < 1 or args.ram_gib <= 0 or not 0 <= args.gpu_experts <= 512 or args.max_tokens < 1:
        parser.error("invalid thread count, memory budget, expert count or generation length")
    model = args.dir.resolve()
    experts = args.experts or model.parent / "nano_m"
    converted = (experts / "experts_m.json").is_file()
    if args.experts and not converted:
        parser.error("missing experts_m.json")
    if args.profile and not converted:
        parser.error("--profile requires converted experts")
    if args.no_skip:
        os.environ["NANO_SKIPR"] = os.environ["NANO_PSKIPR"] = "64"
    tok = nano_ref.Tekken(model / "tekken.json")
    prompts = [gen.chat_ids(tok, p, args.effort) for p in args.prompt]
    if any(len(ids) + args.max_tokens > args.ctx for ids in prompts):
        parser.error("prompt and generation exceed --ctx")
    torch.set_num_threads(1)
    cls = nano_one.Fused if converted else nano_graph.Graphed
    print(f"{cls.__name__}, {args.threads} threads, {args.ram_gib:g} GiB cache, "
          f"{args.gpu_experts} GPU experts per layer", flush=True)
    engine = cls(str(model), threads=args.threads, max_pos=args.ctx, mexp=str(experts) if converted else None)
    try:
        print(engine.prepare(gpu_experts=args.gpu_experts, ram_gb=args.ram_gib), flush=True)
        engine.lib.nano_skip_count.restype = ctypes.c_int64
        if args.profile:
            engine.lib.nano_token_stats.argtypes = [ctypes.POINTER(ctypes.c_double)]
            engine.lib.nano_token_stats.restype = None
            timing = (ctypes.c_double * 4)()
        for ids in prompts:
            engine.reset()
            start = time.perf_counter()
            logits = engine.feed(ids)
            token = gen.argmax(logits)
            counts = engine.io_stats()
            engine.lib.nano_skip_count()
            if args.profile:
                engine.lib.nano_token_stats(timing)  # discard prefill and earlier counters
            out = []
            first = time.perf_counter()
            while token != tok.eos and len(out) < args.max_tokens:
                out.append(token)
                if len(out) == args.max_tokens:
                    break
                token = gen.argmax(engine.step([token]))
            end = time.perf_counter()
            steps = max(0, len(out) - 1 + int(token == tok.eos))
            reads, hits, pending, ahead, used = engine.io_stats() - counts
            print(tok.decode(out), flush=True)
            print(f"prompt={len(ids)} first_token_s={first-start:.3f} decode_steps={steps} "
                  f"decode_tok_s={steps/(end-first):.2f} finish={'eos' if token == tok.eos else 'limit'} "
                  f"reads={reads} hits={hits} pending={pending} prefetched={ahead} used={used} "
                  f"skipped={engine.lib.nano_skip_count()}", flush=True)
            if args.profile and steps:
                engine.lib.nano_token_stats(timing)
                wait, expert, stall, stalls = timing
                ms = 1000 / steps
                print(f"ms/step total={(end-first)*ms:.2f} wait_for_gpu={wait*ms:.2f} "
                      f"expert_io_wait={stall*ms:.2f} expert_other={(expert-stall)*ms:.2f} "
                      f"outside_layers={(end-first-wait-expert)*ms:.2f} "
                      f"stalls/step={stalls/steps:.2f}", flush=True)
    finally:
        engine.lib.nano_io_free()


if __name__ == "__main__":
    main()
