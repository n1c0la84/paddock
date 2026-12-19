# paddock

I have a gaming laptop: an RTX 4060 with 8 GB of video memory, a Core Ultra 9
185H, 32 GB of RAM. Nothing special. I wanted to run a real model on it, not a
toy. paddock runs Mistral 5 Nano (NemoChonk-Nano-95B-A7B): 95 billion
parameters, a mixture of experts that touches about 7 billion of them for each
token.

The general purpose engines have to work for every model and every machine. So
I wrote one that works for exactly these models and exactly this kind of
machine. That's paddock.

On my laptop Nano writes at **29-31 tokens per second**, from the official
weights, even though its experts take **37 GB** and don't fit in the RAM: they
are paged from the SSD like virtual memory.

paddock also runs a smaller model, Qwen4-35B-A3B, and you switch between the
two from the app. Qwen4 writes at about **48 tokens per second**, reads long
prompts at 150-220 tokens per second and uses 4.7 GB of video memory with a
32k context. Its full numbers against llama.cpp, including where llama.cpp does
better, are on the
[benchmarks page](https://ssilvestri15.github.io/paddock/bench.html).

## How it works, in short

### Mistral 5 Nano: experts paged from the SSD

Nano has 28 MoE layers with 512 experts each, of which the router picks 10,
plus a shared expert: about 37 GB of experts, more than the RAM. So they are
paged. A 17 GB cache in RAM holds the most used ones; when a token routes to an
expert that isn't there, it is read from the SSD (one unbuffered read, split in
4 parallel requests) and the least recently used one is evicted. Read-ahead
threads fetch the experts the next layer is likely to need, and the three
lowest-ranked experts of a layer are not waited for if they're still on the
disk.

The whole token runs as one CUDA graph. The routed experts are handed to the
CPU right after the router reads its input, so the CPU computes them while the
GPU runs the attention or recurrent block of the same layer. The trunk is
stored in 4 bits (e2m1 with a scale per 32 values), the experts' up projection
as released (MXFP4) and the down projection in a 2-bit format fitted with an
importance matrix. On held-out text that costs 0.8378 bits per byte against
0.8366 with an FP8 trunk.

Nano's engine lives in `engine/nano`: PyTorch around C and CUDA kernels.
`engine/py/q4nano.py` puts it behind the same interface as the Qwen4 engine,
translating the conversation into Nano's chat format and its answers (reasoning,
tool calls) back, so the app, the agent and the APIs work unchanged.

### Qwen4-35B-A3B: GPU and CPU in step

The model has 40 layers. Each layer has a part that every token needs
(attention, a recurrent block, a router, a shared expert) and 256 experts, of
which the router picks 8.

The part every token needs lives on the GPU. The experts don't fit, so they
are split by how often they are used: the 1,100 most popular ones sit in video
memory, the other ~9,000 stay in RAM and the CPU computes them. At every layer
the GPU writes "I need experts 12, 77, 140..." into shared memory, CPU threads
that are already waiting pick it up, and the answer goes back the same way.
No driver calls in the middle, 40 times per token.

Prompts are read in blocks of 256 tokens on the GPU's tensor cores, and the
CPU groups the work by expert so each expert's weights are read once per block
instead of once per token. The conversation memory (the KV cache) is kept in
fp16 and only takes video memory as the chat grows.

That's most of it. The longer story, with the details, is on
[the how-it-works page](https://ssilvestri15.github.io/paddock/tech.html), and
the full notes (in Italian, with every measurement and every dead end) are in
[analisi-motore-qwen4.md](analisi-motore-qwen4.md).

## What you get

- A desktop app (Windows, a native window) with chats, an agent that can use
  tools on your computer, voice input, and a switch between Mistral 5 Nano and
  Qwen4 (as released, or with an uncensored or a cyber overlay).
- An OpenAI-compatible API on localhost (`/v1/chat/completions`, with tool
  calls), so tools like opencode can use it. There's a ready config in
  `engine/opencode.example.json`. An Anthropic-compatible one too
  (`/v1/messages`, with tool use, thinking and streaming).
- Chats share one engine: each conversation's state is saved to disk and
  restored when you come back to it, instead of being read again.
- Up to three conversations write at the same time, each with its own cache in
  VRAM, stepped together in one GPU graph: on the RTX 4060 Laptop, 52 tok/s in
  all for two instead of 37 for one (`--parallel`, off with `--mtp`).

## Running it

You need Windows 11, an NVIDIA GPU of the RTX 40 generation with 8 GB or more,
an Intel CPU with AVX-VNNI (12th gen or newer), 32 GB of RAM, a fast NVMe SSD
for Nano's experts, the Visual Studio Build Tools, the CUDA toolkit and
Python 3 with `tokenizers` and `jinja2` (and PyTorch with CUDA for Nano).

And the models:

- **Mistral 5 Nano**: its official weights (the folder with `params.json`,
  `tekken.json` and the safetensors), plus the paged expert file made from them
  by `engine/nano/convert_m.py` (`nano_m/experts_m.bin`, about 37 GB, next to
  the weights folder).
- **Qwen4-35B-A3B**: the two files of unsloth's `Qwen4-35B-A3B-UD-IQ4_XS` GGUF,
  about 32 GB. paddock needs it in any case: the server reads its tokenizer and
  chat template from it, also when Nano is loaded.

```sh
cd engine
./mk.sh build.bat          # from Git Bash, or build.bat from cmd
```

Then double-click `engine/bin/paddock.exe`. The first time it asks for the
Qwen4 model file. For Nano, put `nano=path/to/the/weights/folder` in
`paddock.ini` and pick it in the engine panel. Loading takes about a minute.

If you only want the API:

```sh
python engine/py/q4server.py -m path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --nano path/to/nano --variant nano
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

Without `--nano` it serves Qwen4. `--nano-ram` sets the size of Nano's expert
cache (17 GB by default); `python engine/py/q4server.py --help` lists the other
options.

#### Experiments on Nano

The Nano engine reads two environment variables at load, for interpretability
experiments:

- `BLOCK_EXPERTS="layer:expert,..."` stops the router from ever picking those
  experts (their router bias goes to -1e4). **It has a default list of 37
  experts**; set it empty (`BLOCK_EXPERTS=`) for the model as released.
- `ABLATE_DIRS=file.npy` removes, after every write to the residual stream,
  the component along one direction or a subspace per writer
  (`[writers, dim]` or `[writers, rank, dim]`, made by
  `engine/nano/probe_dirs.py`); `ABLATE_RANK=r` keeps only the first r.

The scripts that measure their effect (`probe_*.py`, `eval_ablate.py`) are in
`engine/nano`, described in
[engine/nano/ORGANIZZAZIONE.md](engine/nano/ORGANIZZAZIONE.md).

## Honest limits

It's built for two models and tuned for one laptop. Another GPU generation
needs a change in `build.bat`; another model needs a lot more than that. It
runs on Windows only. With Nano the context is 7,680 tokens, and the speed
depends on the SSD: experts missing from the RAM cache are read from it. And
it's a personal project: it works well for me every day, but it hasn't seen
many other machines yet.

## Thanks

[ds4](https://github.com/antirez/ds4) by antirez showed the way: the CPU
reference implementation of the model is a port of its code, and its CUDA side
guided mine. [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) gave
the quantization formats and the GGUF layout, and are the reference I check
the accuracy against.

MIT license, see [LICENSE](LICENSE) and `engine/LICENSES/`.
