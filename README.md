# paddock

I have a gaming laptop: an RTX 4060 with 8 GB of video memory, a Core Ultra 9
185H, 32 GB of RAM. Nothing special. I wanted to run a real model on it, not a
toy, and Qwen4-35B-A3B looked like the right one: 35 billion parameters, but a
mixture of experts that only touches about 3 billion of them for each token.

The general purpose engines run it, but they have to work for every model and
every machine. So I wrote one that works for exactly one model and exactly this
kind of machine. That's paddock.

On my laptop it writes at about **48 tokens per second**, reads long prompts at
**150-220 tokens per second**, and uses **4.7 GB** of the 8 GB of video memory,
with a 32k context. The full numbers, including where llama.cpp does better,
are on the [benchmarks page](https://ssilvestri15.github.io/paddock/bench.html).

## How it works, in short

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
  tools on your computer, voice input, and a switch to an uncensored variant of
  the model.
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
an Intel CPU with AVX-VNNI (12th gen or newer), 32 GB of RAM, the Visual Studio
Build Tools, the CUDA toolkit and Python 3 with `tokenizers` and `jinja2`.
And the model: the two files of unsloth's `Qwen4-35B-A3B-UD-IQ4_XS` GGUF,
about 32 GB.

```sh
cd engine
./mk.sh build.bat          # from Git Bash, or build.bat from cmd
```

Then double-click `engine/bin/paddock.exe`. The first time it asks for the
model file. Loading takes about a minute.

If you only want the API:

```sh
python engine/py/q4server.py -m path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

`python engine/py/q4server.py --help` lists the options.

## Honest limits

It's built for one model and tuned for one laptop. Another GPU generation
needs a change in `build.bat`; another model needs a lot more than that. It
runs on Windows only. And it's a personal project: it works well for me every
day, but it hasn't seen many other machines yet.

## Thanks

[ds4](https://github.com/antirez/ds4) by antirez showed the way: the CPU
reference implementation of the model is a port of its code, and its CUDA side
guided mine. [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) gave
the quantization formats and the GGUF layout, and are the reference I check
the accuracy against.

MIT license, see [LICENSE](LICENSE) and `engine/LICENSES/`.
