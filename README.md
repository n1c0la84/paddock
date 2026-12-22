# paddock

This fork of [ssilvestri15/paddock](https://github.com/ssilvestri15/paddock)
runs [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on Linux x86-64 with AVX2 + FMA and an NVIDIA GPU. The standalone Nano
CLI works without AVX-VNNI. The Windows GUI and Qwen4 are outside this port.

## Nano on Linux

Use GCC, CUDA-enabled PyTorch, NumPy, regex and nvcc. Set `NVCC` to override
the compiler path and `CUDA_ARCH` to override the default `sm_89`. Put the
four official `consolidated-*.safetensors` shards, `params.json` and
`tekken.json` in one directory. From the repository root, run

```sh
bash engine/nano/build_linux.sh
python engine/nano/test_pager.py
python engine/nano/nano_cli.py --dir /path/to/nano --ram-gib 8 --ctx 4096 --max-tokens 64 "What is 17 times 23? Reply with only the number."
```

On a Ryzen 5 3600 and RTX 4060 8 GB, two short prompts returned the correct
answers (`391` and `Parigi`) at 2.08 and 2.34 tokens/s. Time to first token
was 17.65 and 15.66 seconds respectively. These smoke tests used the original
checkpoint on SATA storage, six CPU threads, an 8 GiB RAM cache and zero
GPU-resident routed experts. Both direct and buffered pager tests passed.

## Ryzen 5 3600 CPU microbenchmark

Six threads gave the fastest result in the CPU benchmark. Five threads
finished within 2%, making that configuration worth testing once the
runtime also needs CPU time for SSD reads.

| Threads | Median time per layer (10 experts) | Effective weight bandwidth |
|---:|---:|---:|
| 1 | 2.314 ms | 11.68 GB/s |
| 5 | 0.986 ms | 27.43 GB/s |
| **6** | **0.969 ms** | **27.91 GB/s** |
| 12 | 1.008 ms | 26.82 GB/s |

The benchmark uses synthetic weights in RAM. It excludes SSD paging,
routing, shared experts, attention and GPU work.

All 3,000 MXFP4 and 3,000 Q2K rows matched independent scalar references
exactly. AddressSanitizer and UndefinedBehaviorSanitizer checks passed.
Disassembly confirmed that the AVX2 build contains no VNNI dot products.

## Run the Linux CPU benchmark

From the repository root on an AVX2 + FMA machine with GCC, run

```sh
cd engine/nano
mkdir -p ../bin/nano
gcc -std=c11 -O3 -mavx2 -mfma -mno-avxvnni -Wall -Wextra -pthread \
    test_kernels.c ../src/threads.c -lm -o ../bin/nano/test_kernels
../bin/nano/test_kernels 6
```

Omit `6` to run only the correctness checks. Both modes work without model
files, Python or CUDA. See the [CPU kernel guide](engine/nano/CPU_KERNELS.md)
for the full thread sweep, CPU affinity settings and shared library build.
On Windows, `engine\nano\build_nano.bat avx2` selects the fallback for
Nano’s CPU experts. The default build retains AVX-VNNI.

## Convert the experts and profile generation

Calibration and conversion completed for all 28 MoE layers on the RTX 4060. To generate or
reuse `imatrix.pt` in the output directory and convert the experts, run

```sh
python engine/nano/convert_m.py --dir /path/to/nano --out /path/to/nano_m
```

Allow about 39 GB for the converted experts. Use `--calibrate-only` to stop
after calibration. Keep the official checkpoint for the rest of the model.
Passing `--experts` selects the fused CUDA graph explicitly. Without this
argument the CLI detects a sibling `nano_m` directory automatically.

To profile the same three prompts in one process, run

```sh
NANO_PRIOR=0 python engine/nano/nano_cli.py --dir /path/to/nano --experts /path/to/nano_m \
  --ram-gib 16 --gpu-experts 24 --threads 6 --ctx 4096 --max-tokens 96 --profile --no-skip \
  "What is 17 times 23? Reply with only the number." \
  "Qual è la capitale della Francia? Rispondi con una sola parola." \
  "Write a Python function that returns the first repeated element of a list, or None if there is none."
```

`NANO_PRIOR=0` removes the router's preference for cached experts.
`--no-skip` keeps low-ranked experts on cache misses. The default fused
configuration can change routing and omit some experts to reduce disk reads.

### Short decode comparison

Ryzen 5 3600, 32 GiB RAM, RTX 4060 8 GB, converted experts and GGUF on NVMe.
Each row used one run of the prompts above in order, greedy decoding, low
reasoning effort and a 4,096-token context. Rates exclude loading and prompt
processing. The aggregate divides total decode steps by total decode time.

| Engine and cache | Arithmetic | Italian | Python | Aggregate tokens/s |
|---|---:|---:|---:|---:|
| Paddock 16 GiB | 11.68 | 16.20 | 14.30 | 14.09 |
| Paddock 20 GiB | 15.02 | 17.87 | 17.63 | 17.16 |
| llama.cpp b13494 | 6.82 | 6.94 | 6.96 | 6.94 |

The llama.cpp server used the 26.8 GB DMix IQ2_XXS GGUF, the same prompt
token IDs, `--cpu-moe --no-repack -ngl 99 -t 6 -fa on -np 1` and no prompt
reuse. The weight formats and expert placement differ. Both engines answered
`391` and `Parigi` correctly and reached the 96-token cap during reasoning
on the Python prompt. These trials cannot establish coding quality or
isolate the effect of the engine alone.

With 16 GiB of expert cache, the fused graph averaged 71.0 ms per decode
step across 149 steps. The CPU spent 35.9 ms blocked on expert reads,
26.7 ms on other expert work and 4.3 ms waiting for GPU routing. Another
4.1 ms elapsed outside the layer loop. The I/O counter measures exposed
stalls only. Reads that overlap computation do not add to that counter.

Changing only `--ram-gib` to 20 reduced the average wait for reads to
23.5 ms per step (40% of 58.3 ms across 146 steps). Other expert work
averaged 26.2 ms. Both cache sizes reported zero skipped experts and
about 85 seconds of engine preparation. Generated lengths varied slightly.
The Python prompt used 95 decode steps in both runs and showed the same
trend, with I/O wait falling from 34.5 to 21.7 ms per step.

## Upstream Windows application

The original author describes the application below. All laptop throughput
figures refer to the upstream Windows setup.

I have a gaming laptop: an RTX 4060 with 8 GB of video memory, a Core Ultra 9
185H, 32 GB of RAM. Nothing special. I wanted to run a real model on it, not a
toy. paddock runs Mistral 5 Nano (NemoChonk-Nano-95B-A7B): 95 billion
parameters, a mixture of experts that touches about 7 billion of them for each
token.

The general purpose engines have to work for every model and every machine. So
I wrote one that works for exactly these models and exactly this kind of
machine. That's paddock.

On my laptop Nano writes at **27-31 tokens per second** on new text, and up to
40 when the experts it needs are already cached, from the official weights,
even though its experts take **37 GB** and don't fit in the RAM: they are paged
from the SSD like virtual memory. It keeps a **32k context**, uses about 16 GB of
RAM and reads prompts at about 180 tokens per second.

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
paged. A 12 GB cache in RAM holds the most used ones, 32 per layer live in
VRAM; when a token routes to an expert that is in neither, it is read from the
SSD (one unbuffered read, split in 4 parallel requests, issued from the E cores)
and the least recently used one is evicted. Read-ahead fetches the experts the
next layer is likely to need. The three lowest-weighted experts of a token are
not read at all when they are missing: the routed sum goes through a norm, so
the others keep its scale, and on held-out text this costs 0.5% in bits per
byte. After a prompt, the experts its last 64 tokens used enter the cache, so
the answer doesn't start cold.

Long prompts are read layer by layer: each MoE layer runs once over the whole
prompt, its cold experts are read ahead in ~16 MB requests of neighbouring
experts (the encrypted SSD serves those at about 4.8 GB/s, against 1.6-2.9 GB/s
for single experts) and computed on the GPU in bf16 batches. The attention keeps
bf16 caches for 32,768 positions, and the decode reads at most the 2,048
positions its indexer picks.

The whole token runs as one CUDA graph. The routed experts are handed to the
CPU right after the router reads its input, so the CPU computes them while the
GPU runs the attention or recurrent block of the same layer. The trunk is kept
in FP8, the experts' up projection as released (MXFP4) and the down projection
in a 2-bit format fitted with an importance matrix. The output head is screened
in 4 bits on the GPU, and only its top candidate rows are read exactly, in FP8
from mapped host memory, which leaves the VRAM to the experts.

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
  tools on your computer, voice input, and a switch between Mistral 5 Nano (as
  released or uncensored) and Qwen4 with its uncensored overlay.
- An OpenAI-compatible API on localhost (`/v1/chat/completions`, with tool
  calls), so tools like opencode can use it. There's a ready config in
  `engine/opencode.example.json`. An Anthropic-compatible one too
  (`/v1/messages`, with tool use, thinking and streaming).
- Chats share one engine: each conversation's state is saved to disk and
  restored when you come back to it, instead of being read again.
- Up to three conversations write at the same time, each with its own cache in
  VRAM, stepped together in one GPU graph: on the RTX 4060 Laptop, 52 tok/s in
  all for two instead of 37 for one (`--parallel`, off with `--mtp`).

## Running the full application on Windows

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
cache (12 GB by default: about 16 GB for the whole process, which leaves the
other programs room on 32 GB; with 17 Windows trimmed the cache and the system
lagged); `--nano-gpu-experts` how many experts per layer go to VRAM (32). The
environment variable `NANO_SKIPR` sets from which weight rank a missing expert is
skipped (7; 64 = never); `python engine/py/q4server.py --help` lists the other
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
  `ABLATE_LAYERS="20-44,60"` limits it to those writers, `ABLATE_ALPHA=a`
  removes only the fraction a, and `ABLATE_MODE` (`state`, `write`, `read`)
  says where the component is taken out.

The scripts that measure their effect (`probe_*.py`, `eval_ablate.py`) are in
`engine/nano`, described in
[engine/nano/ORGANIZZAZIONE.md](engine/nano/ORGANIZZAZIONE.md).

## Limits of the upstream application

It's built for two models and tuned for one laptop. Another GPU generation
needs a change in `build.bat`; another model needs a lot more than that. It
runs on Windows only. With Nano the speed depends on the SSD: experts missing
from the RAM cache are read from it, about 25 per token on new text, so a
BitLocker-encrypted drive (decrypted by the CPU) is what holds it below 40 tokens
per second. And
it's a personal project: it works well for me every day, but it hasn't seen
many other machines yet.

## Thanks

[ds4](https://github.com/antirez/ds4) by antirez showed the way: the CPU
reference implementation of the model is a port of its code, and its CUDA side
guided mine. [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) gave
the quantization formats and the GGUF layout, and are the reference I check
the accuracy against.

MIT license, see [LICENSE](LICENSE) and `engine/LICENSES/`.
