# Nano CPU experts on AVX2 + FMA

This fork can run Nano's MXFP4 and Q2K CPU kernels and the threaded
`nano_moe` entry point on Linux x86-64 without AVX-VNNI. The standalone
test uses synthetic weights. It requires no model download, Python or CUDA.
See the [Linux CLI instructions](../../README.md#nano-on-linux) for end-to-end
inference with the Linux pager and CUDA backend.

## Build and test

From `engine/nano` on an AVX2 + FMA Linux host with GCC, run

```sh
mkdir -p ../bin/nano
gcc -std=c11 -O3 -mavx2 -mfma -mno-avxvnni -Wall -Wextra -pthread \
    test_kernels.c ../src/threads.c -lm -o ../bin/nano/test_kernels
../bin/nano/test_kernels
../bin/nano/test_kernels 6
```

Omit the thread count to run only the scalar checks. The test includes
`csrc/nano_cpu.c` directly to access the static row functions. To build the
CPU expert library separately, run

```sh
gcc -std=c11 -O3 -mavx2 -mfma -mno-avxvnni -fPIC -shared -pthread -Wl,-z,defs \
    csrc/nano_cpu.c ../src/threads.c -lm -o ../bin/nano/libnano_experts.so
```

Selection is compile-time. Replace `-mno-avxvnni` with `-mavxvnni` for the
native path on a compatible CPU. With MSVC, `build_nano.bat avx2` selects
the fallback and `build_nano.bat` retains upstream's VNNI intrinsics.
These switches cover Nano's CPU experts only.

## Why the AVX2 math is exact

The MXFP4 lookup table maps doubled E2M1 values to unsigned bytes in
[0, 24]. A pair of products with signed bytes has magnitude at most
6,144. Adding the corresponding even and odd pair sums still fits in
16 bits (12,288 maximum magnitude). A single widening multiply-add with
ones produces the same eight 32-bit lane sums as the original two VNNI
instructions. Arbitrary unsigned bytes would violate this bound.

Q2K already masks the weights to two bits. The fallback multiplies
adjacent signed 16-bit values by their scales, sums each pair into 32 bits
and adds the 32-bit accumulator with the same wrapping behavior as VPDPWSSD.

The test compares 3,000 rows per format at widths 256, 768 and 4,096
against independent scalar unpacking. It uses zero, positive and negative
extremes and seeded random data on an exactly representable grid.
The benchmark also checks each layer's output against its warm-up on
every timed pass.

## Ryzen 5 3600 measurements

GCC 16.2.1, Linux x86-64, AVX2 + FMA. Each invocation used
`taskset -c 0-$((n-1)) ../bin/nano/test_kernels "$n"` with the first six
logical CPUs on separate physical cores. The process affinity limits the
pool to that CPU set. Individual workers can migrate within it.

| Threads | Median ms per layer | Effective weight GB/s |
|---:|---:|---:|
| 1 | 2.314 | 11.68 |
| 2 | 1.327 | 20.36 |
| 3 | 1.073 | 25.20 |
| 4 | 1.030 | 26.24 |
| 5 | 0.986 | 27.43 |
| 6 | 0.969 | 27.91 |
| 8 | 0.981 | 27.54 |
| 12 | 1.008 | 26.82 |

Each row reports one representative invocation, with the median taken over
11 passes after one warm-up. Each pass runs one token through eight distinct
sets of ten experts using the mixed layout from `convert_m.py` (MXFP4 up,
Q2K down). The sets span 216.27 MB. Effective bandwidth divides the 27.03 MB
of packed weights per layer by elapsed time. The six-thread medians ranged
from 0.968 to 0.970 ms across four invocations.

The timing includes in-memory weight reads, activation quantization,
both projections, activation, reduction and pool synchronization. It
excludes SSD paging, routing, shared experts, attention and GPU work.
Measuring generation speed requires the full model and runtime.
