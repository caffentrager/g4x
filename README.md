# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Inference Engine

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

## Architecture Highlights

- **FITQ 1.0 Native Runtime**: Zero-copy `mmap` loader (`model.fitq`), Hadamard-rotated `plain8` / `T4` / `T5` packed bitstreams, verified exact against FP64 oracle (`acc_diff = 0`, `cos = 1.0000000` across all 10 real tensor families).
- **Hand-Written Zen 3 GAS Assembly (`src/cpu_asm/fitq_zen3.S`)**: `1x`, `2x`, and `4x` multi-token `T4`/`T5` AVX2+BMI2 kernels (`43.3 GB/s` 1x DDR4 saturation, up to `176.0 GB/s` effective BW on `4x`), driven by a pinned 6-core hybrid spin-then-futex thread pool (`~0%` idle CPU, zero hot-path syscalls).
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**:
  - `dp4a` + `lop3` + `shf.l.clamp` fused FITQ `T4`/`T5`/`plain8` decode kernels (`401 GB/s` `o_proj`, `381–419 GB/s` `lm_head`, `276 GB/s` `T5`).
  - `mma.sync.aligned.m16n8k32` INT8 Tensor Core `plain8` GEMM (`acc_diff = 0`) and **fused on-the-fly FITQ `T4`/`T5` Tensor Core prefill MoE** (`fitq_moe_tc_grouped_kernel`, `BN=32/64/128`, `0` spills, **`max_abs = 0.000e+00`** across 44/44 real tests — `5.39x` faster resident prefill MoE!).
  - **Zero-extra-VRAM tiled FP16 Tensor Core Global FlashAttention-2** (`prep_glob_keqv_fp16_strip_kernel` + `gqa_prefill_glob_keqv_fp16_tile_kernel`, `127` regs, `0` spills, `29.6 KB` SMEM → 2 blocks/SM, `3.95x` faster!) alongside FP16 TC SWA FlashAttention-2 (`hd=256`).
  - **`11.32 GiB` Contiguous 2MB-Hugepage Pinned RAM Expert Arena** (`cudaHostRegister`) for zero-copy 25.1 GB/s PCIe Gen4 DMA streaming & instant LRFU promotion without background CPU `memcpy`.
  - **Borrowed-VRAM 2-Layer Lookahead Prefill (`R<=4096`)**: Temporarily borrows the tail of the expert slab during large prefill (`n_tokens >= 1024`) for `R<=4096` activations + double-buffered per-layer cold-expert staging, pre-DMAs `Layer L+1` coalesced cold runs over PCIe Gen4 **100% behind `Layer L` compute (`pcie=0 ms`!)**, executes ALL 128 experts via grouped `BN=32/64/128` TC waves, then restores borrowed slots before decode (zero decode expert loss!).
- **INT8 KV Cache (`187 MiB @ 16K`, `128K` Fits on 8 GiB)**: Per-head INT8 SWA ring buffer (`kSwaKvCap=2048`) + single-buffer INT8 `k_eq_v` Global KV with Split-K decode.
- **MTP Speculative Decoding (`src/runtime/mtp_drafter.{h,cpp}`)**: Zero-dep GGUF v3 loader for Google's official `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB` split-aligned `Q4_0`), sharing target embeddings & layers 28–29 INT8 KV, executed via single-launch CUDA Graph with keep-and-stop cumulative confidence gating (`spec_k=5`, `spec_pmin=0.55`).
- **Lossless Stochastic MTP Rejection Sampling (`include/g4x/sampling.h`)**: Exact Leviathan et al. (2023) rejection sampling (`min(1, p(x)/q(x))` + normalized residual `max(0, p-q)`) for `temperature > 0` / `repeat_penalty > 1.0`, powered by zero-extra-VRAM full-logits Q4_0 MTP CUDA Graph & batched Plain8 LM head (`max_abs_err=0.00235` at `N=200K` Monte Carlo!).
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dependency POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, SWA-safe multi-turn KV prefix caching, exact zero-VRAM `temperature`/`top_k`/`top_p`/`repeat_penalty` sampling with lossless stochastic MTP, `O(N log N)` min-heap BPE tokenizer, persistent `--expert-profile`, optional `--pcie-frac`, and opt-in `--prompt-lookup`.

## Verified Benchmarks (Phase 6)

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux  
**VRAM Baseline**: Phase 6 ran at idle `754–772 MiB` used / `7,089–7,107 MiB` free (Phase 5 ran at `671–688 MiB` idle)  
**Model**: `gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw` + `mtp-gemma-4-26B-A4B-it.gguf` · Load `2.33–2.54s` (incl. `11.32 GiB` pinned RAM arena) + `0.10s` MTP

### Decode Throughput (`max_tokens = 256`, T=0 Greedy, 16K ctx)

| Prompt | Pure 1-tok (`g4x`) | MTP Speculative (`g4x --mtp`) | MTP Acc / Tok/Step |
| :--- | ---: | ---: | :---: |
| `en_struct` | `75.22 tok/s` | **`233.73 tok/s`** | `93.3%` / `5.67` |
| `en_code` | `68.83 tok/s` | **`130.38 tok/s`** | `72.0%` / `4.27` |
| `ko_code` | `70.37 tok/s` | **`117.06 tok/s`** | `52.1%` / `3.08` |
| `ko_prose` | `71.40 tok/s` | **`103.96 tok/s`** | `43.5%` / `2.15` |
| `en_prose` | `69.73 tok/s` | **`97.64 tok/s`** | `47.4%` / `2.80` |
| **Median 5 / Mean 5** | **`70.37 / 71.11 tok/s`** | **`117.06 / 136.55 tok/s`** | `AvgHit 89.2%` |
| **VRAM Experts** | `1,231 / 3,840` (`free 402 MiB`) | `1,158 / 3,840` (`free 642 MiB`) | — |

### Lossless Stochastic MTP (`temp=0.7`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.05`, `seed=42`, `max_tokens=256`)

| Workload (`g4x-cli`) | Pure 1-tok Sampling | Stochastic MTP (Lossless) | Speedup | MTP Acc / Tok/Step |
| :--- | ---: | ---: | :---: | :---: |
| **EN Python Code** | `70.49 tok/s` | **`137.32 tok/s`** | **`1.95x` (`+94.8%`)** | `67.0%` / `4.34` |
| **KO Explanation** | `71.37 tok/s` | **`84.73 tok/s`** | **`1.19x` (`+18.7%`)** | `24.8%` / `2.22` |

### Long-Context Prefill & Needle-in-a-Haystack (`--ctx 36864`)

| Context Length | Phase 4G (`g4x`) | Phase 5 (`g4x`) | Phase 6 (`g4x`) | Speedup vs P5 / 4G | Post-DEC | Needle (`"739482"`) |
| ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `5,270 tok` | `1,142.0 tok/s` (`4.61s`) | `2,398.3 tok/s` (`2.20s`) | **`3,403.0 tok/s` (`1.55s`)** | **`+41.9%`** / **`2.98x`** | `50.4 tok/s` | **PASS** |
| `13,430 tok` | `1,051.3 tok/s` (`12.77s`) | `2,346.6 tok/s` (`5.72s`) | **`3,172.0 tok/s` (`4.23s`)** | **`+35.2%`** / **`3.02x`** | `52.7 tok/s` | **PASS** |
| `30,710 tok` | `866.4 tok/s` (`35.45s`) | `2,051.9 tok/s` (`14.97s`) | **`2,580.2 tok/s` (`11.90s`)** | **`+25.8%`** / **`2.98x`** | `41.1 tok/s` | **PASS** |

*13.4K `--profile` breakdown (Phase 6 vs Phase 5)*: `pcie` wait dropped **`1,883 ms → 0 ms`** (`ap=797 kv=1,374 r=237 mlp=313 ge=1,389 ce=0 pcie=0 cb=78 lm=2 ms`, `98.4%` GPU roofline efficiency!).

### Comparison vs `PolyStrata` (Same RTX 3070 + R5 5600 PC, `UD-Q4_K_XL` + MTP)

| Metric | `PolyStrata` (cold / warm) | `g4x` Phase 6 (cold) | Note |
| :--- | :---: | :---: | :--- |
| **Decode Med5** | `96.3` / `117.6 tok/s` | **`117.06 tok/s`** (`+21.6%` vs cold) | `g4x` ran w/ `1,158` exp (`+88 MiB` desktop idle) |
| **Decode Mean5** | `111.0` / `126.3 tok/s` | **`136.55 tok/s`** (`+23.0%` / `+8.1%`) | Peak `en_struct` **`233.7 tok/s`** |
| **Prefill ~6K / ~13K** | `1,738` / `2,062 tok/s` | **`3,403.0` / `3,172.0 tok/s`** | **`1.96x` / `1.54x` faster!** |

### A/B Tuning Notes (Why Defaults Are Chosen)
- **`--pcie-frac 0.0` (default)**: Monotonically faster than `0.25/0.35/0.45` (`121.03 > 118.17 > 114.50 > 113.72 tok/s`) on RTX 3070 `R=2..8` verify, because decode-time PCIe DMA contends with GDDR6 while Zen 3 ASM reads the contiguous pinned RAM arena with zero GPU contention.
- **`--prompt-lookup` (opt-in)**: Disabled by default (`121.03/139.58` vs `111.25/134.15 tok/s`) since false-positive 3/4-gram matches on general chat undercut 94%-accurate CUDA-Graph MTP; enable for repetitive copy-heavy code edits.

## Build

```bash
cmake -S /home/choi/LLM/engines/g4x -B /home/choi/LLM/engines/g4x/build -DCMAKE_BUILD_TYPE=Release
cmake --build /home/choi/LLM/engines/g4x/build -j 6
```

## Usage

### OpenAI-Compatible Server (`g4x-serve`)

```bash
./build/g4x-serve \
  --model /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --host 127.0.0.1 --port 8080 --ctx 16384
```

Key flags: `--pcie-frac <F>` (default `0.0`), `--expert-profile <path>` (load/save learned VRAM expert cache), `--no-pin-ram`, `--prompt-lookup` (opt-in).  
Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `stop`, `seed`, `enable_thinking`).

### Interactive / One-Shot CLI (`g4x-cli`)

```bash
./build/g4x-cli \
  --model /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --prompt "Write a concise Python quicksort function." --max-tokens 256
```

### Verification & Benchmarks

```bash
./build/test_fitq_ref /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw/model.fitq
./build/bench_roofline
./build/g4x-bench /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --max-tokens 256
```
