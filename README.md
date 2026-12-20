# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Inference Engine

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

## Architecture Highlights

- **FITQ 1.0 Native Runtime**: Zero-copy `mmap` loader (`model.fitq`), Hadamard-rotated `plain8` / `T4` / `T5` packed bitstreams, verified exact against FP64 oracle (`acc_diff = 0`, `cos = 1.0000000` across all 10 real tensor families).
- **Hand-Written Zen 3 GAS Assembly (`src/cpu_asm/fitq_zen3.S`)**: `1x`, `2x`, and `4x` multi-token `T4`/`T5` AVX2+BMI2 kernels (`43.3 GB/s` 1x DDR4 saturation, up to `176.0 GB/s` effective BW on `4x`), driven by a pinned 6-core hybrid spin-then-futex thread pool (`0.0%` idle CPU, zero hot-path syscalls).
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**:
  - `dp4a` + `lop3` + `shf.l.clamp` fused FITQ `T4`/`T5`/`plain8` decode kernels (`401 GB/s` `o_proj`, `381–419 GB/s` `lm_head`, `276 GB/s` `T5`).
  - `mma.sync.aligned.m16n8k32` INT8 Tensor Core `plain8` GEMM (`acc_diff = 0`) and `mma.sync.aligned.m16n8k16` FP16 Tensor Core FlashAttention-2 for both SWA (`hd=256`) and single-buffer `k_eq_v` proportional-RoPE Global (`hd=512`) attention.
  - Zero-stack-frame grouped GPU MoE, 4-slot pipelined async LRFU VRAM expert cache (`~1,128–1,208 / 3,840` resident experts on 8 GiB VRAM), and 3-way overlapped `R=512` union-aliased prefill (GPU waves + PCIe Gen4 staged cold experts + Zen 3 `2x/4x` ASM).
- **INT8 KV Cache (`187 MiB @ 16K`, `128K` Fits on 8 GiB)**: Per-head INT8 SWA ring buffer (`kSwaKvCap=1536`) + single-buffer INT8 `k_eq_v` Global KV with Split-K decode.
- **MTP Speculative Decoding (`src/runtime/mtp_drafter.{h,cpp}`)**: Zero-dep GGUF v3 loader for Google's official `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB` split-aligned `Q4_0`), sharing target embeddings & layers 28–29 INT8 KV, executed via single-launch CUDA Graph with keep-and-stop cumulative confidence gating (`spec_k=5`, `spec_pmin=0.55`).
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dependency POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, SWA-safe multi-turn KV prefix caching, exact zero-VRAM `temperature`/`top_k`/`top_p`/`repeat_penalty` sampling, and `O(N log N)` min-heap BPE tokenizer.

## Verified Benchmarks

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux · Idle VRAM `913–927 MiB` (`6,934–6,948 MiB` free)  
**Model**: `gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw` + `mtp-gemma-4-26B-A4B-it.gguf` · Cold/warm engine load `0.68–0.74s` (+`0.10s` MTP)

### Decode Throughput (`max_tokens = 256`, T=0 Greedy, 16K ctx)

| Prompt | Pure 1-tok (`g4x`) | MTP Speculative (`g4x --mtp`) | MTP Acc / Tok/Step |
| :--- | ---: | ---: | :---: |
| `en_struct` | `77.22 tok/s` | **`223.80 tok/s`** | `97.9%` / `5.86` |
| `en_code` | `66.72 tok/s` | **`103.17 tok/s`** | `67.6%` / `4.13` |
| `ko_code` | `69.18 tok/s` | **`101.22 tok/s`** | `50.9%` / `3.05` |
| `ko_prose` | `72.25 tok/s` | **`100.96 tok/s`** | `44.8%` / `2.21` |
| `en_prose` | `67.63 tok/s` | **`84.73 tok/s`** | `50.0%` / `2.71` |
| **Median 5 / Mean 5** | **`69.18 / 70.60 tok/s`** | **`101.22 / 122.78 tok/s`** | `AvgHit 88.3%` |
| **Peak VRAM** | `7,459 MiB` (`1,208` VRAM exp) | `7,445 MiB` (`1,128` VRAM exp) | — |

### Long-Context Prefill & Needle-in-a-Haystack (`--ctx 36864`)

| Context Length | Prefill Throughput | Prefill Wall Time | Post-Prefill Decode | Needle (`"739482"`) |
| ---: | ---: | ---: | ---: | :---: |
| `5,270 tok` | **`1,142.0 tok/s`** | `4.61 s` | `47.6 tok/s` | **PASS** |
| `13,430 tok` | **`1,051.3 tok/s`** | `12.77 s` | `50.7 tok/s` | **PASS** |
| `30,710 tok` | **`866.4 tok/s`** | `35.45 s` | `42.8 tok/s` | **PASS** |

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

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `stop`, `seed`, `enable_thinking`). Greedy requests (`temperature: 0`) automatically use CUDA-Graph MTP speculative decoding; stochastic requests (`temperature > 0`) use zero-VRAM full-vocab sampling.

### Interactive / One-Shot CLI (`g4x-cli`)

```bash
# Greedy + MTP speculative decoding
./build/g4x-cli \
  --model /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --prompt "Write a concise Python quicksort function." --max-tokens 256

# Stochastic sampling
./build/g4x-cli \
  --model /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --prompt "한국어로 짧은 하이쿠 한 편 지어줘." \
  --max-tokens 128 --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.05
```

### Verification & Benchmarks

```bash
./build/test_fitq_ref /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw/model.fitq
./build/bench_roofline
./build/g4x-bench /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --max-tokens 256
```
