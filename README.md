# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Inference Engine

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

## Architecture Highlights

- **FITQ 1.0 Native Runtime**: Zero-copy `mmap` loader (`model.fitq`), Hadamard-rotated `plain8` / `T4` / `T5` packed bitstreams, verified exact against FP64 oracle (`acc_diff = 0`, `cos = 1.0000000` across all real tensor families).
- **Persistent Rotated Q4/Q6 Dense Sidecar (Phase 8, `src/loader/g4x_q4_pack.{h,cpp}`)**: One-time auto-generated sidecar (`model.fitq.g4x_q4`, `G4XQP2`, `2,553.7 MiB`, built once in `11.9s` without modifying the original `model.fitq`, instant `mmap` reload in `2.28–2.43s`) holding MSE-optimal mid-riser `Q4_0_MR` (`4.50 bpw`, `SQNR 21.33–21.46 dB`) and `Q6_0` (`6.50 bpw`, `SQNR 33.17–33.21 dB`) dense weights. Default layout **`lm=Q4, attn=Q8, mlp=Q4`** (`dense_q4_mask=5, dense_q6_mask=0`) reduces non-expert VRAM from `2,298.2 MiB` to **`1,765.9 MiB` (`-532.3 MiB`)**, fitting up to **`1,434` VRAM experts** (1-tok) or **`1,354` VRAM experts** (MTP) on 8 GiB while preserving full MTP acceptance.
- **Hand-Written Zen 3 GAS Assembly (`src/cpu_asm/fitq_zen3.S`)**: `1x`, `2x`, and `4x` multi-token `T4`/`T5` AVX2+BMI2 kernels (`43.3 GB/s` 1x DDR4 saturation, up to `176.0 GB/s` effective BW on `4x`), driven by a pinned 6-core hybrid spin-then-futex thread pool (`~0%` idle CPU, zero hot-path syscalls).
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**:
  - `dp4a` + `lop3` + `shf.l.clamp` fused FITQ `T4`/`T5`/`plain8` decode kernels plus `Q4_0_MR`/`Q6_0` GEMV, small-batch MM, TC GEMM (`BN=32/64/128`), and softcapped LM head kernels.
  - **Phase 7 Prefill Tensor Core Pipeline**: BF16 TC router (`router_logits_tc_bf16_kernel`), `BM=128, BN=128, BK=64` 2-stage `cp.async.cg` `plain8` GEMM, and fused `BM=128` MoE `down` + `inv_rot_out(128) * w + atomicAdd` epilogue (`kMaxBatchedPairs=4096`).
  - **Fused On-the-Fly FITQ `T4`/`T5` TC MoE** (`fitq_moe_tc_grouped_kernel`, `BN=32/64/128`, `0` spills, `max_abs = 0.000e+00`) + **Zero-extra-VRAM tiled FP16 TC Global FlashAttention-2** (`127` regs, `0` spills).
  - **`11.32 GiB` Contiguous 2MB-Hugepage Pinned RAM Expert Arena** (`cudaHostRegister`) for zero-copy 25.1 GB/s PCIe Gen4 DMA streaming & instant LRFU promotion.
  - **Borrowed-VRAM 2-Layer Lookahead Prefill (`R<=4096`)**: Temporarily borrows the tail of the expert slab during large prefill (`n_tokens >= 1024`) to overlap `Layer L+1` coalesced cold-expert PCIe DMA 100% behind `Layer L` compute (`pcie=0–1 ms`!).
  - **Conditional `d_moe_in_` D2H (Phase 9A)**: Defers CPU MoE input activation copy until cold experts actually require CPU execution (`n_cpu > 0` / `cold_exps.size() > n_dec_pcie`), launching GPU MoE first.
- **Zero-Permanent-VRAM Bundled 27-Layer Vision Tower (Phase 9B, `src/vision/`, `src/gpu_ptx/vision_kernels.cu`)**: Reads all `356` bundled vision tensors (`569.6 MiB`) directly from `model.fitq` (PNG via `libpng16`, JPEG via `libjpeg`, PPM `P6`, base64 `data:` URIs). Runs 2D Neox RoPE, unscaled bidirectional attention, `3×3` avg pool (`× sqrt(1152)`), FP32 standardize + RMSNorm, and `embed_vision.embedding_projection` using **0 bytes of permanent VRAM** (frees temporary ~220 MiB immediately after encoding). Supports bidirectional image-token attention inside `gqa_attn_i8`.
- **INT8 KV Cache (`187 MiB @ 16K`, `128K` Fits on 8 GiB)**: Per-head INT8 SWA ring buffer (`kSwaKvCap=2048`) + single-buffer INT8 `k_eq_v` Global KV with Split-K decode.
- **MTP Speculative Decoding (`src/runtime/mtp_drafter.{h,cpp}`) & Lossless Stochastic Rejection Sampling (`include/g4x/sampling.h`)**: Zero-dep GGUF v3 loader for Google's official `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB` split-aligned `Q4_0`) with CUDA-Graph drafting (`spec_k=5`, `spec_pmin=0.55`) and exact Leviathan et al. (2023) rejection sampling (`N=200,000`, `max_abs_err=0.00235 < 0.00400`).
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dependency POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, OpenAI multimodal `image_url` (`data:...;base64,...` and `file://...`), SWA-safe multi-turn KV prefix caching, and `O(N log N)` min-heap BPE tokenizer.

## Verified Benchmarks (Phase 9 Final Suite)

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux  
**VRAM Baseline**: Idle `694 MiB` before suite → `677 MiB` after (`7,184 MiB` free); inside-process `idle_before=834–852 MiB`  
**Model**: `gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw` + `model.fitq.g4x_q4` (`2,553.7 MiB`) + `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB`) · Load **`2.28–2.35s`** + `0.10s` MTP

### Decode Throughput (`max_tokens = 256`, T=0 Greedy, 16K ctx, no `--profile`)

| Prompt | 1-tok Default (`lm=Q4,attn=Q8,mlp=Q4`) | 1-tok All-Q4 (`--dense-q4-mask 7`) | MTP Default (`mask=5`) | MTP `mask=3` (`lm=Q4,attn=Q4,mlp=Q8`) |
| :--- | ---: | ---: | ---: | ---: |
| `en_struct` | `83.58 tok/s` (`97.2%`) | `93.15 tok/s` (`97.5%`) | **`242.93 tok/s`** (`89.7% / 5.48`) | **`247.91 tok/s`** (`92.1% / 5.48`) |
| `en_code` | `77.30 tok/s` (`91.4%`) | `86.02 tok/s` (`91.8%`) | **`150.95 tok/s`** (`71.3% / 4.20`) | **`156.39 tok/s`** (`69.0% / 4.13`) |
| `ko_code` | `78.77 tok/s` (`93.2%`) | `88.37 tok/s` (`94.9%`) | **`132.35 tok/s`** (`52.9% / 3.08`) | **`140.80 tok/s`** (`54.2% / 3.12`) |
| `ko_prose` | `79.95 tok/s` (`95.8%`) | `88.87 tok/s` (`96.1%`) | **`109.29 tok/s`** (`39.2% / 2.15`) | **`118.52 tok/s`** (`43.1% / 2.13`) |
| `en_prose` | `78.79 tok/s` (`91.0%`) | `87.73 tok/s` (`91.2%`) | **`110.35 tok/s`** (`48.6% / 2.78`) | **`102.98 tok/s`** (`38.9% / 2.24`) |
| **Median 5 / Mean 5** | **`78.79 / 79.68 tok/s`** | **`88.37 / 88.83 tok/s`** | **`132.35 / 149.18 tok/s`** | **`140.80 / 153.32 tok/s`** |
| **AvgHit / VRAM Experts** | `93.7%` / `1,434/3,840` | `94.4%` / `1,572/3,840` | `92.3%` / `1,354/3,840` | `93.2%` / `1,422/3,840` |
| **`free_after`** | `402 MiB` | `402 MiB` | `642 MiB` | `641 MiB` |

*Progression (MTP Greedy, same PC)*: Phase 6 `117.06 / 136.55 tok/s` → Phase 7 `120.75 / 135.54 tok/s` → **Phase 9 Default `132.35 / 149.18 tok/s`** (**`+13.1%` / `+9.2%`** vs Phase 6) and `mask=3` **`140.80 / 153.32 tok/s`**.  
*Pure 1-tok progression*: Phase 6 `70.37 / 71.11 tok/s` → **Phase 9 Default `78.79 / 79.68 tok/s` (`+12.0%`)** / **All-Q4 `88.37 / 88.83 tok/s` (`+25.6%`)**.

### Lossless Stochastic MTP (`g4x-cli`, `temp=0.7`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.05`, `max_tokens=160`)

| Workload | Stochastic MTP Speed | VRAM Hit | MTP Acc / Tok/Step |
| :--- | ---: | ---: | :---: |
| **EN Python Code** | **`150.71 tok/s`** | `91.3%` | `65.9%` / `4.21` |
| **KO Prose** | **`97.13 tok/s`** | `93.9%` | `29.8%` / `2.46` |

### Long-Context Prefill & Needle-in-a-Haystack (`--ctx 36864 --32k --profile`, default `lm=Q4,attn=Q8,mlp=Q4`, `1,395` exp)

| Context Length | Phase 6 (`g4x`) | Phase 7 (`g4x`) | Phase 9 (`g4x`) | Speedup vs P6 | Post-DEC | Needle (`"739482"`) |
| ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `5,270 tok` | `3,403.0 tok/s` (`1.55s`) | `3,984.4 tok/s` | **`4,023.3 tok/s` (`1.31s`)** | **`+18.2%`** | `50.1 tok/s` | **PASS** |
| `13,430 tok` | `3,172.0 tok/s` (`4.23s`) | `3,790.6 tok/s` | **`3,797.3 tok/s` (`3.54s`)** | **`+19.7%`** | `53.0 tok/s` | **PASS** |
| `30,710 tok` | `2,580.2 tok/s` (`11.90s`) | `2,962.8 tok/s` | **`2,922.0 tok/s` (`10.51s`)** | **`+13.2%`** | `40.0 tok/s` | **PASS** |

*13.4K `--profile` breakdown (Phase 9)*: `ap=603 kv=1,359 r=81 mlp=264 ge=1,082 ce=0 pcie=0 cb=78 lm=1 ms` (`hit=67.7%`).

### Multimodal Vision E2E (Bundled 27L Tower, Zero Permanent VRAM)

- **Test image**: `384×384` PNG (navy background, red circle, green square, white `"G4X"` text) → resized `768×768` → `256` soft tokens.
- **`g4x-cli --image ... --mtp`**: Encoded in **`1,682.8 ms`**, TTFT `263.8 ms (1,091.6 tok/s)`, exact description (`"The image contains a red circle, a green square, and the white text \"G4X\" on a dark blue background."`), decode `88.54 tok/s` (`MTP acc=66.7% tok/st=4.33`), **VRAM `703 MiB` before → `700 MiB` after (`0 MiB` permanent overhead)**.
- **`g4x-serve` (HTTP/SSE E2E)**: **5/5 PASS** (`/health`, greedy `1..20`, Korean SSE `temp=0.7`, multi-turn `BLUE-ORION`, base64 PNG vision request).

### Comparison vs `PolyStrata` (Same RTX 3070 + R5 5600 PC, `UD-Q4_K_XL` + MTP)

| Metric | `PolyStrata` (cold / warm) | `g4x` Phase 9 (default, cold) | Speedup vs cold |
| :--- | :---: | :---: | :---: |
| **Decode Med5** | `96.3` / `117.6 tok/s` | **`132.35 tok/s`** | **`+37.4%`** |
| **Decode Mean5** | `111.0` / `126.3 tok/s` | **`149.18 tok/s`** | **`+34.4%`** |
| **Prefill ~5–6K / ~13K** | `1,738` / `2,062 tok/s` | **`4,023.3` / `3,797.3 tok/s`** | **`2.31x` / `1.84x`** |

### A/B Tuning Notes (Why Defaults Are Chosen)
- **`lm=Q4, attn=Q8, mlp=Q4` (`dense_q4_mask=5, dense_q6_mask=0`)**: Controlled Pareto sweep showed `lm_head=Q4` saves `308.5 MiB` with near-zero acceptance loss, while `attn (QKV+O)` drives MTP acceptance; `Q6_0`'s 3-pointer split stream ran slightly slower than `Q8`.
- **`--pcie-frac 0.0` (default)**: Monotonically faster on RTX 3070 `R=2..8` verify because decode-time PCIe DMA contends with GDDR6 while Zen 3 ASM reads the pinned RAM arena with zero GPU contention.
- **`--prompt-lookup` (opt-in)**: Disabled by default so false-positive n-gram matches do not undercut CUDA-Graph MTP on general chat.

## Build

Requires CUDA Toolkit (`sm_86`), CMake, C++20 compiler, `libpng16`, and `libjpeg`.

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

Key flags: `--dense-q8`, `--dense-q4-mask <bitmask>`, `--dense-q6-mask <bitmask>`, `--rebuild-q4`, `--pcie-frac <F>` (default `0.0`), `--expert-profile <path>`, `--no-pin-ram`, `--prompt-lookup` (opt-in).  
Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `stop`, `seed`, `enable_thinking`, multimodal `image_url`).

### Interactive / One-Shot CLI (`g4x-cli`)

```bash
./build/g4x-cli \
  --model /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --image /path/to/image.png \
  --prompt "Describe this image concisely." --max-tokens 256
```

### Verification & Benchmarks

```bash
./build/test_fitq_ref /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw/model.fitq
./build/bench_roofline
./build/g4x-bench /home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw \
  --mtp /home/choi/LLM/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/mtp-gemma-4-26B-A4B-it.gguf \
  --max-tokens 256
```
