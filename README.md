# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Inference Engine

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

## Architecture Highlights

- **FITQ 1.0 Native Runtime**: Zero-copy `mmap` loader (`model.fitq`), Hadamard-rotated `plain8` / `T4` / `T5` packed bitstreams, verified exact against FP64 oracle (`acc_diff = 0`, `cos = 1.0000000` across all real tensor families).
- **Persistent Rotated Q4/Q6 Dense Sidecar (Phase 8 & 10, `src/loader/g4x_q4_pack.{h,cpp}`)**: One-time auto-generated sidecar (`model.fitq.g4x_q4`, `G4XQP2`, `2,553.7 MiB`, built once in `11.9s` without modifying the original `model.fitq`, instant `mmap` reload in `2.28–2.81s`) holding MSE-optimal mid-riser `Q4_0_MR` (`4.50 bpw`, `SQNR 21.33–21.46 dB`) and `Q6_0` (`6.50 bpw`, `SQNR 33.17–33.21 dB`) dense weights. **Phase 10 default layout `lm=Q4, attn=SWA4/G8, mlp=Q4`** (`dense_q4_mask=13, dense_q6_mask=0`) quantizes the 24 SWA attention layers (`!is_global && l != 0`) to `Q4_0_MR` while keeping layer 0 and the 5 global layers (`{5, 11, 17, 23, 29}`) in `Q8`, shrinking non-expert VRAM to **`1,418.9 MiB` (`-347.0 MiB` vs `mask=5`, `-879.3 MiB` vs all-Q8)** and fitting up to **`1,458–1,511` VRAM experts** (1-tok) or **`1,379–1,428` VRAM experts** (MTP) on 8 GiB.
- **Hand-Written Zen 3 GAS Assembly (`src/cpu_asm/fitq_zen3.S`)**: `1x`, `2x`, and `4x` multi-token `T4`/`T5` AVX2+BMI2 kernels (`43.3 GB/s` 1x DDR4 saturation, up to `176.0 GB/s` effective BW on `4x`), driven by a pinned 6-core hybrid spin-then-futex thread pool (`~0%` idle CPU, zero hot-path syscalls).
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**:
  - `dp4a` + `lop3` + `shf.l.clamp` fused FITQ `T4`/`T5`/`plain8` decode kernels plus `Q4_0_MR`/`Q6_0` GEMV, small-batch MM, TC GEMM (`BN=32/64/128`), and softcapped LM head kernels.
  - **Phase 7 Prefill Tensor Core Pipeline**: BF16 TC router (`router_logits_tc_bf16_kernel`), `BM=128, BN=128, BK=64` 2-stage `cp.async.cg` `plain8` GEMM, and fused `BM=128` MoE `down` + `inv_rot_out(128) * w + atomicAdd` epilogue (`kMaxBatchedPairs=4096`).
  - **Fused On-the-Fly FITQ `T4`/`T5` TC MoE** (`fitq_moe_tc_grouped_kernel`, `BN=32/64/128`, `0` spills, `max_abs = 0.000e+00`) + **`Br=4` Zero-extra-VRAM tiled FP16 TC Global `k_eq_v` FlashAttention-2 (Phase 10)** (`256T`, `38.5 KiB` SMEM, `2` blocks/SM, `128` regs, `0` spills, single-warp `__half2` `prep_strip`, `max_abs=2.39e-4`, `cos=1.00000000`).
  - **`11.32 GiB` Contiguous 2MB-Hugepage Pinned RAM Expert Arena** (`cudaHostRegister`) for zero-copy 25.1 GB/s PCIe Gen4 DMA streaming & instant LRFU promotion.
  - **Borrowed-VRAM 2-Layer Lookahead Prefill (`R<=4096`)**: Temporarily borrows the tail of the expert slab during large prefill (`n_tokens >= 1024`) to overlap `Layer L+1` coalesced cold-expert PCIe DMA 100% behind `Layer L` compute (`pcie=0–1 ms`!).
  - **Conditional `d_moe_in_` D2H (Phase 9A)**: Defers CPU MoE input activation copy until cold experts actually require CPU execution (`n_cpu > 0` / `cold_exps.size() > n_dec_pcie`), launching GPU MoE first.
- **Zero-Permanent-VRAM Bundled 27-Layer Vision Tower (Phase 9B, `src/vision/`, `src/gpu_ptx/vision_kernels.cu`)**: Reads all `356` bundled vision tensors (`569.6 MiB`) directly from `model.fitq` (PNG via `libpng16`, JPEG via `libjpeg`, PPM `P6`, base64 `data:` URIs). Runs 2D Neox RoPE, unscaled bidirectional attention, `3×3` avg pool (`× sqrt(1152)`), FP32 standardize + RMSNorm, and `embed_vision.embedding_projection` using **0 bytes of permanent VRAM** (frees temporary ~220 MiB immediately after encoding). Supports bidirectional image-token attention inside `gqa_attn_i8`.
- **INT8 KV Cache (`187 MiB @ 16K`, `128K` Fits on 8 GiB)**: Per-head INT8 SWA ring buffer (`kSwaKvCap=2048`) + single-buffer INT8 `k_eq_v` Global KV with Split-K decode.
- **MTP Speculative Decoding (Phase 10 Conditional `WHILE+IF`, `src/runtime/mtp_drafter.{h,cpp}`) & Lossless Stochastic Rejection Sampling (`include/g4x/sampling.h`)**: Zero-dep GGUF v3 loader for Google's official `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB` split-aligned `Q4_0`) with a **CUDA 13.1 Conditional `WHILE+IF` graph** (`1` launch for all draft steps, skipping `post_proj_` on the final step), **zero-copy mapped `embed_tokens`** (`0 MiB` VRAM, `704.5 MiB` pinned RAM), SFU `__expf` threshold, `spec_k=5`, `spec_pmin=0.55`, and exact Leviathan et al. (2023) rejection sampling (`N=200,000`, `max_abs_err=0.00235 < 0.00400`).
- **Native DFlash Block-Diffusion Speculative Decoding (Phase 10, `src/runtime/dflash_drafter.{h,cpp}`, `src/gpu_ptx/dflash_kernels.{h,cu}`)**: Zero-dep safetensors loader for `z-lab/gemma-4-26B-A4B-it-DFlash` with an auto-generated persistent `Q4_0_MR` sidecar (`model.safetensors.g4x_q4`, `230.6 MiB`, `fc SQNR=19.73 dB`, `min layer SQNR=21.13 dB`, instant reload in `0.14s`, total VRAM `294.5 MiB`), 6-layer target feature tapping (`{1,6,11,17,22,27}`), INT8 KV cache (`4×SWA + 1×Full`), single-pass LM head batch kernels (`R=1..16`, `0` spills), and greedy + lossless stochastic modes (`--dflash`, `--dflash-block`, default `8`).
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dependency POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, OpenAI multimodal `image_url` (`data:...;base64,...` and `file://...`), SWA-safe multi-turn KV prefix caching, and `O(N log N)` min-heap BPE tokenizer.

## Verified Benchmarks (Phase 10 Final Suite)

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux  
**VRAM Baseline**: Same-session `nvidia-smi` idle `874–934 MiB` (`6,926–6,987 MiB` free); inside-process `idle_before=1,032–1,111 MiB` (desktop GUI active)  
**Models**: `gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw` + `model.fitq.g4x_q4` (`2,553.7 MiB`) + MTP (`225.4 MiB`) / DFlash (`294.5 MiB` incl. KV & scratch) · Load `2.66–2.81s` + `0.10s` MTP / `0.14s` DFlash

### Head-to-Head Decode Throughput (`max_tokens = 256`, T=0 Greedy, 16K ctx, default `mask=13`, no `--profile`)

| Prompt | 1-tok (`SWA4/G8`) | **MTP (`WHILE+IF`)** | DFlash (`block=8, pcie=0.0`) | DFlash Winner? |
| :--- | ---: | ---: | ---: | :---: |
| `en_struct` | `91.82 tok/s` (`97.3%`) | `253.66 tok/s` (`93.3% / 5.67`) | **`326.93 tok/s`** (`96.1% / 7.73`) | **`+28.9%`** |
| `en_code` | `84.20 tok/s` (`91.0%`) | `147.69 tok/s` (`65.6% / 4.06`) | **`156.73 tok/s`** (`58.9% / 5.12`) | **`+6.1%`** |
| `ko_code` | `84.86 tok/s` (`93.8%`) | **`137.80 tok/s`** (`53.4% / 3.05`) | `123.73 tok/s` (`31.5% / 3.20`) | MTP `+11.4%` |
| `ko_prose` | `85.83 tok/s` (`95.9%`) | **`115.06 tok/s`** (`41.9% / 2.10`) | `70.16 tok/s` (`9.5% / 1.66`) | MTP `+64.0%` |
| `en_prose` | `85.56 tok/s` (`90.9%`) | **`112.09 tok/s`** (`48.4% / 2.66`) | `82.04 tok/s` (`21.7% / 2.52`) | MTP `+36.6%` |
| **Median 5 / Mean 5** | **`85.56 / 86.45 tok/s`** | **`137.80 / 153.26 tok/s`** | `123.73 / 151.92 tok/s` | MTP `+11.4%` Med5 |
| **AvgHit / VRAM Experts** | `93.8%` / `1,458/3,840` | `92.3%` / `1,379/3,840` | `93.1%` / `1,366/3,840` | — |
| **`free_after`** | `403 MiB` | `642 MiB` | `721 MiB` | — |

*Isolated SWA-Q4 (`mask=13` vs `mask=5`) A/B (`256 tok`, same `idle_before=916–935 MiB`)*:
- **1-tok**: `mask=5` (`1,402 exp`) `78.96 / 79.88` → **`mask=13` (`1,511 exp`) `86.37 / 86.54 tok/s` (`+9.4% / +8.3%`)**.
- **MTP**: `mask=5` (`1,328 exp`) `132.01 / 148.64` → **`mask=13` (`1,428 exp`) `138.28 / 157.00 tok/s` (`+4.7% / +5.6%`)**, and with Conditional `WHILE+IF` graph (`idle_before=994 MiB`, `1,405 exp`) **`140.68 / 157.25 tok/s`**.

### DFlash Block Size & PCIe Sweep (`256 tok`, T=0 Greedy, 16K ctx)

| Config | `en_struct` | `en_code` | `ko_code` | `ko_prose` | `en_prose` | **Med5 / Mean5** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`block=8, pcie=0.0`** | **`321.15`** (`7.73`) | **`161.95`** (`5.22`) | **`116.72`** (`3.08`) | `64.39` (`1.52`) | `75.17` (`2.33`) | **`116.72 / 147.88`** |
| `block=10, pcie=0.0` | `282.66` (`9.44`) | `141.09` (`5.82`) | `93.22` (`3.12`) | `48.63` (`1.51`) | `60.32` (`2.27`) | `93.22 / 125.19` |
| `block=12, pcie=0.0` | `290.46` (`10.62`) | `134.97` (`6.10`) | `89.59` (`3.20`) | `47.59` (`1.58`) | `57.91` (`2.37`) | `89.59 / 124.10` |
| `block=16, pcie=0.0` | `295.96` (`12.14`) | `127.93` (`6.74`) | `81.00` (`3.16`) | `41.69` (`1.52`) | `53.68` (`2.45`) | `81.00 / 120.05` |
| `block=8, pcie=0.25` | `302.78` (`7.39`) | `159.08` (`5.33`) | `109.22` (`2.94`) | `64.51` (`1.58`) | **`82.52`** (`2.56`) | `109.22 / 143.62` |
| `block=8, pcie=0.40` | `309.23` (`7.73`) | `147.21` (`5.02`) | `112.40` (`3.16`) | **`64.84`** (`1.63`) | `76.12` (`2.46`) | `112.40 / 141.96` |

*Takeaway*: DFlash (`block=8`) wins structured/code English (`en_struct` **`326.93 tok/s`**, `en_code` **`156.73 tok/s`**), while **MTP (`WHILE+IF`) remains the better general-purpose drafter on 8 GiB** because its adaptive stopping avoids wasting `R=8` verification rows on Korean/prose and stochastic tokens.

### Lossless Stochastic Head-to-Head (`g4x-cli`, `temp=0.7`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.05`, `max_tokens=160`, `seed=42`)

| Workload | **MTP Stochastic** | DFlash Stochastic (`block=8`) |
| :--- | ---: | ---: |
| **EN Python Code (Dijkstra)** | **`138.93 tok/s`** (`56.2% / 3.81`, hit `91.3%`) | `115.59 tok/s` (`36.3% / 3.56`, hit `90.6%`) |
| **KO Prose (한국의 사계절)** | **`90.26 tok/s`** (`22.9% / 2.08`, hit `95.2%`) | `54.35 tok/s` (`6.1% / 1.42`, hit `96.4%`) |

### Long-Context Prefill & Needle-in-a-Haystack (`--ctx 36864 --32k --profile`, `mask=5` apples-to-apples)

| Context Length | Phase 6 (`g4x`) | Phase 9 (`Br=2`) | **Phase 10 (`Br=4` TC FA2)** | `kv` Delta (P9→P10) | Needle (`"739482"`) |
| ---: | ---: | ---: | ---: | :---: | :---: |
| `5,270 tok` | `3,403.0 tok/s` (`1.55s`) | `4,023.3 tok/s` (`kv=329 ms`) | **`4,028.1 tok/s`** (`kv=307 ms`) | `-6.7%` | **PASS** |
| `13,430 tok` | `3,172.0 tok/s` (`4.23s`) | `3,797.3 tok/s` (`kv=1,359 ms`) | **`3,936.3 tok/s`** (`kv=1,214 ms`) | **`-10.7%`** | **PASS** |
| `30,710 tok` | `2,580.2 tok/s` (`11.90s`) | `2,922.0 tok/s` (`kv=5,616 ms`) | **`3,175.8 tok/s` (`9.67s`)** | **`-13.6%`** | **PASS** |

*Historical progression (MTP Greedy)*: Phase 6 `117.06 / 136.55 tok/s` → Phase 9 (`mask=5`) `132.35 / 149.18 tok/s` → **Phase 10 (`mask=13` + `WHILE+IF`) `137.80–140.68 / 153.26–157.25 tok/s`** (**`+17.7%` to `+20.2%` Med5** vs Phase 6).  
*Pure 1-tok progression*: Phase 6 `70.37 / 71.11 tok/s` → Phase 9 (`mask=5`) `78.79 / 79.68 tok/s` → **Phase 10 (`mask=13`) `85.56–86.37 / 86.45–86.54 tok/s`** (**`+21.6%` to `+22.7%` Med5** vs Phase 6).

### Multimodal Vision E2E (Bundled 27L Tower, Zero Permanent VRAM)

- **Test image**: `384×384` PNG (navy background, red circle, green square, white `"G4X"` text) → resized `768×768` → `256` soft tokens.
- **`g4x-cli --image ... --mtp`**: Encoded in **`1,682.8 ms`**, TTFT `263.8 ms (1,091.6 tok/s)`, exact description (`"The image contains a red circle, a green square, and the white text \"G4X\" on a dark blue background."`), decode `88.54 tok/s` (`MTP acc=66.7% tok/st=4.33`), **VRAM `703 MiB` before → `700 MiB` after (`0 MiB` permanent overhead)**.
- **`g4x-serve` (HTTP/SSE E2E)**: **5/5 PASS** (`/health`, greedy `1..20`, Korean SSE `temp=0.7`, multi-turn `BLUE-ORION`, base64 PNG vision request).

### Comparison vs `PolyStrata` (Same RTX 3070 + R5 5600 PC, `UD-Q4_K_XL` + MTP)

| Metric | `PolyStrata` (cold / warm) | `g4x` Phase 10 (default, cold) | Speedup vs cold |
| :--- | :---: | :---: | :---: |
| **Decode Med5** | `96.3` / `117.6 tok/s` | **`137.80–140.68 tok/s`** | **`+43.1–46.1%`** |
| **Decode Mean5** | `111.0` / `126.3 tok/s` | **`153.26–157.25 tok/s`** | **`+38.1–41.7%`** |
| **Prefill ~5–6K / ~13K** | `1,738` / `2,062 tok/s` | **`4,028.1` / `3,936.3 tok/s`** | **`2.32x` / `1.91x`** |

### A/B Tuning Notes (Why Defaults Are Chosen)
- **`lm=Q4, attn=SWA4/G8, mlp=Q4` (`dense_q4_mask=13, dense_q6_mask=0`)**: Layer-wise SWA-Q4 saves `347.0 MiB` (`+100..+109` experts) while keeping L0 and the 5 global layers in `Q8` to preserve long-range precision and MTP acceptance.
- **`--pcie-frac 0.0` (default)**: Monotonically faster on RTX 3070 verify (`R=2..8`) for both MTP and DFlash because decode-time PCIe DMA contends with GDDR6 while Zen 3 ASM reads the pinned RAM arena with zero GPU contention.
- **`--dflash-block 8` (default)**: Beat `10`, `12`, and `16` on all 5 prompts (`+44%` Med5 vs `16`) by reducing `R`-row cold-expert activations and draft overhead.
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

Key flags: `--dflash <dir>`, `--dflash-block <K>` (default `8`), `--dense-q8`, `--dense-q4-mask <bitmask>` (default `13`, bit 3 = SWA Q4), `--dense-q6-mask <bitmask>`, `--rebuild-q4`, `--pcie-frac <F>` (default `0.0`), `--expert-profile <path>`, `--no-pin-ram`, `--prompt-lookup` (opt-in).  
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
