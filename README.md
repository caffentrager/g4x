# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Engine for High-Speed Korean Chat

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

### Primary Target: Interactive Korean Chat (`한국어 채팅`)
Korean chat differs from English structured code generation: agglutinative morphology and higher subword entropy yield lower draft acceptance rates (`~30–48%` with the 100M MTP drafter) and exercise a distinct subset of MoE experts. `g4x` separates **quality-first Korean chat** from **speed-first `2.25 bpw` throughput modes**:

- **Quality-First — Lossless Korean Chat (`EXACT 4.5bpw`)**: **`119.8–134.5 tok/s`** stochastic (bit-exact Leviathan rejection sampling, spotless Korean prose/facts/code), `130.7–160.1 tok/s` greedy Korean technical Q&A/code.
- **Quality-First — HOBBIT-VRAM Mixed Precision (`--vram-mixed 480`)**: keeps the 480 hottest experts in exact `4.5bpw` + `~2,004` experts in GPU-native `Q2_LM` (`64.7%` VRAM, `98.3–99.5%` hit rate) — clean Korean prose and polite chat at **`133.7–138.5 tok/s`** stochastic, **`183.15 Med5 / 206.45 Mean5`** greedy (`en_struct 334.29`, `ko_code 183.15`), and **`4,672.7 tok/s`** Korean prefill (`2.2K`).
- **Speed-First (Lossy `2.25 bpw`) — Max Throughput (`--vram-q2` / `--moe-topk 5`)**: up to **`2,937/3,840` (`76.5%`, or `3,069/3,840 = 79.9%` with `--kv-tq`)** experts resident inside 8 GiB VRAM (`99.1–99.9%` hit rate), reaching **`194.10 Med5 / 231.05 Mean5`**, **`en_struct 384.18 tok/s`**, **`ko_code 194.10` / `KO_TECH_CODE 199.58 tok/s`**, and **`5,570.6 tok/s`** Korean prefill (`2.2K`) / **`3,590.9 tok/s`** @ `30.5K` (`21/21` 32K Korean Needle `"739482"` PASS). Uniform `2.25 bpw` can introduce occasional Korean spelling or proper-noun errors on creative/factual prose compared to `EXACT` or `--vram-mixed 480`.

---

## Korean Chat Quickstart & Recommended Presets

### 1. One-Time Korean Chat Calibration (~20s)
Generates a `60 KiB` v2 profile (`ko_chat.g4xp`) containing both expert hit counts and **DuoServe-MoE inter-layer transition affinity tables** from 20 diverse prompts (16 Korean chat + 4 English code/tech):

```bash
./build/g4x-bench \
  --model /path/to/gemma4-heretic-fitq-4.5bpw \
  --mtp /path/to/mtp-gemma-4-26B-A4B-it.gguf \
  --calibrate-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp
```

### 2. Recommended `g4x-serve` Presets

- **Preset A — 100% Lossless Korean Chat (`EXACT 4.5bpw`, spotless Korean/code/facts)**
  ```bash
  ./build/g4x-serve \
    --model /path/to/gemma4-heretic-fitq-4.5bpw \
    --mtp /path/to/gemma-4-26B-A4B-it-mtp-fresh-astra.gguf \
    --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp \
    --expert-profile-ro --host 127.0.0.1 --port 8080 --ctx 16384
  ```
  *Recommended `--mtp` drafter*: [`oneiron-dev/gemma-4-26B-A4B-it-MTP-v1-GGUF`](https://huggingface.co/oneiron-dev/gemma-4-26B-A4B-it-MTP-v1-GGUF) (`gemma-4-26B-A4B-it-mtp-fresh-astra.gguf`, `192.1 MiB`, 12.4K on-policy distillation). `MtpDrafter` natively loads `Q4_0`, `Q4_K`, `Q2_K`, `Q8_0`, `F16`, `BF16`, and `F32` MTP GGUF files by repacking non-`Q4_0` weights into the same `100.3 MiB` FR-Spec 32K split-`Q4_0` VRAM slab at load time.
- **Preset B — Recommended Fast Korean Chat (`--vram-mixed 480`, HOBBIT-VRAM, `Med5=183.15`)**
  Add `--vram-mixed 480` (first run builds the `6.0 GiB` `model.fitq.g4x_cold_q2` v2 sidecar once; keeps the top 480 hottest experts in exact `4.5bpw` and fills remaining VRAM with GPU-native `Q2_LM`, achieving `64.7%` VRAM residency and clean Korean prose/empathy chat).
- **Preset C — Ultra-Fast GPU-Q2 (`--vram-q2`, Speed-First / Lossy `2.25 bpw`, `Med5=181.76 / Mean5=212.53`)**
  Add `--vram-q2` (auto-tunes MTP to `spec_k=6, spec_pmin=0.45`; `76.5%` VRAM residency with FR-Spec 32K KO+EN shortlist, `99.1–99.9%` VRAM hit rate, `5,069.7 tok/s` prefill @ 2.2K). Recommended for speed-sensitive structured/code workflows; note that uniform `2.25 bpw` can introduce occasional Korean spelling/proper-noun errors on creative/factual prose.
- **Preset D — Max Throughput (`--vram-q2 --moe-topk 6` or `5`, Speed-First / Lossy, `Med5=194.10 / Mean5=231.05`)**
  Add `--vram-q2 --moe-topk 5` (opt-in middle-layer MoE routing pruning on layers `1..28` with exact weight renormalization; layers `0` and `29` stay full `k=8`). Reaches **`en_struct 384.18`**, **`ko_code 194.10`**, **`KO_TECH_CODE 199.58`**, and **`5,570.6 tok/s`** prefill while keeping `3/3` 32K Korean Needle PASS.
  *(For maximum exact-`4.5bpw` VRAM speed without GPU-Q2, Phase 12 cold-RAM options remain available: `--cold-q2 --cold-q2-thr 0.45`, or `--case-skip 0.25 --moe-spec-budget 3`, plus `--auto-balance` with `--dflash`.)*

---

## 2026 Research Techniques Integrated into `g4x`

| Technique | Paper / Source | Implementation Files | Mode | Verified Impact |
| :--- | :--- | :--- | :---: | :--- |
| **GPU-Native `Q2_LM` (2.25 bpw) & HOBBIT-VRAM** | Phase 13A + 14 (`Q2_LM` + `HOBBIT` 2026) | `src/gpu_ptx/fitq_sm86.cu`, `src/runtime/gemma4_engine.{h,cpp}` | Opt-in `--vram-q2` / `--vram-mixed <N>` | Zero-LUT SWAR `unpack_q2_lm_s8` (`{-10,-3,+3,+10}`) + `dp4a` / `q2_moe_tc` FP16 TC kernels (`0` spills); **`64.7–79.9%` VRAM residency** (`98.3–99.9%` hit rate), **`183.15–194.10 Med5`** |
| **FR-Spec 32K KO+EN Shortlist** | FR-Spec (`2025–2026`) + Gemma 4 char-block fix | `src/runtime/tokenizer.{h,cpp}`, `src/gpu_ptx/mtp_kernels.{h,cu}`, `src/runtime/mtp_drafter.{h,cpp}` | **Default ON** (`--mtp-full-vocab` to disable) | Keeps `<1024`/special + **all 1–2 char ASCII/SP across full 262K vocab** (fixes Gemma 4's `236,743..236,880` single-char block) + all `4,678` Hangul + top `24,102` ASCII BPE; MTP VRAM **`226.2 → 100.3 MiB` (`-126.0 MiB`, `+78` Q2 experts)**, draft latency **`0.81 → 0.48–0.51 ms/d`** |
| **Skinny Tree-MTP + Exact SpecInfer Stochastic Verify & KV Compaction** | SpecInfer / Tree-MTP (`2024–2026`) | `src/gpu_ptx/mtp_kernels.{h,cu}`, `src/runtime/mtp_drafter.{h,cpp}`, `src/gpu_ptx/turboquant_kv.{h,cu}`, `src/runtime/gemma4_engine.{h,cpp}` | Opt-in `--tree` | Confidence-gated Skinny Tree (`B<=2`, `R<=8`, depth `6`, lazy `B=1,2` CUDA Graphs) + exact without-replacement SpecInfer verification + `compact_kv_tree` (INT8 & TQ4). Raises `tok/st` by **`+11–21%`** on stochastic Korean chat; Linear Conditional `WHILE+IF` MTP remains default because it wins on `tok/s` (`+2.7–15.7%`) across 256-tok Korean chat prompts |
| **Adaptive Middle-Layer MoE Routing Pruning** | Phase 14 (Layer-protected top-K / cum-weight pruning) | `src/runtime/gemma4_engine.{h,cpp}` | Opt-in `--moe-topk <K>` / `--moe-wthr <F>` | Prunes layers `1..28` only (`L0` and `L29` stay full `k=8`) with exact weight renormalization (`sum_orig / sum_kept`); **`en_struct 384.18`**, **`Mean5=231.05`**, **`5,570.6 tok/s`** prefill, `32K Needle 3/3 PASS` |
| **Lossless GPU Stochastic Compaction** | Phase 11A + 12A (Draft + Target-Verify) | `include/g4x/sampling.h`, `src/gpu_ptx/mtp_kernels.{h,cu}`, `src/runtime/gemma4_engine.cpp` | **Default ON** | `R×1 MiB → R×8.2 KiB` D2H, `0` spills, **`steps=32 mismatches=0`** bit-exact Leviathan parity |
| **DuoServe-MoE Inter-Layer Affinity** | `arXiv:2509.07379v2` (Apr 2026) | `src/runtime/gemma4_engine.{h,cpp}`, `tests/bench_e2e.cpp` (`.g4xp` v2) | **Default ON** | `29×128×4` transition affinity (`ko_chat.g4xp`, `60 KiB`); KO Prose **`120.58 → 134.45 tok/s` (`+11.5%`)** vs v1 |
| **Farthest-Future Cache Eviction** | `arXiv:2611.15842` (Nov 2026) | `src/runtime/gemma4_engine.cpp` (`poll_async_promote`) | **Default ON** | Protects active & affinity-predicted upcoming experts without altering routing (`ΔNLL = 0`) |
| **FineMoE Preemption & Priority** | `EuroSys 2026` | `src/runtime/gemma4_engine.cpp` (`poll_async_promote`) | **Default ON** | `1/(l - l_now)` promotion urgency; pauses background promotions during urgent staged PCIe DMAs |
| **APEX Adaptive Horizon & Prefetch** | `arXiv:2608.11688` (Aug 2026) | `src/runtime/mtp_drafter.{h,cpp}`, `src/runtime/gemma4_engine.h` | **Default ON** | Dynamically tunes stochastic MTP horizon (`step1_thr ∈ [0.36, 0.44]`, `eff_max_k ∈ [3..5]`) & prefetch width (`+0..+2`) |
| **Ultra-Low-Bit AVX2 `[M/4][K/64]` + `vpshufb` LUT Decode** | Intel Research `arXiv:2508.06753v3` (Aug 2026) · T-MAC / Vec-LUT (`2025–2026`) | `src/loader/g4x_cold_q2.{h,cpp}`, `src/cpu_asm/cpu_kernels.cpp` | Opt-in `--cold-q2` | `G4XCQ2` v2 packs 128 int2 weights/YMM load + 4-row `vphaddd`; `cnt=2: 0.038 ms (2.78x)`, `cnt=4: 0.060 ms (2.45x)` vs L3-warm FITQ; `ce` **`-31.8% ~ -40.3%`** |
| **HOBBIT Tiered Cold Precision** | `HOBBIT` (2026) | `src/runtime/gemma4_engine.{h,cpp}` | Opt-in `--cold-q2-thr <F>` | Cold misses with `w / w_max >= thr` use exact `4.5bpw` FITQ; tail uses `2.25bpw` `Q2_LM` (KO Prose **`134.85 tok/s`**, greedy prose `+7.4..+11.0%` vs uniform Q2) |
| **FreeToken Roofline & Activation-Aware Split** | `arXiv:2608.16157` (Aug 2026) · `arXiv:2611.40668` (Nov 2026) | `src/runtime/gemma4_engine.cpp` (`calibrate_roofline`, `step_batch`) | Prefill **ON** / Verify `--auto-balance` | `<15 ms` startup probe measures live PCIe Gen4 BW (`25.2–25.8 GB/s`) & CPU cost (`a + b*cnt`); **`+4.9%` Med5** on DFlash verify |
| **CASE Contribution-Based Skipping** | `arXiv:2612.18209` (Dec 2026) | `include/g4x/kernels.h`, `src/cpu_asm/cpu_kernels.cpp`, `src/runtime/gemma4_engine.cpp` | Opt-in `--case-skip <tau>` | Outlier-block `Ω` sampled GeGLU proxy (`~0.41%` FLOPs) skips `~28–34%` of non-top-2 cold misses; NEVER skips VRAM hits or top-2 experts; 30.7K Needle `3/3 PASS` |
| **MoE-Spec Verify Expert Budgeting** | `arXiv:2602.16052` (Feb 2026) | `src/runtime/gemma4_engine.cpp` (`step_batch`) | Opt-in `--moe-spec-budget <N>` | Caps speculative-only (`tok >= 1`) cold experts/layer while keeping 100% of anchor (`tok == 0`) cold misses; MTP **`179.64 Mean5`**, DFlash **`180.82 Mean5`** |
| **Google TurboQuant KV Cache** | `ICLR 2026` | `src/gpu_ptx/turboquant_kv.{h,cu}` | Opt-in `--kv-tq` | FWHT-256/512 + 3b LM/1b QJL K + 4b LM V (`0` spills, `WHILE+IF` compatible); **`-49.5%` KV VRAM** (`+110` Q2 VRAM experts -> `3,069/3,840 = 79.9%` @ 32K!), 30.5K Needle `3/3 PASS` |
| **Native DFlash Block-Diffusion** | `ICML 2026` + EMA Adaptive | `src/runtime/dflash_drafter.{h,cpp}`, `src/gpu_ptx/dflash_kernels.{h,cu}` | Opt-in `--dflash <dir>` | Persistent `Q4_0_MR` sidecar (`230.6 MiB`, `294.5 MiB` total VRAM); EMA block sizing `3..16` (`--no-dflash-adaptive` to fix) |
| **Native EAGLE-3 Drafter** | `EAGLE-3` (`arXiv:2503.01840`) / Speculators | `src/runtime/eagle3_drafter.{h,cpp}`, `src/gpu_ptx/eagle3_kernels.{h,cu}` | Opt-in `--eagle3 <dir>` | Persistent `Q4_0` sidecar (`.g4x_e3q4`, `101.8 MiB`, `123–139 MiB` total VRAM, greedy + lossless stochastic); retained as opt-in — 4-layer FR-Spec MTP beats 1-layer Korean EAGLE-3 (`BCCard`) by `+17–52%` on RTX 3070 8 GiB |
| **Universal GGUF MTP Loader** | `Q4_0`/`Q4_K`/`Q2_K`/`Q8_0`/`F16`/`BF16`/`F32` | `src/loader/gguf_min.h`, `src/runtime/mtp_drafter.cpp` | **Default ON** | Auto-dequantizes and repacks non-`Q4_0` MTP GGUF drafters into the `100.3 MiB` FR-Spec 32K split-`Q4_0` slab; enables `oneiron-dev` MTP-v1 (**`226.89 Med5`**, **`+7.6%` KO mean**) |

*Why `vpshufb` centroid decode + `vpmaddubsw` instead of pure INT8 activation-LUT on Zen 3?*  
AMD Zen 3 has a 32 KiB L1D per core and no AVX-VNNI. Precomputing per-group INT8 activation LUTs per token adds L1 pressure and introduces extra quantization error, whereas storing `[M/4][K/64]` blocked-interleaved 2-bit integer Lloyd-Max centroids `{-10,-3,+3,+10}` and decoding via `vpshufb` directly into `vpmaddubsw` preserves exact INT8 activation precision (`rel_l2 = 6.38e-8 .. 1.25e-7`) and saturates DDR4 bandwidth.

*Excluded / Non-Applicable 2026 Techniques*:
- **`NVFP4`**: Requires hardware FP4 Tensor Cores (unavailable on Ampere `sm_86` RTX 3070).
- **`Fast-dLLM` / `dLLM-Cache`**: Diffusion LLM architectures only (not autoregressive MoE).
- **`BITCOS` / `BitNet.cpp`**: 1.58-bit ternary weights only.
- **`ASP-DAC 2026` (`arXiv:2512.16473`)**: Listed as related work only (full algorithm details beyond abstract were not verified).

---

## Core Architecture Highlights

- **FITQ 1.0 Native Runtime**: Zero-copy `mmap` loader (`model.fitq`), Hadamard-rotated `plain8` / `T4` / `T5` packed bitstreams, verified exact against FP64 oracle (`acc_diff = 0`, `cos = 1.0000000`).
- **Persistent Rotated Q4/Q6 Dense Sidecar (`src/loader/g4x_q4_pack.{h,cpp}`)**: `G4XQP2` (`2,553.7 MiB`, instant `mmap` reload) with default Phase 10 layout `lm=Q4, attn=SWA4/G8, mlp=Q4` (`dense_q4_mask=13`, `non_exp=1,418.9 MiB`, `-347.0 MiB` vs `mask=5`, `-879.3 MiB` vs all-Q8).
- **Hand-Written Zen 3 GAS Assembly (`src/cpu_asm/fitq_zen3.S`)**: `1x`/`2x`/`4x` multi-token `T4`/`T5` AVX2+BMI2 kernels (`43.3 GB/s` 1x, up to `176.0 GB/s` effective BW on `4x`) driven by a pinned 6-core hybrid spin-then-futex pool.
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**: `dp4a` + `lop3` + `shf.l.clamp` fused decode, GPU-native `Q2_LM` (`batched_moe_q2_kernel<IsGateUp, MaxCnt>`, `q2_moe_tc_*`, `0` spills), BF16 TC router, `BM=128, BN=128, BK=64` 2-stage `cp.async.cg` GEMM, fused on-the-fly FITQ `T4`/`T5` TC MoE (`0` spills), and `Br=4` Global `k_eq_v` FP16 TC FlashAttention-2 (`0` spills).
- **Pinned RAM Expert Arena**: `11.32 GiB` (`EXACT`), `17.30 GiB` (`--vram-mixed`), or `5.98 GiB` (`--vram-q2`) contiguous pinned host memory + zero-copy `25.2–25.8 GB/s` PCIe Gen4 DMA streaming + borrowed-VRAM 2-layer lookahead prefill.
- **MTP Conditional `WHILE+IF` Graph + FR-Spec 32K (`src/runtime/mtp_drafter.{h,cpp}`)**: Supports `Q4_0`, `Q4_K`, `Q2_K`, `Q8_0`, `F16`, `BF16`, and `F32` MTP GGUF files (auto-repacked to split-`Q4_0` in the same `100.3 MiB` VRAM slab with FR-Spec 32K KO+EN shortlist vs `226.2 MiB` full 262K; recommended: `oneiron-dev/gemma-4-26B-A4B-it-MTP-v1-GGUF`), CUDA 13.1 Conditional `WHILE+IF` graph (`1` launch for all draft steps), opt-in Skinny Tree-MTP (`--tree`), zero-copy mapped `embed_tokens` (`0 MiB` VRAM).
- **Opt-In EAGLE-3 Drafter (`src/runtime/eagle3_drafter.{h,cpp}`, `src/gpu_ptx/eagle3_kernels.{h,cu}`)**: Loads vLLM/Speculators 1-layer EAGLE-3 checkpoints (`[1,14,26]` 0-based aux hidden taps, Neox RoPE, `d2t` offset mapping) with a persistent `Q4_0` sidecar (`.g4x_e3q4`, `101.8 MiB`, total `123–139 MiB` VRAM), supporting both greedy and lossless stochastic drafting in `g4x-cli`, `g4x-serve`, and `g4x-bench`.
- **Zero-Permanent-VRAM 27-Layer Vision Tower (`src/vision/`)**: Bundled `356` vision tensors (`569.6 MiB`), PNG/JPEG/PPM/base64 `data:` URI support, `0 MiB` permanent VRAM overhead.
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dep POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, multimodal `image_url`, SWA-safe KV prefix caching, and `O(N log N)` BPE tokenizer.

---

## Verified Benchmarks (Phase 13–14 Suite)

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`, `448 GB/s` GDDR6) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux  
**VRAM Baseline Note**: Phase 14 `g4x-bench` and `g4x-cli` ran at `nvidia-smi` idle **`535–585 MiB` used / `7,276–7,325 MiB` free** (`free_after=515–517 MiB`). Phase 12 baseline ran at `537–546 MiB` idle (`VRAM_exp=1,486–1,515`).

### 1. Greedy 5-Prompt `g4x-bench` (`256 tok`, T=0, 16K ctx, `ko_chat.g4xp`)

| Mode / Config | `en_struct` | `en_code` | `ko_code` | `ko_prose` | `en_prose` | **Med5 / Mean5** | `AvgHit` | `VRAM_exp` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Phase 12 MTP `EXACT` (`4.5bpw`) | `248.26` | `154.08` | `147.01` | `123.09` | `113.77` | `147.01 / 157.24` | — | `1,515` |
| Phase 12 MTP `Q2_V2 + CASE + MOESPEC` | `260.65` | `208.29` | `157.21` | `126.85` | `145.19` | `157.21 / 179.64` | — | `1,515` |
| Phase 12 DFlash `Q2_V2 + AB + CASE + MS` | `324.73` | `215.38` | `147.74` | `94.59` | `121.64` | `147.74 / 180.82` | — | `1,499` |
| **Phase 14 `--vram-mixed 480`** (`idle=555`) | `334.29` | `229.16` | `183.15` | `140.48` | `145.15` | **`183.15 / 206.45`** | `98.3%` | `2,484` (`64.7%`) |
| Phase 14 `--vram-q2` (`idle=585`, lossy 2.25b) | `347.37` | `242.25` | `181.76` | `156.85` | `134.44` | `181.76 / 212.53` | `99.1%` | `2,909` (`75.8%`) |
| Phase 14 `--vram-q2 --moe-topk 6` (`idle=535`) | `370.37` | **`267.18`** | `176.32` | **`168.47`** | **`169.25`** | `176.32 / 230.32` | **`99.2%`** | `2,937` (`76.5%`) |
| **Phase 14 `--vram-q2 --moe-topk 5`** (`idle=535`) | **`384.18`** | `261.88` | **`194.10`** | `165.43` | `149.69` | **`194.10 / 231.05`** | **`99.2%`** | `2,937` (`76.5%`) |

*(All Phase 14 `--vram-q2` runs use the committed default `spec_k=6, spec_pmin=0.45` and FR-Spec 32K KO+EN shortlist. `--vram-q2` ran at `50 MiB` higher desktop overhead than `K6`/`K5`, hence `2,909` vs `2,937` experts.)*

### 2. Korean 256-Token Decode (`g4x-cli`, 16K ctx, `ko_chat.g4xp`, `idle=535–582 MiB`)

**A. Greedy Technical Korean Q&A / Code / Structured Summary**

| Config | `KO_TECH_PROSE` (메모리 병목) | `KO_TECH_CODE` (LRU 캐시) | `KO_TECH_STRCT` (최적화 표+JSON) | Quality Note |
| :--- | ---: | ---: | ---: | :--- |
| `EXACT` (`4.5bpw`) | `134.85` (`44.0% / 2.39`) | `160.14` (`54.3% / 3.01`) | `143.84` (`52.5% / 2.61`) | 100% exact `4.5bpw` |
| **`--vram-mixed 480`** | `154.17` (`47.5% / 2.42`) | `166.73` (`50.6% / 2.64`) | `156.76` (`49.5% / 2.59`) | Top-480 exact; clean Korean prose |
| `--vram-q2` (lossy) | `160.82` (`38.0% / 2.44`) | `182.56` (`45.9% / 2.81`) | **`171.55`** (`45.0% / 2.64`) | Uniform `2.25 bpw` |
| `--vram-q2 --moe-topk 5` | **`172.72`** (`39.8% / 2.39`) | **`199.58`** (`48.2% / 2.81`) | `168.32` (`40.9% / 2.42`) | `L0`/`L29` full `k=8` |

**B. Creative / Factual Korean Prompts & Stochastic Korean Chat (`temp=0.7, top_p=0.9, top_k=40, repeat_penalty=1.05, seed=42`)**

| Config | `KO_PROSE` (한국의 사계절) | `KO_CODE` (Dijkstra) | `KO_STRUCT` (주요 도시 10곳) | `KO_CHAT` Stoch (서울 근교) | `KO_EMPATHY` Stoch (위로) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `EXACT` (Linear) | `130.72` (`40.9%/1.95`) | — | — | `123.10` (`31.8%/2.06`) | — |
| `EXACT` (`--tree`) | — | — | — | `119.77` (`21.7%/2.49`) | — |
| **`--vram-mixed 480` (Linear)** | `128.11` (`37.8%/1.80`) | `178.77` (`55.5%/2.84`)\* | `143.38` (`43.3%/2.19`) | **`133.65`** (`32.9%/2.13`) | **`138.48`** (`32.8%/2.22`) |
| `--vram-mixed 480` (`--tree`) | — | — | — | `126.57` (`20.8%/2.44`) | `119.73` (`18.4%/2.27`) |
| `--vram-q2` (Linear, lossy) | `124.07` (`28.5%/1.63`) | `171.37` (`42.9%/2.67`) | `146.36` (`33.6%/2.25`) | `139.06` (`29.7%/2.03`) | `137.28` (`28.0%/2.03`) |
| `--vram-q2` (`--tree`, lossy) | — | — | — | `130.12` (`19.1%/2.31`) | `130.07` (`18.1%/2.25`) |
| `--vram-q2 --moe-topk 5` | **`138.18`** (`31.5%/1.68`) | **`187.23`** (`43.1%/2.64`) | **`158.43`** (`32.8%/2.31`) | — | — |

*\*Honest Quality Comparison*:
- **`EXACT 4.5bpw`**: Spotless Korean spelling, proper nouns (`두물머리`, `세미원`, `연핫도그`, `파주 헤이리 예술마을`), and identifiers.
- **`--vram-mixed 480`**: Clean, natural Korean prose and polite empathy chat (`두물머리`, `세미원`, `고개를 내밉니다`, `쑥과 냉이`); one minor code-identifier slip (`distances[current나]`) was observed on `KO_CODE`. Use `EXACT` when 100% lossless code/fact accuracy is required.
- **`--vram-q2` (uniform `2.25 bpw`)**: Occasional Korean typos and factual/proper-noun errors on creative or factual prompts (e.g., `내밉 middle`, `흐드둑하게`, `두물여울`, `국립공리`, `광주 72만`).
- **Linear vs Opt-In `--tree` (Skinny Tree-MTP `(8,6)`)**: On all 5 measured 256-tok stochastic Korean chat runs, Tree-MTP increased `tok/st` by **`+11–21%`** while reducing `tok/s` by **`-2.7%` to `-13.5%`** due to larger verification rows (`R<=8`). Consequently, Linear Conditional `WHILE+IF` MTP is the default and `--tree` is opt-in.

### 3. Korean Prefill & 32K Korean Needle (`--ctx 36864`, `dense_q4_mask=13`, Needle `"739482"`)

| Config | `VRAM_exp` | `102 tok` PP | `1,077 tok` PP | `2,247 tok` PP | `7,669 tok` PP | `19,369 tok` PP | `30,484 tok` PP | Needle |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `exact` | `1,558` (`40.6%`) | `811.5` (`125.7ms`) | `2,303.8` | `4,135.6` | `4,478.7` | `3,759.6` | `3,214.2` | **3/3 PASS** |
| `mixed-480` | `2,518` (`65.6%`) | `1,842.3` (`55.4ms`) | `4,350.1` | `4,672.7` | `4,386.3` | `3,693.1` | `3,202.6` | **3/3 PASS** |
| `vram-q2` | `2,959` (`77.1%`) | **`2,100.1`** (`48.6ms`) | **`4,744.7`** | `5,069.7` | `4,680.3` | `3,827.5` | `3,281.9` | **3/3 PASS** |
| `vram-q2 + --kv-tq` | **`3,069` (`79.9%`)** | `2,085.3` (`48.9ms`) | `3,501.4` | `3,319.6` | `3,009.4` | `2,628.1` | `2,356.0` | **3/3 PASS** |
| `vram-q2 + --moe-topk 6` | `2,937` (`76.5%`) | — | — | `5,479.8` | `5,070.2` | `4,130.8` | `3,464.3` | **3/3 PASS** |
| **`vram-q2 + --moe-topk 5`** | `2,937` (`76.5%`) | — | — | **`5,570.6`** | **`5,294.2`** | **`4,221.4`** | **`3,590.9`** | **3/3 PASS** |
| `vram-q2 + --moe-wthr 0.45` | `2,937` (`76.5%`) | — | — | `5,404.3` | `4,928.4` | `4,054.8` | `3,449.8` | **3/3 PASS** |

*(Total: **21/21 PASS** across all 7 configurations. For the first 4 configs, `102 / 1,077 / 2,247 tok` were measured at `idle=540 MiB` before the suffix-preserving `30,484` Needle prompt fix; `7,669 / 19,369 / 30,484 tok` were verified with the fixed prompt. `k6 / k5 / wt0.45` ran at `idle=535–538 MiB`.)*

### 4. Comparison vs `PolyStrata` (Same RTX 3070 + R5 5600 PC, `UD-Q4_K_XL` + MTP)

| Metric | `PolyStrata` (cold / warm) | `g4x` Phase 14 `--vram-mixed 480` | `g4x` Phase 14 `--vram-q2 --moe-topk 5` | Speedup vs cold |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Med5** | `96.3` / `117.6 tok/s` | `183.15 tok/s` | **`194.10 tok/s`** | **`1.90x` / `2.02x`** |
| **Decode Mean5** | `111.0` / `126.3 tok/s` | `206.45 tok/s` | **`231.05 tok/s`** | **`1.86x` / `2.08x`** |
| **Prefill ~2.2–6K** | `1,738 tok/s` (~5.5K) | `4,672.7` (2.2K) / `4,386.3` (7.7K) | **`5,570.6`** (2.2K) / **`5,294.2`** (7.7K) | **`2.52–3.21x`** |

### 5. RTX 3070 8 GiB Hardware Roofline Analysis
Per verify step (`R=4–5`, `--vram-q2`, `dense_q4_mask=13`, `k=5..6`), `g4x` reads:
- `774.5 MB` Attention + `301 MB` Shared MLP + `415 MB` LM Head + `~140 MB` Router/KV + `755–906 MB` `Q2_LM` MoE experts = **`2.38–2.54 GB` GDDR6 reads/step**.
- At `~375 GB/s` sustained RTX 3070 GDDR6 bandwidth (`448 GB/s` theoretical), pure weight reads take `~6.5 ms`, attention/norms/combine add `~3.0 ms`, and FR-Spec MTP drafting takes `~1.5 ms` → **`~11.0–13.5 ms/step` physical floor**.
- Structured output (`tok/st=6.07`) already hits **`347–384 tok/s`** (breaking `300+ tok/s`!).
- Free-form Korean prose/chat (`tok/st=1.63–2.44`, limited by the 100M MTP drafter's intrinsic `~30–48%` Korean top-1 match rate) sits at **`124–199 tok/s`**. Breaking `300 tok/s` on free-form Korean prose requires either a stronger Korean-tuned drafter (`acc >= 70%`) or a higher-bandwidth GPU (`>= 650 GB/s`).

### 6. Multimodal Vision & `g4x-serve` SSE E2E
- `384×384` PNG → `768×768` (`256` soft tokens): encoded in **`1,682.8 ms`**, TTFT `263.8 ms (1,091.6 tok/s)`, decode `88.54 tok/s` (`MTP acc=66.7% tok/st=4.33`), **VRAM `703 → 700 MiB` (`0 MiB` permanent overhead)**.
- Phase 14 `g4x-serve` smoke test (`--vram-mixed 480 --tree`, Korean SSE `temp=0.7`): `/health` `200`, `TTFT=32.8 ms`, `29` clean UTF-8 Korean chunks (`124.46 tok/s`), clean shutdown returning GPU to `550 MiB used / 7,311 MiB free`.

### 7. MTP Drafter A/B/C Comparison (`Official` vs `Scientist42 D-PACE` vs `oneiron-dev MTP-v1`)
Same-session comparison on RTX 3070 8 GiB (`16K ctx`, `256 tok`, `ko_chat.g4xp`, FR-Spec 32K, `100.3 MiB` MTP VRAM; `nvidia-smi` idle **`667–784 MiB` used / `7,077–7,193 MiB` free**, Peak **`~7,659–7,692 MiB`**). All three drafters load into the exact same `100.3 MiB` split-`Q4_0` slab.

| Suite / Metric | Official MTP | Scientist42 D-PACE | **`oneiron-dev` MTP-v1** | Gain vs Official |
| :--- | ---: | ---: | ---: | :---: |
| `g4x-bench MIXED_480` (`Med5 / Mean5`) | `182.27 / 196.99` | **`187.68`** / `207.02` | `187.33` / **`209.46`** | **`+6.3%` Mean5** |
| `g4x-bench Q2+K5` (`Med5 / Mean5`) | `187.05 / 222.91` | `222.74 / 236.57` | **`226.89 / 236.73`** | **`+21.3%` Med5** (`ko_code 187.05 → 226.89`) |
| `g4x-cli` `MIXED_480` `KO_TECH_CODE` (T=0) | `146.81` (`43.2%`) | `143.05` (`45.8%`) | **`165.93`** (`69.1%`) | **`+13.0%`** |
| `g4x-cli` `MIXED_480` `KO_TECH_PROSE` (T=0) | `155.32` (`48.7%`) | `160.04` (`52.1%`) | **`165.36`** (`61.3%`) | **`+6.5%`** |
| `g4x-cli` `MIXED_480` `KO_PROSE` (T=0) | `132.60` (`42.3%`) | `135.86` (`46.4%`) | **`138.97`** (`61.8%`) | **`+4.8%`** |
| `g4x-cli` `MIXED_480` `KO_CHAT` (T=0.7) | `113.21` (`26.1%`) | `117.62` (`27.3%`) | **`128.04`** (`33.5%`) | **`+13.1%`** |
| `g4x-cli` `MIXED_480` `KO_EMPATHY` (T=0.7) | `126.69` (`31.0%`) | **`135.57`** (`35.0%`) | `128.31` (`32.7%`) | **`+7.0%`** *(S42)* |
| `g4x-cli` `Q2+K5` `KO_TECH_CODE` (T=0) | **`174.62`** (`41.0%`) | `157.11` (`41.1%`) | `166.84` (`52.1%`) | *(Official)* |
| `g4x-cli` `Q2+K5` `KO_TECH_PROSE` (T=0) | `153.15` (`33.3%`) | `181.19` (`44.1%`) | **`185.13`** (`58.7%`) | **`+20.9%`** |
| **Korean 7-Prompt Mean (`g4x-cli`)** | **`143.20`** | **`147.21` (`+2.8%`)** | **`154.08`** | **`+7.6%`** |

*Note on `oneiron-dev` MTP-v1 vs 1-layer Korean EAGLE-3*: `oneiron-dev`'s 12.4K on-policy distillation sharpens confidence calibration, lifting Korean acceptance from `~40%` to `60–70%` and cutting wasted verify rows/MoE work by `25–30%`. For comparison, in an earlier clean baseline (`501–520 MiB` idle), 4-layer FR-Spec Official MTP also outperformed 1-layer Korean EAGLE-3 (`BCCard/MoAI-gemma-4-26B-A4B-it-speculator.eagle3`, `123–139 MiB` VRAM) by **`+17–52%`** across all tested Korean/English workloads (`--eagle3` remains available as an opt-in feature).

---

## Build

Requires CUDA Toolkit (`sm_86`), CMake, C++20 compiler, `libpng16`, and `libjpeg`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## Usage & CLI Flags

Key flags (`g4x-serve`, `g4x-cli`, `g4x-bench`):
- **Drafters & FR-Spec**: `--mtp <gguf>` (supports `Q4_0`/`Q4_K`/`Q2_K`/`Q8_0`/`F16`/`BF16`/`F32`), `--dflash <dir>`, `--dflash-block <K>` (default `16`, adaptive `3..K` on), `--no-dflash-adaptive`, `--eagle3 <dir>` (opt-in 1-layer EAGLE-3 drafter, greedy + lossless stochastic, creates `.g4x_e3q4` sidecar), `--rebuild-eagle3-q4`, `--spec-k <N>` (default `5`, `6` with `--vram-q2`), `--spec-pmin <F>` (default `0.55`, `0.45` with `--vram-q2`), `--mtp-full-vocab` (disable FR-Spec 32K KO+EN shortlist), `--prompt-lookup` (opt-in).
- **Opt-In Skinny Tree-MTP**: `--tree` (enables confidence-gated Tree-MTP with exact SpecInfer stochastic verify & KV compaction; higher `tok/st`, lower `tok/s` on 256-tok Korean chat), `--no-tree` (default linear), `--tree-nodes <N>` (default `8`), `--tree-depth <D>` (default `6`).
- **Korean Chat & Profiles**: `--expert-profile <path>`, `--expert-profile-ro`, `--calibrate-profile <path>` (`g4x-bench`, creates `.g4xp` v2 with DuoServe-MoE affinity).
- **GPU-Native `Q2_LM` & HOBBIT-VRAM (Phase 13–14)**: `--vram-q2` (all VRAM experts `Q2_LM`, speed-first/lossy), `--vram-mixed <N>` (HOBBIT-VRAM: keep top-`N` hottest experts exact `4.5bpw`, rest `Q2_LM`), `--moe-topk <K>` (`4..8`, default `8`=off; opt-in middle-layer `1..28` pruning), `--moe-wthr <F>` (default `0`=off; opt-in middle-layer cum-weight pruning).
- **Dense & KV Precision**: `--dense-q8`, `--dense-q4-mask <bitmask>` (default `13`, bit 3 = SWA Q4), `--dense-q6-mask <bitmask>`, `--rebuild-q4`, `--kv-tq` (opt-in TurboQuant `-49.5%` KV VRAM).
- **Phase 12 Cold-RAM Expert & Scheduling (Opt-In)**: `--cold-q2` (`Q2_LM` 2.25 bpw `[M/4][K/64]` AVX2), `--cold-q2-thr <F>` (HOBBIT threshold, default `0.45`, `0` = all Q2), `--rebuild-cold-q2`, `--auto-balance` (FreeToken Roofline dynamic verify split), `--case-skip <F>` (default `0` = off), `--moe-spec-budget <N>` (default `0` = off), `--pcie-frac <F>` (default `0.0`), `--no-pin-ram`.

### Verification & Benchmarks

```bash
./build/test_fitq_ref /path/to/gemma4-heretic-fitq-4.5bpw/model.fitq
./build/bench_roofline
./build/g4x-cli --model /path/to/gemma4-heretic-fitq-4.5bpw \
  --mtp /path/to/mtp-gemma-4-26B-A4B-it.gguf \
  --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp --expert-profile-ro \
  --vram-mixed 480 --temp 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.05 \
  --prompt "주말에 서울 근교로 당일치기 힐링 여행 가기 좋은 곳 3곳을 존댓말로 추천해 주세요." --max-tokens 256
./build/g4x-bench --model /path/to/gemma4-heretic-fitq-4.5bpw \
  --mtp /path/to/mtp-gemma-4-26B-A4B-it.gguf \
  --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp --expert-profile-ro \
  --vram-q2 --moe-topk 5 --ctx 16384 --max-tokens 256
```
