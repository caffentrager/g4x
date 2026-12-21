# g4x — Hardware-Specialized Gemma 4 26B-A4B FITQ Engine for High-Speed Korean Chat

`g4x` is a zero-dependency C++20 / x86-64 Zen 3 GAS AVX2+FMA+BMI2 / CUDA Ampere `sm_86` PTX+Tensor-Core inference engine built specifically for running **Gemma 4 26B-A4B FITQ-4.5bpw** (`karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw`) at hardware speed-of-light on consumer 8 GiB GPUs (**NVIDIA RTX 3070 `sm_86` + AMD Ryzen 5 5600 6C/12T Zen 3 + DDR4**).

### Primary Target: Interactive Korean Chat (`한국어 채팅`)
Korean chat differs from English structured code generation: agglutinative morphology and subword entropy yield lower greedy/stochastic draft acceptance rates (`~35–42%`) and exercise a distinct subset of MoE experts. `g4x` prioritizes **fast, natural, polite Korean chat (`temp=0.7, top_p=0.9, top_k=40, repeat_penalty=1.05`)** without sacrificing exact target fidelity:

- **Lossless Stochastic Korean Chat (exact `4.5bpw`, bit-exact Leviathan rejection sampling)**: **`119.8–134.5 tok/s`** (`+49.0%` vs Phase 10 `90.26 tok/s`, TTFT `69.5–70.0 ms`).
- **Balanced Korean Chat (opt-in HOBBIT `Q2_LM` v2 + exact `4.5bpw` hot/top-weight experts)**: **`134.85 tok/s`** (`KO_PROSE`, TTFT `66.6 ms`) / **`135.59 tok/s`** (`Q2_V2`, `+50.2%` vs Phase 10).
- **Greedy 5-Prompt Decode (`256 tok`, 16K ctx)**: up to **`158.23 Med5 / 179.64 Mean5 tok/s`** (MTP) and **`147.74 Med5 / 180.82 Mean5 tok/s`** (DFlash Adaptive, `en_struct 324.73`, `en_code 215.38`).
- **32K Long-Context Prefill & Needle**: **`4,326.0 tok/s`** @ 5.3K, **`4,069.0 tok/s`** @ 13.4K, **`3,274.4 tok/s`** @ 30.7K, **`3/3` Needle `"739482"` PASS**.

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

- **Preset A — 100% Lossless Korean Chat (Default Exact `4.5bpw`, `~120–134 tok/s`)**
  ```bash
  ./build/g4x-serve \
    --model /path/to/gemma4-heretic-fitq-4.5bpw \
    --mtp /path/to/mtp-gemma-4-26B-A4B-it.gguf \
    --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp \
    --expert-profile-ro --host 127.0.0.1 --port 8080 --ctx 16384
  ```
- **Preset B — Balanced Korean Chat (HOBBIT Tiered Precision, `~129–135 tok/s` KO)**
  Add `--cold-q2 --cold-q2-thr 0.45` (first run builds the `6.0 GiB` `model.fitq.g4x_cold_q2` v2 sidecar once; VRAM hot experts and high relative-weight cold experts remain exact `4.5bpw`).
- **Preset C — Max Throughput (Greedy/Code/Long-Output, MTP `179.6 Mean5` / DFlash `180.8 Mean5`)**
  Add `--cold-q2 --cold-q2-thr 0.0 --case-skip 0.25 --moe-spec-budget 3` (add `--auto-balance` when using `--dflash`).

---

## 2026 Research Techniques Integrated into `g4x`

| Technique | Paper / Source | Implementation Files | Mode | Verified Impact |
| :--- | :--- | :--- | :---: | :--- |
| **Lossless GPU Stochastic Compaction** | Phase 11A + 12A (Draft + Target-Verify) | `include/g4x/sampling.h`, `src/gpu_ptx/mtp_kernels.{h,cu}`, `src/runtime/gemma4_engine.cpp` | **Default ON** | `R×1 MiB → R×8.2 KiB` D2H, `0` spills, **`steps=32 mismatches=0`** bit-exact Leviathan parity |
| **DuoServe-MoE Inter-Layer Affinity** | `arXiv:2509.07379v2` (Apr 2026) | `src/runtime/gemma4_engine.{h,cpp}`, `tests/bench_e2e.cpp` (`.g4xp` v2) | **Default ON** | `29×128×4` transition affinity (`ko_chat.g4xp`, `60 KiB`); KO Prose **`120.58 → 134.45 tok/s` (`+11.5%`)** vs v1 |
| **Farthest-Future Cache Eviction** | `arXiv:2611.15842` (Nov 2026) | `src/runtime/gemma4_engine.cpp` (`poll_async_promote`) | **Default ON** | Protects active & affinity-predicted upcoming experts without altering routing (`ΔNLL = 0`) |
| **FineMoE Preemption & Priority** | `EuroSys 2026` | `src/runtime/gemma4_engine.cpp` (`poll_async_promote`) | **Default ON** | `1/(l - l_now)` promotion urgency; pauses background promotions during urgent staged PCIe DMAs |
| **APEX Adaptive Horizon & Prefetch** | `arXiv:2608.11688` (Aug 2026) | `src/runtime/mtp_drafter.{h,cpp}`, `src/runtime/gemma4_engine.h` | **Default ON** | Dynamically tunes stochastic MTP horizon (`step1_thr ∈ [0.36, 0.44]`, `eff_max_k ∈ [3..5]`) & prefetch width (`+0..+2`) |
| **Ultra-Low-Bit AVX2 `[M/4][K/64]` + `vpshufb` LUT Decode** | Intel Research `arXiv:2508.06753v3` (Aug 2026) · T-MAC / Vec-LUT (`2025–2026`) | `src/loader/g4x_cold_q2.{h,cpp}`, `src/cpu_asm/cpu_kernels.cpp` | Opt-in `--cold-q2` | `G4XCQ2` v2 packs 128 int2 weights/YMM load + 4-row `vphaddd`; `cnt=2: 0.038 ms (2.78x)`, `cnt=4: 0.060 ms (2.45x)` vs L3-warm FITQ; `ce` **`-31.8% ~ -40.3%`** |
| **HOBBIT Tiered Cold Precision** | `HOBBIT` (2026) | `src/runtime/gemma4_engine.{h,cpp}` | Opt-in `--cold-q2-thr <F>` | Cold misses with `w / w_max >= thr` use exact `4.5bpw` FITQ; tail uses `2.25bpw` `Q2_LM` (KO Prose **`134.85 tok/s`**, greedy prose `+7.4..+11.0%` vs uniform Q2) |
| **FreeToken Roofline & Activation-Aware Split** | `arXiv:2608.16157` (Aug 2026) · `arXiv:2611.40668` (Nov 2026) | `src/runtime/gemma4_engine.cpp` (`calibrate_roofline`, `step_batch`) | Prefill **ON** / Verify `--auto-balance` | `<15 ms` startup probe measures live PCIe Gen4 BW (`25.8 GB/s`) & CPU cost (`a + b*cnt`); **`+4.9%` Med5** on DFlash verify |
| **CASE Contribution-Based Skipping** | `arXiv:2612.18209` (Dec 2026) | `include/g4x/kernels.h`, `src/cpu_asm/cpu_kernels.cpp`, `src/runtime/gemma4_engine.cpp` | Opt-in `--case-skip <tau>` | Outlier-block `Ω` sampled GeGLU proxy (`~0.41%` FLOPs) skips `~28–34%` of non-top-2 cold misses; NEVER skips VRAM hits or top-2 experts; 30.7K Needle `3/3 PASS` |
| **MoE-Spec Verify Expert Budgeting** | `arXiv:2602.16052` (Feb 2026) | `src/runtime/gemma4_engine.cpp` (`step_batch`) | Opt-in `--moe-spec-budget <N>` | Caps speculative-only (`tok >= 1`) cold experts/layer while keeping 100% of anchor (`tok == 0`) cold misses; MTP **`179.64 Mean5`**, DFlash **`180.82 Mean5`** |
| **Google TurboQuant KV Cache** | `ICLR 2026` | `src/gpu_ptx/turboquant_kv.{h,cu}` | Opt-in `--kv-tq` | FWHT-256/512 + 3b LM/1b QJL K + 4b LM V (`0` spills, `WHILE+IF` compatible); **`-49.5%` KV VRAM** (`+57` VRAM experts @ 32K), 30.7K Needle `3/3 PASS` |
| **Native DFlash Block-Diffusion** | `ICML 2026` + EMA Adaptive | `src/runtime/dflash_drafter.{h,cpp}`, `src/gpu_ptx/dflash_kernels.{h,cu}` | Opt-in `--dflash <dir>` | Persistent `Q4_0_MR` sidecar (`230.6 MiB`, `294.5 MiB` total VRAM); EMA block sizing `3..16` (`--no-dflash-adaptive` to fix) |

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
- **Ampere `sm_86` CUDA + Inline PTX & Tensor Cores (`src/gpu_ptx/`)**: `dp4a` + `lop3` + `shf.l.clamp` fused decode, BF16 TC router, `BM=128, BN=128, BK=64` 2-stage `cp.async.cg` GEMM, fused on-the-fly FITQ `T4`/`T5` TC MoE (`0` spills), and `Br=4` Global `k_eq_v` FP16 TC FlashAttention-2 (`0` spills).
- **`11.32 GiB` Contiguous 2MB-Hugepage Pinned RAM Expert Arena**: Zero-copy `25.8 GB/s` PCIe Gen4 DMA streaming + borrowed-VRAM 2-layer lookahead prefill (`R<=4096`) + conditional `d_moe_in_` D2H.
- **MTP Conditional `WHILE+IF` Graph (`src/runtime/mtp_drafter.{h,cpp}`)**: Official `mtp-gemma-4-26B-A4B-it.gguf` (`225.4 MiB` `Q4_0`), CUDA 13.1 Conditional `WHILE+IF` graph (`1` launch for all draft steps), zero-copy mapped `embed_tokens` (`0 MiB` VRAM).
- **Zero-Permanent-VRAM 27-Layer Vision Tower (`src/vision/`)**: Bundled `356` vision tensors (`569.6 MiB`), PNG/JPEG/PPM/base64 `data:` URI support, `0 MiB` permanent VRAM overhead.
- **OpenAI HTTP/SSE Server (`g4x-serve`) & CLI (`g4x-cli`)**: Zero-dep POSIX TCP server (`/health`, `/v1/models`, `/v1/chat/completions`), UTF-8 codepoint-boundary SSE streaming, multimodal `image_url`, SWA-safe KV prefix caching, and `O(N log N)` BPE tokenizer.

---

## Verified Benchmarks (Phase 12 Suite)

**Testbed**: NVIDIA RTX 3070 8 GiB (`sm_86`) · AMD Ryzen 5 5600 (6C/12T Zen 3) · 60 GiB DDR4 · Linux  
**VRAM Baseline Note**: Same-session Phase 12 `nvidia-smi` idle was **`537–546 MiB` used / `7,315–7,324 MiB` free** (`VRAM_exp=1,509–1,515` MTP / `1,483–1,499` DFlash) and **`504 MiB` / `7,356 MiB` free** for 32K Needle (`VRAM_exp=1,457`). Earlier Phase 11C ran at `779–841 MiB` idle (`~240–300 MiB` higher desktop overhead, `1,429–1,430` MTP experts) and Phase 10 at `874–934 MiB` idle. All comparisons within each Phase table are strictly apples-to-apples.

### 1. Korean Chat Stochastic Throughput (`g4x-cli`, `temp=0.7, top_p=0.9, top_k=40, repeat_penalty=1.05, max_tokens=160, seed=42`, `ko_chat.g4xp`)

| Config | `KO_PROSE` (한국의 사계절) | `KO_CHAT` (서울 근교 여행) | `EN_CODE` (Dijkstra) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `EXACT` (Phase 12A lossless) | `119.83` (`33.6%/2.19`) | `131.90` (`38.8%/2.50`) | `130.91` (`52.1%/3.48`) | 100% exact `4.5bpw` |
| `Q2_V2` (`--cold-q2-thr 0.0`) | `121.48` (`32.6%/2.19`) | `120.70` (`33.2%/2.16`) | `141.91` (`47.4%/3.14`) | `[M4][K64]` 4-row AVX2 |
| **`HOBBIT_045` (`--cold-q2-thr 0.45`)** | **`134.85`** (`39.2%/2.46`) | `128.86` (`37.1%/2.39`) | `135.22` (`48.9%/3.33`) | TTFT `66.6 ms` on KO Prose |
| `CASE_025` (`Q2_V2 + --case-skip 0.25`) | `124.42` (`case=30.1%`) | `125.17` (`case=33.7%`) | **`148.48`** (`case=32.0%`) | Top-2 & VRAM hits protected |
| `MOESPEC_3` (`Q2_V2 + --moe-spec-budget 3`) | `124.06` (`drop=373`) | **`132.76`** (`drop=210`) | `148.32` (`drop=2,517`) | Anchor token 100% kept |
| `COMBINED` (`Q2_V2 + CASE + MoE-Spec`) | `130.00` (`643/2253, d=285`) | `128.93` (`710/2374, d=245`) | `145.41` (`1263/4537, d=2480`) | Fluency verified clean |

*Korean Prose Stochastic Progression*: Phase 10 `90.26` → Phase 11A `106.19` → Phase 12A Exact (`ko_bilingual`) `129.33` → Phase 12C Exact (`ko_chat` v2) `134.45` → Phase 12B/C `HOBBIT_045 / Q2_V2` **`134.85–135.59 tok/s`** (**`+50.2%` vs Phase 10**).

### 2. Greedy 5-Prompt Decode (`256 tok`, T=0, 16K ctx, `ko_chat.g4xp`, `idle=537 MiB`)

| Mode / Config | `en_struct` | `en_code` | `ko_code` | `ko_prose` | `en_prose` | **Med5 / Mean5** | `VRAM_exp` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| MTP `EXACT` (Phase 12A) | `248.26` | `154.08` | `147.01` | `123.09` | `113.77` | `147.01 / 157.24` | `1,515` |
| MTP `Q2_V2` (`thr=0.0`) | `254.44` | `185.38` | `154.91` | `119.71` | `121.99` | `154.91 / 167.28` | `1,515` |
| MTP `Q2_V2 + CASE 0.25` | `250.67` | `189.17` | `156.64` | **`130.32`** | `136.28` | `156.64 / 172.62` | `1,515` |
| MTP `Q2_V2 + MOESPEC 3` | **`268.18`** | `193.32` | **`158.23`** | `119.35` | `136.17` | **`158.23`** `/ 175.05` | `1,515` |
| **MTP `Q2_V2 + CASE + MOESPEC`** | `260.65` | **`208.29`** | `157.21` | `126.85` | **`145.19`** | **`157.21 / 179.64`** | `1,515` |
| DFlash Adaptive `Q2_V2 + Auto-Balance` | `312.23` | `187.48` | `139.24` | `93.56` | `116.75` | `139.24 / 169.85` | `1,486` |
| **DFlash Adaptive + `Q2_V2 + AB + CASE + MS`** | **`324.73`** | **`215.38`** | **`147.74`** | `94.59` | `121.64` | **`147.74 / 180.82`** | `1,499` |

*Apples-to-apples `MTP --profile` (128 tok, `1,510 exp`, `idle=542 MiB`) — `[M4][K64]` `ce` CPU time reduction*:
- `en_struct`: `6.6 → 4.5 ms` (**`-31.8%`**) · `en_code`: `11.6 → 7.7 ms` (**`-33.6%`**) · `ko_code`: `6.0 → 4.0 ms` (**`-33.3%`**) · `ko_prose`: `3.9 → 2.4 ms` (**`-38.5%`**) · `en_prose`: `7.7 → 4.6 ms` (**`-40.3%`**) (`Med5 114.59 → 132.37 tok/s`, `+15.5%`).

*Turn 1 `ko_bilingual.g4xp` HOBBIT comparison (`idle=542 MiB`, `1,509–1,510 exp`)*: MTP `HOBBIT 0.45` (`Med5=151.55 / Mean5=166.51`) beat uniform `Q2_V2` on prose (`ko_prose 129.34` vs `120.38`, `en_prose 136.59` vs `123.10`).

### 3. Long-Context 32K Prefill & Needle-in-a-Haystack (`--ctx 36864 --32k`, `mask=5`, Needle `"739482"`)

| Config | KV VRAM / `VRAM_exp` | `5,270 tok` PP | `13,430 tok` PP | `30,710 tok` PP | Post-DEC (`5.3K / 13.4K / 30.7K`) | Needle |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| Phase 11 INT8 KV (default) | `382.3 MiB` / `1,366` | `4,087.6 tok/s` | `3,962.1 tok/s` | `3,215.2 tok/s` | `49.6 / 51.8 / 40.2 tok/s` | **3/3 PASS** |
| Phase 11B `--kv-tq` (TurboQuant) | **`193.0 MiB` (`-49.5%`)** / `1,423` | `2,833.2 tok/s` | `2,660.6 tok/s` | `2,284.0 tok/s` | `— / — / 27.8 tok/s` | **3/3 PASS** |
| **Phase 12C `Q2_V2` (`thr=0.0`)** | `382.3 MiB` / `1,457` | **`4,326.0 tok/s`** | `4,065.6 tok/s` | `3,265.3 tok/s` | `64.1 / 59.5 /` **`46.7 tok/s`** | **3/3 PASS** |
| **Phase 12C `Q2_V2 + CASE 0.25`** | `382.3 MiB` / `1,457` | `4,307.0 tok/s` | **`4,069.0 tok/s`** | **`3,274.4 tok/s`** | **`65.3 / 59.9`** `/ 46.1 tok/s` | **3/3 PASS** |

*(Phase 12C Needle ran at `nvidia-smi 504 MiB` idle, `1,457 exp` vs Phase 11 `1,366 exp`.)*

### 4. Comparison vs `PolyStrata` (Same RTX 3070 + R5 5600 PC, `UD-Q4_K_XL` + MTP)

| Metric | `PolyStrata` (cold / warm) | `g4x` Phase 10 (cold) | `g4x` Phase 12C (cold) | Speedup vs cold |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Med5** | `96.3` / `117.6 tok/s` | `137.80–140.68 tok/s` | **`157.21–158.23 tok/s`** | **`+63.3–64.3%`** |
| **Decode Mean5** | `111.0` / `126.3 tok/s` | `153.26–157.25 tok/s` | **`179.64 tok/s`** (DF **`180.82`**) | **`+61.8%`** (DF **`+62.9%`**) |
| **Prefill ~5–6K / ~13K** | `1,738` / `2,062 tok/s` | `4,028.1` / `3,936.3 tok/s` | **`4,326.0` / `4,069.0 tok/s`** | **`2.49x` / `1.97x`** |

### 5. Multimodal Vision E2E (Zero Permanent VRAM)
- `384×384` PNG → `768×768` (`256` soft tokens): encoded in **`1,682.8 ms`**, TTFT `263.8 ms (1,091.6 tok/s)`, decode `88.54 tok/s` (`MTP acc=66.7% tok/st=4.33`), **VRAM `703 → 700 MiB` (`0 MiB` permanent overhead)**.
- `g4x-serve` HTTP/SSE E2E: **5/5 PASS** (`/health`, greedy `1..20`, Korean SSE `temp=0.7`, multi-turn `BLUE-ORION`, base64 PNG vision).

---

## Build

Requires CUDA Toolkit (`sm_86`), CMake, C++20 compiler, `libpng16`, and `libjpeg`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
```

## Usage & CLI Flags

Key flags (`g4x-serve`, `g4x-cli`, `g4x-bench`):
- **Drafters**: `--mtp <gguf>`, `--dflash <dir>`, `--dflash-block <K>` (default `16`, adaptive `3..K` on), `--no-dflash-adaptive`, `--spec-k <N>` (default `5`), `--spec-pmin <F>` (default `0.55`), `--prompt-lookup` (opt-in).
- **Korean Chat & Profiles**: `--expert-profile <path>`, `--expert-profile-ro`, `--calibrate-profile <path>` (`g4x-bench`, creates `.g4xp` v2 with DuoServe-MoE affinity).
- **Dense & KV Precision**: `--dense-q8`, `--dense-q4-mask <bitmask>` (default `13`, bit 3 = SWA Q4), `--dense-q6-mask <bitmask>`, `--rebuild-q4`, `--kv-tq` (opt-in TurboQuant `-49.5%` KV VRAM).
- **Phase 12 Cold-Expert & Scheduling (Opt-In)**: `--cold-q2` (`Q2_LM` 2.25 bpw `[M/4][K/64]` AVX2), `--cold-q2-thr <F>` (HOBBIT threshold, default `0.45`, `0` = all Q2), `--rebuild-cold-q2`, `--auto-balance` (FreeToken Roofline dynamic verify split), `--case-skip <F>` (CASE outlier-channel skipping, default `0` = off), `--moe-spec-budget <N>` (MoE-Spec verify cold-expert cap, default `0` = off), `--pcie-frac <F>` (default `0.0`), `--no-pin-ram`.

### Verification & Benchmarks

```bash
./build/test_fitq_ref /path/to/gemma4-heretic-fitq-4.5bpw/model.fitq
./build/bench_roofline
./build/g4x-cli --model /path/to/gemma4-heretic-fitq-4.5bpw \
  --mtp /path/to/mtp-gemma-4-26B-A4B-it.gguf \
  --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp --expert-profile-ro \
  --cold-q2 --cold-q2-thr 0.45 --temp 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.05 \
  --prompt "주말에 서울 근교로 당일치기 힐링 여행 가기 좋은 곳 3곳을 존댓말로 추천해 주세요." --max-tokens 160
./build/g4x-bench --model /path/to/gemma4-heretic-fitq-4.5bpw \
  --dflash /path/to/gemma4-26b-a4b-dflash --dflash-block 16 \
  --expert-profile /path/to/gemma4-heretic-fitq-4.5bpw/ko_chat.g4xp --expert-profile-ro \
  --cold-q2 --cold-q2-thr 0.0 --auto-balance --case-skip 0.25 --moe-spec-budget 3 --max-tokens 256
```
