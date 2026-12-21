#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "g4x/fitq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Zen 3 x86-64 GAS (.S) AVX2 + FMA + BMI2 microkernels (System V AMD64 ABI)
// ============================================================================
// Each computes raw unscaled dot products for one 16-row band of K/16 FITQ 16x16 tiles.
// `K` must be a positive multiple of 16 (Gemma 4 26B-A4B uses K=2816 and K=704).
//
// `tile_row` points to (K/16) contiguous 16x16 tiles:
//   t4: W=32 u32 words (128 bytes) per tile -> wc[0..15], wf[0..15]
//   t5: W=40 u32 words (160 bytes) per tile -> wc[0..15], wf[0..23]
//
// Exact FP32 dot product:
//   out_dot16[lr] = sum_{c=0}^{K-1} float(q[lr, c]) * x_rot[c]
// A8 integer dot product:
//   out_acc16[lr] = sum_{c=0}^{K-1} int32_t(q[lr, c]) * int32_t(x_i8[c])
//   (Note: t4 has q in [0..57], safe for vpmaddubsw; t5 has q in [0..229], must NOT overflow s16!)

void g4x_zen3_t4_band_f32(const uint32_t* tile_row, const float* x_rot, int K, float* out_dot16);
void g4x_zen3_t5_band_f32(const uint32_t* tile_row, const float* x_rot, int K, float* out_dot16);
void g4x_zen3_t4_band_a8(const uint32_t* tile_row, const int8_t* x_i8, int K, int32_t* out_acc16);
void g4x_zen3_t5_band_a8(const uint32_t* tile_row, const int8_t* x_i8, int K, int32_t* out_acc16);
void g4x_zen3_t4_band_a8_2x(const uint32_t* tile_row, const int8_t* const* xs, int K, int32_t* out_acc32);
void g4x_zen3_t5_band_a8_2x(const uint32_t* tile_row, const int8_t* const* xs, int K, int32_t* out_acc32);
void g4x_zen3_t4_band_a8_4x(const uint32_t* tile_row, const int8_t* const* xs, int K, int32_t* out_acc64);
void g4x_zen3_t5_band_a8_4x(const uint32_t* tile_row, const int8_t* const* xs, int K, int32_t* out_acc64);

#ifdef __cplusplus
}  // extern "C"
#endif

namespace g4x::cpu {

class SpinPool;

// Input rotation x_rot = FWHT_{rot_in}(D(sign_in) * x) and A8 quantization.
// If x_rot_f32 is non-null, writes rotated FP32 vector.
// If x_i8 is non-null, quantizes x_rot to symmetric int8 [-127..127] with scale & sum.
void rot_in_a8(const float* x, const uint32_t* sign_in, int K, int rot_in,
               float* x_rot_f32, int8_t* x_i8, float* x_scale, int32_t* x_sum);

// Inverse output rotation in-place: y = D(out_signs) * FWHT_{rot_out}(y)
void inv_rot_out(float* y, const uint32_t* out_signs, int M, int rot_out);

// Multi-threaded packed FITQ matvec: y = R_out^-1(W_rot * R_in(x))
// Uses Zen 3 GAS ASM band kernels across SpinPool physical cores 0..5.
void packed_gemv_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                    const uint32_t* sign_in, const uint32_t* out_signs,
                    float unit, int rot_in, int rot_out, int M, int K,
                    const float* x, float* y, bool exact_f32);

// Multi-threaded pre-rotated A8 matvec (no rot_in / inv_rot_out) for raw DDR4 roofline & hybrid MoE.
// If acc_out is non-null, writes raw int32 accumulators [M].
// If y_rot_out is non-null, writes dequantized rotated outputs [M].
void packed_gemv_a8_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K,
                               const int8_t* x_i8, float x_scale, int32_t x_sum,
                               int32_t* acc_out, float* y_rot_out);

// Multi-threaded pre-rotated exact FP32 matvec (no rot_in / inv_rot_out).
void packed_gemv_f32_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                                float unit, int M, int K,
                                const float* x_rot, float* y_rot_out);

// Multi-threaded pre-rotated A8 batched matmul for cnt tokens sharing the same expert (L1/L2 weight reuse).
void packed_gemm_a8_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, int cnt,
                               const int8_t* const* x_i8_ptrs, const float* x_scales, const int32_t* x_sums,
                               float* const* y_rot_ptrs);

// Phase 11C: Ultra-low-bit Q2_LM (2.25 bpw, G=64, integer Lloyd-Max {-10,-3,+3,+10}) Zen 3 AVX2 kernels
void q2_lm_gemv_a8_pre_rot_mt(SpinPool& pool, const uint8_t* qs, const uint16_t* sc,
                              int M, int K, const int8_t* x_i8, float x_scale, float* y_rot_out);

void q2_lm_gemm_a8_pre_rot_mt(SpinPool& pool, const uint8_t* qs, const uint16_t* sc,
                              int M, int K, int cnt,
                              const int8_t* const* x_i8_ptrs, const float* x_scales,
                              float* const* y_rot_ptrs);

// Phase 12C: CASE (arXiv:2612.18209) outlier-channel GLU activation proxy for cold-expert skipping
void case_find_outlier_blocks(const int8_t* x_i8, int K, int out_blks[4]);
float case_estimate_q2_gate_act(const uint8_t* gu_q2_qs, const uint16_t* gu_q2_sc,
                                int M_gate, int K, const int8_t* x_i8, float x_scale,
                                const int outlier_blks[4]);

}  // namespace g4x::cpu

namespace g4x::gpu {

// Input rotation R_in(x) = FWHT_{rot_in}(D(sign_in) * x) for R rows (rot_in in {1, 64, 128, 256, 4096, 8192})
void launch_rot_in_f32(const float* d_x, const uint32_t* d_sign_in, int R, int K, int rot_in,
                       float* d_x_rot, cudaStream_t s);

// Input rotation + A8 quantization (x_i8, x_scale, x_sum).
// When rot_in > 4096 or K > 8192, d_f32_tmp must hold at least R * K floats (rot_in<=8192 runs in SMEM).
void launch_rot_in_a8(const float* d_x, const uint32_t* d_sign_in, int R, int K, int rot_in,
                      int8_t* d_x_i8, float* d_x_scale, int32_t* d_x_sum,
                      float* d_f32_tmp, cudaStream_t s);

// Output inverse rotation R_out^-1(y_rot) = D(out_signs) * FWHT_{rot_out}(y_rot) (rot_out in {1, 64, 128})
void launch_inv_rot_out(const float* d_y_rot, const uint32_t* d_out_signs, int R, int M, int rot_out,
                        float* d_y, cudaStream_t s);

// FITQ packed t4/t5 GEMV (R=1) using sm_86 inline PTX (shf.l.clamp, lop3.b32, dp4a.u32.s32).
// If d_acc_out != nullptr (A8 variant), also writes raw int32 accumulators [M] for exact parity checking.
void launch_packed_gemv_a8(CodeType code, const uint32_t* d_streams, const uint16_t* d_s_row,
                           float unit, int M, int K,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_y_rot, cudaStream_t s, int32_t* d_acc_out = nullptr);

void launch_packed_gemv_f32(CodeType code, const uint32_t* d_streams, const uint16_t* d_s_row,
                            float unit, int M, int K,
                            const float* d_x_rot, float* d_y_rot, cudaStream_t s);

// Plain8 GEMV (u8[M, K], s_row[M]) using sm_86 dp4a.u32.s32 (A8) and exact FP32.
void launch_plain8_gemv_a8(const uint8_t* d_u8, const uint16_t* d_s_row, int M, int K,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_y_rot, cudaStream_t s, int32_t* d_acc_out = nullptr);

void launch_plain8_gemv_f32(const uint8_t* d_u8, const uint16_t* d_s_row, int M, int K,
                            const float* d_x_rot, float* d_y_rot, cudaStream_t s);

// Fused RMSNorm + Input Rotation + A8 quantization (1 launch instead of 2).
// If d_norm_out != nullptr, also writes RMSNorm(d_x, d_w) before rotation (e.g. for MTP tap).
void launch_rms_norm_rot_in_a8(const float* d_x, const float* d_w, const uint32_t* d_sign_in,
                               int R, int K, int rot_in, float eps,
                               int8_t* d_x_i8, float* d_x_scale, int32_t* d_x_sum,
                               float* d_norm_out, cudaStream_t s);

// Multi-matrix Plain8 GEMV sharing one A8 input vector (1 launch for Q+K+V or Gate+Up).
struct Plain8MatDesc {
  const uint8_t* u8 = nullptr;
  const uint16_t* s_row = nullptr;
  float* y_rot = nullptr;
  int M = 0;
};
void launch_plain8_multi_gemv_a8(const Plain8MatDesc* mats, int n_mats, int K,
                                 const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                 cudaStream_t s);

// Grouped GPU MoE parameters passed by value in CUDA constant parameter bank (zero H2D latency).
struct GroupedMoEParams {
  static constexpr int kMaxExp = 8;
  const uint32_t* gu_streams[kMaxExp] = {};
  const uint16_t* gu_s_row[kMaxExp] = {};
  const uint32_t* gu_out_signs[kMaxExp] = {};
  const uint32_t* dn_streams[kMaxExp] = {};
  const uint16_t* dn_s_row[kMaxExp] = {};
  const uint32_t* dn_out_signs[kMaxExp] = {};
  const uint32_t* dn_sign_in[kMaxExp] = {};
  const uint8_t* gu_q2_qs[kMaxExp] = {};
  const uint16_t* gu_q2_sc[kMaxExp] = {};
  const uint8_t* dn_q2_qs[kMaxExp] = {};
  const uint16_t* dn_q2_sc[kMaxExp] = {};
  float gu_unit[kMaxExp] = {};
  float dn_unit[kMaxExp] = {};
  float weight[kMaxExp] = {};
  uint8_t gu_code[kMaxExp] = {};  // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  uint8_t dn_code[kMaxExp] = {};  // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  int n_gpu = 0;
};

// Grouped 4-stage GPU MoE for 1 token (full-SM occupancy 1-band-per-block + fused inv_rot/gelu/rot/sum!):
// Stage 1: gate_up packed GEMV (88 x n_sub blocks, optimal 22/16 warps) -> d_exp_gu[n_gpu, 1408] (rotated)
// Stage 2: inv_rot_out(64) + gelu_tanh(gate)*up + rot_in_a8(64) -> d_dn_x_i8[n_gpu, 704], sc[n_gpu], sum[n_gpu]
// Stage 3: down packed GEMV (176 x n_sub blocks, optimal 8 warps) -> d_moe_each[n_gpu, 2816] (rotated)
// Stage 4: 22-block parallel inv_rot_out(128) * weight[e] + sum (+ optional d_moe_cpu) -> d_moe_sum[2816]
void launch_grouped_moe_a8(const GroupedMoEParams& p,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_exp_gu, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                           float* d_moe_each, float* d_moe_sum, cudaStream_t s);

// Reduce grouped rotated down outputs + optional CPU sum into d_moe_sum[2816] across 22 parallel blocks.
void launch_grouped_dn_invrot_sum(const GroupedMoEParams& p, const float* d_moe_each,
                                  const float* d_moe_cpu, bool has_cpu,
                                  float* d_moe_sum, cudaStream_t s);

// ============================================================================
// Phase 4C: Batched Plain8 GEMM (R=1..256: dp4a weight-reuse for R<=8, sm_86 INT8 Tensor Core mma.sync for R>=9!)
// ============================================================================
void launch_plain8_mm_a8(const uint8_t* d_u8, const uint16_t* d_s_row, int M, int K, int R,
                         const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                         float* d_y_rot, cudaStream_t s, int32_t* d_acc_out = nullptr);

// Batched Packed MoE work-item descriptor (each item processes up to 8 tokens routed to ONE resident expert,
// decoding each 16x16 FITQ tile ONCE for all `cnt` tokens!).
struct alignas(16) BatchedExpWork {
  const uint32_t* gu_streams;
  const uint16_t* gu_s_row;
  const uint32_t* gu_out_signs;
  const uint32_t* dn_streams;
  const uint16_t* dn_s_row;
  const uint32_t* dn_out_signs;
  const uint32_t* dn_sign_in;
  const uint8_t* gu_q2_qs;
  const uint16_t* gu_q2_sc;
  const uint8_t* dn_q2_qs;
  const uint16_t* dn_q2_sc;
  float gu_unit;
  float dn_unit;
  int32_t pair_base;  // offset in [0..total_gpu_pairs) for this work item's cnt pairs
  int32_t cnt;        // 1..8 tokens in this work item
  int32_t tok[8];     // batch row index r in [0..R-1]
  float w[8];         // router weight
  uint8_t gu_code;    // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  uint8_t dn_code;    // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  uint16_t pad;
};

// Per-row deterministic reduction entry (for verify R<=8 bit-exact parity with R=1!)
struct alignas(16) RowPairMap {
  int32_t count;
  int32_t pair_idx[8];
  const uint32_t* dn_out_signs[8];
  float weight[8];
};

// Launch batched GPU MoE over `n_items` work items (`total_pairs` routed token-expert pairs).
// - If `d_row_map != nullptr` (R <= 8 verify), uses 100% deterministic per-row reduction (bit-exact with R=1).
// - If `d_row_map == nullptr` (R >= 9 prefill), scatters via atomicAdd directly into d_moe_sum[R, 2816].
void launch_batched_moe_a8(const BatchedExpWork* d_work, const int32_t* d_gu_t4_idx, int n_gu4,
                           const int32_t* d_gu_t5_idx, int n_gu5,
                           const int32_t* d_dn_t4_idx, int n_dn4,
                           const int32_t* d_dn_t5_idx, int n_dn5,
                           const int32_t* d_pair_to_work, int total_pairs, int R,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                           float* d_moe_pair_rot,
                           const RowPairMap* d_row_map,
                           const float* d_moe_cpu, bool has_cpu,
                           float* d_moe_sum, cudaStream_t s,
                           const int32_t* d_gu_q2_idx = nullptr, int n_gu_q2 = 0,
                           const int32_t* d_dn_q2_idx = nullptr, int n_dn_q2 = 0,
                           const int32_t* d_gu_q2_1_idx = nullptr, int n_gu_q2_1 = 0,
                           const int32_t* d_dn_q2_1_idx = nullptr, int n_dn_q2_1 = 0,
                           const int32_t* d_gu_t6_idx = nullptr, int n_gu6 = 0,
                           const int32_t* d_gu_t3p5_idx = nullptr, int n_gu35 = 0,
                           const int32_t* d_gu_t3_idx = nullptr, int n_gu3 = 0,
                           const int32_t* d_dn_t6_idx = nullptr, int n_dn6 = 0,
                           const int32_t* d_dn_t3p5_idx = nullptr, int n_dn35 = 0,
                           const int32_t* d_dn_t3_idx = nullptr, int n_dn3 = 0);

// Single-expert batched GPU execution (for PCIe-staged cold experts during large R>=16 prefill!):
// Computes ALL `cnt` tokens (Tensor Core BN=32/64 for cnt>=9, dp4a slices of 8 for cnt<=8) for ONE staged expert
// and atomicAdds into d_moe_sum[tok, 2816].
void launch_staged_expert_batch_a8(CodeType gu_code, const uint32_t* gu_streams, const uint16_t* gu_s_row,
                                   const uint32_t* gu_out_signs, float gu_unit,
                                   CodeType dn_code, const uint32_t* dn_streams, const uint16_t* dn_s_row,
                                   const uint32_t* dn_out_signs, const uint32_t* dn_sign_in, float dn_unit,
                                   const int32_t* d_toks, const float* d_ws, int cnt,
                                   const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                   float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                                   float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s);

void launch_staged_q2_expert_batch_a8(const uint8_t* gu_q2_qs, const uint16_t* gu_q2_sc,
                                      const uint32_t* gu_out_signs,
                                      const uint8_t* dn_q2_qs, const uint16_t* dn_q2_sc,
                                      const uint32_t* dn_out_signs, const uint32_t* dn_sign_in,
                                      const int32_t* d_toks, const float* d_ws, int cnt,
                                      const int8_t* d_x_i8, const float* d_x_scale,
                                      float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                                      float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s);

// ============================================================================
// Phase 5: Fused FITQ T4/T5 -> Ampere sm_86 INT8 Tensor Core Prefill MoE
// ============================================================================
struct alignas(16) PrefillExpDesc {
  const uint32_t* gu_streams;
  const uint16_t* gu_s_row;
  const uint32_t* gu_out_signs;
  const uint32_t* dn_streams;
  const uint16_t* dn_s_row;
  const uint32_t* dn_out_signs;
  const uint32_t* dn_sign_in;
  const uint8_t* gu_q2_qs;
  const uint16_t* gu_q2_sc;
  const uint8_t* dn_q2_qs;
  const uint16_t* dn_q2_sc;
  float gu_unit;
  float dn_unit;
  int32_t pair_base;
  int32_t cnt;
  uint8_t gu_code;   // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  uint8_t dn_code;   // 0=T4, 1=T5, 2=Q2_LM, 3=T6, 4=T3P5, 5=T3
  uint16_t pad;
};

struct PrefillTileRef {
  int32_t exp_idx;
  int32_t tok_off;
};

struct PrefillCodeTileGroup {
  const PrefillTileRef* gu32 = nullptr; int n_gu32 = 0;
  const PrefillTileRef* gu64 = nullptr; int n_gu64 = 0;
  const PrefillTileRef* gu128 = nullptr; int n_gu128 = 0;
  const PrefillTileRef* dn32 = nullptr; int n_dn32 = 0;
  const PrefillTileRef* dn64 = nullptr; int n_dn64 = 0;
};

// Launch grouped resident-VRAM prefill MoE wave via fused FITQ-unpack + INT8 Tensor Core mma.sync.m16n8k32.
// Scatters weighted inverse-rotated outputs via atomicAdd into d_moe_sum[R, 2816].
// `extra_codes` optionally points to 3 groups: [0]=T6, [1]=T3P5, [2]=T3.
void launch_prefill_moe_tc_a8(const PrefillExpDesc* d_descs,
                              const PrefillTileRef* d_gu_t4_32, int n_gu4_32,
                              const PrefillTileRef* d_gu_t4_64, int n_gu4_64,
                              const PrefillTileRef* d_gu_t4_128, int n_gu4_128,
                              const PrefillTileRef* d_gu_t5_32, int n_gu5_32,
                              const PrefillTileRef* d_gu_t5_64, int n_gu5_64,
                              const PrefillTileRef* d_gu_t5_128, int n_gu5_128,
                              const PrefillTileRef* d_dn_t4_32, int n_dn4_32,
                              const PrefillTileRef* d_dn_t4_64, int n_dn4_64,
                              const PrefillTileRef* d_dn_t4_128, int n_dn4_128,
                              const PrefillTileRef* d_dn_t5_32, int n_dn5_32,
                              const PrefillTileRef* d_dn_t5_64, int n_dn5_64,
                              const PrefillTileRef* d_dn_t5_128, int n_dn5_128,
                              const int32_t* d_toks, const float* d_ws,
                              const int32_t* d_pair_to_exp, int total_pairs,
                              const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                              float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                              float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s,
                              const PrefillTileRef* d_gu_q2_32 = nullptr, int n_gu_q2_32 = 0,
                              const PrefillTileRef* d_gu_q2_64 = nullptr, int n_gu_q2_64 = 0,
                              const PrefillTileRef* d_gu_q2_128 = nullptr, int n_gu_q2_128 = 0,
                              const PrefillTileRef* d_dn_q2_32 = nullptr, int n_dn_q2_32 = 0,
                              const PrefillTileRef* d_dn_q2_64 = nullptr, int n_dn_q2_64 = 0,
                              const PrefillCodeTileGroup* extra_codes = nullptr);

// Direct single-expert FITQ Tensor Core matmul helper (used for staged cold experts and unit tests).
// When is_gate_up=true: M=1408, K=2816, gathers rows of d_x_i8 via d_toks[0..cnt-1].
// When is_gate_up=false: M=2816, K=704, reads contiguous rows d_x_i8[0..cnt-1] (d_toks ignored).
void launch_fitq_moe_tc_single_a8(CodeType code, bool is_gate_up,
                                  const uint32_t* d_streams, const uint16_t* d_s_row, float unit,
                                  const int32_t* d_toks, int cnt,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float* d_y_rot, cudaStream_t s);

void launch_q2_moe_tc_single_a8(bool is_gate_up,
                                const uint8_t* d_q2_qs, const uint16_t* d_q2_sc,
                                const int32_t* d_toks, int cnt,
                                const int8_t* d_x_i8, const float* d_x_scale,
                                float* d_y_rot, cudaStream_t s);

// ============================================================================
// Phase 8: Mid-Riser Rotated-Q4 (Q4_0_MR, 4.50 bpw, block=32) Dense Kernels
// ============================================================================
// Nibble layout per 16-byte block: byte j in [0..15] holds lo = q[j], hi = q[16 + j].
// Reconstruction: w[b*32 + i] = fp16_to_f32(d_sc[r*(K/32)+b]) * (2 * q[i] - 15).
void launch_q4_gemv_a8(const uint8_t* d_qs, const uint16_t* d_sc, int M, int K,
                       const int8_t* d_x_i8, const float* d_x_scale,
                       float* d_y_rot, cudaStream_t s);

void launch_q4_mm_a8(const uint8_t* d_qs, const uint16_t* d_sc, int M, int K, int R,
                     const int8_t* d_x_i8, const float* d_x_scale,
                     float* d_y_rot, cudaStream_t s);

// Phase 8B: Rotated-Q6 (Q6_0, 6.50 bpw, block=32, ~33 dB SQNR) Dense Kernels
void launch_q6_gemv_a8(const uint8_t* d_ql, const uint8_t* d_qh, const uint16_t* d_sc,
                       int M, int K,
                       const int8_t* d_x_i8, const float* d_x_scale,
                       float* d_y_rot, cudaStream_t s);

void launch_q6_mm_a8(const uint8_t* d_ql, const uint8_t* d_qh, const uint16_t* d_sc,
                     int M, int K, int R,
                     const int8_t* d_x_i8, const float* d_x_scale,
                     float* d_y_rot, cudaStream_t s);

}  // namespace g4x::gpu
