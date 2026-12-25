#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::ops {

// RMSNorm: out[i] = x[i] * inv_rms(x) * w[i] (if w == nullptr, unit weight = 1.0f).
// Supports in-place (out == x).
void launch_rms_norm(const float* d_x, const float* d_w, int rows, int width, float eps,
                     float* d_out, cudaStream_t s);

// Fused residual add after RMSNorm: x[i] += rms_norm(y, w, eps)[i]
void launch_residual_add_norm(float* d_x, const float* d_y, const float* d_w,
                              int rows, int width, float eps, cudaStream_t s);

// Fused elementwise GELU(tanh) * up: out[i] = gelu_tanh(gate[i]) * up[i]
void launch_gelu_mul(const float* d_gate, const float* d_up, int n, float* d_out, cudaStream_t s);

// Vector add: dst[i] += src[i]
void launch_vec_add(float* d_dst, const float* d_src, int n, cudaStream_t s);

// Initialize precomputed RoPE inverse-frequency tables in GPU __constant__ memory (call once at load).
void init_rope_tables();

// Prepare Q, K, V for a single decode step at `pos`:
// - If q/k/v_out_signs != nullptr, applies fused inv_rot_out(128) in SMEM before RMSNorm + RoPE!
// - Q: [n_q, hd] -> (opt inv_rot_out(128)) -> RMSNorm(q_norm) -> RoPE(pos) into d_q_out [n_q, hd]
// - If k_eq_v == false (SWA layer):
//     K: [n_kv, hd] -> (opt inv_rot_out(128)) -> RMSNorm(k_norm) -> RoPE(pos) -> store FP16 d_k_cache
//     V: [n_kv, hd] -> (opt inv_rot_out(128)) -> RMSNorm(unit) -> store FP16 d_v_cache
// - If k_eq_v == true (Global layer):
//     d_v_raw is ignored; V = RMSNorm(unit)(K_raw) -> store FP16 d_v_cache
//     K = RoPE(V * k_norm, pos) -> store FP16 d_k_cache
void launch_qk_norm_rope_kv_store(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                  const float* d_q_norm, const float* d_k_norm,
                                  int n_q, int n_kv, int hd, int rot_pairs, float rope_theta,
                                  float eps, int pos, int kv_cap, bool k_eq_v,
                                  float* d_q_out, __half* d_k_cache, __half* d_v_cache,
                                  cudaStream_t s,
                                  const uint32_t* d_q_out_signs = nullptr,
                                  const uint32_t* d_k_out_signs = nullptr,
                                  const uint32_t* d_v_out_signs = nullptr);

// Fused post-O-projection kernel (supports R >= 1 rows; 1 block per row):
void launch_post_o_fused(float* d_x, const float* d_o_rot, const uint32_t* d_o_out_signs,
                         const float* d_attn_post_norm, const float* d_ffn_pre_norm_2,
                         const float* d_router_scale, const float* d_ffn_norm,
                         const uint32_t* d_mlp_gu_sign_in,
                         int R, int width, float eps,
                         float* d_moe_in, float* d_router_tmp,
                         int8_t* d_mlp_x_i8, float* d_mlp_x_sc, int32_t* d_mlp_x_sum,
                         cudaStream_t s);

// Fused Shared MLP mid-stage (supports R >= 1 rows; gate_stride = 2*ffn_dim when contiguous [gate;up] per row):
void launch_mlp_invrot_gelu_rot_a8(const float* d_gate_rot, const uint32_t* d_gate_out_signs,
                                   const float* d_up_rot, const uint32_t* d_up_out_signs,
                                   const uint32_t* d_dn_sign_in, int R, int ffn_dim, int row_stride,
                                   int8_t* d_x_i8, float* d_x_sc, int32_t* d_x_sum,
                                   cudaStream_t s);

// Router logits + top-8 select (supports R >= 1 rows) when d_router_tmp[R, hidden] is ready
void launch_router_logits_topk_gemma4(const float* d_tmp, const uint16_t* d_router_proj_bf16,
                                      const float* d_per_expert_scale,
                                      int R, int hidden, int n_experts, int top_k,
                                      int32_t* d_top_ids, float* d_top_w,
                                      float* d_logits, cudaStream_t s);

// Fused dual-branch combine + mlp inv_rot(128) + scalar + next layer norm/rot (supports R >= 1 rows)!
void launch_ffn_combine_next_fused(float* d_x, const float* d_mlp_rot, const uint32_t* d_mlp_out_signs,
                                   const float* d_moe_each, int n_gpu,
                                   const float* d_moe_cpu, bool has_cpu,
                                   const float* d_n1, const float* d_n2, const float* d_n_post,
                                   float layer_scalar, int R, int width, float eps,
                                   const float* d_next_norm, const uint32_t* d_next_sign_in,
                                   int8_t* d_next_x_i8, float* d_next_x_sc, int32_t* d_next_x_sum,
                                   float* d_next_norm_out, cudaStream_t s);

// Batched Plain8 LM Head [V, K] + Softcap + Argmax for R rows (1 <= R <= 8): reads 738 MB ONCE!
void launch_plain8_lm_head_batch_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                        int V, int K, int R,
                                        const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                        float softcap,
                                        float* d_blk_val, int32_t* d_blk_idx,
                                        float* d_out_val, int32_t* d_out_idx,
                                        cudaStream_t s);

// Legacy FP16 KV decode attention (kept for --kv-fp16 A/B parity comparison)
void launch_gqa_decode_attn(const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
                            int n_q, int n_kv, int hd, int pos, int kv_cap, int window,
                            float* d_out, cudaStream_t s);

// Batched (R >= 1) QK norm + RoPE + INT8 KV store (supports fused inv_rot_out(128) & single-buffer k_eq_v!):
// - Positions for row r in [0..R-1]: pos = pos0 + r, slot = pos % kv_cap.
// - If k_eq_v == true (Global layer): stores ONLY V_normed in d_v_i8 / d_v_sc (4x smaller than FP16 K+V!).
// - If k_eq_v == false (SWA layer): stores K in d_k_i8 / d_k_sc and V in d_v_i8 / d_v_sc.
void launch_qk_norm_rope_kv_store_i8(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                     const float* d_q_norm, const float* d_k_norm,
                                     int R, int n_q, int n_kv, int hd, int rot_pairs,
                                     float eps, int pos0, int kv_cap, bool k_eq_v,
                                     float* d_q_out,
                                     int8_t* d_k_i8, __half* d_k_sc,
                                     int8_t* d_v_i8, __half* d_v_sc,
                                     cudaStream_t s,
                                     const uint32_t* d_q_out_signs = nullptr,
                                     const uint32_t* d_k_out_signs = nullptr,
                                     const uint32_t* d_v_out_signs = nullptr,
                                     int q_row_stride = 0, int kv_row_stride = 0,
                                     const int32_t* d_tree_pos = nullptr,
                                     const int32_t* d_pos0 = nullptr);

// Unified unscaled GQA Attention reading INT8 KV (SWA K+V or Global single-buffer k_eq_v with on-the-fly RoPE!).
// - Supports R >= 1 causal rows (row r attends up to `kv_end0 + r`; for MTP drafter pass R=1, kv_end0=seen).
// - When R <= kMaxVerifyRows and d_split_buf != nullptr (sized >= R*n_q*splits*(hd+2) floats,
//   with splits <= 32 for R <= 8 and splits <= 16 for R in 9..16),
//   uses multi-block Split-K across all 46 SMs (including indirect d_kv_end for MTP Global CUDA Graphs)!
inline constexpr int kAttnMaxSplits = 32;
int gqa_attn_i8_num_splits(int R, int kv_end0, int window, bool is_global, bool has_split_buf, bool is_tree = false);
void launch_gqa_attn_i8(const float* d_q,
                        const int8_t* d_k_i8, const __half* d_k_sc,
                        const int8_t* d_v_i8, const __half* d_v_sc,
                        const float* d_k_norm,  // required when k_eq_v == true
                        int R, int n_q, int n_kv, int hd, int kv_end0, int kv_cap, int window, bool k_eq_v,
                        float* d_out, float* d_split_buf, cudaStream_t s,
                        const int32_t* d_kv_end = nullptr,
                        int bidir_start = 0, int bidir_end = 0,
                        bool kv_end_fixed = false,
                        const int32_t* d_tree_pos = nullptr,
                        const uint16_t* d_tree_mask = nullptr,
                        int tree_R = 0,
                        int forced_splits = 0);

// Compact accepted speculative-tree KV slots in ascending depth order (1..n_acc):
// Copies slot `(pos0 + path[d]) % kv_cap` -> `(pos0 + d) % kv_cap` safely in-place.
void launch_kv_compact_tree_i8(int8_t* d_k_i8, __half* d_k_sc,
                               int8_t* d_v_i8, __half* d_v_sc,
                               int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                               const int32_t* d_path, int n_acc, cudaStream_t s);

void launch_kv_compact_tree_fp16(__half* d_k_cache, __half* d_v_cache,
                                 int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                                 const int32_t* d_path, int n_acc, cudaStream_t s);

// Phase 5: 3.95x faster Global k_eq_v FlashAttention-2 prefill (R >= 16, zero extra VRAM):
// Pre-converts INT8 V -> FP16 + one-time __sincosf RoPE K_rot in caller-provided scratch strips
// (v_fp16: [tile_cap * n_kv * 512] halfs, kr_fp16: [tile_cap * n_kv * 128] halfs,
//  d_m/d_l: [R * n_q] floats each) and runs 2-blocks/SM Br=2 Tensor Core attention!
void launch_gqa_prefill_glob_keqv_tiled(const float* d_q,
                                        const int8_t* d_v_i8, const __half* d_v_sc,
                                        const float* d_k_norm,
                                        int R, int n_q, int n_kv, int kv_end0, int kv_cap,
                                        __half* d_v_fp16, __half* d_kr_fp16,
                                        float* d_m, float* d_l, int tile_cap,
                                        float* d_out, cudaStream_t s,
                                        const uint8_t* d_v_tq4 = nullptr);

// Helper for MTP drafter: Q-only RMSNorm + RoPE(pos) (no KV store). Supports R >= 1 batched rows.
void launch_q_norm_rope_only(const float* d_q_raw, const float* d_q_norm,
                             int n_q, int hd, int rot_pairs, float eps, int pos,
                             float* d_q_out, cudaStream_t s,
                             const int32_t* d_pos = nullptr, int R = 1);

// Gemma 4 MoE Router (single token):
// tmp = rms_norm_unit(d_attn_out) * (1/sqrt(hidden)) * d_router_scale
// logits[e] = dot(d_router_proj_bf16[e], tmp)  (e = 0..127)
// probs = softmax(logits) -> top-8 -> renormalize weights -> multiply by d_per_expert_scale[e]
// Writes top-8 expert IDs and final weights to d_top_ids[8], d_top_w[8].
void launch_router_topk_gemma4(const float* d_attn_out, const uint16_t* d_router_proj_bf16,
                               const float* d_router_scale, const float* d_per_expert_scale,
                               int hidden, int n_experts, int top_k, float eps,
                               int32_t* d_top_ids, float* d_top_w,
                               float* d_tmp, float* d_logits, cudaStream_t s);

// Dual-branch FFN combine + residual + layer_scalar:
// comb = rms_norm(d_mlp, n1) + rms_norm(d_moe, n2)
// d_x = (d_x + rms_norm(comb, n_post)) * layer_scalar
void launch_ffn_combine_scalar(float* d_x, const float* d_mlp, const float* d_moe,
                               const float* d_n1, const float* d_n2, const float* d_n_post,
                               float layer_scalar, int width, float eps, cudaStream_t s);

// Fused Plain8 LM Head [V, K] + Softcap (30.0 * tanh(x / 30.0)) + 2-stage GPU Argmax.
// Zero 1 MiB logits transfer during greedy decode!
void launch_plain8_lm_head_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                  int V, int K,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float softcap,
                                  float* d_blk_val, int32_t* d_blk_idx,
                                  float* d_out_val, int32_t* d_out_idx,
                                  cudaStream_t s);

// Exact FP32 variant for Plain8 LM Head + Softcap + Argmax / full logits.
void launch_plain8_lm_head_f32_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                      int V, int K,
                                      const float* d_x_rot,
                                      float softcap,
                                      float* d_blk_val, int32_t* d_blk_idx,
                                      float* d_out_val, int32_t* d_out_idx,
                                      cudaStream_t s);

void launch_plain8_lm_head_f32_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                      int V, int K,
                                      const float* d_x_rot,
                                      float softcap, float* d_logits_out, cudaStream_t s);

// Coalesced Plain8 LM Head [V, K] + Softcap writing full FP32 logits[V] (for temp/top-k/top-p sampling).
void launch_plain8_lm_head_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                  int V, int K,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float softcap, float* d_logits_out, cudaStream_t s);

// Batched Plain8 LM Head [V, K] + Softcap writing FP32 logits[R, V] (1 <= R <= 8): reads 738 MB ONCE!
void launch_plain8_lm_head_batch_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                        int V, int K, int R,
                                        const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                        float softcap, float* d_logits_out, cudaStream_t s);

// Phase 8: Mid-Riser Rotated-Q4 (Q4_0_MR, 4.50 bpw, block=32) LM Head kernels (415 MB vs 738 MB!)
void launch_q4_lm_head_argmax(const uint8_t* d_qs, const uint16_t* d_sc,
                              int V, int K,
                              const int8_t* d_x_i8, const float* d_x_scale,
                              float softcap,
                              float* d_blk_val, int32_t* d_blk_idx,
                              float* d_out_val, int32_t* d_out_idx,
                              cudaStream_t s);

void launch_q4_lm_head_batch_argmax(const uint8_t* d_qs, const uint16_t* d_sc,
                                    int V, int K, int R,
                                    const int8_t* d_x_i8, const float* d_x_scale,
                                    float softcap,
                                    float* d_blk_val, int32_t* d_blk_idx,
                                    float* d_out_val, int32_t* d_out_idx,
                                    cudaStream_t s);

void launch_q4_lm_head_logits(const uint8_t* d_qs, const uint16_t* d_sc,
                              int V, int K,
                              const int8_t* d_x_i8, const float* d_x_scale,
                              float softcap, float* d_logits_out, cudaStream_t s);

void launch_q4_lm_head_batch_logits(const uint8_t* d_qs, const uint16_t* d_sc,
                                    int V, int K, int R,
                                    const int8_t* d_x_i8, const float* d_x_scale,
                                    float softcap, float* d_logits_out, cudaStream_t s);

// Helper: weighted accumulate y_acc[i] += weight * y_exp[i]
void launch_weighted_add(float* d_acc, const float* d_src, float weight, int n, cudaStream_t s);

// Helper: zero buffer
void launch_zero_f32(float* d_buf, int n, cudaStream_t s);

// Helper: batched device-side plain8 argmax finalization constants
inline constexpr int kLmArgmaxMaxBlocks = 1024;

// Compact GPU expert table entry for future grouped launch
struct alignas(8) GpuExpertPtrs {
  const uint32_t* gu_streams = nullptr;
  const uint16_t* gu_s_row = nullptr;
  const uint32_t* gu_out_signs = nullptr;
  const uint32_t* dn_streams = nullptr;
  const uint16_t* dn_s_row = nullptr;
  const uint32_t* dn_out_signs = nullptr;
  const uint32_t* dn_sign_in = nullptr;
  float gu_unit = 0.0f;
  float dn_unit = 0.0f;
  uint8_t gu_code = 0;
  uint8_t dn_code = 0;
  uint16_t pad = 0;
};

}  // namespace g4x::ops
