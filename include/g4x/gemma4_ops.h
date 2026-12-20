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

// Prepare Q, K, V for a single decode step at `pos`:
// - Q: [n_q, hd] -> RMSNorm(q_norm) -> RoPE(pos) in-place into d_q_out [n_q, hd]
// - If k_eq_v == false (SWA layer):
//     K: [n_kv, hd] -> RMSNorm(k_norm) -> RoPE(pos) -> store FP16 to d_k_cache[slot, n_kv, hd]
//     V: [n_kv, hd] -> RMSNorm(unit) -> store FP16 to d_v_cache[slot, n_kv, hd]
// - If k_eq_v == true (Global layer):
//     d_v_raw is ignored; V = RMSNorm(unit)(K_raw) -> store FP16 to d_v_cache[slot, n_kv, hd]
//     K = RoPE(V * k_norm, pos) -> store FP16 to d_k_cache[slot, n_kv, hd]
void launch_qk_norm_rope_kv_store(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                  const float* d_q_norm, const float* d_k_norm,
                                  int n_q, int n_kv, int hd, int rot_pairs, float rope_theta,
                                  float eps, int pos, int kv_cap, bool k_eq_v,
                                  float* d_q_out, __half* d_k_cache, __half* d_v_cache,
                                  cudaStream_t s);

// Unscaled GQA decode attention (Gemma 4 attn_scale = 1.0f!).
// Attends over ring positions [max(0, pos - window + 1) .. pos] (if window > 0) or [0 .. pos] (if window == 0).
// One block per query head; online softmax in FP32 reading FP16 KV cache.
void launch_gqa_decode_attn(const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
                            int n_q, int n_kv, int hd, int pos, int kv_cap, int window,
                            float* d_out, cudaStream_t s);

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

// Exact FP32 variant for Plain8 LM Head + Softcap + Argmax.
void launch_plain8_lm_head_f32_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                      int V, int K,
                                      const float* d_x_rot,
                                      float softcap,
                                      float* d_blk_val, int32_t* d_blk_idx,
                                      float* d_out_val, int32_t* d_out_idx,
                                      cudaStream_t s);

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
