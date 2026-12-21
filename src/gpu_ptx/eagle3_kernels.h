#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::eagle3 {

inline constexpr int kE3LmMaxBlocks = 512;

// RMSNorm(x, w, eps) -> Q8_1 (optional FP32 output d_norm_out). Works for arbitrary K % 32 == 0.
void launch_rms_norm_q8_1(const float* d_x, const float* d_w, int K, float eps,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          float* d_norm_out, cudaStream_t s);

// Fused: e_n = RMSNorm(emb, w_in), h_n = RMSNorm(h, w_h), residual = h_n,
//        quantize concat([e_n, h_n]) [2*dim] -> Q8_1.
void launch_norm_concat_q8_1(const float* d_emb, const float* d_h,
                             const float* d_w_in, const float* d_w_h,
                             int dim, float eps, float* d_res_out,
                             int8_t* d_q, float* d_d, int32_t* d_s,
                             cudaStream_t s);

// Fused: h_mid = res + o_proj; quantize RMSNorm(h_mid, w_post) -> Q8_1.
void launch_res_norm_q8_1(const float* d_res, const float* d_o,
                          const float* d_w_post, int dim, float eps,
                          float* d_mid_out,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          cudaStream_t s);

// Fused: SiLU(gate) * up -> Q8_1 (arbitrary K % 32 == 0).
void launch_silu_mul_q8_1(const float* d_gate, const float* d_up, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          cudaStream_t s);

// Fused: h_next = h_mid + down; quantize RMSNorm(h_next, w_norm) -> Q8_1 (for lm_head).
void launch_res_add_norm_q8_1(const float* d_mid, const float* d_down,
                              const float* d_w_norm, int dim, float eps,
                              float* d_next_out,
                              int8_t* d_q, float* d_d, int32_t* d_s,
                              cudaStream_t s);

// Llama Neox half-split RoPE (theta=10000.0) on Q[n_q, hd] & K[n_kv, hd] + INT8 KV write at slot `pos % kv_cap`.
void launch_rope_kv_write_i8(float* d_q, const float* d_k, const float* d_v,
                             int n_q, int n_kv, int hd, int pos, int kv_cap,
                             float rope_theta,
                             int8_t* d_k_i8, __half* d_k_sc,
                             int8_t* d_v_i8, __half* d_v_sc,
                             cudaStream_t s);

// Causal GQA over INT8 KV cache for R=1 query Q[n_q, hd] attending keys [max(min_kv_pos, pos-kv_cap+1) .. pos].
void launch_causal_gqa_i8(const float* d_q,
                          const int8_t* d_k_i8, const __half* d_k_sc,
                          const int8_t* d_v_i8, const __half* d_v_sc,
                          int pos, int kv_cap, int n_q, int n_kv, int hd,
                          float scale, float* d_out, cudaStream_t s,
                          int min_kv_pos = 0);

// Batched Q8_1 quantization for R rows (row stride K).
void launch_quantize_q8_1_batch(const float* d_x, int R, int K,
                                int8_t* d_q, float* d_d, int32_t* d_s,
                                cudaStream_t s);

// Split-Q4_0 GEMV (qs[M, K/2] 16B aligned, sc[M, K/32] FP16) x Q8_1 -> y[M] FP32.
void launch_q4_0_gemv(const uint8_t* d_qs, const __half* d_wsc, int M, int K,
                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                      float* d_y, cudaStream_t s);

// Batched Split-Q4_0 GEMM (R rows, reads each weight block once for up to 4 rows!) -> y[R, M] FP32.
void launch_q4_0_mm_batch(const uint8_t* d_qs, const __half* d_wsc, int M, int K, int R,
                          const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                          float* d_y, cudaStream_t s);

// Fused Split-Q4_0 LM Head [V, K] + online max/LSE -> real target vocab ID (via d_d2t_vocab) + top-1 prob.
void launch_q4_0_lm_head_argmax_prob(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                     const int32_t* d_d2t_vocab,
                                     const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                     float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                     int32_t* d_out_tok, float* d_out_prob,
                                     cudaStream_t s);

// Split-Q4_0 LM Head [V, K] -> FP32 d_logits[V] (for lossless stochastic rejection sampling).
void launch_q4_0_lm_head_logits(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                float* d_logits_out, cudaStream_t s);

// Batched norms/concat/RoPE/KV-write for context inject (R tokens starting at pos0).
void launch_norm_concat_q8_1_batch(const float* d_emb, const float* d_h,
                                   const float* d_w_in, const float* d_w_h,
                                   int R, int dim, float eps,
                                   int8_t* d_q, float* d_d, int32_t* d_s,
                                   cudaStream_t s);

void launch_rope_kv_write_i8_batch(const float* d_k, const float* d_v,
                                   int R, int n_kv, int hd, int pos0, int kv_cap,
                                   float rope_theta,
                                   int8_t* d_k_i8, __half* d_k_sc,
                                   int8_t* d_v_i8, __half* d_v_sc,
                                   cudaStream_t s);

}  // namespace g4x::eagle3
