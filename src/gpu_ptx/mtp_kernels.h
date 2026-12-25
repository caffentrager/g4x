#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::mtp {

// Quantize FP32 vector x[K] (K % 32 == 0) into per-32-element Q8_1 blocks (q[K], d[K/32], s[K/32]).
void launch_quantize_q8_1(const float* d_x, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s);

// Fused RMSNorm(x, w) + Q8_1 quantize (1 launch!).
// If d_norm_out != nullptr, also writes RMSNorm(x, w) to d_norm_out.
void launch_rms_norm_q8_1(const float* d_x, const float* d_w, int K, float eps,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          float* d_norm_out, cudaStream_t s);

// Fused GELU(tanh)(gate) * up + Q8_1 quantize (1 launch for FFN mid-stage!).
void launch_gelu_mul_q8_1(const float* d_gate, const float* d_up, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s);

// Fused residual + RMSNorm(y, w) * scale + next sub-block RMSNorm(x, next_w) + Q8_1 quantize (1 launch replaces 2!)
void launch_res_add_norm_scale_next_q8_1(float* d_x, const float* d_y, const float* d_w,
                                         float scale, const float* d_next_w, int width, float eps,
                                         int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s);

// Fused residual + RMSNorm(y, w) * scale (for post-attention & post-FFN of drafter!).
void launch_residual_add_norm_scale(float* d_x, const float* d_y, const float* d_w,
                                    float scale, int width, float eps, cudaStream_t s);

// Aligned split-Q4_0 GEMV (qs[M, K/2] 16-byte aligned, d_sc[M, K/32] FP16) x Q8_1 -> y[M] FP32
// Uses sm_86 dp4a.u32.s32 at 400+ GB/s!
void launch_q4_0_gemv(const uint8_t* d_qs, const __half* d_wsc, int M, int K,
                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                      float* d_y, cudaStream_t s);

// Fused Q4_0 LM Head [V, K=1024] + Online Softmax Max/LSE -> argmax token ID + exact top-1 probability!
// Zero 1 MiB logits buffer needed! Enables early-stop confidence gating!
// Optional `d_short_to_vocab` (FR-Spec): maps shortlist row index -> real vocab token ID.
inline constexpr int kMtpLmMaxBlocks = 512;
void launch_q4_0_lm_head_argmax_prob(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                     const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                     float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                     int32_t* d_out_idx, float* d_out_prob, cudaStream_t s,
                                     const int32_t* d_short_to_vocab = nullptr);

// Full-logits Q4_0 LM Head [V, K=1024] -> FP32 d_logits_out[V] (for lossless stochastic MTP sampling).
// Caller provides scratch buffer `d_logits_out` (e.g., reusing target's d_qkv_raw_ for 0 extra VRAM).
void launch_q4_0_lm_head_logits(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                float* d_logits_out, cudaStream_t s);

// Phase 13B: Batched Tree-MTP kernels (B = 1..4 frontier nodes sharing Q4_0 weights read ONCE!)
void launch_embed_lookup_i8_scaled_batch(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                                         const int32_t* d_tok_ids, int B, int dim,
                                         float emb_scale, float* d_out, int out_stride,
                                         cudaStream_t s);

void launch_quantize_q8_1_batch(const float* d_x, int B, int K, int x_stride,
                                int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s);

void launch_rms_norm_q8_1_batch(const float* d_x, const float* d_w, int B, int K, float eps,
                                int8_t* d_q, float* d_d, int32_t* d_s,
                                float* d_norm_out, cudaStream_t s);

void launch_gelu_mul_q8_1_batch(const float* d_gate, const float* d_up, int B, int K, int row_stride,
                                int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s);

void launch_res_add_norm_scale_next_q8_1_batch(float* d_x, const float* d_y, const float* d_w,
                                               float scale, const float* d_next_w,
                                               int B, int width, float eps,
                                               int8_t* d_q, float* d_d, int32_t* d_s,
                                               cudaStream_t s);

void launch_q4_0_mm_batch(const uint8_t* d_qs, const __half* d_wsc, int M, int K, int B,
                          const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                          float* d_y, cudaStream_t s);

// Batched Q4_0 LM head returning exact top-3 (real_vocab_id, softmax_prob) per row in [B, 3].
// Scratch sizes: d_blk_val[B * kMtpLmMaxBlocks * 3], d_blk_idx[B * kMtpLmMaxBlocks * 3],
//                d_blk_lse[B * kMtpLmMaxBlocks].
void launch_q4_0_lm_head_top3_prob_batch(const uint8_t* d_qs, const __half* d_wsc, int V, int K, int B,
                                         const int32_t* d_short_to_vocab,
                                         const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                         float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                         int32_t* d_out_toks, float* d_out_probs, cudaStream_t s);

void launch_q4_0_lm_head_logits_batch(const uint8_t* d_qs, const __half* d_wsc, int V, int K, int B,
                                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                      float* d_logits_out, cudaStream_t s);

// 100%-lossless GPU candidate compaction for stochastic MTP (1 MiB logits D2H -> ~8 KiB packet!).
inline constexpr int kStochMaxCand = 1024;
struct alignas(16) StochCandPacket {
  int32_t count;
  int32_t pad;
  float vals[kStochMaxCand];
  int32_t ids[kStochMaxCand];
};

void launch_apply_repeat_penalty(float* d_logits, int V,
                                 const int32_t* d_uniq_ids, int n_uniq,
                                 float repeat_penalty, cudaStream_t s,
                                 float presence_penalty = 0.0f);

void launch_apply_repeat_penalty_batch(float* d_logits, int V, int R,
                                       const int32_t* d_uniq_ids_256, const int32_t* d_n_uniq,
                                       float repeat_penalty, cudaStream_t s,
                                       float presence_penalty = 0.0f);

void launch_logits_compact_cutoff(const float* d_logits, int V, float temperature,
                                  float* d_blk_max, float* d_max_out,
                                  StochCandPacket* d_pkt, cudaStream_t s,
                                  float min_p = 0.0f);

void launch_logits_compact_cutoff_batch(const float* d_logits, int V, int R, float temperature,
                                        float* d_blk_max, int blk_stride, float* d_max_out,
                                        StochCandPacket* d_pkts, cudaStream_t s,
                                        float min_p = 0.0f);

// Device-side loop state for CUDA 13.1 Conditional WHILE Graph MTP drafting (1 launch for all K steps!).
struct alignas(16) MtpLoopState {
  int32_t pos_seen[2];     // [0]=pos0, [1]=seen (read indirectly by RoPE & GQA)
  int32_t cur_tok;         // current anchor/draft token ID
  int32_t step;            // 0..max_k-1
  int32_t n_out;           // number of accepted-for-verify draft tokens
  int32_t max_k;           // max draft steps (1..16)
  float p_min;             // cumulative early-stop threshold
  float cum_prob;          // running product of top-1 draft probabilities
  int32_t out_tokens[16];  // drafted token IDs
};

// Zero-copy device embedding lookup: out[i] = dequant_i8(emb_u8[tok_id, i], emb_sc[tok_id]) * emb_scale.
void launch_embed_lookup_i8_scaled(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                                   const int32_t* d_tok_id, int dim, float emb_scale,
                                   float* d_out, cudaStream_t s);

// Host-callable wrapper returning the kernel function pointer & params isn't needed if we add node directly.
// Updates MtpLoopState and sets CUDA graph conditional handles for WHILE loop & IF post_proj skip!
void add_mtp_step_gate_node(cudaGraph_t graph,
                            const cudaGraphNode_t* deps, size_t n_deps,
                            MtpLoopState* d_state,
                            const int32_t* d_out_tok,
                            const float* d_out_prob,
                            cudaGraphConditionalHandle while_handle,
                            cudaGraphConditionalHandle post_handle,
                            cudaGraphNode_t* node_out);

}  // namespace g4x::mtp
