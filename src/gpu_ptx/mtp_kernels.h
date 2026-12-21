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
inline constexpr int kMtpLmMaxBlocks = 512;
void launch_q4_0_lm_head_argmax_prob(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                     const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                     float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                     int32_t* d_out_idx, float* d_out_prob, cudaStream_t s);

// Full-logits Q4_0 LM Head [V, K=1024] -> FP32 d_logits_out[V] (for lossless stochastic MTP sampling).
// Caller provides scratch buffer `d_logits_out` (e.g., reusing target's d_qkv_raw_ for 0 extra VRAM).
void launch_q4_0_lm_head_logits(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                float* d_logits_out, cudaStream_t s);

}  // namespace g4x::mtp
