#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::vision::gpu {

// Exact FP32 GEMM against FITQ int8row weights:
//   y[r, m] = sum_{k=0}^{K-1} x[r, k] * (fp16(sc[m]) * (float(u8[m, k]) - 128.0f))
void launch_vit_int8row_mm(const uint8_t* d_u8, const uint16_t* d_sc_fp16,
                           int M, int K, int N_rows,
                           const float* d_x, float* d_y, cudaStream_t s);

// Add 2D lookup position embeddings:
//   x[py * n_px + px, d] += bf16(pos_tbl[0, px, d]) + bf16(pos_tbl[1, py, d])
void launch_vit_add_pos2d(float* d_x, const uint16_t* d_pos_tbl_bf16,
                          int n_px, int n_py, int dim, int pos_size, cudaStream_t s);

// RMSNorm with optional BF16 weight (if d_w_bf16 == nullptr, unit weight 1.0f).
void launch_vit_rms_norm(const float* d_x, const uint16_t* d_w_bf16,
                         int rows, int width, float eps, float* d_out, cudaStream_t s);

// Per-head RMSNorm (Q, K with BF16 weights; V with unit weight) + 2D Neox RoPE on Q and K.
// hd must be even (Gemma 4 ViT uses hd=72, half=36, qtr=18).
void launch_vit_qkv_norm_rope2d(float* d_q, float* d_k, float* d_v,
                                const uint16_t* d_qn_bf16, const uint16_t* d_kn_bf16,
                                int n_px, int n_py, int n_heads, int hd,
                                float rope_theta, float eps, cudaStream_t s);

// Bidirectional unscaled (kq_scale = 1.0f) FlashAttention-style online softmax.
void launch_vit_bidir_attn(const float* d_q, const float* d_k, const float* d_v,
                           int N_p, int n_heads, int hd, float* d_out, cudaStream_t s);

// GELU(tanh) * up elementwise.
void launch_vit_gelu_mul(const float* d_gate, const float* d_up, int n, float* d_out, cudaStream_t s);

// Residual add after RMSNorm: x[r, d] += rms_norm(sub[r], w_bf16, eps)[d]
void launch_vit_res_add_norm(float* d_x, const float* d_sub, const uint16_t* d_w_bf16,
                             int rows, int width, float eps, cudaStream_t s);

// 3x3 spatial average pool * sqrt(dim) -> FP32 (pooled - std_bias) * std_scale -> unit RMSNorm.
void launch_vit_pool_std_norm(const float* d_x, int n_px, int n_py, int dim, int pool_k,
                              const uint16_t* d_std_bias_bf16, const uint16_t* d_std_scale_bf16,
                              float eps, float* d_out, cudaStream_t s);

}  // namespace g4x::vision::gpu
