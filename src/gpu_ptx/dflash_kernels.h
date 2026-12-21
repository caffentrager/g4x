#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::dflash {

// Pack target layer output d_x[R, 2816] into d_tap[R, n_taps * 2816] at tap column `tap_idx * 2816`.
void launch_tap_pack(const float* d_x, int R, int hidden, int tap_idx, int n_taps,
                     float* d_tap, cudaStream_t s);

// Look up `K` token embeddings from zero-copy target embed_tokens and scale by `emb_scale = sqrt(2816)`.
void launch_embed_block_i8(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                           const int32_t* d_toks, int K, int dim, float emb_scale,
                           float* d_out, cudaStream_t s);

// Batched Qwen3RMSNorm (x * inv_rms * w, eps) -> FP32 output.
void launch_rms_norm_f32(const float* d_x, const float* d_w, int R, int dim, float eps,
                         float* d_out, cudaStream_t s);

// Batched Qwen3RMSNorm (x * inv_rms * w, eps) + per-row symmetric INT8 quantization (for gpu::launch_q4_mm_a8).
void launch_rms_norm_quant_a8(const float* d_x, const float* d_w, int R, int dim, float eps,
                              int8_t* d_x_i8, float* d_x_sc, cudaStream_t s);

// Batched per-row symmetric INT8 quantization (no norm, for gpu::launch_q4_mm_a8).
void launch_quant_a8(const float* d_x, int R, int dim,
                     int8_t* d_x_i8, float* d_x_sc, cudaStream_t s);

// Inject context K/V rows (from qkv or kv concat with row stride `kv_stride` bytes=floats):
// applies k_norm + Neox half-split RoPE (theta=1e6) to K, quantizes K and V per head to INT8, writes into ring/linear KV cache.
void launch_k_norm_rope_kv_inject_i8(const float* d_k_src, const float* d_v_src, int src_stride,
                                     const float* d_k_norm, int R, int n_kv, int hd, float eps,
                                     int pos0, int kv_cap,
                                     int8_t* d_k_i8, __half* d_k_sc,
                                     int8_t* d_v_i8, __half* d_v_sc,
                                     cudaStream_t s);

// Noise-block Q/K RMSNorm + Neox half-split RoPE (theta=1e6) in-place/out for Q[R, n_q*hd], K[R, n_kv*hd].
// Reads Q, K, V from concatenated QKV output with row stride `qkv_stride`.
void launch_qk_norm_rope_noise(const float* d_qkv, int qkv_stride,
                               const float* d_q_norm, const float* d_k_norm,
                               int R, int n_q, int n_kv, int hd, float eps, int pos0,
                               float* d_q_out, float* d_k_out, float* d_v_out,
                               cudaStream_t s);

// DFlash attention: Q[K, 32*128] attends over INT8 context KV [0..cache_len-1] + FP32 noise KV [cache_len..cache_len+K-1].
// `is_causal=true, window=2048` on layers 0..3; `is_causal=false, window=0` on layer 4.
void launch_dflash_attn_i8(const float* d_q,
                           const int8_t* d_k_i8, const __half* d_k_sc,
                           const int8_t* d_v_i8, const __half* d_v_sc,
                           const float* d_k_noise, const float* d_v_noise,
                           int K, int cache_len, int kv_cap, int window, bool is_causal,
                           int n_q, int n_kv, int hd, float scale,
                           float* d_out, cudaStream_t s);

// Batched SiLU(gate) * up + per-row symmetric INT8 quant (reads concatenated [gate; up] with row stride `2*ffn`).
void launch_silu_mul_quant_a8(const float* d_gu, int R, int ffn,
                              int8_t* d_x_i8, float* d_x_sc, cudaStream_t s);

// Residual add: x[i] += y[i].
void launch_res_add(float* d_x, const float* d_y, int n, cudaStream_t s);

}  // namespace g4x::dflash
