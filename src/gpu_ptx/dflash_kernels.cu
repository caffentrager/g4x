#include "gpu_ptx/dflash_kernels.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace g4x::dflash {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float sm[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = (tid < 8) ? sm[tid] : 0.0f;
  if (wid == 0) {
    tot = warp_sum(tot);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float block_max_256(float v) {
  __shared__ float sm[8];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_max(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = (tid < 8) ? sm[tid] : 0.0f;
  if (wid == 0) {
    tot = warp_max(tot);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float block_sum_128(float v) {
  __shared__ float sm[4];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = (tid < 4) ? sm[tid] : 0.0f;
  if (wid == 0) {
    tot = warp_sum(tot);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float block_max_128(float v) {
  __shared__ float sm[4];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_max(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = (tid < 4) ? sm[tid] : 0.0f;
  if (wid == 0) {
    tot = warp_max(tot);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__global__ void tap_pack_kernel(const float* __restrict__ x, int hidden, int tap_idx, int n_taps,
                                float* __restrict__ tap) {
  const int r = blockIdx.x;
  const float* src = x + static_cast<size_t>(r) * hidden;
  float* dst = tap + static_cast<size_t>(r) * (n_taps * hidden) + static_cast<size_t>(tap_idx) * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void embed_block_i8_kernel(const uint8_t* __restrict__ emb_u8,
                                      const uint16_t* __restrict__ emb_sc,
                                      const int32_t* __restrict__ toks,
                                      int dim, float emb_scale,
                                      float* __restrict__ out) {
  const int r = blockIdx.x;
  const int32_t tok = toks[r];
  const uint8_t* row = emb_u8 + static_cast<size_t>(tok) * dim;
  const float sc = __half2float(__ushort_as_half(emb_sc[tok])) * emb_scale;
  float* dst = out + static_cast<size_t>(r) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    dst[i] = (static_cast<float>(row[i]) - 128.0f) * sc;
  }
}

__global__ void rms_norm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    int dim, float eps, float* __restrict__ out) {
  const int r = blockIdx.x;
  const float* xr = x + static_cast<size_t>(r) * dim;
  float* yr = out + static_cast<size_t>(r) * dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum_256(ss) / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = xr[i] * inv * w[i];
  }
}

__global__ void rms_norm_quant_a8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                         int dim, float eps,
                                         int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
  const int r = blockIdx.x;
  const float* xr = x + static_cast<size_t>(r) * dim;
  int8_t* qr = x_i8 + static_cast<size_t>(r) * dim;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum_256(ss) / static_cast<float>(dim) + eps);
  float amax = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float nv = xr[i] * inv * w[i];
    amax = fmaxf(amax, fabsf(nv));
  }
  const float mx = block_max_256(amax);
  const float sc = mx / 127.0f;
  const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (threadIdx.x == 0) x_sc[r] = sc;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float nv = xr[i] * inv * w[i];
    int iv = __float2int_rn(nv * isc);
    qr[i] = static_cast<int8_t>(max(-127, min(127, iv)));
  }
}

__global__ void quant_a8_kernel(const float* __restrict__ x, int dim,
                                int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
  const int r = blockIdx.x;
  const float* xr = x + static_cast<size_t>(r) * dim;
  int8_t* qr = x_i8 + static_cast<size_t>(r) * dim;
  float amax = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(xr[i]));
  }
  const float mx = block_max_256(amax);
  const float sc = mx / 127.0f;
  const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (threadIdx.x == 0) x_sc[r] = sc;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    int iv = __float2int_rn(xr[i] * isc);
    qr[i] = static_cast<int8_t>(max(-127, min(127, iv)));
  }
}

// One block (128 threads) per (row, kv_head): K norm + Neox RoPE (theta=1e6) + INT8 KV store (K and V).
__global__ void k_norm_rope_kv_inject_i8_kernel(const float* __restrict__ k_src,
                                                const float* __restrict__ v_src,
                                                int src_stride,
                                                const float* __restrict__ k_norm,
                                                int n_kv, int hd, float eps,
                                                int pos0, int kv_cap,
                                                int8_t* __restrict__ k_i8, __half* __restrict__ k_sc,
                                                int8_t* __restrict__ v_i8, __half* __restrict__ v_sc) {
  const int r = blockIdx.y;
  const int kvh = blockIdx.x;
  const int d = threadIdx.x;
  const int pos = pos0 + r;
  const int slot = pos % kv_cap;
  const int half_d = hd >> 1;

  const float* kr = k_src + static_cast<size_t>(r) * src_stride + kvh * hd;
  const float* vr = v_src + static_cast<size_t>(r) * src_stride + kvh * hd;

  const float kv_val = kr[d];
  const float k_inv = rsqrtf(block_sum_128(kv_val * kv_val) / static_cast<float>(hd) + eps);
  const float kn = kv_val * k_inv * k_norm[d];

  __shared__ float sm_k[128];
  sm_k[d] = kn;
  __syncthreads();

  const int p = (d < half_d) ? d : (d - half_d);
  const float freq = powf(1000000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(hd));
  float si, co;
  __sincosf(static_cast<float>(pos) * freq, &si, &co);
  const float a = sm_k[p];
  const float b = sm_k[p + half_d];
  const float k_rot = (d < half_d) ? (a * co - b * si) : (b * co + a * si);

  const float k_amax = block_max_128(fabsf(k_rot));
  const float ks = k_amax / 127.0f;
  const float iks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
  const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
  if (d == 0) k_sc[hidx] = __float2half_rn(ks);
  k_i8[hidx * hd + d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(k_rot * iks))));

  const float vv = vr[d];
  const float v_amax = block_max_128(fabsf(vv));
  const float vs = v_amax / 127.0f;
  const float ivs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
  if (d == 0) v_sc[hidx] = __float2half_rn(vs);
  v_i8[hidx * hd + d] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * ivs))));
}

// One block (128 threads) per (row, head) where head in [0..n_q+n_kv-1]
__global__ void qk_norm_rope_noise_kernel(const float* __restrict__ qkv, int qkv_stride,
                                          const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          int n_q, int n_kv, int hd, float eps, int pos0,
                                          float* __restrict__ q_out,
                                          float* __restrict__ k_out,
                                          float* __restrict__ v_out) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  const int pos = pos0 + r;
  const int half_d = hd >> 1;
  const float* row = qkv + static_cast<size_t>(r) * qkv_stride;

  if (h < n_q) {
    const float* qr = row + h * hd;
    const float val = qr[d];
    const float inv = rsqrtf(block_sum_128(val * val) / static_cast<float>(hd) + eps);
    __shared__ float sm[128];
    sm[d] = val * inv * q_norm[d];
    __syncthreads();
    const int p = (d < half_d) ? d : (d - half_d);
    const float freq = powf(1000000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(hd));
    float si, co;
    __sincosf(static_cast<float>(pos) * freq, &si, &co);
    const float a = sm[p], b = sm[p + half_d];
    q_out[(static_cast<size_t>(r) * n_q + h) * hd + d] =
        (d < half_d) ? (a * co - b * si) : (b * co + a * si);
  } else {
    const int kvh = h - n_q;
    const float* kr = row + n_q * hd + kvh * hd;
    const float* vr = row + (n_q + n_kv) * hd + kvh * hd;
    const float val = kr[d];
    const float inv = rsqrtf(block_sum_128(val * val) / static_cast<float>(hd) + eps);
    __shared__ float sm[128];
    sm[d] = val * inv * k_norm[d];
    __syncthreads();
    const int p = (d < half_d) ? d : (d - half_d);
    const float freq = powf(1000000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(hd));
    float si, co;
    __sincosf(static_cast<float>(pos) * freq, &si, &co);
    const float a = sm[p], b = sm[p + half_d];
    k_out[(static_cast<size_t>(r) * n_kv + kvh) * hd + d] =
        (d < half_d) ? (a * co - b * si) : (b * co + a * si);
    v_out[(static_cast<size_t>(r) * n_kv + kvh) * hd + d] = vr[d];
  }
}

// 1 block (128 threads = 1 element/thread for hd=128) per (r, qh).
__global__ void dflash_attn_i8_kernel(const float* __restrict__ q,
                                      const int8_t* __restrict__ k_i8, const __half* __restrict__ k_sc,
                                      const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                      const float* __restrict__ k_noise, const float* __restrict__ v_noise,
                                      int K, int cache_len, int kv_cap, int window, bool is_causal,
                                      int n_q, int n_kv, int hd, float scale,
                                      float* __restrict__ out) {
  const int r = blockIdx.y;
  const int qh = blockIdx.x;
  const int kvh = qh / (n_q / n_kv);
  const int d = threadIdx.x;
  const int q_pos = cache_len + r;

  const float qd = q[(static_cast<size_t>(r) * n_q + qh) * hd + d] * scale;
  float m = -FLT_MAX;
  float l = 0.0f;
  float o = 0.0f;

  const int start_k = (window > 0 && q_pos - window + 1 > 0) ? (q_pos - window + 1) : 0;

  // 1. Committed INT8 context KV cache [start_k .. cache_len - 1]
  for (int t = start_k; t < cache_len; ++t) {
    const int slot = t % kv_cap;
    const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
    const float ks = __half2float(__ldg(k_sc + hidx));
    const float kd = static_cast<float>(__ldg(k_i8 + hidx * hd + d)) * ks;
    const float s = block_sum_128(qd * kd);
    const float m_new = fmaxf(m, s);
    const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - m_new);
    const float p = __expf(s - m_new);
    const float vs = __half2float(__ldg(v_sc + hidx));
    const float vd = static_cast<float>(__ldg(v_i8 + hidx * hd + d)) * vs;
    o = o * alpha + p * vd;
    l = l * alpha + p;
    m = m_new;
  }

  // 2. Noise block FP32 KV [0 .. K - 1] (causal on layers 0..3, bidirectional on layer 4)
  const int n_end = is_causal ? (r + 1) : K;
  for (int j = 0; j < n_end; ++j) {
    const size_t off = (static_cast<size_t>(j) * n_kv + kvh) * hd + d;
    const float s = block_sum_128(qd * k_noise[off]);
    const float m_new = fmaxf(m, s);
    const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - m_new);
    const float p = __expf(s - m_new);
    o = o * alpha + p * v_noise[off];
    l = l * alpha + p;
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  out[(static_cast<size_t>(r) * n_q + qh) * hd + d] = o * inv_l;
}

__global__ void silu_mul_quant_a8_kernel(const float* __restrict__ gu, int ffn,
                                         int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
  const int r = blockIdx.x;
  const float* gp = gu + static_cast<size_t>(r) * (2 * ffn);
  const float* up = gp + ffn;
  int8_t* qr = x_i8 + static_cast<size_t>(r) * ffn;
  float amax = 0.0f;
  for (int i = threadIdx.x; i < ffn; i += blockDim.x) {
    const float g = gp[i];
    const float v = (g / (1.0f + __expf(-g))) * up[i];
    amax = fmaxf(amax, fabsf(v));
  }
  const float mx = block_max_256(amax);
  const float sc = mx / 127.0f;
  const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (threadIdx.x == 0) x_sc[r] = sc;
  for (int i = threadIdx.x; i < ffn; i += blockDim.x) {
    const float g = gp[i];
    const float v = (g / (1.0f + __expf(-g))) * up[i];
    int iv = __float2int_rn(v * isc);
    qr[i] = static_cast<int8_t>(max(-127, min(127, iv)));
  }
}

__global__ void res_add_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

}  // namespace

void launch_tap_pack(const float* d_x, int R, int hidden, int tap_idx, int n_taps,
                     float* d_tap, cudaStream_t s) {
  tap_pack_kernel<<<R, 256, 0, s>>>(d_x, hidden, tap_idx, n_taps, d_tap);
}

void launch_embed_block_i8(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                           const int32_t* d_toks, int K, int dim, float emb_scale,
                           float* d_out, cudaStream_t s) {
  embed_block_i8_kernel<<<K, 256, 0, s>>>(d_emb_u8, d_emb_sc, d_toks, dim, emb_scale, d_out);
}

void launch_rms_norm_f32(const float* d_x, const float* d_w, int R, int dim, float eps,
                         float* d_out, cudaStream_t s) {
  rms_norm_f32_kernel<<<R, 256, 0, s>>>(d_x, d_w, dim, eps, d_out);
}

void launch_rms_norm_quant_a8(const float* d_x, const float* d_w, int R, int dim, float eps,
                              int8_t* d_x_i8, float* d_x_sc, cudaStream_t s) {
  rms_norm_quant_a8_kernel<<<R, 256, 0, s>>>(d_x, d_w, dim, eps, d_x_i8, d_x_sc);
}

void launch_quant_a8(const float* d_x, int R, int dim,
                     int8_t* d_x_i8, float* d_x_sc, cudaStream_t s) {
  quant_a8_kernel<<<R, 256, 0, s>>>(d_x, dim, d_x_i8, d_x_sc);
}

void launch_k_norm_rope_kv_inject_i8(const float* d_k_src, const float* d_v_src, int src_stride,
                                     const float* d_k_norm, int R, int n_kv, int hd, float eps,
                                     int pos0, int kv_cap,
                                     int8_t* d_k_i8, __half* d_k_sc,
                                     int8_t* d_v_i8, __half* d_v_sc,
                                     cudaStream_t s) {
  k_norm_rope_kv_inject_i8_kernel<<<dim3(n_kv, R), 128, 0, s>>>(
      d_k_src, d_v_src, src_stride, d_k_norm, n_kv, hd, eps, pos0, kv_cap,
      d_k_i8, d_k_sc, d_v_i8, d_v_sc);
}

void launch_qk_norm_rope_noise(const float* d_qkv, int qkv_stride,
                               const float* d_q_norm, const float* d_k_norm,
                               int R, int n_q, int n_kv, int hd, float eps, int pos0,
                               float* d_q_out, float* d_k_out, float* d_v_out,
                               cudaStream_t s) {
  qk_norm_rope_noise_kernel<<<dim3(n_q + n_kv, R), 128, 0, s>>>(
      d_qkv, qkv_stride, d_q_norm, d_k_norm, n_q, n_kv, hd, eps, pos0,
      d_q_out, d_k_out, d_v_out);
}

void launch_dflash_attn_i8(const float* d_q,
                           const int8_t* d_k_i8, const __half* d_k_sc,
                           const int8_t* d_v_i8, const __half* d_v_sc,
                           const float* d_k_noise, const float* d_v_noise,
                           int K, int cache_len, int kv_cap, int window, bool is_causal,
                           int n_q, int n_kv, int hd, float scale,
                           float* d_out, cudaStream_t s) {
  dflash_attn_i8_kernel<<<dim3(n_q, K), 128, 0, s>>>(
      d_q, d_k_i8, d_k_sc, d_v_i8, d_v_sc, d_k_noise, d_v_noise,
      K, cache_len, kv_cap, window, is_causal, n_q, n_kv, hd, scale, d_out);
}

void launch_silu_mul_quant_a8(const float* d_gu, int R, int ffn,
                              int8_t* d_x_i8, float* d_x_sc, cudaStream_t s) {
  silu_mul_quant_a8_kernel<<<R, 256, 0, s>>>(d_gu, ffn, d_x_i8, d_x_sc);
}

void launch_res_add(float* d_x, const float* d_y, int n, cudaStream_t s) {
  const int blocks = (n + 255) / 256;
  res_add_kernel<<<blocks, 256, 0, s>>>(d_x, d_y, n);
}

}  // namespace g4x::dflash
