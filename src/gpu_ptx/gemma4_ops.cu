#include "g4x/gemma4_ops.h"
#include "g4x/spec.h"
#include "gpu_ptx/turboquant_kv.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace g4x::ops {
namespace {

__constant__ float c_inv_freq_swa[128];
__constant__ float c_inv_freq_glob[64];
static bool g_rope_tables_ready = false;

__device__ __forceinline__ float signed_val(float v, const uint32_t* signs, int i) {
  return (signs && ((signs[i >> 5] >> (i & 31)) & 1u)) ? -v : v;
}

template <int kRot, int kThreads>
__device__ __forceinline__ void inv_rot_smem(float* buf, const uint32_t* signs, int sign_base, int n) {
  constexpr unsigned full = 0xffffffffu;
  for (int i = threadIdx.x; i < n; i += kThreads) {
    float v = buf[i];
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    buf[i] = v;
  }
  __syncthreads();
#pragma unroll
  for (int h = 32; h < kRot; h <<= 1) {
    for (int j = threadIdx.x; j < (n >> 1); j += kThreads) {
      const int idx = j + (j & -h);
      const float a = buf[idx];
      const float b = buf[idx + h];
      buf[idx] = a + b;
      buf[idx + h] = a - b;
    }
    __syncthreads();
  }
  const float norm = (kRot == 64) ? 0.125f : 0.08838834764831845f;
  for (int i = threadIdx.x; i < n; i += kThreads) {
    buf[i] = signed_val(buf[i] * norm, signs, sign_base + i);
  }
  __syncthreads();
}

template <int kRot, int kThreads>
__device__ __forceinline__ void fwd_rot_quantize_smem(float* buf, const uint32_t* signs, int n,
                                                      int8_t* q_out, float* sc_out, int32_t* sum_out) {
  constexpr unsigned full = 0xffffffffu;
  constexpr int kWarps = kThreads / 32;
  __shared__ float sm_peak[kWarps];
  __shared__ int sm_sum[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

  for (int i = tid; i < n; i += kThreads) {
    float v = signed_val(buf[i], signs, i);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    buf[i] = v;
  }
  __syncthreads();
#pragma unroll
  for (int h = 32; h < kRot; h <<= 1) {
    for (int j = tid; j < (n >> 1); j += kThreads) {
      const int idx = j + (j & -h);
      const float a = buf[idx];
      const float b = buf[idx + h];
      buf[idx] = a + b;
      buf[idx + h] = a - b;
    }
    __syncthreads();
  }
  const float norm = (kRot == 64) ? 0.125f : ((kRot == 256) ? 0.0625f : 0.08838834764831845f);
  float peak = 0.0f;
  for (int i = tid; i < n; i += kThreads) {
    const float v = buf[i] * norm;
    buf[i] = v;
    peak = fmaxf(peak, fabsf(v));
  }
#pragma unroll
  for (int h = 16; h > 0; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) sm_peak[wid] = peak;
  __syncthreads();
  peak = sm_peak[lane % kWarps];
#pragma unroll
  for (int h = kWarps / 2; h > 0; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  const float scale = peak / 127.0f;
  int sum = 0;
  for (int i = tid; i < n; i += kThreads) {
    int v = (scale > 0.0f) ? __float2int_rn(buf[i] / scale) : 0;
    v = max(-127, min(127, v));
    q_out[i] = static_cast<int8_t>(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) sm_sum[wid] = sum;
  __syncthreads();
  if (!wid) {
    sum = __reduce_add_sync(full, (lane < kWarps) ? sm_sum[lane] : 0);
    if (!lane) {
      *sc_out = scale;
      *sum_out = sum;
    }
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float smem[kThreads / 32];
  v = warp_sum(v);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float tot = 0.0f;
  if (wid == 0) {
    tot = (lane < (kThreads / 32)) ? smem[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) smem[0] = tot;
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ int dp4a_u8_s8(uint32_t a, int32_t b, int32_t c) {
  int res;
  asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                int width, float eps, float* __restrict__ out) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * width;
  float* outr = out + static_cast<size_t>(row) * width;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<256>(ss) / static_cast<float>(width) + eps);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float wt = w ? w[i] : 1.0f;
    outr[i] = xr[i] * inv * wt;
  }
}

__global__ void residual_add_norm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                         const float* __restrict__ w, int width, float eps) {
  const int row = blockIdx.x;
  const float* yr = y + static_cast<size_t>(row) * width;
  float* xr = x + static_cast<size_t>(row) * width;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float v = yr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<256>(ss) / static_cast<float>(width) + eps);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    xr[i] += yr[i] * inv * w[i];
  }
}

__global__ void gelu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                int n, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = gelu_tanh(gate[i]) * up[i];
}

__global__ void vec_add_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void weighted_add_kernel(float* __restrict__ dst, const float* __restrict__ src, float w, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += w * src[i];
}

__global__ void zero_f32_kernel(float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = 0.0f;
}

// One block per head (Q heads first, then K/V heads)
template <int kThreads>
__global__ void qk_norm_rope_kv_kernel(const float* __restrict__ q_raw,
                                       const float* __restrict__ k_raw,
                                       const float* __restrict__ v_raw,
                                       const float* __restrict__ q_norm,
                                       const float* __restrict__ k_norm,
                                       const uint32_t* __restrict__ q_out_signs,
                                       const uint32_t* __restrict__ k_out_signs,
                                       const uint32_t* __restrict__ v_out_signs,
                                       int n_q, int n_kv, int hd, int rot_pairs,
                                       float rope_theta, float eps, int pos, int kv_cap,
                                       bool k_eq_v,
                                       float* __restrict__ q_out,
                                       __half* __restrict__ k_cache,
                                       __half* __restrict__ v_cache) {
  const int item = blockIdx.x;
  const int half = hd >> 1;
  const int slot = pos % kv_cap;
  const float* inv_freq = (hd == 512) ? c_inv_freq_glob : c_inv_freq_swa;
  (void)rope_theta;

  extern __shared__ float sh[];  // hd floats

  if (item < n_q) {
    const float* src = q_raw + static_cast<size_t>(item) * hd;
    for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = src[i];
    __syncthreads();
    if (q_out_signs) inv_rot_smem<128, kThreads>(sh, q_out_signs, item * hd, hd);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float v = sh[i];
      ss += v * v;
    }
    const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hd) + eps);
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      sh[i] = sh[i] * inv * q_norm[i];
    }
    __syncthreads();
    float* dst = q_out + static_cast<size_t>(item) * hd;
    for (int d = threadIdx.x; d < half; d += kThreads) {
      float x0 = sh[d];
      float x1 = sh[d + half];
      if (d < rot_pairs) {
        const float ang = static_cast<float>(pos) * inv_freq[d];
        float si, co;
        sincosf(ang, &si, &co);
        dst[d] = x0 * co - x1 * si;
        dst[d + half] = x1 * co + x0 * si;
      } else {
        dst[d] = x0;
        dst[d + half] = x1;
      }
    }
    return;
  }

  const int h = item - n_q;
  if (h < n_kv) {
    const float* ksrc = k_raw + static_cast<size_t>(h) * hd;
    for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = ksrc[i];
    __syncthreads();
    if (k_out_signs) inv_rot_smem<128, kThreads>(sh, k_out_signs, h * hd, hd);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float v = sh[i];
      ss += v * v;
    }
    const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hd) + eps);

    __half* kdst = k_cache + (static_cast<size_t>(slot) * n_kv + h) * hd;
    __half* vdst = v_cache + (static_cast<size_t>(slot) * n_kv + h) * hd;

    if (k_eq_v) {
      // V = unit RMSNorm(K_raw), K = RoPE(V * k_norm)
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        const float vn = sh[i] * inv;
        vdst[i] = __float2half_rn(vn);
        sh[i] = vn * k_norm[i];
      }
      __syncthreads();
      for (int d = threadIdx.x; d < half; d += kThreads) {
        float x0 = sh[d];
        float x1 = sh[d + half];
        if (d < rot_pairs) {
          const float ang = static_cast<float>(pos) * inv_freq[d];
          float si, co;
          sincosf(ang, &si, &co);
          kdst[d] = __float2half_rn(x0 * co - x1 * si);
          kdst[d + half] = __float2half_rn(x1 * co + x0 * si);
        } else {
          kdst[d] = __float2half_rn(x0);
          kdst[d + half] = __float2half_rn(x1);
        }
      }
    } else {
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        sh[i] = sh[i] * inv * k_norm[i];
      }
      __syncthreads();
      for (int d = threadIdx.x; d < half; d += kThreads) {
        float x0 = sh[d];
        float x1 = sh[d + half];
        if (d < rot_pairs) {
          const float ang = static_cast<float>(pos) * inv_freq[d];
          float si, co;
          sincosf(ang, &si, &co);
          kdst[d] = __float2half_rn(x0 * co - x1 * si);
          kdst[d + half] = __float2half_rn(x1 * co + x0 * si);
        } else {
          kdst[d] = __float2half_rn(x0);
          kdst[d + half] = __float2half_rn(x1);
        }
      }
      // Now normalize V (unit weight)
      __syncthreads();
      const float* vsrc = v_raw + static_cast<size_t>(h) * hd;
      for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = vsrc[i];
      __syncthreads();
      if (v_out_signs) inv_rot_smem<128, kThreads>(sh, v_out_signs, h * hd, hd);
      float vss = 0.0f;
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        const float v = sh[i];
        vss += v * v;
      }
      const float vinv = rsqrtf(block_sum<kThreads>(vss) / static_cast<float>(hd) + eps);
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        vdst[i] = __float2half_rn(sh[i] * vinv);
      }
    }
  }
}

// Fast vectorized unscaled GQA decode attention (uint4 = 8 FP16 elems/load, 1 block per query head).
template <int kHd>
__global__ void gqa_decode_attn_kernel(const float* __restrict__ q,
                                       const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache,
                                       int n_q, int n_kv, int pos, int kv_cap, int window,
                                       float* __restrict__ out) {
  constexpr int kWarps = 4;
  constexpr int kVec = kHd / 256;  // 1 uint4 (8 halfs) for hd=256, 2 uint4 (16 halfs) for hd=512
  constexpr int kD = kVec * 8;
  const int qh = blockIdx.x;
  const int g = n_q / n_kv;
  const int kvh = qh / g;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float q_reg[kD];
  const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh) * kHd);
#pragma unroll
  for (int v = 0; v < kVec; ++v) {
    const float4 a = q4[(lane * kVec + v) * 2 + 0];
    const float4 b = q4[(lane * kVec + v) * 2 + 1];
    q_reg[v * 8 + 0] = a.x; q_reg[v * 8 + 1] = a.y; q_reg[v * 8 + 2] = a.z; q_reg[v * 8 + 3] = a.w;
    q_reg[v * 8 + 4] = b.x; q_reg[v * 8 + 5] = b.y; q_reg[v * 8 + 6] = b.z; q_reg[v * 8 + 7] = b.w;
  }

  float acc[kD];
#pragma unroll
  for (int i = 0; i < kD; ++i) acc[i] = 0.0f;
  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  const int t_start = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
  for (int t = t_start + wid; t <= pos; t += kWarps) {
    const int slot = t % kv_cap;
    const uint4* kr4 = reinterpret_cast<const uint4*>(k_cache + (static_cast<size_t>(slot) * n_kv + kvh) * kHd);
    float dot = 0.0f;
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      const uint4 kv = __ldg(kr4 + lane * kVec + v);
      const __half2 h0 = *reinterpret_cast<const __half2*>(&kv.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&kv.y);
      const __half2 h2 = *reinterpret_cast<const __half2*>(&kv.z);
      const __half2 h3 = *reinterpret_cast<const __half2*>(&kv.w);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2);
      const float2 f3 = __half22float2(h3);
      dot = fmaf(q_reg[v * 8 + 0], f0.x, dot);
      dot = fmaf(q_reg[v * 8 + 1], f0.y, dot);
      dot = fmaf(q_reg[v * 8 + 2], f1.x, dot);
      dot = fmaf(q_reg[v * 8 + 3], f1.y, dot);
      dot = fmaf(q_reg[v * 8 + 4], f2.x, dot);
      dot = fmaf(q_reg[v * 8 + 5], f2.y, dot);
      dot = fmaf(q_reg[v * 8 + 6], f3.x, dot);
      dot = fmaf(q_reg[v * 8 + 7], f3.y, dot);
    }
    const float score = warp_sum(dot);  // attn_scale = 1.0f for Gemma 4!
    const float m_new = fmaxf(m_w, score);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    const uint4* vr4 = reinterpret_cast<const uint4*>(v_cache + (static_cast<size_t>(slot) * n_kv + kvh) * kHd);
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      const uint4 vv = __ldg(vr4 + lane * kVec + v);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
      acc[v * 8 + 0] = fmaf(p, f0.x, acc[v * 8 + 0] * alpha);
      acc[v * 8 + 1] = fmaf(p, f0.y, acc[v * 8 + 1] * alpha);
      acc[v * 8 + 2] = fmaf(p, f1.x, acc[v * 8 + 2] * alpha);
      acc[v * 8 + 3] = fmaf(p, f1.y, acc[v * 8 + 3] * alpha);
      acc[v * 8 + 4] = fmaf(p, f2.x, acc[v * 8 + 4] * alpha);
      acc[v * 8 + 5] = fmaf(p, f2.y, acc[v * 8 + 5] * alpha);
      acc[v * 8 + 6] = fmaf(p, f3.x, acc[v * 8 + 6] * alpha);
      acc[v * 8 + 7] = fmaf(p, f3.y, acc[v * 8 + 7] * alpha);
    }
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_acc[kWarps][kHd];

  if (lane == 0) {
    sm_m[wid] = m_w;
    sm_l[wid] = l_w;
  }
#pragma unroll
  for (int i = 0; i < kD; ++i) sm_acc[wid][lane * kD + i] = acc[i];
  __syncthreads();

  if (wid == 0) {
    float g_m = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, sm_m[w]);
    float g_l = 0.0f;
    float ws[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (sm_m[w] == -FLT_MAX) ? 0.0f : expf(sm_m[w] - g_m);
      g_l += sm_l[w] * ws[w];
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float* outr = out + static_cast<size_t>(qh) * kHd;
#pragma unroll
    for (int i = 0; i < kD; ++i) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * kD + i] * ws[w];
      outr[lane * kD + i] = v * inv_l;
    }
  }
}

template <int kThreads>
__device__ __forceinline__ float block_max(float v) {
  __shared__ float smem[kThreads / 32];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float tot = 0.0f;
  if (wid == 0) {
    tot = (lane < (kThreads / 32)) ? smem[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, o));
    if (lane == 0) smem[0] = tot;
  }
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float unpack_s8(uint32_t w, int byte_idx) {
  const int32_t s = static_cast<int32_t>(w << (24 - 8 * byte_idx)) >> 24;
  return static_cast<float>(s);
}

// Batched (R >= 1) QK norm + RoPE + INT8 KV store (single-buffer V_normed for Global k_eq_v!)
template <int kThreads>
__global__ void qk_norm_rope_kv_store_i8_kernel(const float* __restrict__ q_raw,
                                                const float* __restrict__ k_raw,
                                                const float* __restrict__ v_raw,
                                                const float* __restrict__ q_norm,
                                                const float* __restrict__ k_norm,
                                                const uint32_t* __restrict__ q_out_signs,
                                                const uint32_t* __restrict__ k_out_signs,
                                                const uint32_t* __restrict__ v_out_signs,
                                                int n_q, int n_kv, int hd, int rot_pairs,
                                                float eps, int pos0, int kv_cap, bool k_eq_v,
                                                int q_row_stride, int kv_row_stride,
                                                const int32_t* d_tree_pos,
                                                const int32_t* d_pos0,
                                                float* __restrict__ q_out,
                                                int8_t* __restrict__ k_i8, __half* __restrict__ k_sc,
                                                int8_t* __restrict__ v_i8, __half* __restrict__ v_sc) {
  if (d_pos0) pos0 = *d_pos0;
  const int item = blockIdx.x;
  const int row = blockIdx.y;
  const int pos = d_tree_pos ? d_tree_pos[row] : (pos0 + row);
  const int slot = (pos0 + row) % kv_cap;
  const int half = hd >> 1;
  const float* inv_freq = (hd == 512) ? c_inv_freq_glob : c_inv_freq_swa;

  extern __shared__ float sh[];  // hd floats

  if (item < n_q) {
    const float* src = q_raw + static_cast<size_t>(row) * q_row_stride + static_cast<size_t>(item) * hd;
    for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = src[i];
    __syncthreads();
    if (q_out_signs) inv_rot_smem<128, kThreads>(sh, q_out_signs, item * hd, hd);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float v = sh[i];
      ss += v * v;
    }
    const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hd) + eps);
    for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = sh[i] * inv * q_norm[i];
    __syncthreads();
    float* dst = q_out + (static_cast<size_t>(row) * n_q + item) * hd;
    for (int d = threadIdx.x; d < half; d += kThreads) {
      const float x0 = sh[d];
      const float x1 = sh[d + half];
      if (d < rot_pairs) {
        float si, co;
        sincosf(static_cast<float>(pos) * inv_freq[d], &si, &co);
        dst[d] = x0 * co - x1 * si;
        dst[d + half] = x1 * co + x0 * si;
      } else {
        dst[d] = x0;
        dst[d + half] = x1;
      }
    }
    return;
  }

  const int h = item - n_q;
  if (h >= n_kv) return;

  const size_t kv_head_idx = static_cast<size_t>(slot) * n_kv + h;
  const float* ksrc = k_raw + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(h) * hd;
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = ksrc[i];
  __syncthreads();
  if (k_out_signs) inv_rot_smem<128, kThreads>(sh, k_out_signs, h * hd, hd);
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    const float v = sh[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hd) + eps);

  if (k_eq_v) {
    // Global k_eq_v: store ONLY unit-RMSNormed V in INT8 (4x smaller than FP16 K+V!)
    float amax = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float vn = sh[i] * inv;
      sh[i] = vn;
      amax = fmaxf(amax, fabsf(vn));
    }
    const float sc = block_max<kThreads>(amax) / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int8_t* vdst = v_i8 + kv_head_idx * hd;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      int qv = __float2int_rn(sh[i] * inv_sc);
      vdst[i] = static_cast<int8_t>(max(-127, min(127, qv)));
    }
    if (threadIdx.x == 0) v_sc[kv_head_idx] = __float2half_rn(sc);
    return;
  }

  // SWA layer: store RoPE(RMSNorm(K)) in INT8 + unit-RMSNorm(V) in INT8
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = sh[i] * inv * k_norm[i];
  __syncthreads();
  float k_amax = 0.0f;
  for (int d = threadIdx.x; d < half; d += kThreads) {
    const float x0 = sh[d];
    const float x1 = sh[d + half];
    float r0 = x0, r1 = x1;
    if (d < rot_pairs) {
      float si, co;
      sincosf(static_cast<float>(pos) * inv_freq[d], &si, &co);
      r0 = x0 * co - x1 * si;
      r1 = x1 * co + x0 * si;
    }
    sh[d] = r0;
    sh[d + half] = r1;
    k_amax = fmaxf(k_amax, fmaxf(fabsf(r0), fabsf(r1)));
  }
  const float ksc = block_max<kThreads>(k_amax) / 127.0f;
  const float inv_ksc = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
  int8_t* kdst = k_i8 + kv_head_idx * hd;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    int qv = __float2int_rn(sh[i] * inv_ksc);
    kdst[i] = static_cast<int8_t>(max(-127, min(127, qv)));
  }
  if (threadIdx.x == 0) k_sc[kv_head_idx] = __float2half_rn(ksc);

  __syncthreads();
  const float* vsrc = v_raw + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(h) * hd;
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = vsrc[i];
  __syncthreads();
  if (v_out_signs) inv_rot_smem<128, kThreads>(sh, v_out_signs, h * hd, hd);
  float vss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    const float v = sh[i];
    vss += v * v;
  }
  const float vinv = rsqrtf(block_sum<kThreads>(vss) / static_cast<float>(hd) + eps);
  float v_amax = 0.0f;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    const float vn = sh[i] * vinv;
    sh[i] = vn;
    v_amax = fmaxf(v_amax, fabsf(vn));
  }
  const float vsc = block_max<kThreads>(v_amax) / 127.0f;
  const float inv_vsc = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
  int8_t* vdst = v_i8 + kv_head_idx * hd;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    int qv = __float2int_rn(sh[i] * inv_vsc);
    vdst[i] = static_cast<int8_t>(max(-127, min(127, qv)));
  }
  if (threadIdx.x == 0) v_sc[kv_head_idx] = __float2half_rn(vsc);
}

// Q-only RMSNorm + RoPE(pos) (for MTP drafter; supports device-indirect d_pos for CUDA Graph!)
template <int kThreads>
__global__ void q_norm_rope_only_kernel(const float* __restrict__ q_raw,
                                        const float* __restrict__ q_norm,
                                        int hd, int rot_pairs, float eps, int pos,
                                        const int32_t* __restrict__ d_pos,
                                        float* __restrict__ q_out) {
  if (d_pos) pos = *d_pos;
  const int item = blockIdx.x;
  const int row = blockIdx.y;
  const int half = hd >> 1;
  const float* inv_freq = (hd == 512) ? c_inv_freq_glob : c_inv_freq_swa;
  extern __shared__ float sh[];
  const float* src = q_raw + (static_cast<size_t>(row) * gridDim.x + static_cast<size_t>(item)) * hd;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    const float v = src[i];
    sh[i] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hd) + eps);
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = sh[i] * inv * q_norm[i];
  __syncthreads();
  float* dst = q_out + (static_cast<size_t>(row) * gridDim.x + static_cast<size_t>(item)) * hd;
  for (int d = threadIdx.x; d < half; d += kThreads) {
    const float x0 = sh[d];
    const float x1 = sh[d + half];
    if (d < rot_pairs) {
      float si, co;
      sincosf(static_cast<float>(pos) * inv_freq[d], &si, &co);
      dst[d] = x0 * co - x1 * si;
      dst[d + half] = x1 * co + x0 * si;
    } else {
      dst[d] = x0;
      dst[d + half] = x1;
    }
  }
}

// Unified SWA INT8 GQA Attention (hd=256, R >= 1 causal, optional Split-K for long R==1, optional tree mask)
__device__ __forceinline__ uint32_t pack_s8x4_from_f32(float f0, float f1, float f2, float f3, float inv_sc) {
  int v0 = max(-127, min(127, __float2int_rn(f0 * inv_sc)));
  int v1 = max(-127, min(127, __float2int_rn(f1 * inv_sc)));
  int v2 = max(-127, min(127, __float2int_rn(f2 * inv_sc)));
  int v3 = max(-127, min(127, __float2int_rn(f3 * inv_sc)));
  return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0)))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v3))) << 24);
}

// Phase 17: KV-head-shared SWA GQA-2 kernel (n_q=16, n_kv=8, hd=256, 2 Q-heads/KV):
// Cuts SWA K+V DRAM reads by 2x across all 25 SWA layers with 0 extra SMEM & 0 extra barriers!
__global__ void gqa_attn_i8_swa_gqa2_kernel(const float* __restrict__ q,
                                            const int8_t* __restrict__ k_i8, const __half* __restrict__ k_sc,
                                            const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                            int n_q, int n_kv, int kv_end0, int kv_cap, int window, int n_splits,
                                            const int32_t* __restrict__ d_kv_end,
                                            int bidir_start, int bidir_end,
                                            bool kv_end_fixed,
                                            float* __restrict__ out, float* __restrict__ split_buf) {
  if (d_kv_end) kv_end0 = *d_kv_end;
  constexpr int kWarps = 4;
  constexpr int kHd = 256;
  const int kvh = blockIdx.x;
  const int row = blockIdx.y;
  const int sp = blockIdx.z;
  const int qh0 = kvh * 2;
  const int qh1 = qh0 + 1;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  auto load_q_i8 = [&](int qh, uint32_t& p0, uint32_t& p1, float& qsc) {
    const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_q + qh) * kHd);
    const float4 qa = q4[lane * 2 + 0];
    const float4 qb = q4[lane * 2 + 1];
    float amax = fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    qsc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    p0 = pack_s8x4_from_f32(qa.x, qa.y, qa.z, qa.w, inv);
    p1 = pack_s8x4_from_f32(qb.x, qb.y, qb.z, qb.w, inv);
  };
  uint32_t q0_p0, q0_p1, q1_p0, q1_p1;
  float q0_sc, q1_sc;
  load_q_i8(qh0, q0_p0, q0_p1, q0_sc);
  load_q_i8(qh1, q1_p0, q1_p1, q1_sc);

  float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m0 = -FLT_MAX, l0 = 0.0f;
  float m1 = -FLT_MAX, l1 = 0.0f;

  const int query_pos = kv_end0 + row;
  int kv_end = kv_end_fixed ? kv_end0 : query_pos;
  if (!kv_end_fixed && bidir_end > bidir_start && kv_end >= bidir_start && kv_end < bidir_end) {
    kv_end = bidir_end - 1;
  }
  const int t_start = (window > 0 && query_pos >= window) ? (query_pos - window + 1) : 0;
  const int n_tok = kv_end - t_start + 1;
  const int t0 = t_start + (n_tok * sp) / n_splits;
  const int t1 = t_start + (n_tok * (sp + 1)) / n_splits;

  for (int t = t1 - 1 - wid; t >= t0; t -= kWarps) {
    const int slot = t % kv_cap;
    const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_i8 + hidx * kHd) + lane);
    const float ksc = __half2float(__ldg(k_sc + hidx));

    int id0 = __dp4a(static_cast<int>(q0_p0), static_cast<int>(kv.x), 0);
    id0 = __dp4a(static_cast<int>(q0_p1), static_cast<int>(kv.y), id0);
    int id1 = __dp4a(static_cast<int>(q1_p0), static_cast<int>(kv.x), 0);
    id1 = __dp4a(static_cast<int>(q1_p1), static_cast<int>(kv.y), id1);

    const float s0 = warp_sum(static_cast<float>(id0)) * (ksc * q0_sc);
    const float s1 = warp_sum(static_cast<float>(id1)) * (ksc * q1_sc);

    const bool hi0 = (s0 > m0);
    const bool hi1 = (s1 > m1);
    const bool act0 = hi0 || ((s0 - m0) > -20.0f);
    const bool act1 = hi1 || ((s1 - m1) > -20.0f);
    if (act0 || act1) {
      const float vsc = __half2float(__ldg(v_sc + hidx));
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8 + hidx * kHd) + lane);
      float v0 = unpack_s8(vv.x, 0), v1 = unpack_s8(vv.x, 1), v2 = unpack_s8(vv.x, 2), v3 = unpack_s8(vv.x, 3);
      float v4 = unpack_s8(vv.y, 0), v5 = unpack_s8(vv.y, 1), v6 = unpack_s8(vv.y, 2), v7 = unpack_s8(vv.y, 3);
      if (hi0) {
        const float a = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - s0);
        m0 = s0; l0 = l0 * a + 1.0f;
        acc0[0] = fmaf(vsc, v0, acc0[0] * a); acc0[1] = fmaf(vsc, v1, acc0[1] * a);
        acc0[2] = fmaf(vsc, v2, acc0[2] * a); acc0[3] = fmaf(vsc, v3, acc0[3] * a);
        acc0[4] = fmaf(vsc, v4, acc0[4] * a); acc0[5] = fmaf(vsc, v5, acc0[5] * a);
        acc0[6] = fmaf(vsc, v6, acc0[6] * a); acc0[7] = fmaf(vsc, v7, acc0[7] * a);
      } else if (act0) {
        const float p = __expf(s0 - m0);
        l0 += p; const float pv = p * vsc;
        acc0[0] = fmaf(pv, v0, acc0[0]); acc0[1] = fmaf(pv, v1, acc0[1]);
        acc0[2] = fmaf(pv, v2, acc0[2]); acc0[3] = fmaf(pv, v3, acc0[3]);
        acc0[4] = fmaf(pv, v4, acc0[4]); acc0[5] = fmaf(pv, v5, acc0[5]);
        acc0[6] = fmaf(pv, v6, acc0[6]); acc0[7] = fmaf(pv, v7, acc0[7]);
      }
      if (hi1) {
        const float a = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - s1);
        m1 = s1; l1 = l1 * a + 1.0f;
        acc1[0] = fmaf(vsc, v0, acc1[0] * a); acc1[1] = fmaf(vsc, v1, acc1[1] * a);
        acc1[2] = fmaf(vsc, v2, acc1[2] * a); acc1[3] = fmaf(vsc, v3, acc1[3] * a);
        acc1[4] = fmaf(vsc, v4, acc1[4] * a); acc1[5] = fmaf(vsc, v5, acc1[5] * a);
        acc1[6] = fmaf(vsc, v6, acc1[6] * a); acc1[7] = fmaf(vsc, v7, acc1[7] * a);
      } else if (act1) {
        const float p = __expf(s1 - m1);
        l1 += p; const float pv = p * vsc;
        acc1[0] = fmaf(pv, v0, acc1[0]); acc1[1] = fmaf(pv, v1, acc1[1]);
        acc1[2] = fmaf(pv, v2, acc1[2]); acc1[3] = fmaf(pv, v3, acc1[3]);
        acc1[4] = fmaf(pv, v4, acc1[4]); acc1[5] = fmaf(pv, v5, acc1[5]);
        acc1[6] = fmaf(pv, v6, acc1[6]); acc1[7] = fmaf(pv, v7, acc1[7]);
      }
    }
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_acc[kWarps][kHd];
  auto finalize_head = [&](int qh, float mw, float lw, const float acc[8]) {
    if (lane == 0) { sm_m[wid] = mw; sm_l[wid] = lw; }
#pragma unroll
    for (int i = 0; i < 8; ++i) sm_acc[wid][lane * 8 + i] = acc[i];
    __syncthreads();
    if (wid == 0) {
      float g_m = -FLT_MAX;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, sm_m[w]);
      float g_l = 0.0f;
      float ws[kWarps];
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        ws[w] = (sm_m[w] == -FLT_MAX) ? 0.0f : expf(sm_m[w] - g_m);
        g_l += sm_l[w] * ws[w];
      }
      if (n_splits == 1) {
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* outr = out + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float v = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * 8 + i] * ws[w];
          outr[lane * 8 + i] = v * inv_l;
        }
      } else {
        float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
        if (lane == 0) { sb[0] = g_m; sb[1] = g_l; }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float v = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * 8 + i] * ws[w];
          sb[2 + lane * 8 + i] = v;
        }
      }
    }
    __syncthreads();
  };
  finalize_head(qh0, m0, l0, acc0);
  finalize_head(qh1, m1, l1, acc1);
}

__global__ void gqa_attn_i8_swa_kernel(const float* __restrict__ q,
                                       const int8_t* __restrict__ k_i8, const __half* __restrict__ k_sc,
                                       const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                       int n_q, int n_kv, int kv_end0, int kv_cap, int window, int n_splits,
                                       const int32_t* __restrict__ d_kv_end,
                                       int bidir_start, int bidir_end,
                                       bool kv_end_fixed,
                                       const int32_t* __restrict__ d_tree_pos,
                                       const uint16_t* __restrict__ d_tree_mask,
                                       int tree_R,
                                       float* __restrict__ out, float* __restrict__ split_buf) {
  if (d_kv_end) kv_end0 = *d_kv_end;
  constexpr int kWarps = 4;
  constexpr int kHd = 256;
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int sp = blockIdx.z;
  const int kvh = qh / (n_q / n_kv);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_q + qh) * kHd);
  const float4 qa = q4[lane * 2 + 0];
  const float4 qb = q4[lane * 2 + 1];
  float q_amax = fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w)));
  q_amax = fmaxf(q_amax, fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q_amax = fmaxf(q_amax, __shfl_xor_sync(0xffffffffu, q_amax, o));
  const float q_i8_sc = q_amax * (1.0f / 127.0f);
  const float q_i8_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
  const uint32_t q_p0 = pack_s8x4_from_f32(qa.x, qa.y, qa.z, qa.w, q_i8_inv);
  const uint32_t q_p1 = pack_s8x4_from_f32(qb.x, qb.y, qb.z, qb.w, q_i8_inv);

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  const int query_pos = kv_end0 + row;
  int kv_end = kv_end_fixed ? kv_end0 : (d_tree_mask ? (kv_end0 + tree_R - 1) : query_pos);
  if (!d_tree_mask && !kv_end_fixed && bidir_end > bidir_start && kv_end >= bidir_start && kv_end < bidir_end) {
    kv_end = bidir_end - 1;
  }
  const int my_pos = (d_tree_mask && d_tree_pos) ? d_tree_pos[row] : query_pos;
  const uint16_t my_mask = d_tree_mask ? d_tree_mask[row] : 0u;
  const int t_start = (window > 0 && my_pos >= window) ? (my_pos - window + 1) : 0;
  const int n_tok = kv_end - t_start + 1;
  const int t0 = t_start + (n_tok * sp) / n_splits;
  const int t1 = t_start + (n_tok * (sp + 1)) / n_splits;

  // Phase 17: Scan descending (most recent tokens first) + dp4a Q*K + lossless -20.0 V-skip!
  for (int t = t1 - 1 - wid; t >= t0; t -= kWarps) {
    if (d_tree_mask && t >= kv_end0) {
      if (!((my_mask >> (t - kv_end0)) & 1u)) continue;
    }
    const int slot = t % kv_cap;
    const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_i8 + hidx * kHd) + lane);
    int idot = 0;
    idot = __dp4a(static_cast<int>(q_p0), static_cast<int>(kv.x), idot);
    idot = __dp4a(static_cast<int>(q_p1), static_cast<int>(kv.y), idot);
    const float ksc = __half2float(__ldg(k_sc + hidx));
    const float score = warp_sum(static_cast<float>(idot)) * (ksc * q_i8_sc);

    if (score > m_w) {
      const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - score);
      m_w = score;
      l_w = l_w * alpha + 1.0f;
      const float vsc = __half2float(__ldg(v_sc + hidx));
      const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8 + hidx * kHd) + lane);
      acc[0] = fmaf(vsc, unpack_s8(vv.x, 0), acc[0] * alpha);
      acc[1] = fmaf(vsc, unpack_s8(vv.x, 1), acc[1] * alpha);
      acc[2] = fmaf(vsc, unpack_s8(vv.x, 2), acc[2] * alpha);
      acc[3] = fmaf(vsc, unpack_s8(vv.x, 3), acc[3] * alpha);
      acc[4] = fmaf(vsc, unpack_s8(vv.y, 0), acc[4] * alpha);
      acc[5] = fmaf(vsc, unpack_s8(vv.y, 1), acc[5] * alpha);
      acc[6] = fmaf(vsc, unpack_s8(vv.y, 2), acc[6] * alpha);
      acc[7] = fmaf(vsc, unpack_s8(vv.y, 3), acc[7] * alpha);
    } else {
      const float diff = score - m_w;
      if (diff > -20.0f) {
        const float p = __expf(diff);
        l_w += p;
        const float pv = p * __half2float(__ldg(v_sc + hidx));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8 + hidx * kHd) + lane);
        acc[0] = fmaf(pv, unpack_s8(vv.x, 0), acc[0]);
        acc[1] = fmaf(pv, unpack_s8(vv.x, 1), acc[1]);
        acc[2] = fmaf(pv, unpack_s8(vv.x, 2), acc[2]);
        acc[3] = fmaf(pv, unpack_s8(vv.x, 3), acc[3]);
        acc[4] = fmaf(pv, unpack_s8(vv.y, 0), acc[4]);
        acc[5] = fmaf(pv, unpack_s8(vv.y, 1), acc[5]);
        acc[6] = fmaf(pv, unpack_s8(vv.y, 2), acc[6]);
        acc[7] = fmaf(pv, unpack_s8(vv.y, 3), acc[7]);
      }
    }
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_acc[kWarps][kHd];
  if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
#pragma unroll
  for (int i = 0; i < 8; ++i) sm_acc[wid][lane * 8 + i] = acc[i];
  __syncthreads();

  if (wid == 0) {
    float g_m = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, sm_m[w]);
    float g_l = 0.0f;
    float ws[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (sm_m[w] == -FLT_MAX) ? 0.0f : expf(sm_m[w] - g_m);
      g_l += sm_l[w] * ws[w];
    }
    if (n_splits == 1) {
      const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
      float* outr = out + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * 8 + i] * ws[w];
        outr[lane * 8 + i] = v * inv_l;
      }
    } else {
      float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
      if (lane == 0) { sb[0] = g_m; sb[1] = g_l; }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * 8 + i] * ws[w];
        sb[2 + lane * 8 + i] = v;
      }
    }
  }
}

// Unified Global Single-Buffer INT8 k_eq_v GQA Attention (hd=512, on-the-fly proportional RoPE on 64 pairs!)
// Reads ONLY V_normed INT8 once per token -> 4x less KV bandwidth & 4x smaller VRAM than FP16 K+V!
__global__ void gqa_attn_i8_glob_keqv_kernel(const float* __restrict__ q,
                                             const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                             const float* __restrict__ k_norm,
                                             int n_q, int n_kv, int kv_end0, int kv_cap, int n_splits,
                                             const int32_t* __restrict__ d_kv_end,
                                             int bidir_start, int bidir_end,
                                             bool kv_end_fixed,
                                             const int32_t* __restrict__ d_tree_pos,
                                             const uint16_t* __restrict__ d_tree_mask,
                                             int tree_R,
                                             float* __restrict__ out, float* __restrict__ split_buf) {
  if (d_kv_end) kv_end0 = *d_kv_end;
  constexpr int kWarps = 4;
  constexpr int kHd = 512;
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int sp = blockIdx.z;
  const int kvh = qh / (n_q / n_kv);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ float sm_kn[kHd];
  for (int i = tid; i < kHd; i += 128) sm_kn[i] = k_norm[i];
  __syncthreads();

  // Lane l owns pair elements d = l*8..l*8+7 (lo) and d+256 (hi). Lanes 0..7 own all 64 rotated pairs!
  float q_lo[8], q_hi[8];
  const float* qr = q + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d = lane * 8 + j;
    const float ql = qr[d];
    const float qh_v = qr[d + 256];
    if (lane >= 8) {
      q_lo[j] = ql * sm_kn[d];
      q_hi[j] = qh_v * sm_kn[d + 256];
    } else {
      q_lo[j] = ql;
      q_hi[j] = qh_v;
    }
  }

  float acc_lo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  int kv_end = kv_end_fixed ? kv_end0 : (d_tree_mask ? (kv_end0 + tree_R - 1) : (kv_end0 + row));
  if (!d_tree_mask && !kv_end_fixed && bidir_end > bidir_start && kv_end >= bidir_start && kv_end < bidir_end) {
    kv_end = bidir_end - 1;
  }
  const uint16_t my_mask = d_tree_mask ? d_tree_mask[row] : 0u;
  const int n_tok = kv_end + 1;
  const int t0 = (n_tok * sp) / n_splits;
  const int t1 = (n_tok * (sp + 1)) / n_splits;

  for (int t = t0 + wid; t < t1; t += kWarps) {
    if (d_tree_mask && t >= kv_end0) {
      if (!((my_mask >> (t - kv_end0)) & 1u)) continue;
    }
    const int rope_t = (d_tree_mask && d_tree_pos && t >= kv_end0) ? d_tree_pos[t - kv_end0] : t;
    const int slot = t % kv_cap;
    const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
    const uint2* v2 = reinterpret_cast<const uint2*>(v_i8 + hidx * kHd);
    const uint2 vlo_w = __ldg(v2 + lane);
    const uint2 vhi_w = __ldg(v2 + 32 + lane);

    float vlo[8], vhi[8];
    vlo[0] = unpack_s8(vlo_w.x, 0); vlo[1] = unpack_s8(vlo_w.x, 1);
    vlo[2] = unpack_s8(vlo_w.x, 2); vlo[3] = unpack_s8(vlo_w.x, 3);
    vlo[4] = unpack_s8(vlo_w.y, 0); vlo[5] = unpack_s8(vlo_w.y, 1);
    vlo[6] = unpack_s8(vlo_w.y, 2); vlo[7] = unpack_s8(vlo_w.y, 3);
    vhi[0] = unpack_s8(vhi_w.x, 0); vhi[1] = unpack_s8(vhi_w.x, 1);
    vhi[2] = unpack_s8(vhi_w.x, 2); vhi[3] = unpack_s8(vhi_w.x, 3);
    vhi[4] = unpack_s8(vhi_w.y, 0); vhi[5] = unpack_s8(vhi_w.y, 1);
    vhi[6] = unpack_s8(vhi_w.y, 2); vhi[7] = unpack_s8(vhi_w.y, 3);

    float dot = 0.0f;
    if (lane < 8) {
      const float tf = static_cast<float>(rope_t);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane * 8 + j;
        float si, co;
        __sincosf(tf * c_inv_freq_glob[d], &si, &co);
        const float a = vlo[j] * sm_kn[d];
        const float b = vhi[j] * sm_kn[d + 256];
        dot = fmaf(q_lo[j], a * co - b * si, dot);
        dot = fmaf(q_hi[j], b * co + a * si, dot);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot = fmaf(q_lo[j], vlo[j], dot);
        dot = fmaf(q_hi[j], vhi[j], dot);
      }
    }
    const float sc = __half2float(__ldg(v_sc + hidx));
    const float score = warp_sum(dot) * sc;

    const float m_new = fmaxf(m_w, score);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    const float pv = p * sc;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc_lo[j] = fmaf(pv, vlo[j], acc_lo[j] * alpha);
      acc_hi[j] = fmaf(pv, vhi[j], acc_hi[j] * alpha);
    }
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_acc[kWarps][kHd];
  if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sm_acc[wid][lane * 8 + j] = acc_lo[j];
    sm_acc[wid][256 + lane * 8 + j] = acc_hi[j];
  }
  __syncthreads();

  if (wid == 0) {
    float g_m = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, sm_m[w]);
    float g_l = 0.0f;
    float ws[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      ws[w] = (sm_m[w] == -FLT_MAX) ? 0.0f : expf(sm_m[w] - g_m);
      g_l += sm_l[w] * ws[w];
    }
    if (n_splits == 1) {
      const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
      float* outr = out + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float vl = 0.0f, vh = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          vl += sm_acc[w][lane * 8 + j] * ws[w];
          vh += sm_acc[w][256 + lane * 8 + j] * ws[w];
        }
        outr[lane * 8 + j] = vl * inv_l;
        outr[256 + lane * 8 + j] = vh * inv_l;
      }
    } else {
      float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
      if (lane == 0) { sb[0] = g_m; sb[1] = g_l; }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float vl = 0.0f, vh = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          vl += sm_acc[w][lane * 8 + j] * ws[w];
          vh += sm_acc[w][256 + lane * 8 + j] * ws[w];
        }
        sb[2 + lane * 8 + j] = vl;
        sb[2 + 256 + lane * 8 + j] = vh;
      }
    }
  }
}

// KV-head-shared Global Single-Buffer INT8 k_eq_v GQA-8 Split-K kernel (n_q=16, n_kv=2, hd=512).
// Phase 17: Double-buffered 8-token tiles (2 barriers / 8 tokens = 3x fewer barriers), overlapped
// __sincosf + global loads, exact FP32 RoPE dims (lane<8) + dp4a non-RoPE dims (lane>=8), and
// descending scan with warp-uniform -20.0 V-skip!
__global__ void gqa_attn_i8_glob_keqv_gqa8_kernel(const float* __restrict__ q,
                                                  const int8_t* __restrict__ v_i8,
                                                  const __half* __restrict__ v_sc,
                                                  const float* __restrict__ k_norm,
                                                  int n_q, int n_kv, int kv_end0, int kv_cap, int n_splits,
                                                  const int32_t* __restrict__ d_kv_end,
                                                  int bidir_start, int bidir_end,
                                                  bool kv_end_fixed,
                                                  float* __restrict__ out, float* __restrict__ split_buf) {
  if (d_kv_end) kv_end0 = *d_kv_end;
  constexpr int kHd = 512;
  constexpr int kTile = 8;
  const int row = blockIdx.x;
  const int kvh = blockIdx.y;
  const int sp = blockIdx.z;
  const int tid = threadIdx.x;  // 0..255 (8 warps = 8 Q-heads per KV head)
  const int lane = tid & 31;
  const int wid = tid >> 5;     // 0..7
  const int qh = kvh * 8 + wid;

  __shared__ float sm_kn[kHd];                   // 2,048 B
  __shared__ int8_t sm_v[2][kTile][kHd];         // 8,192 B
  __shared__ float sm_sc[2][kTile];              //    64 B
  __shared__ float sm_kr_lo[2][kTile][64];       // 4,096 B
  __shared__ float sm_kr_hi[2][kTile][64];       // 4,096 B

  sm_kn[tid] = k_norm[tid];
  sm_kn[tid + 256] = k_norm[tid + 256];
  __syncthreads();

  float q_lo[8], q_hi[8];
  const float* qr = q + (static_cast<size_t>(row) * n_q + qh) * kHd;
  float q_nope_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d = lane * 8 + j;
    const float ql = qr[d];
    const float qh_v = qr[d + 256];
    if (lane >= 8) {
      const float a = ql * sm_kn[d];
      const float b = qh_v * sm_kn[d + 256];
      q_lo[j] = a;
      q_hi[j] = b;
      q_nope_amax = fmaxf(q_nope_amax, fmaxf(fabsf(a), fabsf(b)));
    } else {
      q_lo[j] = ql;
      q_hi[j] = qh_v;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q_nope_amax = fmaxf(q_nope_amax, __shfl_xor_sync(0xffffffffu, q_nope_amax, o));
  const float q_i8_sc = q_nope_amax * (1.0f / 127.0f);
  const float q_i8_inv = (q_nope_amax > 0.0f) ? (127.0f / q_nope_amax) : 0.0f;
  uint32_t qlo_p0 = 0, qlo_p1 = 0, qhi_p0 = 0, qhi_p1 = 0;
  if (lane >= 8) {
    qlo_p0 = pack_s8x4_from_f32(q_lo[0], q_lo[1], q_lo[2], q_lo[3], q_i8_inv);
    qlo_p1 = pack_s8x4_from_f32(q_lo[4], q_lo[5], q_lo[6], q_lo[7], q_i8_inv);
    qhi_p0 = pack_s8x4_from_f32(q_hi[0], q_hi[1], q_hi[2], q_hi[3], q_i8_inv);
    qhi_p1 = pack_s8x4_from_f32(q_hi[4], q_hi[5], q_hi[6], q_hi[7], q_i8_inv);
  }

  float acc_lo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  int kv_end = kv_end_fixed ? kv_end0 : (kv_end0 + row);
  if (!kv_end_fixed && bidir_end > bidir_start && kv_end >= bidir_start && kv_end < bidir_end) {
    kv_end = bidir_end - 1;
  }
  const int n_tok = kv_end + 1;
  const int t0 = (n_tok * sp) / n_splits;
  const int t1 = (n_tok * (sp + 1)) / n_splits;

  const int tk = tid >> 5;  // 0..7 (token index within tile)
  const int c0 = tid & 31;  // 0..31 (handles c0 and c0 + 32)
  const int c1 = c0 + 32;
  const float invf0 = c_inv_freq_glob[c0];
  const float invf1 = c_inv_freq_glob[c1];
  int cur = 0;

  for (int tb_end = t1; tb_end > t0; tb_end -= kTile) {
    const int tb = max(t0, tb_end - kTile);
    const int n_cur = tb_end - tb;
    const int lt = tb + tk;
    float si0 = 0.0f, co0 = 1.0f, si1 = 0.0f, co1 = 1.0f;
    if (tk < n_cur) {
      const int slot = lt % kv_cap;
      const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
      const uint2* vbase = reinterpret_cast<const uint2*>(v_i8 + hidx * kHd);
      const uint2 vw0 = __ldg(vbase + c0);
      const uint2 vw1 = __ldg(vbase + c1);
      // Overlap SFU __sincosf with global DRAM/L2 loads!
      __sincosf(static_cast<float>(lt) * invf0, &si0, &co0);
      __sincosf(static_cast<float>(lt) * invf1, &si1, &co1);
      *reinterpret_cast<uint2*>(&sm_v[cur][tk][c0 * 8]) = vw0;
      *reinterpret_cast<uint2*>(&sm_v[cur][tk][c1 * 8]) = vw1;
      if (c0 == 0) sm_sc[cur][tk] = __half2float(__ldg(v_sc + hidx));
    }
    __syncthreads();

    if (tk < n_cur) {
      const float a0 = static_cast<float>(sm_v[cur][tk][c0]) * sm_kn[c0];
      const float b0 = static_cast<float>(sm_v[cur][tk][c0 + 256]) * sm_kn[c0 + 256];
      sm_kr_lo[cur][tk][c0] = a0 * co0 - b0 * si0;
      sm_kr_hi[cur][tk][c0] = b0 * co0 + a0 * si0;
      const float a1 = static_cast<float>(sm_v[cur][tk][c1]) * sm_kn[c1];
      const float b1 = static_cast<float>(sm_v[cur][tk][c1 + 256]) * sm_kn[c1 + 256];
      sm_kr_lo[cur][tk][c1] = a1 * co1 - b1 * si1;
      sm_kr_hi[cur][tk][c1] = b1 * co1 + a1 * si1;
    }
    __syncthreads();

    for (int k = n_cur - 1; k >= 0; --k) {
      float dot = 0.0f;
      if (lane < 8) {
        const float* kl = &sm_kr_lo[cur][k][lane * 8];
        const float* kh = &sm_kr_hi[cur][k][lane * 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dot = fmaf(q_lo[j], kl[j], dot);
          dot = fmaf(q_hi[j], kh[j], dot);
        }
      } else {
        const uint2 vlo_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][lane * 8]);
        const uint2 vhi_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][256 + lane * 8]);
        int idot = 0;
        idot = __dp4a(static_cast<int>(qlo_p0), static_cast<int>(vlo_w.x), idot);
        idot = __dp4a(static_cast<int>(qlo_p1), static_cast<int>(vlo_w.y), idot);
        idot = __dp4a(static_cast<int>(qhi_p0), static_cast<int>(vhi_w.x), idot);
        idot = __dp4a(static_cast<int>(qhi_p1), static_cast<int>(vhi_w.y), idot);
        dot = static_cast<float>(idot) * q_i8_sc;
      }
      const float sc = sm_sc[cur][k];
      const float score = warp_sum(dot) * sc;
      if (score > m_w) {
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - score);
        m_w = score;
        l_w = l_w * alpha + 1.0f;
        const uint2 vlo_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][lane * 8]);
        const uint2 vhi_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][256 + lane * 8]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc_lo[j]     = fmaf(sc, unpack_s8(vlo_w.x, j), acc_lo[j]     * alpha);
          acc_lo[j + 4] = fmaf(sc, unpack_s8(vlo_w.y, j), acc_lo[j + 4] * alpha);
          acc_hi[j]     = fmaf(sc, unpack_s8(vhi_w.x, j), acc_hi[j]     * alpha);
          acc_hi[j + 4] = fmaf(sc, unpack_s8(vhi_w.y, j), acc_hi[j + 4] * alpha);
        }
      } else {
        const float diff = score - m_w;
        if (diff > -20.0f) {
          const float p = __expf(diff);
          l_w += p;
          const float pv = p * sc;
          const uint2 vlo_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][lane * 8]);
          const uint2 vhi_w = *reinterpret_cast<const uint2*>(&sm_v[cur][k][256 + lane * 8]);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc_lo[j]     = fmaf(pv, unpack_s8(vlo_w.x, j), acc_lo[j]);
            acc_lo[j + 4] = fmaf(pv, unpack_s8(vlo_w.y, j), acc_lo[j + 4]);
            acc_hi[j]     = fmaf(pv, unpack_s8(vhi_w.x, j), acc_hi[j]);
            acc_hi[j + 4] = fmaf(pv, unpack_s8(vhi_w.y, j), acc_hi[j + 4]);
          }
        }
      }
    }
    cur ^= 1;
  }

  if (n_splits == 1) {
    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    float* outr = out + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      outr[lane * 8 + j] = acc_lo[j] * inv_l;
      outr[256 + lane * 8 + j] = acc_hi[j] * inv_l;
    }
  } else {
    float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
    if (lane == 0) { sb[0] = m_w; sb[1] = l_w; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sb[2 + lane * 8 + j] = acc_lo[j];
      sb[2 + 256 + lane * 8 + j] = acc_hi[j];
    }
  }
}

// ============================================================================
// Phase 4E: Ampere sm_86 FP16 Tensor Core FlashAttention-2 for Prefill (R >= 16)!
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (81.3 TFLOPS on RTX 3070!)
// Cuts 13.4K prefill attention from 17,496 ms -> ~600-900 ms (20x+ faster!!)!
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
  __half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// SWA Ampere FP16 Tensor Core FlashAttention-2 (hd=256, n_q=16, n_kv=8 -> 2 Q-heads/KV):
// Block = 4 warps (128 threads), M = 16 Q-vectors (8 rows x 2 Q-heads), N = 16 KV tokens/tile.
// Each warp owns 64 dims of hd=256 (Q slice in 16 regs, O slice in 32 regs, 0 spills, 20.6 KiB SMEM!).
__global__ void gqa_prefill_swa_tc_kernel(const float* __restrict__ q,
                                          const int8_t* __restrict__ k_i8, const __half* __restrict__ k_sc,
                                          const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                          int R, int n_q, int n_kv, int kv_end0, int kv_cap, int window,
                                          float* __restrict__ out) {
  constexpr int kWarps = 4;
  constexpr int kHd = 256;
  constexpr int kPad = 8;  // stride 264 halfs -> 0 SMEM bank conflicts on col-major V loads!
  constexpr int kBc = 16;

  __shared__ __half sm_k[kBc][kHd + kPad];  // 8,448 B
  __shared__ __half sm_v[kBc][kHd + kPad];  // 8,448 B
  __shared__ float sm_s[kWarps][16][16];    // 4,096 B
  __shared__ __half sm_p[16][16];           //   512 B
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];

  const int kvh = blockIdx.x;
  const int row0 = blockIdx.y * 8;
  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3 -> owns d_base = wid * 64 .. +63
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3
  const int d_base = wid * 64;

  if (tid < 16) {
    sm_m[tid] = -FLT_MAX;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 0.0f;
  }

  // Load this warp's [16, 64] Q slice into 16 uint32_t (f16x2) registers ONCE!
  // Q-vector index m in 0..15 maps to: row = row0 + (m >> 1), qh = kvh * 2 + (m & 1).
  auto load_q_h2 = [&](int m, int d_off) -> uint32_t {
    const int r = row0 + (m >> 1);
    if (r >= R) return 0u;
    const int qh = kvh * 2 + (m & 1);
    const float* qr = q + (static_cast<size_t>(r) * n_q + qh) * kHd + d_off;
    return pack_h2(__float2half_rn(qr[0]), __float2half_rn(qr[1]));
  };
  uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int d0 = d_base + ks * 16 + t * 2;
    q_a0[ks] = load_q_h2(g,     d0);
    q_a1[ks] = load_q_h2(g + 8, d0);
    q_a2[ks] = load_q_h2(g,     d0 + 8);
    q_a3[ks] = load_q_h2(g + 8, d0 + 8);
  }

  // Output accumulator O[16, 64] = 8 tiles of m16n8 (32 FP32 regs/thread)
  float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};

  const int row_max = min(R - 1, row0 + 7);
  const int kv_end_max = kv_end0 + row_max;
  const int t_start_min = (window > 0 && (kv_end0 + row0) >= window) ? (kv_end0 + row0 - window + 1) : 0;

  for (int tb = t_start_min; tb <= kv_end_max; tb += kBc) {
    // 1. Cooperative INT8 -> scaled FP16 load of 16 KV tokens (128 threads x 4 passes x 8 elems = 16x256!)
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int tk = pass * 4 + wid;
      const int lt = tb + tk;
      if (lt <= kv_end_max) {
        const int slot = lt % kv_cap;
        const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
        const float ksc = __half2float(__ldg(k_sc + hidx));
        const float vsc = __half2float(__ldg(v_sc + hidx));
        const uint2 kw = __ldg(reinterpret_cast<const uint2*>(k_i8 + hidx * kHd) + lane);
        const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_i8 + hidx * kHd) + lane);
        __half* kd = &sm_k[tk][lane * 8];
        __half* vd = &sm_v[tk][lane * 8];
        kd[0] = __float2half_rn(unpack_s8(kw.x, 0) * ksc);
        kd[1] = __float2half_rn(unpack_s8(kw.x, 1) * ksc);
        kd[2] = __float2half_rn(unpack_s8(kw.x, 2) * ksc);
        kd[3] = __float2half_rn(unpack_s8(kw.x, 3) * ksc);
        kd[4] = __float2half_rn(unpack_s8(kw.y, 0) * ksc);
        kd[5] = __float2half_rn(unpack_s8(kw.y, 1) * ksc);
        kd[6] = __float2half_rn(unpack_s8(kw.y, 2) * ksc);
        kd[7] = __float2half_rn(unpack_s8(kw.y, 3) * ksc);
        vd[0] = __float2half_rn(unpack_s8(vw.x, 0) * vsc);
        vd[1] = __float2half_rn(unpack_s8(vw.x, 1) * vsc);
        vd[2] = __float2half_rn(unpack_s8(vw.x, 2) * vsc);
        vd[3] = __float2half_rn(unpack_s8(vw.x, 3) * vsc);
        vd[4] = __float2half_rn(unpack_s8(vw.y, 0) * vsc);
        vd[5] = __float2half_rn(unpack_s8(vw.y, 1) * vsc);
        vd[6] = __float2half_rn(unpack_s8(vw.y, 2) * vsc);
        vd[7] = __float2half_rn(unpack_s8(vw.y, 3) * vsc);
      } else {
        uint4 zero = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_k[tk][lane * 8]) = zero;
        *reinterpret_cast<uint4*>(&sm_v[tk][lane * 8]) = zero;
      }
    }
    __syncthreads();

    // 2. GEMM 1: S_partial[16, 16] = Q_slice[16, 64] @ K_slice[16, 64]^T (8 Tensor Core MMAs!)
    float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = d_base + ks * 16 + t * 2;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kr = nt * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][d0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[kr][d0 + 8]);
        mma_m16n8k16_f16(s0[nt], s1[nt], s2[nt], s3[nt],
                         q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks], b0, b1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      sm_s[wid][g][nt * 8 + t * 2 + 0] = s0[nt];
      sm_s[wid][g][nt * 8 + t * 2 + 1] = s1[nt];
      sm_s[wid][g + 8][nt * 8 + t * 2 + 0] = s2[nt];
      sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
    }
    __syncthreads();

    // 3. Online Softmax across 16 rows x 16 cols (2 passes of 128 threads = 8 rows/pass, 16 threads/row!)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int mr = pass * 8 + (tid >> 4);
      const int c = tid & 15;
      const int r = row0 + (mr >> 1);
      const int my_kv_end = kv_end0 + r;
      const int my_t_start = (window > 0 && my_kv_end >= window) ? (my_kv_end - window + 1) : 0;
      const int lt = tb + c;
      float s = -FLT_MAX;
      if (r < R && lt >= my_t_start && lt <= my_kv_end) {
        s = sm_s[0][mr][c] + sm_s[1][mr][c] + sm_s[2][mr][c] + sm_s[3][mr][c];
      }
      float rmax = s;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
      const float m_old = sm_m[mr];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
      const float p = (s == -FLT_MAX) ? 0.0f : __expf(s - m_new);
      float psum = p;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off, 16);
      if (c == 0) {
        sm_m[mr] = m_new;
        sm_l[mr] = sm_l[mr] * alpha + psum;
        sm_alpha[mr] = alpha;
      }
      sm_p[mr][c] = __float2half_rn(p);
    }
    __syncthreads();

    // 4. Rescale O by alpha + GEMM 2: O[16, 64] += P[16, 16] @ V_slice[16, 64] (8 Tensor Core MMAs!)
    const float al0 = sm_alpha[g];
    const float al1 = sm_alpha[g + 8];
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2]);
    const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2 + 8]);
    const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2 + 8]);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o0[nt] *= al0; o1[nt] *= al0;
      o2[nt] *= al1; o3[nt] *= al1;
      const int col = d_base + nt * 8 + g;
      const uint32_t vb0 = pack_h2(sm_v[t * 2][col], sm_v[t * 2 + 1][col]);
      const uint32_t vb1 = pack_h2(sm_v[t * 2 + 8][col], sm_v[t * 2 + 9][col]);
      mma_m16n8k16_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
    }
    __syncthreads();
  }

  // Write normalized O[16, 64] directly to out[(row * n_q + qh) * 256 + d_base .. +63]!
  auto store_row = [&](int mr, int nt, float v0, float v1) {
    const int r = row0 + (mr >> 1);
    if (r >= R) return;
    const int qh = kvh * 2 + (mr & 1);
    const float inv_l = (sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f;
    float* outr = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
    outr[0] = v0 * inv_l;
    outr[1] = v1 * inv_l;
  };
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    store_row(g,     nt, o0[nt], o1[nt]);
    store_row(g + 8, nt, o2[nt], o3[nt]);
  }
}

// Global Single-Buffer INT8 k_eq_v Ampere FP16 Tensor Core FlashAttention-2 (hd=512, n_q=16, n_kv=2 -> 8 Q-heads/KV):
// Phase 5: Br=4 (M=32 Q-vectors = 4 rows x 8 Q-heads), N=16 KV tokens/tile -> 2x fewer KV dequants & __sincosf RoPE!
// Block = 8 warps (256 threads); each warp owns 64 dims of hd=512 and processes two M=16 halves (mh=0,1) sharing sm_v/sm_kr.
__global__ void gqa_prefill_glob_keqv_tc_kernel(const float* __restrict__ q,
                                                const int8_t* __restrict__ v_i8, const __half* __restrict__ v_sc,
                                                const float* __restrict__ k_norm,
                                                int R, int n_q, int n_kv, int kv_end0, int kv_cap,
                                                float* __restrict__ out) {
  constexpr int kWarps = 8;
  constexpr int kHd = 512;
  constexpr int kPad = 8;  // stride 520 halfs -> 0 SMEM bank conflicts on col-major V loads!
  constexpr int kBc = 16;

  __shared__ float sm_kn[kHd];              //  2,048 B
  __shared__ __half sm_v[kBc][kHd + kPad];  // 16,640 B (scaled FP16 V_normed)
  __shared__ __half sm_kr_lo[kBc][64];      //  2,048 B (RoPE'd K[0..63])
  __shared__ __half sm_kr_hi[kBc][64];      //  2,048 B (RoPE'd K[256..319])
  __shared__ float sm_s[kWarps][16][16];    //  8,192 B (reused across mh=0,1)
  __shared__ __half sm_p[16][16];           //    512 B (reused across mh=0,1)
  __shared__ float sm_m[32];
  __shared__ float sm_l[32];
  __shared__ float sm_alpha[32];

  const int kvh = blockIdx.x;
  const int row0 = blockIdx.y * 4;
  const int tid = threadIdx.x;  // 0..255 (8 warps)
  const int wid = tid >> 5;     // 0..7 -> owns d_base = wid * 64 .. +63
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3
  const int d_base = wid * 64;
  const bool is_rot_warp = (wid == 0 || wid == 4);

  sm_kn[tid] = k_norm[tid];
  sm_kn[tid + 256] = k_norm[tid + 256];
  if (tid < 32) {
    sm_m[tid] = -FLT_MAX;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 0.0f;
  }
  __syncthreads();

  auto load_q_h2 = [&](int mh, int m, int d_off) -> uint32_t {
    const int mr = mh * 16 + m;
    const int r = row0 + (mr >> 3);
    if (r >= R) return 0u;
    const int qh = kvh * 8 + (mr & 7);
    const float* qr = q + (static_cast<size_t>(r) * n_q + qh) * kHd + d_off;
    float q0 = qr[0], q1 = qr[1];
    if (!is_rot_warp) {
      q0 *= sm_kn[d_off];
      q1 *= sm_kn[d_off + 1];
    }
    return pack_h2(__float2half_rn(q0), __float2half_rn(q1));
  };

  float oA0[8] = {}, oA1[8] = {}, oA2[8] = {}, oA3[8] = {};
  float oB0[8] = {}, oB1[8] = {}, oB2[8] = {}, oB3[8] = {};
  const int row_max = min(R - 1, row0 + 3);
  const int kv_end_max = kv_end0 + row_max;

  for (int tb = 0; tb <= kv_end_max; tb += kBc) {
    // 1. Cooperative coalesced INT8 -> scaled FP16 load of 16 V tokens (256 threads x 2 passes x 16B!)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tk = pass * 8 + wid;
      const int lt = tb + tk;
      if (lt <= kv_end_max) {
        const int slot = lt % kv_cap;
        const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
        const float vsc = __half2float(__ldg(v_sc + hidx));
        const uint4 vw = __ldg(reinterpret_cast<const uint4*>(v_i8 + hidx * kHd) + lane);
        __half* vd = &sm_v[tk][lane * 16];
        vd[ 0] = __float2half_rn(unpack_s8(vw.x, 0) * vsc);
        vd[ 1] = __float2half_rn(unpack_s8(vw.x, 1) * vsc);
        vd[ 2] = __float2half_rn(unpack_s8(vw.x, 2) * vsc);
        vd[ 3] = __float2half_rn(unpack_s8(vw.x, 3) * vsc);
        vd[ 4] = __float2half_rn(unpack_s8(vw.y, 0) * vsc);
        vd[ 5] = __float2half_rn(unpack_s8(vw.y, 1) * vsc);
        vd[ 6] = __float2half_rn(unpack_s8(vw.y, 2) * vsc);
        vd[ 7] = __float2half_rn(unpack_s8(vw.y, 3) * vsc);
        vd[ 8] = __float2half_rn(unpack_s8(vw.z, 0) * vsc);
        vd[ 9] = __float2half_rn(unpack_s8(vw.z, 1) * vsc);
        vd[10] = __float2half_rn(unpack_s8(vw.z, 2) * vsc);
        vd[11] = __float2half_rn(unpack_s8(vw.z, 3) * vsc);
        vd[12] = __float2half_rn(unpack_s8(vw.w, 0) * vsc);
        vd[13] = __float2half_rn(unpack_s8(vw.w, 1) * vsc);
        vd[14] = __float2half_rn(unpack_s8(vw.w, 2) * vsc);
        vd[15] = __float2half_rn(unpack_s8(vw.w, 3) * vsc);
      } else {
        uint4 z = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16 + 0]) = z;
        *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16 + 8]) = z;
      }
    }
    __syncthreads();

    // 2. Cooperative ONE-TIME __sincosf RoPE on the 64 rotated pairs for all 16 tokens (4 __sincosf/thread!)
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int idx = tid + s * 256;
      const int tk = idx >> 6;
      const int d = idx & 63;
      const int lt = tb + tk;
      if (lt <= kv_end_max) {
        float si, co;
        __sincosf(static_cast<float>(lt) * c_inv_freq_glob[d], &si, &co);
        const float a = __half2float(sm_v[tk][d]) * sm_kn[d];
        const float b = __half2float(sm_v[tk][d + 256]) * sm_kn[d + 256];
        sm_kr_lo[tk][d] = __float2half_rn(a * co - b * si);
        sm_kr_hi[tk][d] = __float2half_rn(b * co + a * si);
      } else {
        sm_kr_lo[tk][d] = __float2half_rn(0.0f);
        sm_kr_hi[tk][d] = __float2half_rn(0.0f);
      }
    }
    __syncthreads();

    // Two M=16 halves (rows [row0..row0+1] and [row0+2..row0+3]) sharing sm_v, sm_kr_lo, sm_kr_hi!
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
      // 3. GEMM 1: S_partial[16, 16] = Q_slice[16, 64] @ K_slice[16, 64]^T
      float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_base + ks * 16 + t * 2;
        const int d_loc = ks * 16 + t * 2;
        const uint32_t qa0 = load_q_h2(mh, g,     d0);
        const uint32_t qa1 = load_q_h2(mh, g + 8, d0);
        const uint32_t qa2 = load_q_h2(mh, g,     d0 + 8);
        const uint32_t qa3 = load_q_h2(mh, g + 8, d0 + 8);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int kr = nt * 8 + g;
          uint32_t b0, b1;
          if (wid == 0) {
            b0 = *reinterpret_cast<const uint32_t*>(&sm_kr_lo[kr][d_loc]);
            b1 = *reinterpret_cast<const uint32_t*>(&sm_kr_lo[kr][d_loc + 8]);
          } else if (wid == 4) {
            b0 = *reinterpret_cast<const uint32_t*>(&sm_kr_hi[kr][d_loc]);
            b1 = *reinterpret_cast<const uint32_t*>(&sm_kr_hi[kr][d_loc + 8]);
          } else {
            b0 = *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + d_loc]);
            b1 = *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + d_loc + 8]);
          }
          mma_m16n8k16_f16(s0[nt], s1[nt], s2[nt], s3[nt], qa0, qa1, qa2, qa3, b0, b1);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        sm_s[wid][g][nt * 8 + t * 2 + 0] = s0[nt];
        sm_s[wid][g][nt * 8 + t * 2 + 1] = s1[nt];
        sm_s[wid][g + 8][nt * 8 + t * 2 + 0] = s2[nt];
        sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
      }
      __syncthreads();

      // 4. Online Softmax across 16 rows x 16 cols
      {
        const int mr_loc = tid >> 4;
        const int mr = mh * 16 + mr_loc;
        const int c = tid & 15;
        const int r = row0 + (mr >> 3);
        const int my_kv_end = kv_end0 + r;
        const int lt = tb + c;
        float s = -FLT_MAX;
        if (r < R && lt <= my_kv_end) {
          s = sm_s[0][mr_loc][c] + sm_s[1][mr_loc][c] + sm_s[2][mr_loc][c] + sm_s[3][mr_loc][c] +
              sm_s[4][mr_loc][c] + sm_s[5][mr_loc][c] + sm_s[6][mr_loc][c] + sm_s[7][mr_loc][c];
        }
        float rmax = s;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
        const float m_old = sm_m[mr];
        const float m_new = fmaxf(m_old, rmax);
        const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
        const float p = (s == -FLT_MAX) ? 0.0f : __expf(s - m_new);
        float psum = p;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off, 16);
        if (c == 0) {
          sm_m[mr] = m_new;
          sm_l[mr] = sm_l[mr] * alpha + psum;
          sm_alpha[mr] = alpha;
        }
        sm_p[mr_loc][c] = __float2half_rn(p);
      }
      __syncthreads();

      // 5. Rescale O + GEMM 2: O[16, 64] += P[16, 16] @ V_slice[16, 64]
      const float al0 = sm_alpha[mh * 16 + g];
      const float al1 = sm_alpha[mh * 16 + g + 8];
      const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2]);
      const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2]);
      const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2 + 8]);
      const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2 + 8]);
      float* oo0 = (mh == 0) ? oA0 : oB0;
      float* oo1 = (mh == 0) ? oA1 : oB1;
      float* oo2 = (mh == 0) ? oA2 : oB2;
      float* oo3 = (mh == 0) ? oA3 : oB3;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        oo0[nt] *= al0; oo1[nt] *= al0;
        oo2[nt] *= al1; oo3[nt] *= al1;
        const int col = d_base + nt * 8 + g;
        const uint32_t vb0 = pack_h2(sm_v[t * 2][col], sm_v[t * 2 + 1][col]);
        const uint32_t vb1 = pack_h2(sm_v[t * 2 + 8][col], sm_v[t * 2 + 9][col]);
        mma_m16n8k16_f16(oo0[nt], oo1[nt], oo2[nt], oo3[nt], pa0, pa1, pa2, pa3, vb0, vb1);
      }
      __syncthreads();
    }
  }

  auto store_row = [&](int mr, int nt, float v0, float v1) {
    const int r = row0 + (mr >> 3);
    if (r >= R) return;
    const int qh = kvh * 8 + (mr & 7);
    const float inv_l = (sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f;
    float* outr = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
    outr[0] = v0 * inv_l;
    outr[1] = v1 * inv_l;
  };
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    store_row(g,      nt, oA0[nt], oA1[nt]);
    store_row(g + 8,  nt, oA2[nt], oA3[nt]);
    store_row(g + 16, nt, oB0[nt], oB1[nt]);
    store_row(g + 24, nt, oB2[nt], oB3[nt]);
  }
}

__global__ void gqa_split_merge_kernel(const float* __restrict__ split_buf,
                                       int n_q, int hd, int n_splits,
                                       float* __restrict__ out) {
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row * n_q + qh) * n_splits;
  __shared__ float sm_w[kAttnMaxSplits];
  __shared__ float sm_inv_l;
  if (tid == 0) {
    float g_m = -FLT_MAX;
    float ms[kAttnMaxSplits], ls[kAttnMaxSplits];
    for (int sp = 0; sp < n_splits; ++sp) {
      const float* sb = split_buf + (base + sp) * (hd + 2);
      ms[sp] = sb[0];
      ls[sp] = sb[1];
      g_m = fmaxf(g_m, ms[sp]);
    }
    float g_l = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float w = (ms[sp] == -FLT_MAX) ? 0.0f : expf(ms[sp] - g_m);
      sm_w[sp] = w;
      g_l += ls[sp] * w;
    }
    sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  }
  __syncthreads();
  const float inv_l = sm_inv_l;
  float* outr = out + (static_cast<size_t>(row) * n_q + qh) * hd;
  for (int i = tid; i < hd; i += blockDim.x) {
    float v = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float w = sm_w[sp];
      if (w != 0.0f) {
        const float* sb = split_buf + (base + sp) * (hd + 2);
        v += sb[2 + i] * w;
      }
    }
    outr[i] = v * inv_l;
  }
}

// Fast 3-stage multi-block Gemma 4 router: 32 blocks stream 720 KiB BF16 at full GDDR6 bandwidth (~5 us total).
__global__ void router_prep_kernel(const float* __restrict__ attn_out,
                                   const float* __restrict__ r_scale,
                                   int hidden, float eps, float* __restrict__ tmp) {
  constexpr int kThreads = 256;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += kThreads) {
    const float v = attn_out[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum<kThreads>(ss) / static_cast<float>(hidden) + eps);
  const float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
  for (int i = threadIdx.x; i < hidden; i += kThreads) {
    tmp[i] = attn_out[i] * inv * inv_sqrt_h * r_scale[i];
  }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
  const uint32_t u = __float_as_uint(v);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Phase 7A: BF16 Tensor Core Router GEMM for prefill (BM=32, BN=64, BK=32, 4 warps = 128 threads)
// Cuts 13.4K router time from ~237 ms -> ~20 ms!
__global__ void router_logits_tc_bf16_kernel(const float* __restrict__ tmp,
                                             const uint16_t* __restrict__ proj_bf16,
                                             int R, int hidden, int n_experts,
                                             float* __restrict__ logits) {
  __shared__ uint16_t sm_w[32][40];  // 2,560 B (+8 half pad -> 16B aligned & 0 bank conflicts!)
  __shared__ uint16_t sm_x[64][40];  // 5,120 B

  const int tid = threadIdx.x;  // 0..127 (4 warps = 2 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;   // 0..1 -> 16 experts each
  const int wid_n = wid & 1;    // 0..1 -> 32 tokens each
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  const int m_blk = blockIdx.x * 32;
  const int r_blk = blockIdx.y * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r0 = r_blk + wid_n * 32;

  float d0[4] = {}, d1[4] = {}, d2[4] = {}, d3[4] = {};

  for (int kk = 0; kk < hidden; kk += 32) {
    // Load 32x32 BF16 weights (1 uint4 = 8 BF16s per thread)
    {
      const int rr = tid >> 2;  // 0..31
      const int q = tid & 3;    // 0..3
      const int ge = m_blk + rr;
      uint4 wv = (ge < n_experts)
                     ? __ldg(reinterpret_cast<const uint4*>(proj_bf16 + static_cast<size_t>(ge) * hidden + kk) + q)
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm_w[rr][q * 8]) = wv;
    }
    // Load 64x32 FP32 activations -> BF16 (2 passes x 8 floats/thread)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int rr = (tid >> 2) + pass * 32;
      const int q = tid & 3;
      const int gr = r_blk + rr;
      uint16_t* dst = &sm_x[rr][q * 8];
      if (gr < R) {
        const float4* src = reinterpret_cast<const float4*>(tmp + static_cast<size_t>(gr) * hidden + kk);
        const float4 f0 = __ldg(src + 2 * q);
        const float4 f1 = __ldg(src + 2 * q + 1);
        dst[0] = f32_to_bf16_rn(f0.x);
        dst[1] = f32_to_bf16_rn(f0.y);
        dst[2] = f32_to_bf16_rn(f0.z);
        dst[3] = f32_to_bf16_rn(f0.w);
        dst[4] = f32_to_bf16_rn(f1.x);
        dst[5] = f32_to_bf16_rn(f1.y);
        dst[6] = f32_to_bf16_rn(f1.z);
        dst[7] = f32_to_bf16_rn(f1.w);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 16 + t * 2;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_w[wid_m * 16 + g][ko]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_w[wid_m * 16 + g + 8][ko]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_w[wid_m * 16 + g][ko + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_w[wid_m * 16 + g + 8][ko + 8]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int xr = wid_n * 32 + nt * 8 + g;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[xr][ko]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[xr][ko + 8]);
        mma_m16n8k16_bf16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const int e0 = m0 + g;
  const int e1 = m0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + t * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      if (e0 < n_experts) logits[static_cast<size_t>(c0) * n_experts + e0] = d0[nt];
      if (e1 < n_experts) logits[static_cast<size_t>(c0) * n_experts + e1] = d2[nt];
    }
    if (c1 < R) {
      if (e0 < n_experts) logits[static_cast<size_t>(c1) * n_experts + e0] = d1[nt];
      if (e1 < n_experts) logits[static_cast<size_t>(c1) * n_experts + e1] = d3[nt];
    }
  }
}

__global__ void router_logits_mb_kernel(const float* __restrict__ tmp,
                                        const uint16_t* __restrict__ proj_bf16,
                                        int hidden, int n_experts,
                                        float* __restrict__ logits) {
  constexpr int kWarps = 4;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int e = blockIdx.x * kWarps + wid;
  const int row = blockIdx.y;
  if (e >= n_experts) return;

  const uint4* wrow = reinterpret_cast<const uint4*>(proj_bf16 + static_cast<size_t>(e) * hidden);
  const float4* trow = reinterpret_cast<const float4*>(tmp + static_cast<size_t>(row) * hidden);
  const int chunks = hidden >> 3;  // 8 BF16 elements per uint4 (16 bytes)
  float s = 0.0f;
  for (int c = lane; c < chunks; c += 32) {
    const uint4 wv = __ldg(wrow + c);
    const float4 t0 = __ldg(trow + 2 * c);
    const float4 t1 = __ldg(trow + 2 * c + 1);
    s += bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) * t0.x;
    s += bf16_to_f32(static_cast<uint16_t>(wv.x >> 16)) * t0.y;
    s += bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) * t0.z;
    s += bf16_to_f32(static_cast<uint16_t>(wv.y >> 16)) * t0.w;
    s += bf16_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) * t1.x;
    s += bf16_to_f32(static_cast<uint16_t>(wv.z >> 16)) * t1.y;
    s += bf16_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) * t1.z;
    s += bf16_to_f32(static_cast<uint16_t>(wv.w >> 16)) * t1.w;
  }
  s = warp_sum(s);
  if (lane == 0) logits[static_cast<size_t>(row) * n_experts + e] = s;
}

// Warp-parallel softmax + top-8 selection for n_experts == 128 (gridDim.x = R rows!).
__global__ void router_topk_select_kernel(float* __restrict__ logits,
                                          const float* __restrict__ per_exp_scale,
                                          int n_experts, int top_k,
                                          int32_t* __restrict__ top_ids,
                                          float* __restrict__ top_w) {
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x;
  logits += static_cast<size_t>(row) * n_experts;
  top_ids += static_cast<size_t>(row) * top_k;
  top_w += static_cast<size_t>(row) * top_k;

  if (top_k <= 0 || top_k > n_experts) return;
  if (n_experts == 128 && top_k <= 8) {
    bool finite = true;
    float v[4];
    float mx = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = logits[lane + j * 32];
      finite &= isfinite(v[j]);
      mx = fmaxf(mx, v[j]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, o));

    if (!__all_sync(full, finite)) {
      if (lane < top_k) {
        top_ids[lane] = lane;
        top_w[lane] = per_exp_scale[lane] / top_k;
      }
      return;
    }
    float sum_e = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = expf(v[j] - mx);
      sum_e += v[j];
    }
    sum_e = warp_sum(sum_e);
    const float inv_sum = 1.0f / sum_e;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv_sum;

    float sel_w[8];
    int32_t sel_id[8];
    float sel_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float best_p = -1.0f;
      int best_e = 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = lane + j * 32;
        if (v[j] > best_p || (v[j] == best_p && e < best_e)) {
          best_p = v[j];
          best_e = e;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(full, best_p, o);
        const int oe = __shfl_xor_sync(full, best_e, o);
        if (op > best_p || (op == best_p && oe < best_e)) {
          best_p = op;
          best_e = oe;
        }
      }
      if (best_e < 0 || best_e >= n_experts || !isfinite(best_p)) {
        if (lane < top_k) {
          top_ids[lane] = lane;
          top_w[lane] = per_exp_scale[lane] / top_k;
        }
        return;
      }
      sel_id[k] = best_e;
      sel_w[k] = best_p;
      sel_sum += best_p;
      // Mask chosen expert across the lane that owns it
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (best_e == lane + j * 32) v[j] = -2.0f;
      }
    }
    if (lane < top_k) {
      const float renorm = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
      const int e = (unsigned(sel_id[lane]) < unsigned(n_experts)) ? sel_id[lane] : lane;
      top_ids[lane] = e;
      top_w[lane] = sel_w[lane] * renorm * per_exp_scale[e];
    }
    return;
  }

  if (lane != 0) return;
  float mx = -FLT_MAX;
  for (int e = 0; e < n_experts; ++e) {
    if (!isfinite(logits[e])) {
      for (int k = 0; k < top_k; ++k) {
        top_ids[k] = k;
        top_w[k] = per_exp_scale[k] / top_k;
      }
      return;
    }
    mx = fmaxf(mx, logits[e]);
  }
  double sum_exp = 0.0;
  for (int e = 0; e < n_experts; ++e) {
    const float p = expf(logits[e] - mx);
    logits[e] = p;
    sum_exp += static_cast<double>(p);
  }
  const float inv_sum = 1.0f / static_cast<float>(sum_exp);
  for (int e = 0; e < n_experts; ++e) logits[e] *= inv_sum;

  float sel_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int best_e = 0;
    float best_p = -1.0f;
    for (int e = 0; e < n_experts; ++e) {
      if (logits[e] > best_p) {
        best_p = logits[e];
        best_e = e;
      }
    }
    top_ids[k] = best_e;
    top_w[k] = best_p;
    sel_sum += best_p;
    logits[best_e] = -2.0f;
  }
  const float renorm = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int e = unsigned(top_ids[k]) < unsigned(n_experts) ? top_ids[k] : k;
    top_w[k] = top_w[k] * renorm * per_exp_scale[e];
  }
}

__global__ void ffn_combine_scalar_kernel(float* __restrict__ x,
                                          const float* __restrict__ mlp,
                                          const float* __restrict__ moe,
                                          const float* __restrict__ n1,
                                          const float* __restrict__ n2,
                                          const float* __restrict__ n_post,
                                          float scalar, int width, float eps) {
  extern __shared__ float comb[];
  float ss1 = 0.0f, ss2 = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float a = mlp[i];
    const float b = moe[i];
    ss1 += a * a;
    ss2 += b * b;
  }
  const float inv1 = rsqrtf(block_sum<256>(ss1) / static_cast<float>(width) + eps);
  const float inv2 = rsqrtf(block_sum<256>(ss2) / static_cast<float>(width) + eps);

  float ssc = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float c = mlp[i] * inv1 * n1[i] + moe[i] * inv2 * n2[i];
    comb[i] = c;
    ssc += c * c;
  }
  const float invc = rsqrtf(block_sum<256>(ssc) / static_cast<float>(width) + eps);
  for (int i = threadIdx.x; i < width; i += 256) {
    x[i] = (x[i] + comb[i] * invc * n_post[i]) * scalar;
  }
}

// Fused post-O-projection kernel (1 launch replaces 5!):
// 1. o_out = inv_rot_out(128)(o_rot, o_out_signs)
// 2. x += rms_norm(o_out, attn_post_norm)
// 3. moe_in = rms_norm(x, ffn_pre_norm_2)
// 4. router_tmp = rms_norm_unit(x) * inv_sqrt_h * router_scale
// 5. mlp_x_i8/sc/sum = rot_in_a8(rms_norm(x, ffn_norm), mlp_gu_sign_in, 256)
__global__ void post_o_fused_kernel(float* __restrict__ x,
                                    const float* __restrict__ o_rot,
                                    const uint32_t* __restrict__ o_out_signs,
                                    const float* __restrict__ attn_post_norm,
                                    const float* __restrict__ ffn_pre_norm_2,
                                    const float* __restrict__ router_scale,
                                    const float* __restrict__ ffn_norm,
                                    const uint32_t* __restrict__ mlp_gu_sign_in,
                                    int width, float eps,
                                    float* __restrict__ moe_in,
                                    float* __restrict__ router_tmp,
                                    int8_t* __restrict__ mlp_x_i8,
                                    float* __restrict__ mlp_x_sc,
                                    int32_t* __restrict__ mlp_x_sum) {
  extern __shared__ float sm[];  // 2 * width floats
  float* sm_o = sm;
  float* sm_x = sm + width;
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * width;
  x += off;
  o_rot += off;
  moe_in += off;
  router_tmp += off;
  mlp_x_i8 += off;
  mlp_x_sc += row;
  mlp_x_sum += row;

  for (int i = threadIdx.x; i < width; i += 256) sm_o[i] = o_rot[i];
  __syncthreads();
  inv_rot_smem<128, 256>(sm_o, o_out_signs, 0, width);

  float ss_o = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float v = sm_o[i];
    ss_o += v * v;
  }
  const float inv_o = rsqrtf(block_sum<256>(ss_o) / static_cast<float>(width) + eps);

  float ss_x = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float xv = x[i] + sm_o[i] * inv_o * attn_post_norm[i];
    x[i] = xv;
    sm_x[i] = xv;
    ss_x += xv * xv;
  }
  const float inv_x = rsqrtf(block_sum<256>(ss_x) / static_cast<float>(width) + eps);
  const float inv_sqrt_h = rsqrtf(static_cast<float>(width));

  // Write moe_in, router_tmp, and prepare ffn_norm(x) in sm_o for rot_in_a8(256)!
  for (int i = threadIdx.x; i < width; i += 256) {
    const float xn = sm_x[i] * inv_x;
    moe_in[i] = xn * ffn_pre_norm_2[i];
    router_tmp[i] = xn * inv_sqrt_h * router_scale[i];
    sm_o[i] = xn * ffn_norm[i];
  }
  __syncthreads();
  fwd_rot_quantize_smem<256, 256>(sm_o, mlp_gu_sign_in, width, mlp_x_i8, mlp_x_sc, mlp_x_sum);
}

// Fused Shared MLP mid-stage: inv_rot_out(64)(gate) & (up) -> gelu_tanh(g)*u -> rot_in_a8(64) (gridDim.x = R)
__global__ void mlp_invrot_gelu_rot_a8_kernel(const float* __restrict__ gate_rot,
                                              const uint32_t* __restrict__ gate_out_signs,
                                              const float* __restrict__ up_rot,
                                              const uint32_t* __restrict__ up_out_signs,
                                              const uint32_t* __restrict__ dn_sign_in,
                                              int ffn_dim, int row_stride,
                                              int8_t* __restrict__ x_i8,
                                              float* __restrict__ x_sc,
                                              int32_t* __restrict__ x_sum) {
  extern __shared__ float sm[];  // 2 * ffn_dim floats
  float* sm_g = sm;
  float* sm_u = sm + ffn_dim;
  const int row = blockIdx.x;
  gate_rot += static_cast<size_t>(row) * row_stride;
  up_rot += static_cast<size_t>(row) * row_stride;
  x_i8 += static_cast<size_t>(row) * ffn_dim;
  x_sc += row;
  x_sum += row;

  for (int i = threadIdx.x; i < ffn_dim; i += 256) {
    sm_g[i] = gate_rot[i];
    sm_u[i] = up_rot[i];
  }
  __syncthreads();
  inv_rot_smem<64, 256>(sm_g, gate_out_signs, 0, ffn_dim);
  inv_rot_smem<64, 256>(sm_u, up_out_signs, 0, ffn_dim);
  for (int i = threadIdx.x; i < ffn_dim; i += 256) {
    sm_g[i] = gelu_tanh(sm_g[i]) * sm_u[i];
  }
  __syncthreads();
  fwd_rot_quantize_smem<64, 256>(sm_g, dn_sign_in, ffn_dim, x_i8, x_sc, x_sum);
}

// Fused dual-branch combine + mlp inv_rot(128) + MoE sum + scalar + next norm+rot_in_a8(256) (gridDim.x = R)
__global__ void ffn_combine_next_fused_kernel(float* __restrict__ x,
                                              const float* __restrict__ mlp_rot,
                                              const uint32_t* __restrict__ mlp_out_signs,
                                              const float* __restrict__ moe_each, int n_gpu,
                                              const float* __restrict__ moe_cpu, bool has_cpu,
                                              const float* __restrict__ n1,
                                              const float* __restrict__ n2,
                                              const float* __restrict__ n_post,
                                              float scalar, int width, float eps,
                                              const float* __restrict__ next_norm,
                                              const uint32_t* __restrict__ next_sign_in,
                                              int8_t* __restrict__ next_x_i8,
                                              float* __restrict__ next_x_sc,
                                              int32_t* __restrict__ next_x_sum,
                                              float* __restrict__ next_norm_out) {
  extern __shared__ float sm[];  // 2 * width floats
  float* sm_mlp = sm;
  float* sm_moe = sm + width;
  const int row = blockIdx.x;
  const size_t off = static_cast<size_t>(row) * width;
  x += off;
  mlp_rot += off;
  if (moe_cpu) moe_cpu += off;
  if (next_x_i8) next_x_i8 += off;
  if (next_x_sc) next_x_sc += row;
  if (next_x_sum) next_x_sum += row;
  if (next_norm_out) next_norm_out += off;

  for (int i = threadIdx.x; i < width; i += 256) sm_mlp[i] = mlp_rot[i];
  __syncthreads();
  if (mlp_out_signs) inv_rot_smem<128, 256>(sm_mlp, mlp_out_signs, 0, width);

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float a = sm_mlp[i];
    float b = has_cpu ? moe_cpu[i] : 0.0f;
    for (int e = 0; e < n_gpu; ++e) b += moe_each[static_cast<size_t>(e) * width + i];
    sm_moe[i] = b;
    ss1 += a * a;
    ss2 += b * b;
  }
  const float inv1 = rsqrtf(block_sum<256>(ss1) / static_cast<float>(width) + eps);
  const float inv2 = rsqrtf(block_sum<256>(ss2) / static_cast<float>(width) + eps);

  float ssc = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float c = sm_mlp[i] * inv1 * n1[i] + sm_moe[i] * inv2 * n2[i];
    sm_mlp[i] = c;
    ssc += c * c;
  }
  const float invc = rsqrtf(block_sum<256>(ssc) / static_cast<float>(width) + eps);

  float ss_next = 0.0f;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float nx = (x[i] + sm_mlp[i] * invc * n_post[i]) * scalar;
    x[i] = nx;
    sm_moe[i] = nx;
    ss_next += nx * nx;
  }
  if (!next_norm) return;

  const float inv_next = rsqrtf(block_sum<256>(ss_next) / static_cast<float>(width) + eps);
  for (int i = threadIdx.x; i < width; i += 256) {
    const float nv = sm_moe[i] * inv_next * next_norm[i];
    if (next_norm_out) next_norm_out[i] = nv;
    sm_mlp[i] = nv;
  }
  __syncthreads();
  fwd_rot_quantize_smem<256, 256>(sm_mlp, next_sign_in, width, next_x_i8, next_x_sc, next_x_sum);
}

__global__ void plain8_lm_argmax_s1_kernel(const uint8_t* __restrict__ u8,
                                           const uint16_t* __restrict__ s_row,
                                           int V, int K,
                                           const int8_t* __restrict__ x_i8,
                                           const float* __restrict__ x_scale,
                                           const int32_t* __restrict__ x_sum,
                                           float softcap,
                                           float* __restrict__ blk_val,
                                           int32_t* __restrict__ blk_idx) {
  (void)softcap;
  constexpr int kWarps = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k16 = K >> 4;
  const float sc_x = *x_scale;
  const int64_t sum_x = static_cast<int64_t>(*x_sum);

  float best_v = -FLT_MAX;
  int32_t best_i = -1;

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
    const int4* xrow = reinterpret_cast<const int4*>(x_i8);
    int32_t acc = 0;
    for (int c = lane; c < k16; c += 32) {
      const uint4 wv = __ldg(wrow + c);
      const int4 xv = __ldg(xrow + c);
      acc = dp4a_u8_s8(wv.x, xv.x, acc);
      acc = dp4a_u8_s8(wv.y, xv.y, acc);
      acc = dp4a_u8_s8(wv.z, xv.z, acc);
      acc = dp4a_u8_s8(wv.w, xv.w, acc);
    }
    acc = static_cast<int32_t>(warp_sum(static_cast<float>(acc)));
    if (lane == 0) {
      const float sr = __half2float(__ushort_as_half(s_row[r]));
      const float logit = static_cast<float>(static_cast<int64_t>(acc) - 128LL * sum_x) * sc_x * sr;
      if (logit > best_v) {
        best_v = logit;
        best_i = r;
      }
    }
  }

  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > bv) {
        bv = sm_v[w];
        bi = sm_i[w];
      }
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
  }
}

__global__ void plain8_lm_argmax_s1_intsum_kernel(const uint8_t* __restrict__ u8,
                                                  const uint16_t* __restrict__ s_row,
                                                  int V, int K,
                                                  const int8_t* __restrict__ x_i8,
                                                  const float* __restrict__ x_scale,
                                                  const int32_t* __restrict__ x_sum,
                                                  float softcap,
                                                  float* __restrict__ blk_val,
                                                  int32_t* __restrict__ blk_idx) {
  (void)softcap;
  constexpr int kWarps = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k16 = K >> 4;
  const float sc_x = *x_scale;
  const int64_t sum_x = static_cast<int64_t>(*x_sum);

  float best_v = -FLT_MAX;
  int32_t best_i = -1;

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
    const int4* xrow = reinterpret_cast<const int4*>(x_i8);
    int32_t acc = 0;
    for (int c = lane; c < k16; c += 32) {
      const uint4 wv = __ldg(wrow + c);
      const int4 xv = __ldg(xrow + c);
      acc = dp4a_u8_s8(wv.x, xv.x, acc);
      acc = dp4a_u8_s8(wv.y, xv.y, acc);
      acc = dp4a_u8_s8(wv.z, xv.z, acc);
      acc = dp4a_u8_s8(wv.w, xv.w, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
      const float sr = __half2float(__ushort_as_half(s_row[r]));
      const float logit = static_cast<float>(static_cast<int64_t>(acc) - 128LL * sum_x) * sc_x * sr;
      if (logit > best_v) {
        best_v = logit;
        best_i = r;
      }
    }
  }

  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > bv) {
        bv = sm_v[w];
        bi = sm_i[w];
      }
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
  }
}

__global__ void plain8_lm_f32_argmax_s1_kernel(const uint8_t* __restrict__ u8,
                                               const uint16_t* __restrict__ s_row,
                                               int V, int K,
                                               const float* __restrict__ x_rot,
                                               float softcap,
                                               float* __restrict__ blk_val,
                                               int32_t* __restrict__ blk_idx) {
  (void)softcap;
  constexpr int kWarps = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k16 = K >> 4;

  float best_v = -FLT_MAX;
  int32_t best_i = -1;

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
    const float sr = __half2float(__ushort_as_half(s_row[r]));
    double acc = 0.0;
    for (int c = lane; c < k16; c += 32) {
      const uint4 wv = __ldg(wrow + c);
      const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
      const int base = c * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t wd = words[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float w = sr * (static_cast<float>((wd >> (8 * b)) & 0xFFu) - 128.0f);
          acc += static_cast<double>(w) * static_cast<double>(x_rot[base + i * 4 + b]);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
      const float logit = static_cast<float>(acc);
      if (logit > best_v) {
        best_v = logit;
        best_i = r;
      }
    }
  }

  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > bv) {
        bv = sm_v[w];
        bi = sm_i[w];
      }
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
  }
}

__global__ void argmax_s2_kernel(const float* __restrict__ blk_val,
                                 const int32_t* __restrict__ blk_idx,
                                 int n, float softcap,
                                 float* __restrict__ out_val,
                                 int32_t* __restrict__ out_idx) {
  float bv = -FLT_MAX;
  int32_t bi = -1;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = blk_val[i];
    if (v > bv) {
      bv = v;
      bi = blk_idx[i];
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi && oi >= 0)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) {
    sm_v[wid] = bv;
    sm_i[wid] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = -FLT_MAX;
    int32_t fi = -1;
    for (int w = 0; w < (blockDim.x >> 5); ++w) {
      if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi && sm_i[w] >= 0)) {
        fv = sm_v[w];
        fi = sm_i[w];
      }
    }
    if (softcap > 0.0f && fv > -FLT_MAX) fv = softcap * tanhf(fv / softcap);
    *out_val = fv;
    *out_idx = fi;
  }
}

// Ultra-low-register coalesced uint4 dp4a Batched LM Head [V, K] Argmax for exact kR in 2..8!
// Stores best_v/best_i/sc/bias in SMEM -> only ~36-44 regs (vs 124!), 100% GDDR6 coalescing (~390-415 GB/s!!)!
template <int kR>
__global__ void plain8_lm_batch_argmax_s1_kernel(const uint8_t* __restrict__ u8,
                                                 const uint16_t* __restrict__ s_row,
                                                 int V, int K,
                                                 const int8_t* __restrict__ x_i8,
                                                 const float* __restrict__ x_scale,
                                                 const int32_t* __restrict__ x_sum,
                                                 float* __restrict__ blk_val,
                                                 int32_t* __restrict__ blk_idx) {
  constexpr int kWarps = 8;
  __shared__ float sm_sc[kR];
  __shared__ int64_t sm_bias[kR];
  __shared__ float sm_bv[kWarps][kR];
  __shared__ int32_t sm_bi[kWarps][kR];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k16 = K >> 4;

  if (tid < kR) {
    sm_sc[tid] = x_scale[tid];
    sm_bias[tid] = 128LL * static_cast<int64_t>(x_sum[tid]);
  }
  if (lane < kR) {
    sm_bv[wid][lane] = -FLT_MAX;
    sm_bi[wid][lane] = -1;
  }
  __syncthreads();

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
    int32_t acc[kR];
#pragma unroll
    for (int t = 0; t < kR; ++t) acc[t] = 0;
    for (int c = lane; c < k16; c += 32) {
      const uint4 wv = __ldg(wrow + c);
#pragma unroll
      for (int t = 0; t < kR; ++t) {
        const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8 + static_cast<size_t>(t) * K) + c);
        acc[t] = dp4a_u8_s8(wv.x, xv.x, acc[t]);
        acc[t] = dp4a_u8_s8(wv.y, xv.y, acc[t]);
        acc[t] = dp4a_u8_s8(wv.z, xv.z, acc[t]);
        acc[t] = dp4a_u8_s8(wv.w, xv.w, acc[t]);
      }
    }
    const float sr = (lane == 0) ? __half2float(__ushort_as_half(__ldg(s_row + r))) : 0.0f;
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      const int32_t a = __reduce_add_sync(0xffffffffu, acc[t]);
      if (lane == 0) {
        const float logit = static_cast<float>(static_cast<int64_t>(a) - sm_bias[t]) * sm_sc[t] * sr;
        if (logit > sm_bv[wid][t]) {
          sm_bv[wid][t] = logit;
          sm_bi[wid][t] = r;
        }
      }
    }
  }
  __syncthreads();

  if (tid < kR) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_bv[w][tid] > bv || (sm_bv[w][tid] == bv && sm_bi[w][tid] >= 0 && (bi < 0 || sm_bi[w][tid] < bi))) {
        bv = sm_bv[w][tid];
        bi = sm_bi[w][tid];
      }
    }
    blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
    blk_idx[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bi;
  }
}

// Ampere sm_86 INT8 Tensor Core Batched LM Head [V, K=2816] Argmax for 2..8 verify tokens!
// Caches ALL R<=8 x K=2816 inputs in SMEM ONCE (22 KiB), runs mma.sync.aligned.m16n8k32 (~36 regs vs 124!)
__global__ void plain8_lm_tc_batch_argmax_s1_kernel(const uint8_t* __restrict__ u8,
                                                    const uint16_t* __restrict__ s_row,
                                                    int V, int R,
                                                    const int8_t* __restrict__ x_i8,
                                                    const float* __restrict__ x_scale,
                                                    const int32_t* __restrict__ x_sum,
                                                    float* __restrict__ blk_val,
                                                    int32_t* __restrict__ blk_idx) {
  constexpr int kK = 2816;
  constexpr int kKw = kK / 4;  // 704 u32 words
  __shared__ uint32_t sm_x[8][kKw + 1];  // +1 pad -> bank stride 1 -> 0 bank conflicts!
  __shared__ float sm_bv[8][32];
  __shared__ int32_t sm_bi[8][32];

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  // Load ALL R x 2816 bytes of X into SMEM ONCE for the entire 262,144-vocab sweep!
  for (int idx = tid; idx < 8 * kKw; idx += 128) {
    const int rr = idx / kKw;
    const int ww = idx - rr * kKw;
    sm_x[rr][ww] = (rr < R)
                       ? __ldg(reinterpret_cast<const uint32_t*>(x_i8 + static_cast<size_t>(rr) * kK) + ww)
                       : 0u;
  }
  __syncthreads();

  const int c0 = tg * 2;
  const int c1 = c0 + 1;
  const float sc0 = (c0 < R) ? x_scale[c0] : 0.0f;
  const float sc1 = (c1 < R) ? x_scale[c1] : 0.0f;
  const int64_t bias0 = (c0 < R) ? (128LL * static_cast<int64_t>(x_sum[c0])) : 0LL;
  const int64_t bias1 = (c1 < R) ? (128LL * static_cast<int64_t>(x_sum[c1])) : 0LL;

  float bv0 = -FLT_MAX, bv1 = -FLT_MAX;
  int32_t bi0 = -1, bi1 = -1;

  for (int m_blk = blockIdx.x * 64; m_blk < V; m_blk += gridDim.x * 64) {
    const int m0 = m_blk + wid * 16;
    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
    const bool ok0 = r0 < V;
    const bool ok1 = r1 < V;
    const uint8_t* w0 = ok0 ? (u8 + static_cast<size_t>(r0) * kK) : nullptr;
    const uint8_t* w1 = ok1 ? (u8 + static_cast<size_t>(r1) * kK) : nullptr;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll 4
    for (int kk = 0; kk < kK; kk += 32) {
      const int kw = kk >> 2;
      uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      if (ok0) {
        a0 = __ldg(reinterpret_cast<const uint32_t*>(w0 + kk) + tg);
        a2 = __ldg(reinterpret_cast<const uint32_t*>(w0 + kk) + 4 + tg);
      }
      if (ok1) {
        a1 = __ldg(reinterpret_cast<const uint32_t*>(w1 + kk) + tg);
        a3 = __ldg(reinterpret_cast<const uint32_t*>(w1 + kk) + 4 + tg);
      }
      const uint32_t b0 = sm_x[g][kw + tg];
      const uint32_t b1 = sm_x[g][kw + 4 + tg];
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    const float sr0 = ok0 ? __half2float(__ushort_as_half(__ldg(s_row + r0))) : 0.0f;
    const float sr1 = ok1 ? __half2float(__ushort_as_half(__ldg(s_row + r1))) : 0.0f;
    if (c0 < R) {
      if (ok0) {
        const float l0 = static_cast<float>(static_cast<int64_t>(d0) - bias0) * sc0 * sr0;
        if (l0 > bv0 || (l0 == bv0 && (bi0 < 0 || r0 < bi0))) { bv0 = l0; bi0 = r0; }
      }
      if (ok1) {
        const float l2 = static_cast<float>(static_cast<int64_t>(d2) - bias0) * sc0 * sr1;
        if (l2 > bv0 || (l2 == bv0 && (bi0 < 0 || r1 < bi0))) { bv0 = l2; bi0 = r1; }
      }
    }
    if (c1 < R) {
      if (ok0) {
        const float l1 = static_cast<float>(static_cast<int64_t>(d1) - bias1) * sc1 * sr0;
        if (l1 > bv1 || (l1 == bv1 && (bi1 < 0 || r0 < bi1))) { bv1 = l1; bi1 = r0; }
      }
      if (ok1) {
        const float l3 = static_cast<float>(static_cast<int64_t>(d3) - bias1) * sc1 * sr1;
        if (l3 > bv1 || (l3 == bv1 && (bi1 < 0 || r1 < bi1))) { bv1 = l3; bi1 = r1; }
      }
    }
  }

  const int slot = wid * 8 + g;
  sm_bv[c0][slot] = bv0;
  sm_bi[c0][slot] = bi0;
  sm_bv[c1][slot] = bv1;
  sm_bi[c1][slot] = bi1;
  __syncthreads();

  if (tid < R) {
    float fbv = -FLT_MAX;
    int32_t fbi = -1;
    for (int s = 0; s < 32; ++s) {
      const float v = sm_bv[tid][s];
      const int32_t i = sm_bi[tid][s];
      if (v > fbv || (v == fbv && i >= 0 && (fbi < 0 || i < fbi))) {
        fbv = v;
        fbi = i;
      }
    }
    blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = fbv;
    blk_idx[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = fbi;
  }
}

__global__ void plain8_lm_logits_softcap_kernel(const uint8_t* __restrict__ u8,
                                                const uint16_t* __restrict__ s_row,
                                                int V, int K,
                                                const int8_t* __restrict__ x_i8,
                                                const float* __restrict__ x_scale,
                                                const int32_t* __restrict__ x_sum,
                                                float softcap,
                                                float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= V) return;
  const int k16 = K >> 4;
  const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
  const int4* xrow = reinterpret_cast<const int4*>(x_i8);
  int32_t acc = 0;
#pragma unroll 4
  for (int c = lane; c < k16; c += 32) {
    const uint4 wv = __ldg(wrow + c);
    const int4 xv = __ldg(xrow + c);
    acc = dp4a_u8_s8(wv.x, xv.x, acc);
    acc = dp4a_u8_s8(wv.y, xv.y, acc);
    acc = dp4a_u8_s8(wv.z, xv.z, acc);
    acc = dp4a_u8_s8(wv.w, xv.w, acc);
  }
  acc = __reduce_add_sync(0xffffffffu, acc);
  if (lane == 0) {
    const float sr = __half2float(__ushort_as_half(__ldg(s_row + r)));
    float v = static_cast<float>(static_cast<int64_t>(acc) - 128LL * static_cast<int64_t>(*x_sum)) * (*x_scale) * sr;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits_out[r] = v;
  }
}

__global__ void plain8_lm_logits_f32_softcap_kernel(const uint8_t* __restrict__ u8,
                                                    const uint16_t* __restrict__ s_row,
                                                    int V, int K,
                                                    const float* __restrict__ x_rot,
                                                    float softcap,
                                                    float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= V) return;
  const int k16 = K >> 4;
  const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
  const float sr = __half2float(__ushort_as_half(__ldg(s_row + r)));
  double acc = 0.0;
  for (int c = lane; c < k16; c += 32) {
    const uint4 wv = __ldg(wrow + c);
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    const int base = c << 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t wd = ws[i];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float w = sr * (static_cast<float>((wd >> (8 * b)) & 0xFFu) - 128.0f);
        acc += static_cast<double>(w) * static_cast<double>(x_rot[base + i * 4 + b]);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    float v = static_cast<float>(acc);
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits_out[r] = v;
  }
}

template <int kR>
__global__ void plain8_lm_batch_logits_kernel(const uint8_t* __restrict__ u8,
                                              const uint16_t* __restrict__ s_row,
                                              int V, int K,
                                              const int8_t* __restrict__ x_i8,
                                              const float* __restrict__ x_scale,
                                              const int32_t* __restrict__ x_sum,
                                              float softcap,
                                              float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  __shared__ float sm_sc[kR];
  __shared__ int64_t sm_bias[kR];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k16 = K >> 4;

  if (tid < kR) {
    sm_sc[tid] = x_scale[tid];
    sm_bias[tid] = 128LL * static_cast<int64_t>(x_sum[tid]);
  }
  __syncthreads();

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + static_cast<size_t>(r) * K);
    int32_t acc[kR];
#pragma unroll
    for (int t = 0; t < kR; ++t) acc[t] = 0;
    for (int c = lane; c < k16; c += 32) {
      const uint4 wv = __ldg(wrow + c);
#pragma unroll
      for (int t = 0; t < kR; ++t) {
        const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8 + static_cast<size_t>(t) * K) + c);
        acc[t] = dp4a_u8_s8(wv.x, xv.x, acc[t]);
        acc[t] = dp4a_u8_s8(wv.y, xv.y, acc[t]);
        acc[t] = dp4a_u8_s8(wv.z, xv.z, acc[t]);
        acc[t] = dp4a_u8_s8(wv.w, xv.w, acc[t]);
      }
    }
    const float sr = (lane == 0) ? __half2float(__ushort_as_half(__ldg(s_row + r))) : 0.0f;
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      const int32_t a = __reduce_add_sync(0xffffffffu, acc[t]);
      if (lane == 0) {
        float v = static_cast<float>(static_cast<int64_t>(a) - sm_bias[t]) * sm_sc[t] * sr;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits_out[static_cast<size_t>(t) * V + r] = v;
      }
    }
  }
}

__global__ void argmax_s2_batch_kernel(const float* __restrict__ blk_val,
                                       const int32_t* __restrict__ blk_idx,
                                       int n, float softcap,
                                       float* __restrict__ out_val,
                                       int32_t* __restrict__ out_idx) {
  const int row = blockIdx.x;
  blk_val += static_cast<size_t>(row) * n;
  blk_idx += static_cast<size_t>(row) * n;
  float bv = -FLT_MAX;
  int32_t bi = -1;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = blk_val[i];
    if (v > bv) { bv = v; bi = blk_idx[i]; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi && oi >= 0)) { bv = ov; bi = oi; }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = -FLT_MAX;
    int32_t fi = -1;
    for (int w = 0; w < (blockDim.x >> 5); ++w) {
      if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi && sm_i[w] >= 0)) { fv = sm_v[w]; fi = sm_i[w]; }
    }
    if (softcap > 0.0f && fv > -FLT_MAX) fv = softcap * tanhf(fv / softcap);
    out_val[row] = fv;
    out_idx[row] = fi;
  }
}

}  // namespace

void launch_rms_norm(const float* d_x, const float* d_w, int rows, int width, float eps,
                     float* d_out, cudaStream_t s) {
  rms_norm_kernel<<<rows, 256, 0, s>>>(d_x, d_w, width, eps, d_out);
}

void launch_residual_add_norm(float* d_x, const float* d_y, const float* d_w,
                              int rows, int width, float eps, cudaStream_t s) {
  residual_add_norm_kernel<<<rows, 256, 0, s>>>(d_x, d_y, d_w, width, eps);
}

void launch_gelu_mul(const float* d_gate, const float* d_up, int n, float* d_out, cudaStream_t s) {
  gelu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(d_gate, d_up, n, d_out);
}

void launch_vec_add(float* d_dst, const float* d_src, int n, cudaStream_t s) {
  vec_add_kernel<<<(n + 255) / 256, 256, 0, s>>>(d_dst, d_src, n);
}

void launch_weighted_add(float* d_acc, const float* d_src, float weight, int n, cudaStream_t s) {
  weighted_add_kernel<<<(n + 255) / 256, 256, 0, s>>>(d_acc, d_src, weight, n);
}

void launch_zero_f32(float* d_buf, int n, cudaStream_t s) {
  zero_f32_kernel<<<(n + 255) / 256, 256, 0, s>>>(d_buf, n);
}

void init_rope_tables() {
  if (g_rope_tables_ready) return;
  float swa[128], glob[64];
  for (int d = 0; d < 128; ++d) swa[d] = std::pow(10000.0f, -2.0f * static_cast<float>(d) / 256.0f);
  for (int d = 0; d < 64; ++d) glob[d] = std::pow(1000000.0f, -2.0f * static_cast<float>(d) / 512.0f);
  cudaMemcpyToSymbol(c_inv_freq_swa, swa, sizeof(swa));
  cudaMemcpyToSymbol(c_inv_freq_glob, glob, sizeof(glob));
  g_rope_tables_ready = true;
}

void launch_qk_norm_rope_kv_store(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                  const float* d_q_norm, const float* d_k_norm,
                                  int n_q, int n_kv, int hd, int rot_pairs, float rope_theta,
                                  float eps, int pos, int kv_cap, bool k_eq_v,
                                  float* d_q_out, __half* d_k_cache, __half* d_v_cache,
                                  cudaStream_t s,
                                  const uint32_t* d_q_out_signs,
                                  const uint32_t* d_k_out_signs,
                                  const uint32_t* d_v_out_signs) {
  if (!g_rope_tables_ready) init_rope_tables();
  const int blocks = n_q + n_kv;
  const size_t smem = static_cast<size_t>(hd) * sizeof(float);
  qk_norm_rope_kv_kernel<128><<<blocks, 128, smem, s>>>(
      d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
      d_q_out_signs, d_k_out_signs, d_v_out_signs,
      n_q, n_kv, hd, rot_pairs, rope_theta, eps, pos, kv_cap, k_eq_v,
      d_q_out, d_k_cache, d_v_cache);
}

void launch_post_o_fused(float* d_x, const float* d_o_rot, const uint32_t* d_o_out_signs,
                         const float* d_attn_post_norm, const float* d_ffn_pre_norm_2,
                         const float* d_router_scale, const float* d_ffn_norm,
                         const uint32_t* d_mlp_gu_sign_in,
                         int R, int width, float eps,
                         float* d_moe_in, float* d_router_tmp,
                         int8_t* d_mlp_x_i8, float* d_mlp_x_sc, int32_t* d_mlp_x_sum,
                         cudaStream_t s) {
  const size_t smem = static_cast<size_t>(2 * width) * sizeof(float);
  post_o_fused_kernel<<<R, 256, smem, s>>>(
      d_x, d_o_rot, d_o_out_signs, d_attn_post_norm, d_ffn_pre_norm_2,
      d_router_scale, d_ffn_norm, d_mlp_gu_sign_in, width, eps,
      d_moe_in, d_router_tmp, d_mlp_x_i8, d_mlp_x_sc, d_mlp_x_sum);
}

void launch_mlp_invrot_gelu_rot_a8(const float* d_gate_rot, const uint32_t* d_gate_out_signs,
                                   const float* d_up_rot, const uint32_t* d_up_out_signs,
                                   const uint32_t* d_dn_sign_in, int R, int ffn_dim, int row_stride,
                                   int8_t* d_x_i8, float* d_x_sc, int32_t* d_x_sum,
                                   cudaStream_t s) {
  if (row_stride <= 0) row_stride = ffn_dim;
  const size_t smem = static_cast<size_t>(2 * ffn_dim) * sizeof(float);
  mlp_invrot_gelu_rot_a8_kernel<<<R, 256, smem, s>>>(
      d_gate_rot, d_gate_out_signs, d_up_rot, d_up_out_signs, d_dn_sign_in, ffn_dim, row_stride,
      d_x_i8, d_x_sc, d_x_sum);
}

void launch_router_logits_topk_gemma4(const float* d_tmp, const uint16_t* d_router_proj_bf16,
                                      const float* d_per_expert_scale,
                                      int R, int hidden, int n_experts, int top_k,
                                      int32_t* d_top_ids, float* d_top_w,
                                      float* d_logits, cudaStream_t s) {
  if (R >= 9 && n_experts == 128 && (hidden % 32) == 0) {
    const dim3 grid(n_experts / 32, (R + 63) / 64);
    router_logits_tc_bf16_kernel<<<grid, 128, 0, s>>>(d_tmp, d_router_proj_bf16, R, hidden, n_experts, d_logits);
  } else {
    const dim3 grid((n_experts + 3) / 4, R);
    router_logits_mb_kernel<<<grid, 128, 0, s>>>(d_tmp, d_router_proj_bf16, hidden, n_experts, d_logits);
  }
  router_topk_select_kernel<<<R, 32, 0, s>>>(d_logits, d_per_expert_scale, n_experts, top_k, d_top_ids, d_top_w);
}

void launch_ffn_combine_next_fused(float* d_x, const float* d_mlp_rot, const uint32_t* d_mlp_out_signs,
                                   const float* d_moe_each, int n_gpu,
                                   const float* d_moe_cpu, bool has_cpu,
                                   const float* d_n1, const float* d_n2, const float* d_n_post,
                                   float layer_scalar, int R, int width, float eps,
                                   const float* d_next_norm, const uint32_t* d_next_sign_in,
                                   int8_t* d_next_x_i8, float* d_next_x_sc, int32_t* d_next_x_sum,
                                   float* d_next_norm_out, cudaStream_t s) {
  const size_t smem = static_cast<size_t>(2 * width) * sizeof(float);
  ffn_combine_next_fused_kernel<<<R, 256, smem, s>>>(
      d_x, d_mlp_rot, d_mlp_out_signs, d_moe_each, n_gpu, d_moe_cpu, has_cpu,
      d_n1, d_n2, d_n_post, layer_scalar, width, eps,
      d_next_norm, d_next_sign_in, d_next_x_i8, d_next_x_sc, d_next_x_sum, d_next_norm_out);
}

void launch_plain8_lm_head_batch_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                        int V, int K, int R,
                                        const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                        float softcap,
                                        float* d_blk_val, int32_t* d_blk_idx,
                                        float* d_out_val, int32_t* d_out_idx,
                                        cudaStream_t s) {
  if (R <= 1) {
    launch_plain8_lm_head_argmax(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum,
                                 softcap, d_blk_val, d_blk_idx, d_out_val, d_out_idx, s);
    return;
  }
  constexpr int nblk = 276;
  (void)plain8_lm_tc_batch_argmax_s1_kernel;
  switch (R) {
    case 2: plain8_lm_batch_argmax_s1_kernel<2><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 3: plain8_lm_batch_argmax_s1_kernel<3><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 4: plain8_lm_batch_argmax_s1_kernel<4><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 5: plain8_lm_batch_argmax_s1_kernel<5><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 6: plain8_lm_batch_argmax_s1_kernel<6><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 7: plain8_lm_batch_argmax_s1_kernel<7><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 8: plain8_lm_batch_argmax_s1_kernel<8><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 9: plain8_lm_batch_argmax_s1_kernel<9><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 10: plain8_lm_batch_argmax_s1_kernel<10><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 11: plain8_lm_batch_argmax_s1_kernel<11><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 12: plain8_lm_batch_argmax_s1_kernel<12><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 13: plain8_lm_batch_argmax_s1_kernel<13><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 14: plain8_lm_batch_argmax_s1_kernel<14><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    case 15: plain8_lm_batch_argmax_s1_kernel<15><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
    default: plain8_lm_batch_argmax_s1_kernel<16><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, d_blk_val, d_blk_idx); break;
  }
  argmax_s2_batch_kernel<<<R, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
}

void launch_gqa_decode_attn(const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
                            int n_q, int n_kv, int hd, int pos, int kv_cap, int window,
                            float* d_out, cudaStream_t s) {
  if (hd == 256) {
    gqa_decode_attn_kernel<256><<<n_q, 128, 0, s>>>(
        d_q, d_k_cache, d_v_cache, n_q, n_kv, pos, kv_cap, window, d_out);
  } else {
    gqa_decode_attn_kernel<512><<<n_q, 128, 0, s>>>(
        d_q, d_k_cache, d_v_cache, n_q, n_kv, pos, kv_cap, window, d_out);
  }
}

void launch_qk_norm_rope_kv_store_i8(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                     const float* d_q_norm, const float* d_k_norm,
                                     int R, int n_q, int n_kv, int hd, int rot_pairs,
                                     float eps, int pos0, int kv_cap, bool k_eq_v,
                                     float* d_q_out,
                                     int8_t* d_k_i8, __half* d_k_sc,
                                     int8_t* d_v_i8, __half* d_v_sc,
                                     cudaStream_t s,
                                     const uint32_t* d_q_out_signs,
                                     const uint32_t* d_k_out_signs,
                                     const uint32_t* d_v_out_signs,
                                     int q_row_stride, int kv_row_stride,
                                     const int32_t* d_tree_pos,
                                     const int32_t* d_pos0) {
  if (!g_rope_tables_ready) init_rope_tables();
  if (q_row_stride <= 0) q_row_stride = n_q * hd;
  if (kv_row_stride <= 0) kv_row_stride = n_kv * hd;
  const dim3 grid(n_q + n_kv, R);
  const size_t smem = static_cast<size_t>(hd) * sizeof(float);
  qk_norm_rope_kv_store_i8_kernel<128><<<grid, 128, smem, s>>>(
      d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
      d_q_out_signs, d_k_out_signs, d_v_out_signs,
      n_q, n_kv, hd, rot_pairs, eps, pos0, kv_cap, k_eq_v,
      q_row_stride, kv_row_stride, d_tree_pos, d_pos0, d_q_out, d_k_i8, d_k_sc, d_v_i8, d_v_sc);
}

__global__ void kv_compact_tree_i8_kernel(int8_t* __restrict__ k_i8, __half* __restrict__ k_sc,
                                          int8_t* __restrict__ v_i8, __half* __restrict__ v_sc,
                                          int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                                          const int32_t* __restrict__ path, int n_acc) {
  if (blockIdx.x != 0) return;
  for (int d = 1; d <= n_acc; ++d) {
    const int src_rel = path[d];
    if (src_rel == d) continue;
    const int src_slot = (pos0 + src_rel) % kv_cap;
    const int dst_slot = (pos0 + d) % kv_cap;
    for (int h = 0; h < n_kv; ++h) {
      const size_t si = static_cast<size_t>(src_slot) * n_kv + h;
      const size_t di = static_cast<size_t>(dst_slot) * n_kv + h;
      const int n_u4 = (hd >> 4);
      const uint4* vs = reinterpret_cast<const uint4*>(v_i8 + si * hd);
      uint4* vd = reinterpret_cast<uint4*>(v_i8 + di * hd);
      for (int i = threadIdx.x; i < n_u4; i += blockDim.x) vd[i] = vs[i];
      if (!k_eq_v) {
        const uint4* ks = reinterpret_cast<const uint4*>(k_i8 + si * hd);
        uint4* kd = reinterpret_cast<uint4*>(k_i8 + di * hd);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) kd[i] = ks[i];
      }
      if (threadIdx.x == 0) {
        v_sc[di] = v_sc[si];
        if (!k_eq_v) k_sc[di] = k_sc[si];
      }
    }
    __syncthreads();
  }
}

void launch_kv_compact_tree_i8(int8_t* d_k_i8, __half* d_k_sc,
                               int8_t* d_v_i8, __half* d_v_sc,
                               int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                               const int32_t* d_path, int n_acc, cudaStream_t s) {
  if (n_acc <= 0) return;
  kv_compact_tree_i8_kernel<<<1, 128, 0, s>>>(
      d_k_i8, d_k_sc, d_v_i8, d_v_sc, n_kv, hd, pos0, kv_cap, k_eq_v, d_path, n_acc);
}

__global__ void kv_compact_tree_fp16_kernel(__half* __restrict__ k_cache,
                                            __half* __restrict__ v_cache,
                                            int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                                            const int32_t* __restrict__ path, int n_acc) {
  if (blockIdx.x != 0) return;
  for (int d = 1; d <= n_acc; ++d) {
    const int src_rel = path[d];
    if (src_rel == d) continue;
    const int src_slot = (pos0 + src_rel) % kv_cap;
    const int dst_slot = (pos0 + d) % kv_cap;
    const int n_u4 = (hd * static_cast<int>(sizeof(__half))) >> 4;
    for (int h = 0; h < n_kv; ++h) {
      const size_t si = static_cast<size_t>(src_slot) * n_kv + h;
      const size_t di = static_cast<size_t>(dst_slot) * n_kv + h;
      const uint4* vs = reinterpret_cast<const uint4*>(v_cache + si * hd);
      uint4* vd = reinterpret_cast<uint4*>(v_cache + di * hd);
      for (int i = threadIdx.x; i < n_u4; i += blockDim.x) vd[i] = vs[i];
      if (!k_eq_v && k_cache) {
        const uint4* ks = reinterpret_cast<const uint4*>(k_cache + si * hd);
        uint4* kd = reinterpret_cast<uint4*>(k_cache + di * hd);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) kd[i] = ks[i];
      }
    }
    __syncthreads();
  }
}

void launch_kv_compact_tree_fp16(__half* d_k_cache, __half* d_v_cache,
                                 int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
                                 const int32_t* d_path, int n_acc, cudaStream_t s) {
  if (n_acc <= 0) return;
  kv_compact_tree_fp16_kernel<<<1, 128, 0, s>>>(
      d_k_cache, d_v_cache, n_kv, hd, pos0, kv_cap, k_eq_v, d_path, n_acc);
}

int gqa_attn_i8_num_splits(int R, int kv_end0, int window, bool is_global, bool has_split_buf, bool is_tree) {
  if (!has_split_buf || R > spec::kMaxVerifyRows) return 1;
  const int n_tok = (is_global || window <= 0) ? (kv_end0 + R) : std::min(kv_end0 + R, window);
  if (is_global && !is_tree) {
    if (n_tok >= 2048)               return (R <= 2) ? 32 : ((R <= 6) ? 16 : 8);
    if (n_tok >= 1024)               return (R <= 6) ? 16 : 8;
    if (n_tok >= 256)                return (R <= 2) ? 16 : ((R <= 6) ? 8 : 4);
    if (n_tok >= 64 && R <= 2)       return 4;
    return 1;
  }
  if (is_global) {
    if (n_tok >= 2048)               return (R <= 2) ? 16 : ((R <= 4) ? 8 : 4);
    if (n_tok >= 512)                return (R <= 2) ? 8  : ((R <= 6) ? 4 : 2);
    if (n_tok >= 256 && R == 1)      return 4;
    return 1;
  }
  if (n_tok >= 512 && R <= 2)        return 4;
  if (n_tok >= 512 && R <= 6)        return 2;
  return 1;
}

void launch_gqa_attn_i8(const float* d_q,
                        const int8_t* d_k_i8, const __half* d_k_sc,
                        const int8_t* d_v_i8, const __half* d_v_sc,
                        const float* d_k_norm,
                        int R, int n_q, int n_kv, int hd, int kv_end0, int kv_cap, int window, bool k_eq_v,
                        float* d_out, float* d_split_buf, cudaStream_t s,
                        const int32_t* d_kv_end,
                        int bidir_start, int bidir_end,
                        bool kv_end_fixed,
                        const int32_t* d_tree_pos,
                        const uint16_t* d_tree_mask,
                        int tree_R,
                        int forced_splits) {
  if (!g_rope_tables_ready) init_rope_tables();
  // Phase 4E: Ampere sm_86 FP16 Tensor Core FlashAttention-2 for causal prefill (R >= 16)!
  if (R >= 16 && d_kv_end == nullptr && bidir_end <= bidir_start && !kv_end_fixed && d_tree_mask == nullptr) {
    if (k_eq_v && hd == 512 && n_q == 16 && n_kv == 2) {
      const dim3 grid(n_kv, (R + 3) / 4);
      gqa_prefill_glob_keqv_tc_kernel<<<grid, 256, 0, s>>>(
          d_q, d_v_i8, d_v_sc, d_k_norm, R, n_q, n_kv, kv_end0, kv_cap, d_out);
      return;
    }
    if (!k_eq_v && hd == 256 && n_q == 16 && n_kv == 8) {
      const dim3 grid(n_kv, (R + 7) / 8);
      gqa_prefill_swa_tc_kernel<<<grid, 128, 0, s>>>(
          d_q, d_k_i8, d_k_sc, d_v_i8, d_v_sc, R, n_q, n_kv, kv_end0, kv_cap, window, d_out);
      return;
    }
  }
  // Fast KV-head-shared GQA-8 Split-K path for Global k_eq_v (n_q=16, n_kv=2, hd=512):
  // Cuts Global KV DRAM reads and RoPE trig ops by 8x (and aligns R verify rows in L2 cache!).
  if (k_eq_v && n_q == 16 && n_kv == 2 && hd == 512 && d_tree_mask == nullptr) {
    int n_splits = 1;
    const int max_sp_for_r = (R <= 8) ? kAttnMaxSplits : 16;
    if (d_split_buf != nullptr && R <= spec::kMaxVerifyRows) {
      if (forced_splits > 0) {
        n_splits = std::min(forced_splits, max_sp_for_r);
      } else if (d_kv_end != nullptr) {
        n_splits = (R <= 2) ? 24 : ((R <= 6) ? 16 : 8);
      } else {
        n_splits = std::min(gqa_attn_i8_num_splits(R, kv_end0, window, true, true, false), max_sp_for_r);
      }
    }
    const dim3 grid_g8(R, n_kv, n_splits);
    gqa_attn_i8_glob_keqv_gqa8_kernel<<<grid_g8, 256, 0, s>>>(
        d_q, d_v_i8, d_v_sc, d_k_norm, n_q, n_kv, kv_end0, kv_cap, n_splits, d_kv_end,
        bidir_start, bidir_end, kv_end_fixed, d_out, d_split_buf);
    if (n_splits > 1) {
      gqa_split_merge_kernel<<<dim3(n_q, R), 128, 0, s>>>(d_split_buf, n_q, hd, n_splits, d_out);
    }
    return;
  }

  // Phase 17: KV-head-shared SWA GQA-2 path (n_q=16, n_kv=8, hd=256) cuts SWA K+V DRAM reads by 2x
  // once SWA reaches >= 512 tokens (below 512, 16 Q-head blocks saturate 46 SMs better!).
  const int swa_ntok_est = (window > 0) ? std::min(kv_end0 + R, window) : (kv_end0 + R);
  if (!k_eq_v && n_q == 16 && n_kv == 8 && hd == 256 && d_tree_mask == nullptr &&
      (swa_ntok_est >= 512 || (d_kv_end != nullptr && forced_splits >= 2))) {
    int n_splits = 1;
    const int max_sp_for_r = (R <= 8) ? kAttnMaxSplits : 16;
    if (d_split_buf != nullptr && R <= spec::kMaxVerifyRows) {
      if (forced_splits > 0) {
        n_splits = std::min(forced_splits, max_sp_for_r);
      } else if (d_kv_end == nullptr) {
        n_splits = std::min(gqa_attn_i8_num_splits(R, kv_end0, window, false, true, false), max_sp_for_r);
      }
    }
    const dim3 grid_s2(n_kv, R, n_splits);
    gqa_attn_i8_swa_gqa2_kernel<<<grid_s2, 128, 0, s>>>(
        d_q, d_k_i8, d_k_sc, d_v_i8, d_v_sc, n_q, n_kv, kv_end0, kv_cap, window, n_splits,
        d_kv_end, bidir_start, bidir_end, kv_end_fixed, d_out, d_split_buf);
    if (n_splits > 1) {
      gqa_split_merge_kernel<<<dim3(n_q, R), 128, 0, s>>>(d_split_buf, n_q, hd, n_splits, d_out);
    }
    return;
  }

  int n_splits = 1;
  const int max_sp_for_r = (R <= 8) ? kAttnMaxSplits : 16;
  if (d_split_buf != nullptr && R <= spec::kMaxVerifyRows) {
    if (forced_splits > 0) {
      n_splits = std::min(forced_splits, max_sp_for_r);
    } else if (d_kv_end != nullptr) {
      if (k_eq_v) n_splits = (R <= 2) ? 8 : 4;
    } else {
      n_splits = std::min(gqa_attn_i8_num_splits(R, kv_end0, window, k_eq_v, true, d_tree_mask != nullptr), max_sp_for_r);
    }
  }
  const dim3 grid(n_q, R, n_splits);
  if (k_eq_v) {
    gqa_attn_i8_glob_keqv_kernel<<<grid, 128, 0, s>>>(
        d_q, d_v_i8, d_v_sc, d_k_norm, n_q, n_kv, kv_end0, kv_cap, n_splits, d_kv_end,
        bidir_start, bidir_end, kv_end_fixed, d_tree_pos, d_tree_mask, tree_R, d_out, d_split_buf);
  } else {
    gqa_attn_i8_swa_kernel<<<grid, 128, 0, s>>>(
        d_q, d_k_i8, d_k_sc, d_v_i8, d_v_sc, n_q, n_kv, kv_end0, kv_cap, window, n_splits, d_kv_end,
        bidir_start, bidir_end, kv_end_fixed, d_tree_pos, d_tree_mask, tree_R, d_out, d_split_buf);
  }
  if (n_splits > 1) {
    gqa_split_merge_kernel<<<dim3(n_q, R), 128, 0, s>>>(d_split_buf, n_q, hd, n_splits, d_out);
  }
}

void launch_q_norm_rope_only(const float* d_q_raw, const float* d_q_norm,
                             int n_q, int hd, int rot_pairs, float eps, int pos,
                             float* d_q_out, cudaStream_t s,
                             const int32_t* d_pos, int R) {
  if (!g_rope_tables_ready) init_rope_tables();
  q_norm_rope_only_kernel<128><<<dim3(n_q, R), 128, static_cast<size_t>(hd) * sizeof(float), s>>>(
      d_q_raw, d_q_norm, hd, rot_pairs, eps, pos, d_pos, d_q_out);
}

void launch_router_topk_gemma4(const float* d_attn_out, const uint16_t* d_router_proj_bf16,
                               const float* d_router_scale, const float* d_per_expert_scale,
                               int hidden, int n_experts, int top_k, float eps,
                               int32_t* d_top_ids, float* d_top_w,
                               float* d_tmp, float* d_logits, cudaStream_t s) {
  router_prep_kernel<<<1, 256, 0, s>>>(d_attn_out, d_router_scale, hidden, eps, d_tmp);
  const int blocks = (n_experts + 3) / 4;
  router_logits_mb_kernel<<<blocks, 128, 0, s>>>(d_tmp, d_router_proj_bf16, hidden, n_experts, d_logits);
  router_topk_select_kernel<<<1, 32, 0, s>>>(d_logits, d_per_expert_scale, n_experts, top_k, d_top_ids, d_top_w);
}

void launch_ffn_combine_scalar(float* d_x, const float* d_mlp, const float* d_moe,
                               const float* d_n1, const float* d_n2, const float* d_n_post,
                               float layer_scalar, int width, float eps, cudaStream_t s) {
  const size_t smem = static_cast<size_t>(width) * sizeof(float);
  ffn_combine_scalar_kernel<<<1, 256, smem, s>>>(
      d_x, d_mlp, d_moe, d_n1, d_n2, d_n_post, layer_scalar, width, eps);
}

void launch_plain8_lm_head_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                  int V, int K,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float softcap,
                                  float* d_blk_val, int32_t* d_blk_idx,
                                  float* d_out_val, int32_t* d_out_idx,
                                  cudaStream_t s) {
  (void)plain8_lm_argmax_s1_kernel;
  constexpr int nblk = 276;  // 6 * 46 SMs on RTX 3070
  plain8_lm_argmax_s1_intsum_kernel<<<nblk, 256, 0, s>>>(
      d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_blk_val, d_blk_idx);
  argmax_s2_kernel<<<1, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
}

void launch_plain8_lm_head_f32_argmax(const uint8_t* d_u8, const uint16_t* d_s_row,
                                      int V, int K,
                                      const float* d_x_rot,
                                      float softcap,
                                      float* d_blk_val, int32_t* d_blk_idx,
                                      float* d_out_val, int32_t* d_out_idx,
                                      cudaStream_t s) {
  constexpr int nblk = 276;
  plain8_lm_f32_argmax_s1_kernel<<<nblk, 256, 0, s>>>(
      d_u8, d_s_row, V, K, d_x_rot, softcap, d_blk_val, d_blk_idx);
  argmax_s2_kernel<<<1, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
}

void launch_plain8_lm_head_f32_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                      int V, int K,
                                      const float* d_x_rot,
                                      float softcap, float* d_logits_out, cudaStream_t s) {
  const int blocks = (V + 7) / 8;
  plain8_lm_logits_f32_softcap_kernel<<<blocks, 256, 0, s>>>(
      d_u8, d_s_row, V, K, d_x_rot, softcap, d_logits_out);
}

void launch_plain8_lm_head_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                  int V, int K,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float softcap, float* d_logits_out, cudaStream_t s) {
  const int blocks = (V + 7) / 8;
  plain8_lm_logits_softcap_kernel<<<blocks, 256, 0, s>>>(
      d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out);
}

void launch_plain8_lm_head_batch_logits(const uint8_t* d_u8, const uint16_t* d_s_row,
                                        int V, int K, int R,
                                        const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                        float softcap, float* d_logits_out, cudaStream_t s) {
  if (R <= 1) {
    launch_plain8_lm_head_logits(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out, s);
    return;
  }
  constexpr int nblk = 276;
  switch (R) {
    case 2: plain8_lm_batch_logits_kernel<2><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 3: plain8_lm_batch_logits_kernel<3><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 4: plain8_lm_batch_logits_kernel<4><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 5: plain8_lm_batch_logits_kernel<5><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 6: plain8_lm_batch_logits_kernel<6><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 7: plain8_lm_batch_logits_kernel<7><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 8: plain8_lm_batch_logits_kernel<8><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 9: plain8_lm_batch_logits_kernel<9><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 10: plain8_lm_batch_logits_kernel<10><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 11: plain8_lm_batch_logits_kernel<11><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 12: plain8_lm_batch_logits_kernel<12><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 13: plain8_lm_batch_logits_kernel<13><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 14: plain8_lm_batch_logits_kernel<14><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    case 15: plain8_lm_batch_logits_kernel<15><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
    default: plain8_lm_batch_logits_kernel<16><<<nblk, 256, 0, s>>>(d_u8, d_s_row, V, K, d_x_i8, d_x_scale, d_x_sum, softcap, d_logits_out); break;
  }
}

// Phase 10: Single-warp (32T) INT8 -> FP16 V + __half2 __sincosf RoPE K_rot strip conversion (zero __syncthreads!)
__global__ void prep_glob_keqv_fp16_strip_kernel(const int8_t* __restrict__ v_i8,
                                                 const __half* __restrict__ v_sc,
                                                 const float* __restrict__ k_norm,
                                                 int tile_off, int tile_len,
                                                 int n_kv, int kv_cap,
                                                 __half* __restrict__ v_fp16,
                                                 __half* __restrict__ kr_fp16) {
  const int local_t = blockIdx.x;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int lt = tile_off + local_t;
  const int slot = lt % kv_cap;
  const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
  const float vsc = __half2float(__ldg(v_sc + hidx));
  __half* vdst = v_fp16 + (static_cast<size_t>(kvh) * tile_len + local_t) * 512;
  const uint4 vw = __ldg(reinterpret_cast<const uint4*>(v_i8 + hidx * 512) + tid);
  __half tmp[16];
  tmp[ 0] = __float2half_rn(unpack_s8(vw.x, 0) * vsc);
  tmp[ 1] = __float2half_rn(unpack_s8(vw.x, 1) * vsc);
  tmp[ 2] = __float2half_rn(unpack_s8(vw.x, 2) * vsc);
  tmp[ 3] = __float2half_rn(unpack_s8(vw.x, 3) * vsc);
  tmp[ 4] = __float2half_rn(unpack_s8(vw.y, 0) * vsc);
  tmp[ 5] = __float2half_rn(unpack_s8(vw.y, 1) * vsc);
  tmp[ 6] = __float2half_rn(unpack_s8(vw.y, 2) * vsc);
  tmp[ 7] = __float2half_rn(unpack_s8(vw.y, 3) * vsc);
  tmp[ 8] = __float2half_rn(unpack_s8(vw.z, 0) * vsc);
  tmp[ 9] = __float2half_rn(unpack_s8(vw.z, 1) * vsc);
  tmp[10] = __float2half_rn(unpack_s8(vw.z, 2) * vsc);
  tmp[11] = __float2half_rn(unpack_s8(vw.z, 3) * vsc);
  tmp[12] = __float2half_rn(unpack_s8(vw.w, 0) * vsc);
  tmp[13] = __float2half_rn(unpack_s8(vw.w, 1) * vsc);
  tmp[14] = __float2half_rn(unpack_s8(vw.w, 2) * vsc);
  tmp[15] = __float2half_rn(unpack_s8(vw.w, 3) * vsc);
  *reinterpret_cast<uint4*>(vdst + tid * 16) = *reinterpret_cast<const uint4*>(tmp);
  *reinterpret_cast<uint4*>(vdst + tid * 16 + 8) = *reinterpret_cast<const uint4*>(tmp + 8);
  __syncwarp();
  const int p0 = tid * 2;
  const int p1 = p0 + 1;
  float si0, co0, si1, co1;
  __sincosf(static_cast<float>(lt) * c_inv_freq_glob[p0], &si0, &co0);
  __sincosf(static_cast<float>(lt) * c_inv_freq_glob[p1], &si1, &co1);
  const float a0 = __half2float(vdst[p0]) * k_norm[p0];
  const float b0 = __half2float(vdst[p0 + 256]) * k_norm[p0 + 256];
  const float a1 = __half2float(vdst[p1]) * k_norm[p1];
  const float b1 = __half2float(vdst[p1 + 256]) * k_norm[p1 + 256];
  __half* kdst = kr_fp16 + (static_cast<size_t>(kvh) * tile_len + local_t) * 128;
  *reinterpret_cast<uint32_t*>(kdst + p0) =
      pack_h2(__float2half_rn(a0 * co0 - b0 * si0), __float2half_rn(a1 * co1 - b1 * si1));
  *reinterpret_cast<uint32_t*>(kdst + p0 + 64) =
      pack_h2(__float2half_rn(b0 * co0 + a0 * si0), __float2half_rn(b1 * co1 + a1 * si1));
}

// Phase 5: 2-blocks/SM Br=2, kBc=16 FP16 Tensor Core Global FlashAttention-2 reading pre-converted strip!
// (127 regs, 0 spills, 29,632 B SMEM -> 3.95x faster than on-the-fly INT8+sincos loop!)
__global__ void gqa_prefill_glob_keqv_fp16_tile_kernel(const float* __restrict__ q,
                                                       const __half* __restrict__ v_fp16,
                                                       const __half* __restrict__ kr_fp16,
                                                       const float* __restrict__ k_norm,
                                                       int R, int n_q, int n_kv,
                                                       int kv_end0, int tile_off, int tile_len,
                                                       bool is_first, bool is_last,
                                                       float* __restrict__ d_m,
                                                       float* __restrict__ d_l,
                                                       float* __restrict__ out) {
  constexpr int kWarps = 8;
  constexpr int kHd = 512;
  constexpr int kPad = 8;
  constexpr int kBc = 16;

  __shared__ __half sm_v[kBc][kHd + kPad];  // 16,640 B
  __shared__ __half sm_kr[kBc][128];        //  4,096 B
  __shared__ float sm_s[kWarps][16][16];    //  8,192 B
  __shared__ __half sm_p[16][16];           //    512 B
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];

  const int kvh = blockIdx.x;
  const int row0 = blockIdx.y * 2;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int d_base = wid * 64;
  const bool is_rot = (wid == 0 || wid == 4);

  const int row_max = min(R - 1, row0 + 1);
  const int kv_end_max = kv_end0 + row_max;
  const int valid_len = min(tile_len, kv_end_max - tile_off + 1);

  if (valid_len <= 0) {
    if (is_last) {
      if (tid < 16) {
        const int r = row0 + (tid >> 3);
        const int qh = kvh * 8 + (tid & 7);
        sm_l[tid] = (r < R) ? d_l[static_cast<size_t>(r) * n_q + qh] : 0.0f;
      }
      __syncthreads();
      for (int mr = 0; mr < 16; ++mr) {
        const int r = row0 + (mr >> 3);
        if (r >= R) continue;
        const int qh = kvh * 8 + (mr & 7);
        const float inv_l = (sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f;
        float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base;
        if (lane < 32) {
          op[lane * 2] *= inv_l;
          op[lane * 2 + 1] *= inv_l;
        }
      }
    }
    return;
  }

  float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
  if (is_first) {
    if (tid < 16) {
      sm_m[tid] = -FLT_MAX;
      sm_l[tid] = 0.0f;
      sm_alpha[tid] = 0.0f;
    }
  } else {
    if (tid < 16) {
      const int r = row0 + (tid >> 3);
      const int qh = kvh * 8 + (tid & 7);
      if (r < R) {
        const size_t midx = static_cast<size_t>(r) * n_q + qh;
        sm_m[tid] = d_m[midx];
        sm_l[tid] = d_l[midx];
      } else {
        sm_m[tid] = -FLT_MAX;
        sm_l[tid] = 0.0f;
      }
      sm_alpha[tid] = 0.0f;
    }
    auto ld_row = [&](int mr, int nt, float& v0, float& v1) {
      const int r = row0 + (mr >> 3);
      if (r >= R) { v0 = v1 = 0.0f; return; }
      const int qh = kvh * 8 + (mr & 7);
      const float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
      v0 = op[0];
      v1 = op[1];
    };
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      ld_row(g,     nt, o0[nt], o1[nt]);
      ld_row(g + 8, nt, o2[nt], o3[nt]);
    }
  }

  uint32_t q0[4], q1[4], q2[4], q3[4];
  auto lq = [&](int m, int d_off) -> uint32_t {
    const int r = row0 + (m >> 3);
    if (r >= R) return 0u;
    const float* qr = q + (static_cast<size_t>(r) * n_q + kvh * 8 + (m & 7)) * kHd + d_off;
    float a = qr[0], b = qr[1];
    if (!is_rot) {
      a *= k_norm[d_off];
      b *= k_norm[d_off + 1];
    }
    return pack_h2(__float2half_rn(a), __float2half_rn(b));
  };
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int d0 = d_base + ks * 16 + t * 2;
    q0[ks] = lq(g,     d0);
    q1[ks] = lq(g + 8, d0);
    q2[ks] = lq(g,     d0 + 8);
    q3[ks] = lq(g + 8, d0 + 8);
  }
  __syncthreads();

  const __half* vh_base = v_fp16 + static_cast<size_t>(kvh) * tile_len * kHd;
  const __half* kh_base = kr_fp16 + static_cast<size_t>(kvh) * tile_len * 128;

  for (int tb = 0; tb < valid_len; tb += kBc) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tk = pass * 8 + wid;
      const int lt = tb + tk;
      const bool ok = (lt < valid_len);
      uint4 v0 = ok ? __ldg(reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(lt) * kHd) + lane * 2) : make_uint4(0, 0, 0, 0);
      uint4 v1 = ok ? __ldg(reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(lt) * kHd) + lane * 2 + 1) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16]) = v0;
      *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16 + 8]) = v1;
    }
    {
      const int tk = tid >> 4;
      const int c = tid & 15;
      const int lt = tb + tk;
      *reinterpret_cast<uint4*>(&sm_kr[tk][c * 8]) =
          (lt < valid_len) ? __ldg(reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(lt) * 128) + c)
                           : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float s0[2] = {}, s1[2] = {}, s2[2] = {}, s3[2] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int dl = ks * 16 + t * 2;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int kr = nt * 8 + g;
        const uint32_t b0 = (wid == 0) ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][dl])
                          : (wid == 4) ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][64 + dl])
                                       : *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + dl]);
        const uint32_t b1 = (wid == 0) ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][dl + 8])
                          : (wid == 4) ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][64 + dl + 8])
                                       : *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + dl + 8]);
        mma_m16n8k16_f16(s0[nt], s1[nt], s2[nt], s3[nt], q0[ks], q1[ks], q2[ks], q3[ks], b0, b1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      sm_s[wid][g][nt * 8 + t * 2] = s0[nt];
      sm_s[wid][g][nt * 8 + t * 2 + 1] = s1[nt];
      sm_s[wid][g + 8][nt * 8 + t * 2] = s2[nt];
      sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
    }
    __syncthreads();

    {
      const int mr = tid >> 4;
      const int c = tid & 15;
      const int r = row0 + (mr >> 3);
      const int lt_abs = tile_off + tb + c;
      float s = -FLT_MAX;
      if (r < R && (tb + c) < valid_len && lt_abs <= kv_end0 + r) {
        s = sm_s[0][mr][c] + sm_s[1][mr][c] + sm_s[2][mr][c] + sm_s[3][mr][c] +
            sm_s[4][mr][c] + sm_s[5][mr][c] + sm_s[6][mr][c] + sm_s[7][mr][c];
      }
      float rmax = s;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
      const float m_old = sm_m[mr];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
      const float p = (s == -FLT_MAX) ? 0.0f : __expf(s - m_new);
      float psum = p;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off, 16);
      if (c == 0) {
        sm_m[mr] = m_new;
        sm_l[mr] = sm_l[mr] * alpha + psum;
        sm_alpha[mr] = alpha;
      }
      sm_p[mr][c] = __float2half_rn(p);
    }
    __syncthreads();

    const float al0 = sm_alpha[g];
    const float al1 = sm_alpha[g + 8];
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2]);
    const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2 + 8]);
    const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2 + 8]);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o0[nt] *= al0; o1[nt] *= al0;
      o2[nt] *= al1; o3[nt] *= al1;
      const int col = d_base + nt * 8 + g;
      mma_m16n8k16_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0, pa1, pa2, pa3,
                       pack_h2(sm_v[t * 2][col], sm_v[t * 2 + 1][col]),
                       pack_h2(sm_v[t * 2 + 8][col], sm_v[t * 2 + 9][col]));
    }
    __syncthreads();
  }

  if (!is_last && tid < 16) {
    const int r = row0 + (tid >> 3);
    if (r < R) {
      const size_t midx = static_cast<size_t>(r) * n_q + kvh * 8 + (tid & 7);
      d_m[midx] = sm_m[tid];
      d_l[midx] = sm_l[tid];
    }
  }
  auto st_row = [&](int mr, int nt, float v0, float v1) {
    const int r = row0 + (mr >> 3);
    if (r >= R) return;
    const int qh = kvh * 8 + (mr & 7);
    const float sc = is_last ? ((sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f) : 1.0f;
    float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
    op[0] = v0 * sc;
    op[1] = v1 * sc;
  };
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    st_row(g,     nt, o0[nt], o1[nt]);
    st_row(g + 8, nt, o2[nt], o3[nt]);
  }
}

// Phase 10: Br=4 (M=32, 2.0x V/K_rot reuse, 2 blocks/SM!) FP16 Tensor Core Global FlashAttention-2
// 8 warps (256T, __launch_bounds__(256, 2)), 64 dims/warp, 38.5 KB SMEM -> 2 blocks/SM on sm_86.
__launch_bounds__(256, 2)
__global__ void gqa_prefill_glob_keqv_fp16_br4_kernel(const float* __restrict__ q,
                                                      const __half* __restrict__ v_fp16,
                                                      const __half* __restrict__ kr_fp16,
                                                      const float* __restrict__ k_norm,
                                                      int R, int n_q, int n_kv,
                                                      int kv_end0, int tile_off, int tile_len,
                                                      bool is_first, bool is_last,
                                                      float* __restrict__ d_m,
                                                      float* __restrict__ d_l,
                                                      float* __restrict__ out) {
  constexpr int kWarps = 8;
  constexpr int kHd = 512;
  constexpr int kPad = 8;
  constexpr int kBc = 16;
  constexpr int kBr = 4;
  constexpr int kM = 32;   // 4 query rows * 8 query heads/kv_head
  constexpr int kMT = 2;   // 32 / 16

  __shared__ __half sm_v[kBc][kHd + kPad];   // 16,640 B
  __shared__ __half sm_kr[kBc][128];         //  4,096 B
  __shared__ float sm_s[kWarps][kM][kBc];    // 16,384 B
  __shared__ __half sm_p[kM][kBc];           //  1,024 B
  __shared__ float sm_m[kM];                 //    128 B
  __shared__ float sm_l[kM];                 //    128 B
  __shared__ float sm_alpha[kM];             //    128 B

  const int kvh = blockIdx.x;
  const int row0 = blockIdx.y * kBr;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int d_base = wid * 64;
  const bool is_rot = (wid == 0 || wid == 4);
  const int kr_base = (wid == 0) ? 0 : 64;

  const int row_max = min(R - 1, row0 + kBr - 1);
  const int kv_end_max = kv_end0 + row_max;
  const int valid_len = min(tile_len, kv_end_max - tile_off + 1);

  if (valid_len <= 0) {
    if (is_last) {
      if (tid < kM) {
        const int r = row0 + (tid >> 3);
        const int qh = kvh * 8 + (tid & 7);
        sm_l[tid] = (r < R) ? d_l[static_cast<size_t>(r) * n_q + qh] : 0.0f;
      }
      __syncthreads();
      for (int mr = 0; mr < kM; ++mr) {
        const int r = row0 + (mr >> 3);
        if (r >= R) continue;
        const int qh = kvh * 8 + (mr & 7);
        const float inv_l = (sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f;
        float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base;
        op[lane * 2] *= inv_l;
        op[lane * 2 + 1] *= inv_l;
      }
    }
    return;
  }

  float o0[kMT][8], o1[kMT][8], o2[kMT][8], o3[kMT][8];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o0[mt][nt] = o1[mt][nt] = o2[mt][nt] = o3[mt][nt] = 0.0f;
    }
  }
  if (is_first) {
    if (tid < kM) { sm_m[tid] = -FLT_MAX; sm_l[tid] = 0.0f; sm_alpha[tid] = 0.0f; }
  } else {
    if (tid < kM) {
      const int r = row0 + (tid >> 3);
      const int qh = kvh * 8 + (tid & 7);
      if (r < R) {
        const size_t midx = static_cast<size_t>(r) * n_q + qh;
        sm_m[tid] = d_m[midx];
        sm_l[tid] = d_l[midx];
      } else {
        sm_m[tid] = -FLT_MAX;
        sm_l[tid] = 0.0f;
      }
      sm_alpha[tid] = 0.0f;
    }
    auto ld_row = [&](int mr, int nt, float& v0, float& v1) {
      const int r = row0 + (mr >> 3);
      if (r >= R) { v0 = v1 = 0.0f; return; }
      const int qh = kvh * 8 + (mr & 7);
      const float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
      v0 = op[0]; v1 = op[1];
    };
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ld_row(mt * 16 + g,     nt, o0[mt][nt], o1[mt][nt]);
        ld_row(mt * 16 + g + 8, nt, o2[mt][nt], o3[mt][nt]);
      }
    }
  }

  uint32_t q0[kMT][4], q1[kMT][4], q2[kMT][4], q3[kMT][4];
  auto lq = [&](int m, int d_off) -> uint32_t {
    const int r = row0 + (m >> 3);
    if (r >= R) return 0u;
    const float* qr = q + (static_cast<size_t>(r) * n_q + kvh * 8 + (m & 7)) * kHd + d_off;
    float a = qr[0], b = qr[1];
    if (!is_rot) { a *= k_norm[d_off]; b *= k_norm[d_off + 1]; }
    return pack_h2(__float2half_rn(a), __float2half_rn(b));
  };
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int d0 = d_base + ks * 16 + t * 2;
      q0[mt][ks] = lq(mt * 16 + g,     d0);
      q1[mt][ks] = lq(mt * 16 + g + 8, d0);
      q2[mt][ks] = lq(mt * 16 + g,     d0 + 8);
      q3[mt][ks] = lq(mt * 16 + g + 8, d0 + 8);
    }
  }
  __syncthreads();

  const __half* vh_base = v_fp16 + static_cast<size_t>(kvh) * tile_len * kHd;
  const __half* kh_base = kr_fp16 + static_cast<size_t>(kvh) * tile_len * 128;

  for (int tb = 0; tb < valid_len; tb += kBc) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int tk = pass * 8 + wid;
      const int lt = tb + tk;
      const bool ok = (lt < valid_len);
      uint4 v0 = ok ? __ldg(reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(lt) * kHd) + lane * 2) : make_uint4(0, 0, 0, 0);
      uint4 v1 = ok ? __ldg(reinterpret_cast<const uint4*>(vh_base + static_cast<size_t>(lt) * kHd) + lane * 2 + 1) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16]) = v0;
      *reinterpret_cast<uint4*>(&sm_v[tk][lane * 16 + 8]) = v1;
    }
    {
      const int tk = tid >> 4;
      const int c = tid & 15;
      const int lt = tb + tk;
      *reinterpret_cast<uint4*>(&sm_kr[tk][c * 8]) =
          (lt < valid_len) ? __ldg(reinterpret_cast<const uint4*>(kh_base + static_cast<size_t>(lt) * 128) + c)
                           : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      float s0[2] = {}, s1[2] = {}, s2[2] = {}, s3[2] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int dl = ks * 16 + t * 2;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int kr = nt * 8 + g;
          const uint32_t b0 = is_rot
              ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][kr_base + dl])
              : *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + dl]);
          const uint32_t b1 = is_rot
              ? *reinterpret_cast<const uint32_t*>(&sm_kr[kr][kr_base + dl + 8])
              : *reinterpret_cast<const uint32_t*>(&sm_v[kr][d_base + dl + 8]);
          mma_m16n8k16_f16(s0[nt], s1[nt], s2[nt], s3[nt],
                           q0[mt][ks], q1[mt][ks], q2[mt][ks], q3[mt][ks], b0, b1);
        }
      }
      const int mb = mt * 16;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        sm_s[wid][mb + g][nt * 8 + t * 2] = s0[nt];
        sm_s[wid][mb + g][nt * 8 + t * 2 + 1] = s1[nt];
        sm_s[wid][mb + g + 8][nt * 8 + t * 2] = s2[nt];
        sm_s[wid][mb + g + 8][nt * 8 + t * 2 + 1] = s3[nt];
      }
    }
    __syncthreads();

    {
      const int c = tid & 15;
      const int lt_abs = tile_off + tb + c;
#pragma unroll
      for (int rp = 0; rp < 2; ++rp) {
        const int mr = (tid >> 4) + rp * 16;
        const int r = row0 + (mr >> 3);
        float s = -FLT_MAX;
        if (r < R && (tb + c) < valid_len && lt_abs <= kv_end0 + r) {
          s = (sm_s[0][mr][c] + sm_s[1][mr][c]) + (sm_s[2][mr][c] + sm_s[3][mr][c]) +
              (sm_s[4][mr][c] + sm_s[5][mr][c]) + (sm_s[6][mr][c] + sm_s[7][mr][c]);
        }
        float rmax = s;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
        const float m_old = sm_m[mr];
        const float m_new = fmaxf(m_old, rmax);
        const float alpha = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
        const float p = (s == -FLT_MAX) ? 0.0f : __expf(s - m_new);
        float psum = p;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off, 16);
        if (c == 0) {
          sm_m[mr] = m_new;
          sm_l[mr] = sm_l[mr] * alpha + psum;
          sm_alpha[mr] = alpha;
        }
        sm_p[mr][c] = __float2half_rn(p);
      }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = d_base + nt * 8 + g;
      const uint32_t vb0 = pack_h2(sm_v[t * 2][col], sm_v[t * 2 + 1][col]);
      const uint32_t vb1 = pack_h2(sm_v[t * 2 + 8][col], sm_v[t * 2 + 9][col]);
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        const int mb = mt * 16;
        const float al0 = sm_alpha[mb + g];
        const float al1 = sm_alpha[mb + g + 8];
        o0[mt][nt] *= al0; o1[mt][nt] *= al0;
        o2[mt][nt] *= al1; o3[mt][nt] *= al1;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[mb + g][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[mb + g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[mb + g][t * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[mb + g + 8][t * 2 + 8]);
        mma_m16n8k16_f16(o0[mt][nt], o1[mt][nt], o2[mt][nt], o3[mt][nt], pa0, pa1, pa2, pa3, vb0, vb1);
      }
    }
    __syncthreads();
  }

  if (!is_last && tid < kM) {
    const int r = row0 + (tid >> 3);
    if (r < R) {
      const size_t midx = static_cast<size_t>(r) * n_q + kvh * 8 + (tid & 7);
      d_m[midx] = sm_m[tid];
      d_l[midx] = sm_l[tid];
    }
  }
  auto st_row = [&](int mr, int nt, float v0, float v1) {
    const int r = row0 + (mr >> 3);
    if (r >= R) return;
    const int qh = kvh * 8 + (mr & 7);
    const float sc = is_last ? ((sm_l[mr] > 0.0f) ? (1.0f / sm_l[mr]) : 0.0f) : 1.0f;
    float* op = out + (static_cast<size_t>(r) * n_q + qh) * kHd + d_base + nt * 8 + t * 2;
    op[0] = v0 * sc; op[1] = v1 * sc;
  };
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      st_row(mt * 16 + g,     nt, o0[mt][nt], o1[mt][nt]);
      st_row(mt * 16 + g + 8, nt, o2[mt][nt], o3[mt][nt]);
    }
  }
}

void launch_gqa_prefill_glob_keqv_tiled(const float* d_q,
                                        const int8_t* d_v_i8, const __half* d_v_sc,
                                        const float* d_k_norm,
                                        int R, int n_q, int n_kv, int kv_end0, int kv_cap,
                                        __half* d_v_fp16, __half* d_kr_fp16,
                                        float* d_m, float* d_l, int tile_cap,
                                        float* d_out, cudaStream_t s,
                                        const uint8_t* d_v_tq4) {
  if (!g_rope_tables_ready) init_rope_tables();
  const int n_tok_max = kv_end0 + R;
  const bool use_br4 = (R >= 256);
  const dim3 grid_attn(n_kv, use_br4 ? ((R + 3) / 4) : ((R + 1) / 2));
  for (int off = 0; off < n_tok_max; off += tile_cap) {
    const int tlen = (off + tile_cap < n_tok_max) ? tile_cap : (n_tok_max - off);
    const bool is_first = (off == 0);
    const bool is_last = (off + tlen >= n_tok_max);
    if (d_v_tq4 != nullptr) {
      tq::launch_prep_glob_keqv_fp16_strip_tq4(
          d_v_tq4, d_v_sc, d_k_norm, off, tlen, n_kv, kv_cap, d_v_fp16, d_kr_fp16, s);
    } else {
      prep_glob_keqv_fp16_strip_kernel<<<dim3(tlen, n_kv), 32, 0, s>>>(
          d_v_i8, d_v_sc, d_k_norm, off, tlen, n_kv, kv_cap, d_v_fp16, d_kr_fp16);
    }
    if (use_br4) {
      gqa_prefill_glob_keqv_fp16_br4_kernel<<<grid_attn, 256, 0, s>>>(
          d_q, d_v_fp16, d_kr_fp16, d_k_norm, R, n_q, n_kv, kv_end0, off, tlen,
          is_first, is_last, d_m, d_l, d_out);
    } else {
      gqa_prefill_glob_keqv_fp16_tile_kernel<<<grid_attn, 256, 0, s>>>(
          d_q, d_v_fp16, d_kr_fp16, d_k_norm, R, n_q, n_kv, kv_end0, off, tlen,
          is_first, is_last, d_m, d_l, d_out);
    }
  }
}

// ============================================================================
// Phase 8: Mid-Riser Rotated-Q4 (Q4_0_MR, 4.50 bpw, block=32) LM Head Kernels
// ============================================================================

__device__ __forceinline__ int dp4a_s8_s8_ops(uint32_t a, uint32_t b, int acc) {
  asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(a), "r"(b));
  return acc;
}
__device__ __forceinline__ uint32_t unpack_q4_lo_s8_ops(uint32_t pk) {
  return (((pk << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u;
}
__device__ __forceinline__ uint32_t unpack_q4_hi_s8_ops(uint32_t pk) {
  return (((pk >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u;
}

__global__ void q4_lm_argmax_s1_kernel(const uint8_t* __restrict__ qs,
                                       const uint16_t* __restrict__ sc,
                                       int V, int K,
                                       const int8_t* __restrict__ x_i8,
                                       const float* __restrict__ x_scale,
                                       float* __restrict__ blk_val,
                                       int32_t* __restrict__ blk_idx) {
  constexpr int kWarps = 8;
  __shared__ uint4 sm_x[256];  // up to K=4096 bytes cached in SMEM (256 * 16 = 4096 B)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nblk = K >> 5;
  const int n_x4 = K >> 4;
  const bool use_smem = (n_x4 <= 256);
  if (use_smem) {
    const uint4* xg = reinterpret_cast<const uint4*>(x_i8);
    if (tid < n_x4) sm_x[tid] = __ldg(xg + tid);
    __syncthreads();
  }
  const float sc_x = *x_scale;
  const uint4* x4 = use_smem ? sm_x : reinterpret_cast<const uint4*>(x_i8);

  float best_v = -FLT_MAX;
  int32_t best_i = -1;

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (nblk << 4));
    const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;
    float acc_f = 0.0f;
#pragma unroll 4
    for (int b = lane; b < nblk; b += 32) {
      const uint4 qv = __ldg(wq_row + b);
      const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
      const uint4 xlo = use_smem ? x4[2 * b] : __ldg(x4 + 2 * b);
      const uint4 xhi = use_smem ? x4[2 * b + 1] : __ldg(x4 + 2 * b + 1);
      int d = 0;
      d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.x), xlo.x, d);
      d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.y), xlo.y, d);
      d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.z), xlo.z, d);
      d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.w), xlo.w, d);
      d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.x), xhi.x, d);
      d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.y), xhi.y, d);
      d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.z), xhi.z, d);
      d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.w), xhi.w, d);
      acc_f = __fmaf_rn(static_cast<float>(d), wd, acc_f);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc_f += __shfl_xor_sync(0xffffffffu, acc_f, o);
    if (lane == 0) {
      const float logit = acc_f * sc_x;
      if (logit > best_v) {
        best_v = logit;
        best_i = r;
      }
    }
  }

  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] >= 0 && (bi < 0 || sm_i[w] < bi))) {
        bv = sm_v[w];
        bi = sm_i[w];
      }
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
  }
}

template <int kR>
__global__ void q4_lm_batch_argmax_s1_kernel(const uint8_t* __restrict__ qs,
                                             const uint16_t* __restrict__ sc,
                                             int V, int K,
                                             const int8_t* __restrict__ x_i8,
                                             const float* __restrict__ x_scale,
                                             float* __restrict__ blk_val,
                                             int32_t* __restrict__ blk_idx) {
  constexpr int kWarps = 8;
  __shared__ float sm_sc[kR];
  __shared__ float sm_bv[kWarps][kR];
  __shared__ int32_t sm_bi[kWarps][kR];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nblk = K >> 5;

  if (tid < kR) sm_sc[tid] = x_scale[tid];
  if (lane < kR) {
    sm_bv[wid][lane] = -FLT_MAX;
    sm_bi[wid][lane] = -1;
  }
  __syncthreads();

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (nblk << 4));
    const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;
    float acc_f[kR];
#pragma unroll
    for (int t = 0; t < kR; ++t) acc_f[t] = 0.0f;

    for (int b = lane; b < nblk; b += 32) {
      const uint4 qv = __ldg(wq_row + b);
      const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
      const uint32_t wl0 = unpack_q4_lo_s8_ops(qv.x);
      const uint32_t wl1 = unpack_q4_lo_s8_ops(qv.y);
      const uint32_t wl2 = unpack_q4_lo_s8_ops(qv.z);
      const uint32_t wl3 = unpack_q4_lo_s8_ops(qv.w);
      const uint32_t wh0 = unpack_q4_hi_s8_ops(qv.x);
      const uint32_t wh1 = unpack_q4_hi_s8_ops(qv.y);
      const uint32_t wh2 = unpack_q4_hi_s8_ops(qv.z);
      const uint32_t wh3 = unpack_q4_hi_s8_ops(qv.w);
#pragma unroll
      for (int t = 0; t < kR; ++t) {
        const uint4* xt = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(t) * K);
        const uint4 xlo = __ldg(xt + 2 * b);
        const uint4 xhi = __ldg(xt + 2 * b + 1);
        int d = 0;
        d = dp4a_s8_s8_ops(wl0, xlo.x, d);
        d = dp4a_s8_s8_ops(wl1, xlo.y, d);
        d = dp4a_s8_s8_ops(wl2, xlo.z, d);
        d = dp4a_s8_s8_ops(wl3, xlo.w, d);
        d = dp4a_s8_s8_ops(wh0, xhi.x, d);
        d = dp4a_s8_s8_ops(wh1, xhi.y, d);
        d = dp4a_s8_s8_ops(wh2, xhi.z, d);
        d = dp4a_s8_s8_ops(wh3, xhi.w, d);
        acc_f[t] = __fmaf_rn(static_cast<float>(d), wd, acc_f[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      float s = acc_f[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) {
        const float logit = s * sm_sc[t];
        if (logit > sm_bv[wid][t]) {
          sm_bv[wid][t] = logit;
          sm_bi[wid][t] = r;
        }
      }
    }
  }
  __syncthreads();

  if (tid < kR) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_bv[w][tid] > bv || (sm_bv[w][tid] == bv && sm_bi[w][tid] >= 0 && (bi < 0 || sm_bi[w][tid] < bi))) {
        bv = sm_bv[w][tid];
        bi = sm_bi[w][tid];
      }
    }
    blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
    blk_idx[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bi;
  }
}

__global__ void q4_lm_logits_softcap_kernel(const uint8_t* __restrict__ qs,
                                            const uint16_t* __restrict__ sc,
                                            int V, int K,
                                            const int8_t* __restrict__ x_i8,
                                            const float* __restrict__ x_scale,
                                            float softcap,
                                            float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= V) return;
  const int nblk = K >> 5;
  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (nblk << 4));
  const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_i8);
  float acc_f = 0.0f;
#pragma unroll 4
  for (int b = lane; b < nblk; b += 32) {
    const uint4 qv = __ldg(wq_row + b);
    const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
    const uint4 xlo = __ldg(x4 + 2 * b);
    const uint4 xhi = __ldg(x4 + 2 * b + 1);
    int d = 0;
    d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.x), xlo.x, d);
    d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.y), xlo.y, d);
    d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.z), xlo.z, d);
    d = dp4a_s8_s8_ops(unpack_q4_lo_s8_ops(qv.w), xlo.w, d);
    d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.x), xhi.x, d);
    d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.y), xhi.y, d);
    d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.z), xhi.z, d);
    d = dp4a_s8_s8_ops(unpack_q4_hi_s8_ops(qv.w), xhi.w, d);
    acc_f = __fmaf_rn(static_cast<float>(d), wd, acc_f);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc_f += __shfl_xor_sync(0xffffffffu, acc_f, o);
  if (lane == 0) {
    float v = acc_f * (*x_scale);
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits_out[r] = v;
  }
}

template <int kR>
__global__ void q4_lm_batch_logits_kernel(const uint8_t* __restrict__ qs,
                                          const uint16_t* __restrict__ sc,
                                          int V, int K,
                                          const int8_t* __restrict__ x_i8,
                                          const float* __restrict__ x_scale,
                                          float softcap,
                                          float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  __shared__ float sm_sc[kR];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nblk = K >> 5;

  if (tid < kR) sm_sc[tid] = x_scale[tid];
  __syncthreads();

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (nblk << 4));
    const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;
    float acc_f[kR];
#pragma unroll
    for (int t = 0; t < kR; ++t) acc_f[t] = 0.0f;

    for (int b = lane; b < nblk; b += 32) {
      const uint4 qv = __ldg(wq_row + b);
      const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
      const uint32_t wl0 = unpack_q4_lo_s8_ops(qv.x);
      const uint32_t wl1 = unpack_q4_lo_s8_ops(qv.y);
      const uint32_t wl2 = unpack_q4_lo_s8_ops(qv.z);
      const uint32_t wl3 = unpack_q4_lo_s8_ops(qv.w);
      const uint32_t wh0 = unpack_q4_hi_s8_ops(qv.x);
      const uint32_t wh1 = unpack_q4_hi_s8_ops(qv.y);
      const uint32_t wh2 = unpack_q4_hi_s8_ops(qv.z);
      const uint32_t wh3 = unpack_q4_hi_s8_ops(qv.w);
#pragma unroll
      for (int t = 0; t < kR; ++t) {
        const uint4* xt = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(t) * K);
        const uint4 xlo = __ldg(xt + 2 * b);
        const uint4 xhi = __ldg(xt + 2 * b + 1);
        int d = 0;
        d = dp4a_s8_s8_ops(wl0, xlo.x, d);
        d = dp4a_s8_s8_ops(wl1, xlo.y, d);
        d = dp4a_s8_s8_ops(wl2, xlo.z, d);
        d = dp4a_s8_s8_ops(wl3, xlo.w, d);
        d = dp4a_s8_s8_ops(wh0, xhi.x, d);
        d = dp4a_s8_s8_ops(wh1, xhi.y, d);
        d = dp4a_s8_s8_ops(wh2, xhi.z, d);
        d = dp4a_s8_s8_ops(wh3, xhi.w, d);
        acc_f[t] = __fmaf_rn(static_cast<float>(d), wd, acc_f[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      float s = acc_f[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) {
        float v = s * sm_sc[t];
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits_out[static_cast<size_t>(t) * V + r] = v;
      }
    }
  }
}

void launch_q4_lm_head_argmax(const uint8_t* d_qs, const uint16_t* d_sc,
                              int V, int K,
                              const int8_t* d_x_i8, const float* d_x_scale,
                              float softcap,
                              float* d_blk_val, int32_t* d_blk_idx,
                              float* d_out_val, int32_t* d_out_idx,
                              cudaStream_t s) {
  constexpr int nblk = 276;
  q4_lm_argmax_s1_kernel<<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx);
  argmax_s2_kernel<<<1, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
}

// Phase 13A: Persistent BM=64, BN=16, BK=64 Ampere sm_86 s8 Tensor Core LM Head for R in 9..16 verify.
// Replaces 128 dp4a ALU instructions / 16 B weight with mma.sync.m16n8k32.s8.s8 Tensor Cores!
template <bool ArgmaxMode>
__global__ void q4_lm_tc_bn16_kernel(const uint8_t* __restrict__ qs,
                                     const uint16_t* __restrict__ sc,
                                     int V, int K, int R,
                                     const int8_t* __restrict__ x_i8,
                                     const float* __restrict__ x_scale,
                                     float softcap,
                                     float* __restrict__ blk_val,
                                     int32_t* __restrict__ blk_idx,
                                     float* __restrict__ logits_out) {
  constexpr int kBN = 16;
  constexpr int kWarps = 4;
  __shared__ uint32_t sm_wq[64][9];    // 2,304 B
  __shared__ uint32_t sm_x[kBN][17];   // 1,088 B
  __shared__ float sm_sc[kBN];
  __shared__ float sm_bv[kWarps][kBN];
  __shared__ int32_t sm_bi[kWarps][kBN];

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int nblk = K >> 5;
  const int half_k = K >> 1;

  if (tid < R) sm_sc[tid] = x_scale[tid];
  if constexpr (ArgmaxMode) {
    if (lane < kBN) {
      sm_bv[wid][lane] = -FLT_MAX;
      sm_bi[wid][lane] = -1;
    }
  }
  __syncthreads();

  float best_v[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
  int32_t best_i[4] = {-1, -1, -1, -1};

  for (int m_blk = blockIdx.x * 64; m_blk < V; m_blk += gridDim.x * 64) {
    const int m0 = m_blk + wid * 16;
    float f0[2] = {}, f1[2] = {}, f2[2] = {}, f3[2] = {};
    for (int kk = 0; kk < K; kk += 64) {
      {
        const int rr = tid >> 1;
        const int q2 = tid & 1;
        const int gm = m_blk + rr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gm < V) v = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(gm) * half_k + (kk >> 1)) + q2);
        sm_wq[rr][q2 * 4 + 0] = v.x; sm_wq[rr][q2 * 4 + 1] = v.y;
        sm_wq[rr][q2 * 4 + 2] = v.z; sm_wq[rr][q2 * 4 + 3] = v.w;
      }
      if (tid < 64) {
        const int rr = tid >> 2;
        const int q4 = tid & 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (rr < R) v = __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(rr) * K + kk) + q4);
        sm_x[rr][q4 * 4 + 0] = v.x; sm_x[rr][q4 * 4 + 1] = v.y;
        sm_x[rr][q4 * 4 + 2] = v.z; sm_x[rr][q4 * 4 + 3] = v.w;
      }
      __syncthreads();

      const bool r0_ok = (m0 + g) < V;
      const bool r1_ok = (m0 + g + 8) < V;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int bidx = (kk >> 5) + ks;
        const uint32_t pk0 = sm_wq[wid * 16 + g][ks * 4 + tg];
        const uint32_t pk1 = sm_wq[wid * 16 + g + 8][ks * 4 + tg];
        const uint32_t a0 = unpack_q4_lo_s8_ops(pk0);
        const uint32_t a2 = unpack_q4_hi_s8_ops(pk0);
        const uint32_t a1 = unpack_q4_lo_s8_ops(pk1);
        const uint32_t a3 = unpack_q4_hi_s8_ops(pk1);
        const float sr0 = r0_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g) * nblk + bidx))) : 0.0f;
        const float sr1 = r1_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g + 8) * nblk + bidx))) : 0.0f;
        const int ko = ks * 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const uint32_t b0 = sm_x[nt * 8 + g][ko + tg];
          const uint32_t b1 = sm_x[nt * 8 + g][ko + 4 + tg];
          int t0, t1, t2, t3;
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
              : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
          f0[nt] = __fmaf_rn(static_cast<float>(t0), sr0, f0[nt]);
          f1[nt] = __fmaf_rn(static_cast<float>(t1), sr0, f1[nt]);
          f2[nt] = __fmaf_rn(static_cast<float>(t2), sr1, f2[nt]);
          f3[nt] = __fmaf_rn(static_cast<float>(t3), sr1, f3[nt]);
        }
      }
      __syncthreads();
    }

    const int row0 = m0 + g;
    const int row1 = m0 + g + 8;
    auto handle_out = [&](int slot, int c, int row, float val) {
      if (c >= R || row >= V) return;
      float v = val * sm_sc[c];
      if constexpr (ArgmaxMode) {
        if (v > best_v[slot] || (v == best_v[slot] && (best_i[slot] < 0 || row < best_i[slot]))) {
          best_v[slot] = v;
          best_i[slot] = row;
        }
      } else {
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits_out[static_cast<size_t>(c) * V + row] = v;
      }
    };
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tg * 2;
      const int c1 = c0 + 1;
      if constexpr (ArgmaxMode) {
        handle_out(nt * 2 + 0, c0, row0, f0[nt]);
        handle_out(nt * 2 + 0, c0, row1, f2[nt]);
        handle_out(nt * 2 + 1, c1, row0, f1[nt]);
        handle_out(nt * 2 + 1, c1, row1, f3[nt]);
      } else {
        handle_out(0, c0, row0, f0[nt]);
        handle_out(0, c0, row1, f2[nt]);
        handle_out(0, c1, row0, f1[nt]);
        handle_out(0, c1, row1, f3[nt]);
      }
    }
  }

  if constexpr (ArgmaxMode) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      for (int p = 0; p < 2; ++p) {
        const int s_idx = nt * 2 + p;
        const int col = nt * 8 + tg * 2 + p;
        float bv = best_v[s_idx];
        int32_t bi = best_i[s_idx];
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (g == 0 && col < R) {
          sm_bv[wid][col] = bv;
          sm_bi[wid][col] = bi;
        }
      }
    }
    __syncthreads();
    if (tid < R) {
      float bv = -FLT_MAX;
      int32_t bi = -1;
      for (int w = 0; w < kWarps; ++w) {
        if (sm_bv[w][tid] > bv || (sm_bv[w][tid] == bv && sm_bi[w][tid] >= 0 && (bi < 0 || sm_bi[w][tid] < bi))) {
          bv = sm_bv[w][tid];
          bi = sm_bi[w][tid];
        }
      }
      blk_val[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bv;
      blk_idx[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = bi;
    }
  }
}

void launch_q4_lm_head_batch_argmax(const uint8_t* d_qs, const uint16_t* d_sc,
                                    int V, int K, int R,
                                    const int8_t* d_x_i8, const float* d_x_scale,
                                    float softcap,
                                    float* d_blk_val, int32_t* d_blk_idx,
                                    float* d_out_val, int32_t* d_out_idx,
                                    cudaStream_t s) {
  if (R <= 1) {
    launch_q4_lm_head_argmax(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap,
                             d_blk_val, d_blk_idx, d_out_val, d_out_idx, s);
    return;
  }
  constexpr int nblk = 276;
  if (R >= 9 && R <= 16 && (K % 64) == 0) {
    q4_lm_tc_bn16_kernel<true><<<nblk, 128, 0, s>>>(
        d_qs, d_sc, V, K, R, d_x_i8, d_x_scale, softcap, d_blk_val, d_blk_idx, nullptr);
    argmax_s2_batch_kernel<<<R, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
    return;
  }
  switch (R) {
    case 2: q4_lm_batch_argmax_s1_kernel<2><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 3: q4_lm_batch_argmax_s1_kernel<3><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 4: q4_lm_batch_argmax_s1_kernel<4><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 5: q4_lm_batch_argmax_s1_kernel<5><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 6: q4_lm_batch_argmax_s1_kernel<6><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 7: q4_lm_batch_argmax_s1_kernel<7><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 8: q4_lm_batch_argmax_s1_kernel<8><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 9: q4_lm_batch_argmax_s1_kernel<9><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 10: q4_lm_batch_argmax_s1_kernel<10><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 11: q4_lm_batch_argmax_s1_kernel<11><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 12: q4_lm_batch_argmax_s1_kernel<12><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 13: q4_lm_batch_argmax_s1_kernel<13><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 14: q4_lm_batch_argmax_s1_kernel<14><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    case 15: q4_lm_batch_argmax_s1_kernel<15><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
    default: q4_lm_batch_argmax_s1_kernel<16><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, d_blk_val, d_blk_idx); break;
  }
  argmax_s2_batch_kernel<<<R, 256, 0, s>>>(d_blk_val, d_blk_idx, nblk, softcap, d_out_val, d_out_idx);
}

void launch_q4_lm_head_logits(const uint8_t* d_qs, const uint16_t* d_sc,
                              int V, int K,
                              const int8_t* d_x_i8, const float* d_x_scale,
                              float softcap, float* d_logits_out, cudaStream_t s) {
  const int blocks = (V + 7) / 8;
  q4_lm_logits_softcap_kernel<<<blocks, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out);
}

void launch_q4_lm_head_batch_logits(const uint8_t* d_qs, const uint16_t* d_sc,
                                    int V, int K, int R,
                                    const int8_t* d_x_i8, const float* d_x_scale,
                                    float softcap, float* d_logits_out, cudaStream_t s) {
  if (R <= 1) {
    launch_q4_lm_head_logits(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out, s);
    return;
  }
  constexpr int nblk = 276;
  if (R >= 9 && R <= 16 && (K % 64) == 0) {
    q4_lm_tc_bn16_kernel<false><<<nblk, 128, 0, s>>>(
        d_qs, d_sc, V, K, R, d_x_i8, d_x_scale, softcap, nullptr, nullptr, d_logits_out);
    return;
  }
  switch (R) {
    case 2: q4_lm_batch_logits_kernel<2><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 3: q4_lm_batch_logits_kernel<3><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 4: q4_lm_batch_logits_kernel<4><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 5: q4_lm_batch_logits_kernel<5><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 6: q4_lm_batch_logits_kernel<6><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 7: q4_lm_batch_logits_kernel<7><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 8: q4_lm_batch_logits_kernel<8><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 9: q4_lm_batch_logits_kernel<9><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 10: q4_lm_batch_logits_kernel<10><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 11: q4_lm_batch_logits_kernel<11><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 12: q4_lm_batch_logits_kernel<12><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 13: q4_lm_batch_logits_kernel<13><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 14: q4_lm_batch_logits_kernel<14><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    case 15: q4_lm_batch_logits_kernel<15><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
    default: q4_lm_batch_logits_kernel<16><<<nblk, 256, 0, s>>>(d_qs, d_sc, V, K, d_x_i8, d_x_scale, softcap, d_logits_out); break;
  }
}

}  // namespace g4x::ops
