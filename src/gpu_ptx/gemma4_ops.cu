#include "g4x/gemma4_ops.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace g4x::ops {
namespace {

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
  return smem[0];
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
                                       int n_q, int n_kv, int hd, int rot_pairs,
                                       float rope_theta, float eps, int pos, int kv_cap,
                                       bool k_eq_v,
                                       float* __restrict__ q_out,
                                       __half* __restrict__ k_cache,
                                       __half* __restrict__ v_cache) {
  const int item = blockIdx.x;
  const int half = hd >> 1;
  const int slot = pos % kv_cap;

  extern __shared__ float sh[];  // hd floats

  if (item < n_q) {
    const float* src = q_raw + static_cast<size_t>(item) * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float v = src[i];
      sh[i] = v;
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
        const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(hd));
        const float ang = static_cast<float>(pos) * freq;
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
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float v = ksrc[i];
      sh[i] = v;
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
          const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(hd));
          const float ang = static_cast<float>(pos) * freq;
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
          const float freq = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(hd));
          const float ang = static_cast<float>(pos) * freq;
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
      float vss = 0.0f;
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        const float v = vsrc[i];
        sh[i] = v;
        vss += v * v;
      }
      const float vinv = rsqrtf(block_sum<kThreads>(vss) / static_cast<float>(hd) + eps);
      for (int i = threadIdx.x; i < hd; i += kThreads) {
        vdst[i] = __float2half_rn(sh[i] * vinv);
      }
    }
  }
}

// Fast unscaled GQA decode attention (one block per query head, 4 warps = 128 threads).
// Each warp processes a strided subset of key positions using online softmax, then warps merge.
template <int kHd>
__global__ void gqa_decode_attn_kernel(const float* __restrict__ q,
                                       const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache,
                                       int n_q, int n_kv, int pos, int kv_cap, int window,
                                       float* __restrict__ out) {
  constexpr int kWarps = 4;
  constexpr int kD = kHd / 32;  // 8 for hd=256, 16 for hd=512
  const int qh = blockIdx.x;
  const int g = n_q / n_kv;
  const int kvh = qh / g;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float q_reg[kD];
  const float* qr = q + static_cast<size_t>(qh) * kHd;
#pragma unroll
  for (int i = 0; i < kD; ++i) q_reg[i] = qr[lane * kD + i];

  float acc[kD];
#pragma unroll
  for (int i = 0; i < kD; ++i) acc[i] = 0.0f;
  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  const int t_start = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
  for (int t = t_start + wid; t <= pos; t += kWarps) {
    const int slot = t % kv_cap;
    const __half* kr = k_cache + (static_cast<size_t>(slot) * n_kv + kvh) * kHd;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kD; ++i) {
      dot += q_reg[i] * __half2float(kr[lane * kD + i]);
    }
    const float score = warp_sum(dot);  // attn_scale = 1.0f for Gemma 4!
    const float m_new = fmaxf(m_w, score);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    const __half* vr = v_cache + (static_cast<size_t>(slot) * n_kv + kvh) * kHd;
#pragma unroll
    for (int i = 0; i < kD; ++i) {
      acc[i] = acc[i] * alpha + p * __half2float(vr[lane * kD + i]);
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

__global__ void router_logits_mb_kernel(const float* __restrict__ tmp,
                                        const uint16_t* __restrict__ proj_bf16,
                                        int hidden, int n_experts,
                                        float* __restrict__ logits) {
  constexpr int kWarps = 4;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int e = blockIdx.x * kWarps + wid;
  if (e >= n_experts) return;

  const uint4* wrow = reinterpret_cast<const uint4*>(proj_bf16 + static_cast<size_t>(e) * hidden);
  const float4* trow = reinterpret_cast<const float4*>(tmp);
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
  if (lane == 0) logits[e] = s;
}

__global__ void router_topk_select_kernel(float* __restrict__ logits,
                                          const float* __restrict__ per_exp_scale,
                                          int n_experts, int top_k,
                                          int32_t* __restrict__ top_ids,
                                          float* __restrict__ top_w) {
  if (threadIdx.x != 0) return;
  float mx = -FLT_MAX;
  for (int e = 0; e < n_experts; ++e) mx = fmaxf(mx, logits[e]);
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
    const int e = top_ids[k];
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

void launch_qk_norm_rope_kv_store(const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
                                  const float* d_q_norm, const float* d_k_norm,
                                  int n_q, int n_kv, int hd, int rot_pairs, float rope_theta,
                                  float eps, int pos, int kv_cap, bool k_eq_v,
                                  float* d_q_out, __half* d_k_cache, __half* d_v_cache,
                                  cudaStream_t s) {
  const int blocks = n_q + n_kv;
  const size_t smem = static_cast<size_t>(hd) * sizeof(float);
  qk_norm_rope_kv_kernel<128><<<blocks, 128, smem, s>>>(
      d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
      n_q, n_kv, hd, rot_pairs, rope_theta, eps, pos, kv_cap, k_eq_v,
      d_q_out, d_k_cache, d_v_cache);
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

}  // namespace g4x::ops
