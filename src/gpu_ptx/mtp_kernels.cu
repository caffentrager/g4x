#include "gpu_ptx/mtp_kernels.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace g4x::mtp {
namespace {

__device__ __forceinline__ int dp4a_u8_s8(uint32_t a, int32_t b, int32_t c) {
  int res;
  asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
}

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

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Each warp quantizes 1 block of 32 elements into Q8_1 (q[32], d, s)!
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, int K,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ d,
                                     int32_t* __restrict__ s) {
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int nblk = K >> 5;
  if (blk >= nblk) return;

  const float v = x[blk * 32 + lane];
  const float amax = warp_max(fabsf(v));
  const float sc = amax / 127.0f;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int iv = __float2int_rn(v * inv_sc);
  iv = max(-127, min(127, iv));
  q[blk * 32 + lane] = static_cast<int8_t>(iv);
  const int sum = __reduce_add_sync(0xffffffffu, iv);
  if (lane == 0) {
    d[blk] = sc;
    s[blk] = sum;
  }
}

// Fused RMSNorm(x, w) + Q8_1 quantize for K = 1024 (1 block, 256 threads = 8 warps, 4 blocks/warp!).
__global__ void rms_norm_q8_1_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     int K, float eps,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ d,
                                     int32_t* __restrict__ s,
                                     float* __restrict__ norm_out) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;

  float ss = 0.0f;
  for (int i = tid; i < K; i += 256) {
    const float v = x[i];
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(K) + eps);
  }
  __syncthreads();
  const float inv_rms = sm_red[0];

  const int nblk = K >> 5;
  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = x[idx] * inv_rms * w[idx];
    if (norm_out) norm_out[idx] = nv;
    const float amax = warp_max(fabsf(nv));
    const float sc = amax / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int iv = __float2int_rn(nv * inv_sc);
    iv = max(-127, min(127, iv));
    q[idx] = static_cast<int8_t>(iv);
    const int sum = __reduce_add_sync(0xffffffffu, iv);
    if (lane == 0) {
      d[blk] = sc;
      s[blk] = sum;
    }
  }
}

// Fused GELU(gate)*up + Q8_1 quantize (each warp owns 32 elements = 1 Q8_1 block!)
__global__ void gelu_mul_q8_1_kernel(const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     int K,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ d,
                                     int32_t* __restrict__ s) {
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int nblk = K >> 5;
  if (blk >= nblk) return;

  const int idx = blk * 32 + lane;
  const float v = gelu_tanh(gate[idx]) * up[idx];
  const float amax = warp_max(fabsf(v));
  const float sc = amax / 127.0f;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int iv = __float2int_rn(v * inv_sc);
  iv = max(-127, min(127, iv));
  q[idx] = static_cast<int8_t>(iv);
  const int sum = __reduce_add_sync(0xffffffffu, iv);
  if (lane == 0) {
    d[blk] = sc;
    s[blk] = sum;
  }
}

__global__ void res_add_norm_scale_next_q8_1_kernel(float* __restrict__ x,
                                                    const float* __restrict__ y,
                                                    const float* __restrict__ w,
                                                    float scale,
                                                    const float* __restrict__ next_w,
                                                    int width, float eps,
                                                    int8_t* __restrict__ q,
                                                    float* __restrict__ d,
                                                    int32_t* __restrict__ s) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  __shared__ float sm_x[1024];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = y[i];
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv = sm_red[0];

  float ssx = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float nx = (x[i] + y[i] * inv * w[i]) * scale;
    x[i] = nx;
    sm_x[i] = nx;
    ssx += nx * nx;
  }
  ssx = warp_sum(ssx);
  if (lane == 0) sm_red[wid] = ssx;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv_nx = sm_red[0];

  const int nblk = width >> 5;
  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = sm_x[idx] * inv_nx * next_w[idx];
    const float amax = warp_max(fabsf(nv));
    const float sc = amax / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int iv = __float2int_rn(nv * inv_sc);
    iv = max(-127, min(127, iv));
    q[idx] = static_cast<int8_t>(iv);
    const int sum = __reduce_add_sync(0xffffffffu, iv);
    if (lane == 0) {
      d[blk] = sc;
      s[blk] = sum;
    }
  }
}

__global__ void residual_add_norm_scale_kernel(float* __restrict__ x,
                                               const float* __restrict__ y,
                                               const float* __restrict__ w,
                                               float scale, int width, float eps) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = y[i];
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv = sm_red[0];
  for (int i = tid; i < width; i += 256) {
    x[i] = (x[i] + y[i] * inv * w[i]) * scale;
  }
}

// Compute dot product of ONE 32-element split-Q4_0 block against ONE Q8_1 block using 8x dp4a.u32.s32!
// GGML Q4_0 nibble layout: lo nibbles = elems 0..15, hi nibbles = elems 16..31.
__device__ __forceinline__ float q4_0_block_dot(uint4 qv, __half wsc,
                                                int4 xlo, int4 xhi,
                                                float xd, int32_t xs) {
  constexpr uint32_t m = 0x0F0F0F0Fu;
  int32_t acc = 0;
  acc = dp4a_u8_s8(qv.x & m, xlo.x, acc);
  acc = dp4a_u8_s8(qv.y & m, xlo.y, acc);
  acc = dp4a_u8_s8(qv.z & m, xlo.z, acc);
  acc = dp4a_u8_s8(qv.w & m, xlo.w, acc);
  acc = dp4a_u8_s8((qv.x >> 4) & m, xhi.x, acc);
  acc = dp4a_u8_s8((qv.y >> 4) & m, xhi.y, acc);
  acc = dp4a_u8_s8((qv.z >> 4) & m, xhi.z, acc);
  acc = dp4a_u8_s8((qv.w >> 4) & m, xhi.w, acc);
  return static_cast<float>(acc - 8 * xs) * (__half2float(wsc) * xd);
}

// High-bandwidth split-Q4_0 GEMV: 1 warp per output row (4 warps for small M to fill all 46 SMs!).
template <int kK = 0, int kWarps = 8>
__global__ void q4_0_gemv_kernel(const uint8_t* __restrict__ qs,
                                 const __half* __restrict__ wsc,
                                 int M, int K,
                                 const int8_t* __restrict__ xq,
                                 const float* __restrict__ xd,
                                 const int32_t* __restrict__ xs,
                                 float* __restrict__ y) {
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  if constexpr (kK) K = kK;
  const int nblk = K >> 5;  // K / 32

  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (K >> 1));
  const __half* ws_row = wsc + static_cast<size_t>(r) * nblk;
  const int4* x4 = reinterpret_cast<const int4*>(xq);

  float sum = 0.0f;
#pragma unroll 4
  for (int b = lane; b < nblk; b += 32) {
    const uint4 qv = __ldg(wq_row + b);
    const __half wd = __ldg(ws_row + b);
    const int4 xlo = __ldg(x4 + 2 * b);
    const int4 xhi = __ldg(x4 + 2 * b + 1);
    sum += q4_0_block_dot(qv, wd, xlo, xhi, __ldg(xd + b), __ldg(xs + b));
  }
  sum = warp_sum(sum);
  if (lane == 0) y[r] = sum;
}

// Fused Q4_0 LM Head [V, K=1024] + Online Max & Log-Sum-Exp -> argmax + exact top-1 prob!
// Notice K=1024 -> nblk=32 -> EXACTLY ONE 32-element block per warp lane (zero loop overhead, 410+ GB/s!!)!
__global__ void q4_0_lm_argmax_s1_kernel(const uint8_t* __restrict__ qs,
                                         const __half* __restrict__ wsc,
                                         int V,
                                         const int32_t* __restrict__ short_to_vocab,
                                         const int8_t* __restrict__ xq,
                                         const float* __restrict__ xd,
                                         const int32_t* __restrict__ xs,
                                         float* __restrict__ blk_val,
                                         int32_t* __restrict__ blk_idx,
                                         float* __restrict__ blk_lse) {
  constexpr int kWarps = 8;
  constexpr int kK = 1024;
  constexpr int kNblk = 32;  // 1024 / 32 == 32 == warp size!!
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  // Load the ENTIRE input vector x[1024] into registers ONCE across the 32 warp lanes!!
  const int4* x4 = reinterpret_cast<const int4*>(xq);
  const int4 xlo = __ldg(x4 + 2 * lane);
  const int4 xhi = __ldg(x4 + 2 * lane + 1);
  const float x_d = __ldg(xd + lane);
  const int32_t x_s = __ldg(xs + lane);

  float best_v = -FLT_MAX;
  int32_t best_i = -1;
  float sum_exp = 0.0f;

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (kK >> 1));
    const __half* ws_row = wsc + static_cast<size_t>(r) * kNblk;
    const uint4 qv = __ldg(wq_row + lane);
    const __half wd = __ldg(ws_row + lane);
    const float partial = q4_0_block_dot(qv, wd, xlo, xhi, x_d, x_s);
    const float logit = warp_sum(partial);
    if (lane == 0) {
      const int32_t real_id = short_to_vocab ? short_to_vocab[r] : r;
      if (logit > best_v) {
        const float diff = best_v - logit;
        sum_exp = (best_v == -FLT_MAX || diff < -18.0f) ? 1.0f : (sum_exp * __expf(diff) + 1.0f);
        best_v = logit;
        best_i = real_id;
      } else {
        const float diff = logit - best_v;
        if (diff > -18.0f) sum_exp += __expf(diff);
      }
    }
  }

  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  __shared__ float sm_s[kWarps];
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
    sm_s[wid] = sum_exp;
  }
  __syncthreads();

  if (tid == 0) {
    float bv = -FLT_MAX;
    int32_t bi = -1;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi && sm_i[w] >= 0)) {
        bv = sm_v[w];
        bi = sm_i[w];
      }
    }
    float total_s = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[w] > -FLT_MAX) total_s += sm_s[w] * expf(sm_v[w] - bv);
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
    blk_lse[blockIdx.x] = bv + logf(total_s);
  }
}

__global__ void q4_0_lm_logits_kernel(const uint8_t* __restrict__ qs,
                                      const __half* __restrict__ wsc,
                                      int V,
                                      const int8_t* __restrict__ xq,
                                      const float* __restrict__ xd,
                                      const int32_t* __restrict__ xs,
                                      float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  constexpr int kK = 1024;
  constexpr int kNblk = 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const int4* x4 = reinterpret_cast<const int4*>(xq);
  const int4 xlo = __ldg(x4 + 2 * lane);
  const int4 xhi = __ldg(x4 + 2 * lane + 1);
  const float x_d = __ldg(xd + lane);
  const int32_t x_s = __ldg(xs + lane);

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (kK >> 1));
    const __half* ws_row = wsc + static_cast<size_t>(r) * kNblk;
    const uint4 qv = __ldg(wq_row + lane);
    const __half wd = __ldg(ws_row + lane);
    const float partial = q4_0_block_dot(qv, wd, xlo, xhi, x_d, x_s);
    const float logit = warp_sum(partial);
    if (lane == 0) logits_out[r] = logit;
  }
}

__global__ void q4_0_lm_argmax_s2_kernel(const float* __restrict__ blk_val,
                                         const int32_t* __restrict__ blk_idx,
                                         const float* __restrict__ blk_lse,
                                         int n,
                                         int32_t* __restrict__ out_idx,
                                         float* __restrict__ out_prob) {
  float bv = -FLT_MAX;
  int32_t bi = -1;
  float lse = -FLT_MAX;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = blk_val[i];
    if (v > bv || (v == bv && blk_idx[i] < bi && blk_idx[i] >= 0)) {
      bv = v;
      bi = blk_idx[i];
    }
    const float l = blk_lse[i];
    if (lse == -FLT_MAX) lse = l;
    else {
      const float mx = fmaxf(lse, l);
      lse = mx + logf(expf(lse - mx) + expf(l - mx));
    }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  __shared__ float sm_l[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi && oi >= 0)) { bv = ov; bi = oi; }
    const float ol = __shfl_xor_sync(0xffffffffu, lse, o);
    if (lse == -FLT_MAX) lse = ol;
    else if (ol != -FLT_MAX) {
      const float mx = fmaxf(lse, ol);
      lse = mx + logf(expf(lse - mx) + expf(ol - mx));
    }
  }
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; sm_l[wid] = lse; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = -FLT_MAX;
    int32_t fi = -1;
    float flse = -FLT_MAX;
    for (int w = 0; w < (blockDim.x >> 5); ++w) {
      if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi && sm_i[w] >= 0)) { fv = sm_v[w]; fi = sm_i[w]; }
      if (sm_l[w] > -FLT_MAX) {
        if (flse == -FLT_MAX) flse = sm_l[w];
        else {
          const float mx = fmaxf(flse, sm_l[w]);
          flse = mx + logf(expf(flse - mx) + expf(sm_l[w] - mx));
        }
      }
    }
    *out_idx = fi;
    *out_prob = expf(fv - flse);
  }
}

// Phase 13B: Batched Tree-MTP kernels (B = 1..4 frontier nodes reading Q4_0 weights ONCE!)
__global__ void embed_lookup_i8_scaled_batch_kernel(const uint8_t* __restrict__ emb_u8,
                                                    const uint16_t* __restrict__ emb_sc,
                                                    const int32_t* __restrict__ tok_ids,
                                                    int dim, float emb_scale,
                                                    float* __restrict__ out, int out_stride) {
  const int b = blockIdx.x;
  const int32_t tok = tok_ids[b];
  const uint8_t* row = emb_u8 + static_cast<size_t>(tok) * dim;
  const float sc = __half2float(__ushort_as_half(emb_sc[tok])) * emb_scale;
  float* dst = out + static_cast<size_t>(b) * out_stride;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    dst[i] = (static_cast<float>(row[i]) - 128.0f) * sc;
  }
}

__global__ void quantize_q8_1_batch_kernel(const float* __restrict__ x, int K, int x_stride,
                                           int8_t* __restrict__ q,
                                           float* __restrict__ d,
                                           int32_t* __restrict__ s) {
  const int b = blockIdx.y;
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int nblk = K >> 5;
  if (blk >= nblk) return;
  const float v = x[static_cast<size_t>(b) * x_stride + blk * 32 + lane];
  const float amax = warp_max(fabsf(v));
  const float sc = amax / 127.0f;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int iv = __float2int_rn(v * inv_sc);
  iv = max(-127, min(127, iv));
  q[static_cast<size_t>(b) * K + blk * 32 + lane] = static_cast<int8_t>(iv);
  const int sum = __reduce_add_sync(0xffffffffu, iv);
  if (lane == 0) {
    d[static_cast<size_t>(b) * nblk + blk] = sc;
    s[static_cast<size_t>(b) * nblk + blk] = sum;
  }
}

__global__ void rms_norm_q8_1_batch_kernel(const float* __restrict__ x,
                                           const float* __restrict__ w,
                                           int K, float eps,
                                           int8_t* __restrict__ q,
                                           float* __restrict__ d,
                                           int32_t* __restrict__ s,
                                           float* __restrict__ norm_out) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  const int b = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* xb = x + static_cast<size_t>(b) * K;
  const int nblk = K >> 5;
  int8_t* qb = q + static_cast<size_t>(b) * K;
  float* db = d + static_cast<size_t>(b) * nblk;
  int32_t* sb = s + static_cast<size_t>(b) * nblk;
  float* nb = norm_out ? (norm_out + static_cast<size_t>(b) * K) : nullptr;

  float ss = 0.0f;
  for (int i = tid; i < K; i += 256) {
    const float v = xb[i];
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(K) + eps);
  }
  __syncthreads();
  const float inv_rms = sm_red[0];

  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = xb[idx] * inv_rms * w[idx];
    if (nb) nb[idx] = nv;
    const float amax = warp_max(fabsf(nv));
    const float sc = amax / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int iv = __float2int_rn(nv * inv_sc);
    iv = max(-127, min(127, iv));
    qb[idx] = static_cast<int8_t>(iv);
    const int sum = __reduce_add_sync(0xffffffffu, iv);
    if (lane == 0) { db[blk] = sc; sb[blk] = sum; }
  }
}

__global__ void gelu_mul_q8_1_batch_kernel(const float* __restrict__ gate,
                                           const float* __restrict__ up,
                                           int K, int row_stride,
                                           int8_t* __restrict__ q,
                                           float* __restrict__ d,
                                           int32_t* __restrict__ s) {
  const int b = blockIdx.y;
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int nblk = K >> 5;
  if (blk >= nblk) return;
  const int idx = blk * 32 + lane;
  const float v = gelu_tanh(gate[static_cast<size_t>(b) * row_stride + idx]) *
                  up[static_cast<size_t>(b) * row_stride + idx];
  const float amax = warp_max(fabsf(v));
  const float sc = amax / 127.0f;
  const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int iv = __float2int_rn(v * inv_sc);
  iv = max(-127, min(127, iv));
  q[static_cast<size_t>(b) * K + idx] = static_cast<int8_t>(iv);
  const int sum = __reduce_add_sync(0xffffffffu, iv);
  if (lane == 0) {
    d[static_cast<size_t>(b) * nblk + blk] = sc;
    s[static_cast<size_t>(b) * nblk + blk] = sum;
  }
}

__global__ void res_add_norm_scale_next_q8_1_batch_kernel(float* __restrict__ x,
                                                          const float* __restrict__ y,
                                                          const float* __restrict__ w,
                                                          float scale,
                                                          const float* __restrict__ next_w,
                                                          int width, float eps,
                                                          int8_t* __restrict__ q,
                                                          float* __restrict__ d,
                                                          int32_t* __restrict__ s) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  __shared__ float sm_x[1024];
  const int b = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* xb = x + static_cast<size_t>(b) * width;
  const float* yb = y + static_cast<size_t>(b) * width;
  const int nblk = width >> 5;
  int8_t* qb = q + static_cast<size_t>(b) * width;
  float* db = d + static_cast<size_t>(b) * nblk;
  int32_t* sb = s + static_cast<size_t>(b) * nblk;

  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) { const float v = yb[i]; ss += v * v; }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv = sm_red[0];

  float ssx = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float nx = (xb[i] + yb[i] * inv * w[i]) * scale;
    xb[i] = nx;
    sm_x[i] = nx;
    ssx += nx * nx;
  }
  ssx = warp_sum(ssx);
  if (lane == 0) sm_red[wid] = ssx;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm_red[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv_nx = sm_red[0];

  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = sm_x[idx] * inv_nx * next_w[idx];
    const float amax = warp_max(fabsf(nv));
    const float sc = amax / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int iv = __float2int_rn(nv * inv_sc);
    iv = max(-127, min(127, iv));
    qb[idx] = static_cast<int8_t>(iv);
    const int sum = __reduce_add_sync(0xffffffffu, iv);
    if (lane == 0) { db[blk] = sc; sb[blk] = sum; }
  }
}

template <int kB, int kK = 0, int kWarps = 8>
__global__ void q4_0_mm_small_kernel(const uint8_t* __restrict__ qs,
                                     const __half* __restrict__ wsc,
                                     int M, int K,
                                     const int8_t* __restrict__ xq,
                                     const float* __restrict__ xd,
                                     const int32_t* __restrict__ xs,
                                     float* __restrict__ y) {
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  if constexpr (kK) K = kK;
  const int nblk = K >> 5;
  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (K >> 1));
  const __half* ws_row = wsc + static_cast<size_t>(r) * nblk;
  const int4* x4 = reinterpret_cast<const int4*>(xq);
  float sum[kB] = {};
#pragma unroll 4
  for (int b = lane; b < nblk; b += 32) {
    const uint4 qv = __ldg(wq_row + b);
    const __half wd = __ldg(ws_row + b);
#pragma unroll
    for (int t = 0; t < kB; ++t) {
      const int4* xt = x4 + static_cast<size_t>(t) * (K >> 4);
      const int4 xlo = __ldg(xt + 2 * b);
      const int4 xhi = __ldg(xt + 2 * b + 1);
      sum[t] += q4_0_block_dot(qv, wd, xlo, xhi, __ldg(xd + t * nblk + b), __ldg(xs + t * nblk + b));
    }
  }
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    const float v = warp_sum(sum[t]);
    if (lane == 0) y[static_cast<size_t>(t) * M + r] = v;
  }
}

__device__ __forceinline__ void insert_top3(float& v0, int32_t& i0,
                                            float& v1, int32_t& i1,
                                            float& v2, int32_t& i2,
                                            float v, int32_t idx) {
  if (v > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx; }
  else if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = idx; }
  else if (v > v2) { v2 = v; i2 = idx; }
}

template <int kB>
__global__ void q4_0_lm_top3_s1_kernel(const uint8_t* __restrict__ qs,
                                       const __half* __restrict__ wsc,
                                       int V,
                                       const int32_t* __restrict__ short_to_vocab,
                                       const int8_t* __restrict__ xq,
                                       const float* __restrict__ xd,
                                       const int32_t* __restrict__ xs,
                                       float* __restrict__ blk_val,
                                       int32_t* __restrict__ blk_idx,
                                       float* __restrict__ blk_lse) {
  constexpr int kWarps = 8;
  constexpr int kK = 1024;
  constexpr int kNblk = 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  const int4* x4 = reinterpret_cast<const int4*>(xq);
  int4 xlo[kB], xhi[kB];
  float x_d[kB];
  int32_t x_s[kB];
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    const int4* xt = x4 + static_cast<size_t>(t) * 64;
    xlo[t] = __ldg(xt + 2 * lane);
    xhi[t] = __ldg(xt + 2 * lane + 1);
    x_d[t] = __ldg(xd + t * kNblk + lane);
    x_s[t] = __ldg(xs + t * kNblk + lane);
  }

  float v0[kB], v1[kB], v2[kB], sexp[kB];
  int32_t i0[kB], i1[kB], i2[kB];
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    v0[t] = v1[t] = v2[t] = -FLT_MAX;
    i0[t] = i1[t] = i2[t] = -1;
    sexp[t] = 0.0f;
  }

  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (kK >> 1)) + lane);
    const __half wd = __ldg(wsc + static_cast<size_t>(r) * kNblk + lane);
    const int32_t real_id = short_to_vocab ? short_to_vocab[r] : r;
#pragma unroll
    for (int t = 0; t < kB; ++t) {
      const float logit = warp_sum(q4_0_block_dot(qv, wd, xlo[t], xhi[t], x_d[t], x_s[t]));
      if (lane == 0) {
        if (logit > v0[t]) {
          const float diff = v0[t] - logit;
          sexp[t] = (v0[t] == -FLT_MAX || diff < -18.0f) ? 1.0f : (sexp[t] * __expf(diff) + 1.0f);
        } else {
          const float diff = logit - v0[t];
          if (diff > -18.0f) sexp[t] += __expf(diff);
        }
        insert_top3(v0[t], i0[t], v1[t], i1[t], v2[t], i2[t], logit, real_id);
      }
    }
  }

  __shared__ float sm_v[kB][kWarps][3];
  __shared__ int32_t sm_i[kB][kWarps][3];
  __shared__ float sm_s[kB][kWarps];
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < kB; ++t) {
      sm_v[t][wid][0] = v0[t]; sm_v[t][wid][1] = v1[t]; sm_v[t][wid][2] = v2[t];
      sm_i[t][wid][0] = i0[t]; sm_i[t][wid][1] = i1[t]; sm_i[t][wid][2] = i2[t];
      sm_s[t][wid] = sexp[t];
    }
  }
  __syncthreads();

  if (wid < kB && lane == 0) {
    const int t = wid;
    float fv0 = -FLT_MAX, fv1 = -FLT_MAX, fv2 = -FLT_MAX;
    int32_t fi0 = -1, fi1 = -1, fi2 = -1;
    for (int w = 0; w < kWarps; ++w) {
      for (int j = 0; j < 3; ++j) {
        if (sm_i[t][w][j] >= 0) insert_top3(fv0, fi0, fv1, fi1, fv2, fi2, sm_v[t][w][j], sm_i[t][w][j]);
      }
    }
    float total_s = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_v[t][w][0] > -FLT_MAX) total_s += sm_s[t][w] * expf(sm_v[t][w][0] - fv0);
    }
    const size_t ob = (static_cast<size_t>(t) * gridDim.x + blockIdx.x) * 3;
    blk_val[ob + 0] = fv0; blk_val[ob + 1] = fv1; blk_val[ob + 2] = fv2;
    blk_idx[ob + 0] = fi0; blk_idx[ob + 1] = fi1; blk_idx[ob + 2] = fi2;
    blk_lse[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = fv0 + logf(fmaxf(1e-30f, total_s));
  }
}

__global__ void q4_0_lm_top3_s2_kernel(const float* __restrict__ blk_val,
                                       const int32_t* __restrict__ blk_idx,
                                       const float* __restrict__ blk_lse,
                                       int n_blk,
                                       int32_t* __restrict__ out_toks,
                                       float* __restrict__ out_probs) {
  const int t = blockIdx.x;
  if (threadIdx.x != 0) return;
  float fv0 = -FLT_MAX, fv1 = -FLT_MAX, fv2 = -FLT_MAX;
  int32_t fi0 = -1, fi1 = -1, fi2 = -1;
  float flse = -FLT_MAX;
  const size_t base = static_cast<size_t>(t) * n_blk;
  for (int b = 0; b < n_blk; ++b) {
    for (int j = 0; j < 3; ++j) {
      const int32_t idx = blk_idx[(base + b) * 3 + j];
      const float val = blk_val[(base + b) * 3 + j];
      if (idx >= 0) insert_top3(fv0, fi0, fv1, fi1, fv2, fi2, val, idx);
    }
    const float l = blk_lse[base + b];
    if (l > -FLT_MAX) {
      if (flse == -FLT_MAX) flse = l;
      else {
        const float mx = fmaxf(flse, l);
        flse = mx + logf(expf(flse - mx) + expf(l - mx));
      }
    }
  }
  out_toks[t * 3 + 0] = fi0; out_toks[t * 3 + 1] = fi1; out_toks[t * 3 + 2] = fi2;
  out_probs[t * 3 + 0] = (fi0 >= 0) ? expf(fv0 - flse) : 0.0f;
  out_probs[t * 3 + 1] = (fi1 >= 0) ? expf(fv1 - flse) : 0.0f;
  out_probs[t * 3 + 2] = (fi2 >= 0) ? expf(fv2 - flse) : 0.0f;
}

template <int kB>
__global__ void q4_0_lm_logits_batch_kernel(const uint8_t* __restrict__ qs,
                                            const __half* __restrict__ wsc,
                                            int V,
                                            const int8_t* __restrict__ xq,
                                            const float* __restrict__ xd,
                                            const int32_t* __restrict__ xs,
                                            float* __restrict__ logits_out) {
  constexpr int kWarps = 8;
  constexpr int kK = 1024;
  constexpr int kNblk = 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int4* x4 = reinterpret_cast<const int4*>(xq);
  int4 xlo[kB], xhi[kB];
  float x_d[kB];
  int32_t x_s[kB];
#pragma unroll
  for (int t = 0; t < kB; ++t) {
    const int4* xt = x4 + static_cast<size_t>(t) * 64;
    xlo[t] = __ldg(xt + 2 * lane);
    xhi[t] = __ldg(xt + 2 * lane + 1);
    x_d[t] = __ldg(xd + t * kNblk + lane);
    x_s[t] = __ldg(xs + t * kNblk + lane);
  }
  for (int r = blockIdx.x * kWarps + wid; r < V; r += gridDim.x * kWarps) {
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (kK >> 1)) + lane);
    const __half wd = __ldg(wsc + static_cast<size_t>(r) * kNblk + lane);
#pragma unroll
    for (int t = 0; t < kB; ++t) {
      const float logit = warp_sum(q4_0_block_dot(qv, wd, xlo[t], xhi[t], x_d[t], x_s[t]));
      if (lane == 0) logits_out[static_cast<size_t>(t) * V + r] = logit;
    }
  }
}

}  // namespace

void launch_quantize_q8_1(const float* d_x, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s) {
  const int nblk = K >> 5;
  const int blocks = (nblk + 7) / 8;
  quantize_q8_1_kernel<<<blocks, 256, 0, s>>>(d_x, K, d_q, d_d, d_s);
}

void launch_rms_norm_q8_1(const float* d_x, const float* d_w, int K, float eps,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          float* d_norm_out, cudaStream_t s) {
  rms_norm_q8_1_kernel<<<1, 256, 0, s>>>(d_x, d_w, K, eps, d_q, d_d, d_s, d_norm_out);
}

void launch_gelu_mul_q8_1(const float* d_gate, const float* d_up, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s) {
  const int nblk = K >> 5;
  const int blocks = (nblk + 7) / 8;
  gelu_mul_q8_1_kernel<<<blocks, 256, 0, s>>>(d_gate, d_up, K, d_q, d_d, d_s);
}

void launch_res_add_norm_scale_next_q8_1(float* d_x, const float* d_y, const float* d_w,
                                         float scale, const float* d_next_w, int width, float eps,
                                         int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s) {
  res_add_norm_scale_next_q8_1_kernel<<<1, 256, 0, s>>>(d_x, d_y, d_w, scale, d_next_w, width, eps, d_q, d_d, d_s);
}

void launch_residual_add_norm_scale(float* d_x, const float* d_y, const float* d_w,
                                    float scale, int width, float eps, cudaStream_t s) {
  residual_add_norm_scale_kernel<<<1, 256, 0, s>>>(d_x, d_y, d_w, scale, width, eps);
}

void launch_q4_0_gemv(const uint8_t* d_qs, const __half* d_wsc, int M, int K,
                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                      float* d_y, cudaStream_t s) {
  if (M <= 2048 && K >= 4096) {
    const int blocks = (M + 3) / 4;
    if (K == 4096) q4_0_gemv_kernel<4096, 4><<<blocks, 128, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else if (K == 5632) q4_0_gemv_kernel<5632, 4><<<blocks, 128, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else if (K == 8192) q4_0_gemv_kernel<8192, 4><<<blocks, 128, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else q4_0_gemv_kernel<0, 4><<<blocks, 128, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    return;
  }
  const int blocks = (M + 7) / 8;
  if (K == 1024) q4_0_gemv_kernel<1024, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
  else if (K == 4096) q4_0_gemv_kernel<4096, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
  else if (K == 5632) q4_0_gemv_kernel<5632, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
  else if (K == 8192) q4_0_gemv_kernel<8192, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
  else q4_0_gemv_kernel<0, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
}

void launch_q4_0_lm_head_argmax_prob(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                     const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                     float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                     int32_t* d_out_idx, float* d_out_prob, cudaStream_t s,
                                     const int32_t* d_short_to_vocab) {
  (void)K;
  const int nblk = (V <= 65536) ? 138 : 276;  // 3 or 6 blocks/SM on RTX 3070
  q4_0_lm_argmax_s1_kernel<<<nblk, 256, 0, s>>>(
      d_qs, d_wsc, V, d_short_to_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  q4_0_lm_argmax_s2_kernel<<<1, 256, 0, s>>>(
      d_blk_val, d_blk_idx, d_blk_lse, nblk, d_out_idx, d_out_prob);
}

void launch_q4_0_lm_head_logits(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                float* d_logits_out, cudaStream_t s) {
  (void)K;
  const int nblk = (V <= 65536) ? 138 : 276;
  q4_0_lm_logits_kernel<<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_xq, d_xd, d_xs, d_logits_out);
}

void launch_embed_lookup_i8_scaled_batch(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                                         const int32_t* d_tok_ids, int B, int dim,
                                         float emb_scale, float* d_out, int out_stride,
                                         cudaStream_t s) {
  embed_lookup_i8_scaled_batch_kernel<<<B, 256, 0, s>>>(
      d_emb_u8, d_emb_sc, d_tok_ids, dim, emb_scale, d_out, out_stride);
}

void launch_quantize_q8_1_batch(const float* d_x, int B, int K, int x_stride,
                                int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s) {
  const int nblk = K >> 5;
  dim3 grid((nblk + 7) / 8, B);
  quantize_q8_1_batch_kernel<<<grid, 256, 0, s>>>(d_x, K, x_stride, d_q, d_d, d_s);
}

void launch_rms_norm_q8_1_batch(const float* d_x, const float* d_w, int B, int K, float eps,
                                int8_t* d_q, float* d_d, int32_t* d_s,
                                float* d_norm_out, cudaStream_t s) {
  rms_norm_q8_1_batch_kernel<<<B, 256, 0, s>>>(d_x, d_w, K, eps, d_q, d_d, d_s, d_norm_out);
}

void launch_gelu_mul_q8_1_batch(const float* d_gate, const float* d_up, int B, int K, int row_stride,
                                int8_t* d_q, float* d_d, int32_t* d_s, cudaStream_t s) {
  const int nblk = K >> 5;
  dim3 grid((nblk + 7) / 8, B);
  gelu_mul_q8_1_batch_kernel<<<grid, 256, 0, s>>>(d_gate, d_up, K, row_stride, d_q, d_d, d_s);
}

void launch_res_add_norm_scale_next_q8_1_batch(float* d_x, const float* d_y, const float* d_w,
                                               float scale, const float* d_next_w,
                                               int B, int width, float eps,
                                               int8_t* d_q, float* d_d, int32_t* d_s,
                                               cudaStream_t s) {
  res_add_norm_scale_next_q8_1_batch_kernel<<<B, 256, 0, s>>>(
      d_x, d_y, d_w, scale, d_next_w, width, eps, d_q, d_d, d_s);
}

void launch_q4_0_mm_batch(const uint8_t* d_qs, const __half* d_wsc, int M, int K, int B,
                          const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                          float* d_y, cudaStream_t s) {
  if (B <= 1) { launch_q4_0_gemv(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y, s); return; }
  const int blocks = (M + 7) / 8;
  auto disp = [&](auto tag) {
    constexpr int kB = decltype(tag)::value;
    if (K == 1024) q4_0_mm_small_kernel<kB, 1024, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else if (K == 4096) q4_0_mm_small_kernel<kB, 4096, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else if (K == 5632) q4_0_mm_small_kernel<kB, 5632, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else if (K == 8192) q4_0_mm_small_kernel<kB, 8192, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
    else q4_0_mm_small_kernel<kB, 0, 8><<<blocks, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
  };
  if (B == 2) disp(std::integral_constant<int, 2>{});
  else if (B == 3) disp(std::integral_constant<int, 3>{});
  else disp(std::integral_constant<int, 4>{});
}

void launch_q4_0_lm_head_top3_prob_batch(const uint8_t* d_qs, const __half* d_wsc, int V, int K, int B,
                                         const int32_t* d_short_to_vocab,
                                         const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                         float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                         int32_t* d_out_toks, float* d_out_probs, cudaStream_t s) {
  (void)K;
  const int nblk = (V <= 65536) ? 138 : 276;
  if (B <= 1) q4_0_lm_top3_s1_kernel<1><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_short_to_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  else if (B == 2) q4_0_lm_top3_s1_kernel<2><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_short_to_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  else if (B == 3) q4_0_lm_top3_s1_kernel<3><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_short_to_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  else q4_0_lm_top3_s1_kernel<4><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_short_to_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  q4_0_lm_top3_s2_kernel<<<B, 32, 0, s>>>(d_blk_val, d_blk_idx, d_blk_lse, nblk, d_out_toks, d_out_probs);
}

void launch_q4_0_lm_head_logits_batch(const uint8_t* d_qs, const __half* d_wsc, int V, int K, int B,
                                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                      float* d_logits_out, cudaStream_t s) {
  (void)K;
  const int nblk = (V <= 65536) ? 138 : 276;
  if (B <= 1) q4_0_lm_logits_batch_kernel<1><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_xq, d_xd, d_xs, d_logits_out);
  else if (B == 2) q4_0_lm_logits_batch_kernel<2><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_xq, d_xd, d_xs, d_logits_out);
  else if (B == 3) q4_0_lm_logits_batch_kernel<3><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_xq, d_xd, d_xs, d_logits_out);
  else q4_0_lm_logits_batch_kernel<4><<<nblk, 256, 0, s>>>(d_qs, d_wsc, V, d_xq, d_xd, d_xs, d_logits_out);
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void embed_lookup_i8_scaled_kernel(const uint8_t* __restrict__ emb_u8,
                                              const uint16_t* __restrict__ emb_sc,
                                              const int32_t* __restrict__ tok_id_ptr,
                                              int dim, float emb_scale,
                                              float* __restrict__ out) {
  const int32_t tok = *tok_id_ptr;
  const uint8_t* row = emb_u8 + static_cast<size_t>(tok) * dim;
  const float sc = __half2float(__ushort_as_half(emb_sc[tok])) * emb_scale;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    out[i] = (static_cast<float>(row[i]) - 128.0f) * sc;
  }
}

__global__ void mtp_step_gate_kernel(MtpLoopState* __restrict__ st,
                                     const int32_t* __restrict__ out_tok_ptr,
                                     const float* __restrict__ out_prob_ptr,
                                     cudaGraphConditionalHandle while_h,
                                     cudaGraphConditionalHandle post_h) {
  if (threadIdx.x != 0) return;
  const int step = st->step;
  const int32_t tok = *out_tok_ptr;
  const float prob = *out_prob_ptr;
  float cum = st->cum_prob * prob;
  bool keep_going = false;

  if (st->p_min > 0.0f) {
    const float keep_floor = (step == 0) ? fminf(0.25f, fmaxf(0.15f, st->p_min * 0.55f))
                                         : fminf(0.35f, fmaxf(0.18f, st->p_min * 0.65f));
    const float cum_floor = fminf(0.15f, fmaxf(0.06f, st->p_min * 0.35f));
    if (prob >= keep_floor && cum >= cum_floor) {
      st->out_tokens[st->n_out++] = tok;
      st->cur_tok = tok;
    }
    keep_going = (step + 1 < st->max_k) && (cum >= st->p_min);
  } else {
    st->out_tokens[st->n_out++] = tok;
    st->cur_tok = tok;
    keep_going = (step + 1 < st->max_k);
  }
  st->cum_prob = cum;
  st->step = step + 1;
  cudaGraphSetConditional(while_h, keep_going ? 1u : 0u);
  cudaGraphSetConditional(post_h, keep_going ? 1u : 0u);
}

void launch_embed_lookup_i8_scaled(const uint8_t* d_emb_u8, const uint16_t* d_emb_sc,
                                   const int32_t* d_tok_id, int dim, float emb_scale,
                                   float* d_out, cudaStream_t s) {
  embed_lookup_i8_scaled_kernel<<<1, 256, 0, s>>>(d_emb_u8, d_emb_sc, d_tok_id, dim, emb_scale, d_out);
}

void add_mtp_step_gate_node(cudaGraph_t graph,
                            const cudaGraphNode_t* deps, size_t n_deps,
                            MtpLoopState* d_state,
                            const int32_t* d_out_tok,
                            const float* d_out_prob,
                            cudaGraphConditionalHandle while_handle,
                            cudaGraphConditionalHandle post_handle,
                            cudaGraphNode_t* node_out) {
  cudaKernelNodeParams kp{};
  kp.func = reinterpret_cast<void*>(mtp_step_gate_kernel);
  kp.gridDim = dim3(1);
  kp.blockDim = dim3(32);
  kp.sharedMemBytes = 0;
  void* args[] = {&d_state, &d_out_tok, &d_out_prob, &while_handle, &post_handle};
  kp.kernelParams = args;
  kp.extra = nullptr;
  cudaGraphAddKernelNode(node_out, graph, deps, n_deps, &kp);
}

__global__ void apply_repeat_penalty_kernel(float* __restrict__ logits, int V,
                                            const int32_t* __restrict__ uniq_ids, int n_uniq,
                                            float repeat_penalty, float presence_penalty) {
  for (int i = threadIdx.x; i < n_uniq; i += blockDim.x) {
    const int32_t tid = uniq_ids[i];
    if (tid >= 0 && tid < V) {
      float lg = logits[tid];
      if (repeat_penalty > 1.0f) {
        lg = (lg > 0.0f) ? (lg / repeat_penalty) : (lg * repeat_penalty);
      }
      if (presence_penalty != 0.0f) {
        lg -= presence_penalty;
      }
      logits[tid] = lg;
    }
  }
}

__global__ void logits_max_s1_kernel(const float* __restrict__ logits, int V,
                                     float* __restrict__ blk_max) {
  float mx = -1e30f;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
    mx = fmaxf(mx, logits[i]);
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : -1e30f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) blk_max[blockIdx.x] = v;
  }
}

__global__ void logits_max_s2_kernel(const float* __restrict__ blk_max, int n_blk,
                                     float* __restrict__ max_out,
                                     StochCandPacket* __restrict__ pkt) {
  float mx = -1e30f;
  for (int i = threadIdx.x; i < n_blk; i += blockDim.x) {
    mx = fmaxf(mx, blk_max[i]);
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : -1e30f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) {
      *max_out = v;
      pkt->count = 0;
    }
  }
}

__global__ void logits_compact_cutoff_kernel(const float* __restrict__ logits, int V,
                                             const float* __restrict__ max_ptr,
                                             float margin,
                                             StochCandPacket* __restrict__ pkt) {
  const float cutoff = *max_ptr - margin;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
    const float lg = logits[i];
    if (lg >= cutoff) {
      const int pos = atomicAdd(&pkt->count, 1);
      if (pos < kStochMaxCand) {
        pkt->vals[pos] = lg;
        pkt->ids[pos] = i;
      }
    }
  }
}

void launch_apply_repeat_penalty(float* d_logits, int V,
                                 const int32_t* d_uniq_ids, int n_uniq,
                                 float repeat_penalty, cudaStream_t s,
                                 float presence_penalty) {
  if (n_uniq <= 0 || (repeat_penalty <= 1.0f && presence_penalty == 0.0f)) return;
  const int threads = (n_uniq <= 64) ? 64 : ((n_uniq <= 128) ? 128 : 256);
  apply_repeat_penalty_kernel<<<1, threads, 0, s>>>(
      d_logits, V, d_uniq_ids, n_uniq, repeat_penalty, presence_penalty);
}

void launch_logits_compact_cutoff(const float* d_logits, int V, float temperature,
                                  float* d_blk_max, float* d_max_out,
                                  StochCandPacket* d_pkt, cudaStream_t s,
                                  float min_p) {
  constexpr int nblk = 256;
  float margin = 18.0f * fmaxf(0.05f, temperature);
  if (min_p > 0.0f && temperature > 0.0f) {
    if (min_p >= 1.0f) {
      margin = fminf(margin, 1e-3f);
    } else {
      const float mp_margin = -temperature * logf(min_p) + 1e-3f;
      margin = fminf(margin, mp_margin);
    }
  }
  logits_max_s1_kernel<<<nblk, 256, 0, s>>>(d_logits, V, d_blk_max);
  logits_max_s2_kernel<<<1, 256, 0, s>>>(d_blk_max, nblk, d_max_out, d_pkt);
  logits_compact_cutoff_kernel<<<nblk, 256, 0, s>>>(d_logits, V, d_max_out, margin, d_pkt);
}

__global__ void apply_repeat_penalty_batch_kernel(float* __restrict__ logits, int V,
                                                  const int32_t* __restrict__ uniq_ids_256,
                                                  const int32_t* __restrict__ n_uniq_arr,
                                                  float repeat_penalty, float presence_penalty) {
  const int r = blockIdx.x;
  const int n_uniq = n_uniq_arr[r];
  if (n_uniq <= 0) return;
  float* row_logits = logits + static_cast<size_t>(r) * V;
  const int32_t* row_ids = uniq_ids_256 + static_cast<size_t>(r) * 256;
  for (int i = threadIdx.x; i < n_uniq; i += blockDim.x) {
    const int32_t tid = row_ids[i];
    if (tid >= 0 && tid < V) {
      float lg = row_logits[tid];
      if (repeat_penalty > 1.0f) {
        lg = (lg > 0.0f) ? (lg / repeat_penalty) : (lg * repeat_penalty);
      }
      if (presence_penalty != 0.0f) {
        lg -= presence_penalty;
      }
      row_logits[tid] = lg;
    }
  }
}

__global__ void logits_max_s1_batch_kernel(const float* __restrict__ logits, int V,
                                           float* __restrict__ blk_max, int blk_stride) {
  const int r = blockIdx.y;
  const float* row_logits = logits + static_cast<size_t>(r) * V;
  float mx = -1e30f;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
    mx = fmaxf(mx, row_logits[i]);
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : -1e30f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) blk_max[static_cast<size_t>(r) * blk_stride + blockIdx.x] = v;
  }
}

__global__ void logits_max_s2_batch_kernel(const float* __restrict__ blk_max, int blk_stride, int n_blk,
                                           float* __restrict__ max_out,
                                           StochCandPacket* __restrict__ pkts) {
  const int r = blockIdx.x;
  const float* row_bm = blk_max + static_cast<size_t>(r) * blk_stride;
  float mx = -1e30f;
  for (int i = threadIdx.x; i < n_blk; i += blockDim.x) {
    mx = fmaxf(mx, row_bm[i]);
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : -1e30f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) {
      max_out[r] = v;
      pkts[r].count = 0;
    }
  }
}

__global__ void logits_compact_cutoff_batch_kernel(const float* __restrict__ logits, int V,
                                                   const float* __restrict__ max_ptr,
                                                   float margin,
                                                   StochCandPacket* __restrict__ pkts) {
  const int r = blockIdx.y;
  const float* row_logits = logits + static_cast<size_t>(r) * V;
  StochCandPacket* pkt = pkts + r;
  const float cutoff = max_ptr[r] - margin;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
    const float lg = row_logits[i];
    if (lg >= cutoff) {
      const int pos = atomicAdd(&pkt->count, 1);
      if (pos < kStochMaxCand) {
        pkt->vals[pos] = lg;
        pkt->ids[pos] = i;
      }
    }
  }
}

void launch_apply_repeat_penalty_batch(float* d_logits, int V, int R,
                                       const int32_t* d_uniq_ids_256, const int32_t* d_n_uniq,
                                       float repeat_penalty, cudaStream_t s,
                                       float presence_penalty) {
  if (R <= 0 || (repeat_penalty <= 1.0f && presence_penalty == 0.0f)) return;
  apply_repeat_penalty_batch_kernel<<<R, 256, 0, s>>>(
      d_logits, V, d_uniq_ids_256, d_n_uniq, repeat_penalty, presence_penalty);
}

void launch_logits_compact_cutoff_batch(const float* d_logits, int V, int R, float temperature,
                                        float* d_blk_max, int blk_stride, float* d_max_out,
                                        StochCandPacket* d_pkts, cudaStream_t s,
                                        float min_p) {
  if (R <= 0) return;
  constexpr int nblk = 256;
  float margin = 18.0f * fmaxf(0.05f, temperature);
  if (min_p > 0.0f && temperature > 0.0f) {
    if (min_p >= 1.0f) {
      margin = fminf(margin, 1e-3f);
    } else {
      const float mp_margin = -temperature * logf(min_p) + 1e-3f;
      margin = fminf(margin, mp_margin);
    }
  }
  const dim3 grid(nblk, R);
  logits_max_s1_batch_kernel<<<grid, 256, 0, s>>>(d_logits, V, d_blk_max, blk_stride);
  logits_max_s2_batch_kernel<<<R, 256, 0, s>>>(d_blk_max, blk_stride, nblk, d_max_out, d_pkts);
  logits_compact_cutoff_batch_kernel<<<grid, 256, 0, s>>>(d_logits, V, d_max_out, margin, d_pkts);
}

}  // namespace g4x::mtp
