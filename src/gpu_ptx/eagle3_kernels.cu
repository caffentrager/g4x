#include "gpu_ptx/eagle3_kernels.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace g4x::eagle3 {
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

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void quant_block_q8_1(float v, int blk_idx, int lane,
                                                 int8_t* q, float* d, int32_t* s) {
  const float amax = warp_max(fabsf(v));
  const float sc = amax / 127.0f;
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  int iv = max(-127, min(127, __float2int_rn(v * inv)));
  q[blk_idx * 32 + lane] = static_cast<int8_t>(iv);
  const int sum = __reduce_add_sync(0xffffffffu, iv);
  if (lane == 0) {
    d[blk_idx] = sc;
    s[blk_idx] = sum;
  }
}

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
  const float inv = sm_red[0];
  const int nblk = K >> 5;
  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = x[idx] * inv * w[idx];
    if (norm_out) norm_out[idx] = nv;
    quant_block_q8_1(nv, blk, lane, q, d, s);
  }
}

__global__ void norm_concat_q8_1_batch_kernel(const float* __restrict__ emb,
                                              const float* __restrict__ h,
                                              const float* __restrict__ w_in,
                                              const float* __restrict__ w_h,
                                              int R, int dim, float eps,
                                              float* __restrict__ res_out,
                                              int8_t* __restrict__ q,
                                              float* __restrict__ d,
                                              int32_t* __restrict__ s) {
  const int r = blockIdx.x;
  if (r >= R) return;
  constexpr int kWarps = 8;
  __shared__ float sm_red[2][kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* er = emb + static_cast<size_t>(r) * dim;
  const float* hr = h + static_cast<size_t>(r) * dim;
  float se = 0.0f, sh = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float ev = er[i], hv = hr[i];
    se += ev * ev;
    sh += hv * hv;
  }
  se = warp_sum(se);
  sh = warp_sum(sh);
  if (lane == 0) { sm_red[0][wid] = se; sm_red[1][wid] = sh; }
  __syncthreads();
  if (wid == 0) {
    float te = warp_sum((lane < kWarps) ? sm_red[0][lane] : 0.0f);
    float th = warp_sum((lane < kWarps) ? sm_red[1][lane] : 0.0f);
    if (lane == 0) {
      sm_red[0][0] = rsqrtf(te / static_cast<float>(dim) + eps);
      sm_red[1][0] = rsqrtf(th / static_cast<float>(dim) + eps);
    }
  }
  __syncthreads();
  const float inv_e = sm_red[0][0];
  const float inv_h = sm_red[1][0];
  const int nblk_half = dim >> 5;
  const int nblk_full = nblk_half * 2;
  int8_t* qr = q + static_cast<size_t>(r) * (2 * dim);
  float* dr = d + static_cast<size_t>(r) * nblk_full;
  int32_t* sr = s + static_cast<size_t>(r) * nblk_full;
  float* rr = res_out ? (res_out + static_cast<size_t>(r) * dim) : nullptr;

  for (int blk = wid; blk < nblk_half; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float ev = er[idx] * inv_e * w_in[idx];
    quant_block_q8_1(ev, blk, lane, qr, dr, sr);
    const float hv = hr[idx] * inv_h * w_h[idx];
    if (rr) rr[idx] = hv;
    quant_block_q8_1(hv, nblk_half + blk, lane, qr, dr, sr);
  }
}

__global__ void res_norm_q8_1_kernel(const float* __restrict__ res,
                                     const float* __restrict__ y,
                                     const float* __restrict__ w_next,
                                     int dim, float eps,
                                     float* __restrict__ mid_out,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ d,
                                     int32_t* __restrict__ s) {
  constexpr int kWarps = 8;
  __shared__ float sm_red[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float ss = 0.0f;
  for (int i = tid; i < dim; i += 256) {
    const float v = res[i] + y[i];
    mid_out[i] = v;
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (lane == 0) sm_red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = warp_sum((lane < kWarps) ? sm_red[lane] : 0.0f);
    if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = sm_red[0];
  const int nblk = dim >> 5;
  for (int blk = wid; blk < nblk; blk += kWarps) {
    const int idx = blk * 32 + lane;
    const float nv = mid_out[idx] * inv * w_next[idx];
    quant_block_q8_1(nv, blk, lane, q, d, s);
  }
}

__global__ void silu_mul_q8_1_kernel(const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     int K,
                                     int8_t* __restrict__ q,
                                     float* __restrict__ d,
                                     int32_t* __restrict__ s) {
  const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk >= (K >> 5)) return;
  const int idx = blk * 32 + lane;
  const float v = silu(gate[idx]) * up[idx];
  quant_block_q8_1(v, blk, lane, q, d, s);
}

__global__ void quantize_q8_1_batch_kernel(const float* __restrict__ x, int R, int K,
                                           int8_t* __restrict__ q,
                                           float* __restrict__ d,
                                           int32_t* __restrict__ s) {
  const int nblk = K >> 5;
  const int gblk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gblk >= R * nblk) return;
  quant_block_q8_1(x[gblk * 32 + lane], gblk, lane, q, d, s);
}

// Llama Neox half-split RoPE (theta=10000.0) on Q[n_q, hd] & K[n_kv, hd] + INT8 per-head KV write.
__global__ void rope_kv_write_i8_kernel(float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        int n_q, int n_kv, int hd,
                                        int pos0, int R, int kv_cap,
                                        float rope_theta,
                                        int8_t* __restrict__ k_i8,
                                        __half* __restrict__ k_sc,
                                        int8_t* __restrict__ v_i8,
                                        __half* __restrict__ v_sc) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int half = hd >> 1;
  const int pos = pos0 + r;
  const int slot = pos % kv_cap;
  const int tid = threadIdx.x;  // 0..half-1 (128 threads for hd=256)

  if (h < n_q && q != nullptr) {
    float* qh = q + (static_cast<size_t>(r) * n_q + h) * hd;
    const float q0 = qh[tid];
    const float q1 = qh[tid + half];
    const float freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(hd));
    const float ang = static_cast<float>(pos) * freq;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    qh[tid] = q0 * cs - q1 * sn;
    qh[tid + half] = q1 * cs + q0 * sn;
  }

  if (h < n_kv) {
    const float* kh = k + (static_cast<size_t>(r) * n_kv + h) * hd;
    const float* vh = v + (static_cast<size_t>(r) * n_kv + h) * hd;
    const float freq = powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(hd));
    const float ang = static_cast<float>(pos) * freq;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    const float k0 = kh[tid];
    const float k1 = kh[tid + half];
    const float rk0 = k0 * cs - k1 * sn;
    const float rk1 = k1 * cs + k0 * sn;
    const float vv0 = vh[tid];
    const float vv1 = vh[tid + half];

    // Block reduce amax over 128 threads (4 warps)
    __shared__ float sm_k[4], sm_v[4];
    const int lane = tid & 31, wid = tid >> 5;
    float ak = warp_max(fmaxf(fabsf(rk0), fabsf(rk1)));
    float av = warp_max(fmaxf(fabsf(vv0), fabsf(vv1)));
    if (lane == 0) { sm_k[wid] = ak; sm_v[wid] = av; }
    __syncthreads();
    if (tid == 0) {
      float mk = fmaxf(fmaxf(sm_k[0], sm_k[1]), fmaxf(sm_k[2], sm_k[3]));
      float mv = fmaxf(fmaxf(sm_v[0], sm_v[1]), fmaxf(sm_v[2], sm_v[3]));
      sm_k[0] = mk / 127.0f;
      sm_v[0] = mv / 127.0f;
    }
    __syncthreads();
    const float sk = sm_k[0], sv = sm_v[0];
    const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
    const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    const size_t base_kv = (static_cast<size_t>(slot) * n_kv + h);
    int8_t* ko = k_i8 + base_kv * hd;
    int8_t* vo = v_i8 + base_kv * hd;
    ko[tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(rk0 * ik))));
    ko[tid + half] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(rk1 * ik))));
    vo[tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv0 * iv))));
    vo[tid + half] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv1 * iv))));
    if (tid == 0) {
      k_sc[base_kv] = __float2half(sk);
      v_sc[base_kv] = __float2half(sv);
    }
  }
}

// 1 block per query head (n_q=16), 256 threads = 8 warps, hd=256 (1 elem/thread).
__global__ void causal_gqa_i8_kernel(const float* __restrict__ q,
                                     const int8_t* __restrict__ k_i8,
                                     const __half* __restrict__ k_sc,
                                     const int8_t* __restrict__ v_i8,
                                     const __half* __restrict__ v_sc,
                                     int pos, int kv_cap, int min_kv_pos,
                                     int n_q, int n_kv, int hd,
                                     float scale, float* __restrict__ out) {
  const int qh = blockIdx.x;
  const int g = n_q / n_kv;
  const int kvh = qh / g;
  const int tid = threadIdx.x;  // 0..255
  const int lane = tid & 31, wid = tid >> 5;
  int start = (pos + 1 > kv_cap) ? (pos + 1 - kv_cap) : 0;
  if (min_kv_pos > start) start = min_kv_pos;
  if (start > pos) start = pos;

  constexpr int kWarps = 8;
  __shared__ float sm_s[kWarps];
  __shared__ float sm_q[256];
  sm_q[tid] = q[qh * hd + tid] * scale;
  __syncthreads();

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;
  float acc = 0.0f;
  const float qv = sm_q[tid];

  for (int p = start; p <= pos; ++p) {
    const int slot = p % kv_cap;
    const size_t base = static_cast<size_t>(slot) * n_kv + kvh;
    const float ks = __half2float(k_sc[base]);
    const float vs = __half2float(v_sc[base]);
    const float kv = static_cast<float>(k_i8[base * hd + tid]) * ks;
    const float dot_w = warp_sum(qv * kv);
    if (lane == 0) sm_s[wid] = dot_w;
    __syncthreads();
    const float score = sm_s[0] + sm_s[1] + sm_s[2] + sm_s[3] + sm_s[4] + sm_s[5] + sm_s[6] + sm_s[7];
    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
    const float wt = expf(score - m_new);
    m_max = m_new;
    l_sum = l_sum * alpha + wt;
    acc = acc * alpha + wt * static_cast<float>(v_i8[base * hd + tid]) * vs;
    __syncthreads();
  }
  const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  out[qh * hd + tid] = acc * inv;
}

template <int kWarps = 8>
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
  const int nblk = K >> 5;
  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (K >> 1));
  const __half* ws_row = wsc + static_cast<size_t>(r) * nblk;
  const int4* x4 = reinterpret_cast<const int4*>(xq);
  float sum = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    sum += q4_0_block_dot(__ldg(wq_row + b), __ldg(ws_row + b),
                          __ldg(x4 + 2 * b), __ldg(x4 + 2 * b + 1),
                          __ldg(xd + b), __ldg(xs + b));
  }
  sum = warp_sum(sum);
  if (lane == 0) y[r] = sum;
}

// Each warp computes 1 output row M across up to 4 input tokens simultaneously (reads weight ONCE!).
template <int kWarps = 8, int kTileR = 4>
__global__ void q4_0_mm_tile_kernel(const uint8_t* __restrict__ qs,
                                    const __half* __restrict__ wsc,
                                    int M, int K, int R, int r0,
                                    const int8_t* __restrict__ xq,
                                    const float* __restrict__ xd,
                                    const int32_t* __restrict__ xs,
                                    float* __restrict__ y) {
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const int nblk = K >> 5;
  const int rc = min(kTileR, R - r0);
  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (K >> 1));
  const __half* ws_row = wsc + static_cast<size_t>(r) * nblk;

  float acc[kTileR] = {};
  for (int b = lane; b < nblk; b += 32) {
    const uint4 qv = __ldg(wq_row + b);
    const __half wd = __ldg(ws_row + b);
#pragma unroll
    for (int t = 0; t < kTileR; ++t) {
      if (t < rc) {
        const size_t ro = static_cast<size_t>(r0 + t) * nblk;
        const int4* x4 = reinterpret_cast<const int4*>(xq + ro * 32);
        acc[t] += q4_0_block_dot(qv, wd, __ldg(x4 + 2 * b), __ldg(x4 + 2 * b + 1),
                                 __ldg(xd + ro + b), __ldg(xs + ro + b));
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kTileR; ++t) {
    const float v = warp_sum(acc[t]);
    if (lane == 0 && t < rc) {
      y[static_cast<size_t>(r0 + t) * M + r] = v;
    }
  }
}

__global__ void q4_0_lm_argmax_s1_kernel(const uint8_t* __restrict__ qs,
                                         const __half* __restrict__ wsc,
                                         int V, int K,
                                         const int32_t* __restrict__ d2t_vocab,
                                         const int8_t* __restrict__ xq,
                                         const float* __restrict__ xd,
                                         const int32_t* __restrict__ xs,
                                         float* __restrict__ blk_val,
                                         int32_t* __restrict__ blk_idx,
                                         float* __restrict__ blk_lse) {
  constexpr int kWarps = 8;
  __shared__ float sm_v[kWarps];
  __shared__ int32_t sm_i[kWarps];
  __shared__ float sm_l[kWarps];

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nblk = K >> 5;
  const int4* x4 = reinterpret_cast<const int4*>(xq);

  float best_v = -FLT_MAX;
  int32_t best_i = 0;
  float lse_m = -FLT_MAX;
  float lse_s = 0.0f;

  const int stride = gridDim.x * kWarps;
  for (int row = blockIdx.x * kWarps + wid; row < V; row += stride) {
    const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(row) * (K >> 1));
    const __half* ws_row = wsc + static_cast<size_t>(row) * nblk;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
      sum += q4_0_block_dot(__ldg(wq_row + b), __ldg(ws_row + b),
                            __ldg(x4 + 2 * b), __ldg(x4 + 2 * b + 1),
                            __ldg(xd + b), __ldg(xs + b));
    }
    const float logit = warp_sum(sum);
    if (lane == 0) {
      if (logit > best_v) {
        best_v = logit;
        best_i = d2t_vocab ? d2t_vocab[row] : row;
      }
      const float nm = fmaxf(lse_m, logit);
      lse_s = (lse_m == -FLT_MAX) ? 1.0f : (lse_s * expf(lse_m - nm) + expf(logit - nm));
      lse_m = nm;
    }
  }
  if (lane == 0) {
    sm_v[wid] = best_v;
    sm_i[wid] = best_i;
    sm_l[wid] = (lse_s > 0.0f) ? (lse_m + logf(lse_s)) : -FLT_MAX;
  }
  __syncthreads();
  if (wid == 0 && lane == 0) {
    float bv = sm_v[0];
    int32_t bi = sm_i[0];
    float lm = sm_l[0];
    float ls = (lm > -FLT_MAX * 0.5f) ? 1.0f : 0.0f;
    for (int w = 1; w < kWarps; ++w) {
      if (sm_v[w] > bv) { bv = sm_v[w]; bi = sm_i[w]; }
      if (sm_l[w] > -FLT_MAX * 0.5f) {
        const float nm = fmaxf(lm, sm_l[w]);
        ls = (ls > 0.0f ? ls * expf(lm - nm) : 0.0f) + expf(sm_l[w] - nm);
        lm = nm;
      }
    }
    blk_val[blockIdx.x] = bv;
    blk_idx[blockIdx.x] = bi;
    blk_lse[blockIdx.x] = (ls > 0.0f) ? (lm + logf(ls)) : -FLT_MAX;
  }
}

__global__ void q4_0_lm_argmax_s2_kernel(const float* __restrict__ blk_val,
                                         const int32_t* __restrict__ blk_idx,
                                         const float* __restrict__ blk_lse,
                                         int n_blocks,
                                         int32_t* __restrict__ out_tok,
                                         float* __restrict__ out_prob) {
  if (threadIdx.x != 0) return;
  float bv = blk_val[0];
  int32_t bi = blk_idx[0];
  float lm = blk_lse[0];
  float ls = (lm > -FLT_MAX * 0.5f) ? 1.0f : 0.0f;
  for (int i = 1; i < n_blocks; ++i) {
    if (blk_val[i] > bv) { bv = blk_val[i]; bi = blk_idx[i]; }
    if (blk_lse[i] > -FLT_MAX * 0.5f) {
      const float nm = fmaxf(lm, blk_lse[i]);
      ls = (ls > 0.0f ? ls * expf(lm - nm) : 0.0f) + expf(blk_lse[i] - nm);
      lm = nm;
    }
  }
  const float lse = (ls > 0.0f) ? (lm + logf(ls)) : bv;
  *out_tok = bi;
  *out_prob = expf(bv - lse);
}

}  // namespace

void launch_rms_norm_q8_1(const float* d_x, const float* d_w, int K, float eps,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          float* d_norm_out, cudaStream_t s) {
  rms_norm_q8_1_kernel<<<1, 256, 0, s>>>(d_x, d_w, K, eps, d_q, d_d, d_s, d_norm_out);
}

void launch_norm_concat_q8_1(const float* d_emb, const float* d_h,
                             const float* d_w_in, const float* d_w_h,
                             int dim, float eps, float* d_res_out,
                             int8_t* d_q, float* d_d, int32_t* d_s,
                             cudaStream_t s) {
  norm_concat_q8_1_batch_kernel<<<1, 256, 0, s>>>(d_emb, d_h, d_w_in, d_w_h, 1, dim, eps, d_res_out, d_q, d_d, d_s);
}

void launch_norm_concat_q8_1_batch(const float* d_emb, const float* d_h,
                                   const float* d_w_in, const float* d_w_h,
                                   int R, int dim, float eps,
                                   int8_t* d_q, float* d_d, int32_t* d_s,
                                   cudaStream_t s) {
  if (R <= 0) return;
  norm_concat_q8_1_batch_kernel<<<R, 256, 0, s>>>(d_emb, d_h, d_w_in, d_w_h, R, dim, eps, nullptr, d_q, d_d, d_s);
}

void launch_res_norm_q8_1(const float* d_res, const float* d_o,
                          const float* d_w_post, int dim, float eps,
                          float* d_mid_out,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          cudaStream_t s) {
  res_norm_q8_1_kernel<<<1, 256, 0, s>>>(d_res, d_o, d_w_post, dim, eps, d_mid_out, d_q, d_d, d_s);
}

void launch_silu_mul_q8_1(const float* d_gate, const float* d_up, int K,
                          int8_t* d_q, float* d_d, int32_t* d_s,
                          cudaStream_t s) {
  const int nblk = K >> 5;
  const int grid = (nblk + 7) / 8;
  silu_mul_q8_1_kernel<<<grid, 256, 0, s>>>(d_gate, d_up, K, d_q, d_d, d_s);
}

void launch_res_add_norm_q8_1(const float* d_mid, const float* d_down,
                              const float* d_w_norm, int dim, float eps,
                              float* d_next_out,
                              int8_t* d_q, float* d_d, int32_t* d_s,
                              cudaStream_t s) {
  res_norm_q8_1_kernel<<<1, 256, 0, s>>>(d_mid, d_down, d_w_norm, dim, eps, d_next_out, d_q, d_d, d_s);
}

void launch_rope_kv_write_i8(float* d_q, const float* d_k, const float* d_v,
                             int n_q, int n_kv, int hd, int pos, int kv_cap,
                             float rope_theta,
                             int8_t* d_k_i8, __half* d_k_sc,
                             int8_t* d_v_i8, __half* d_v_sc,
                             cudaStream_t s) {
  dim3 grid(max(n_q, n_kv), 1);
  rope_kv_write_i8_kernel<<<grid, hd >> 1, 0, s>>>(
      d_q, d_k, d_v, n_q, n_kv, hd, pos, 1, kv_cap, rope_theta,
      d_k_i8, d_k_sc, d_v_i8, d_v_sc);
}

void launch_rope_kv_write_i8_batch(const float* d_k, const float* d_v,
                                   int R, int n_kv, int hd, int pos0, int kv_cap,
                                   float rope_theta,
                                   int8_t* d_k_i8, __half* d_k_sc,
                                   int8_t* d_v_i8, __half* d_v_sc,
                                   cudaStream_t s) {
  if (R <= 0) return;
  dim3 grid(n_kv, R);
  rope_kv_write_i8_kernel<<<grid, hd >> 1, 0, s>>>(
      nullptr, d_k, d_v, 0, n_kv, hd, pos0, R, kv_cap, rope_theta,
      d_k_i8, d_k_sc, d_v_i8, d_v_sc);
}

void launch_causal_gqa_i8(const float* d_q,
                          const int8_t* d_k_i8, const __half* d_k_sc,
                          const int8_t* d_v_i8, const __half* d_v_sc,
                          int pos, int kv_cap, int n_q, int n_kv, int hd,
                          float scale, float* d_out, cudaStream_t s,
                          int min_kv_pos) {
  causal_gqa_i8_kernel<<<n_q, hd, 0, s>>>(
      d_q, d_k_i8, d_k_sc, d_v_i8, d_v_sc, pos, kv_cap, min_kv_pos, n_q, n_kv, hd, scale, d_out);
}

void launch_quantize_q8_1_batch(const float* d_x, int R, int K,
                                int8_t* d_q, float* d_d, int32_t* d_s,
                                cudaStream_t s) {
  const int tot = R * (K >> 5);
  const int grid = (tot + 7) / 8;
  quantize_q8_1_batch_kernel<<<grid, 256, 0, s>>>(d_x, R, K, d_q, d_d, d_s);
}

void launch_q4_0_gemv(const uint8_t* d_qs, const __half* d_wsc, int M, int K,
                      const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                      float* d_y, cudaStream_t s) {
  const int grid = (M + 7) / 8;
  q4_0_gemv_kernel<8><<<grid, 256, 0, s>>>(d_qs, d_wsc, M, K, d_xq, d_xd, d_xs, d_y);
}

void launch_q4_0_mm_batch(const uint8_t* d_qs, const __half* d_wsc, int M, int K, int R,
                          const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                          float* d_y, cudaStream_t s) {
  const int grid = (M + 7) / 8;
  for (int r0 = 0; r0 < R; r0 += 4) {
    q4_0_mm_tile_kernel<8, 4><<<grid, 256, 0, s>>>(d_qs, d_wsc, M, K, R, r0, d_xq, d_xd, d_xs, d_y);
  }
}

void launch_q4_0_lm_head_argmax_prob(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                     const int32_t* d_d2t_vocab,
                                     const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                     float* d_blk_val, int32_t* d_blk_idx, float* d_blk_lse,
                                     int32_t* d_out_tok, float* d_out_prob,
                                     cudaStream_t s) {
  constexpr int nblk = 256;
  q4_0_lm_argmax_s1_kernel<<<nblk, 256, 0, s>>>(
      d_qs, d_wsc, V, K, d_d2t_vocab, d_xq, d_xd, d_xs, d_blk_val, d_blk_idx, d_blk_lse);
  q4_0_lm_argmax_s2_kernel<<<1, 32, 0, s>>>(
      d_blk_val, d_blk_idx, d_blk_lse, nblk, d_out_tok, d_out_prob);
}

void launch_q4_0_lm_head_logits(const uint8_t* d_qs, const __half* d_wsc, int V, int K,
                                const int8_t* d_xq, const float* d_xd, const int32_t* d_xs,
                                float* d_logits_out, cudaStream_t s) {
  const int grid = (V + 7) / 8;
  q4_0_gemv_kernel<8><<<grid, 256, 0, s>>>(d_qs, d_wsc, V, K, d_xq, d_xd, d_xs, d_logits_out);
}

}  // namespace g4x::eagle3
