#include "gpu_ptx/turboquant_kv.h"
#include "g4x/gemma4_ops.h"
#include "g4x/spec.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace g4x::tq {
namespace {

__constant__ float c_tq_inv_freq_swa[128];
__constant__ float c_tq_inv_freq_glob[64];
static bool g_tq_rope_ready = false;

// Exact N(0,1) Lloyd-Max centroids (3-bit for K, 4-bit for V)
__constant__ float c_tq3[8] = {
    -2.15195f, -1.34394f, -0.75601f, -0.24509f,
    +0.24509f, +0.75601f, +1.34394f, +2.15195f
};

__constant__ float c_tq4[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25624f,
    -0.94235f, -0.65676f, -0.38807f, -0.12840f,
    +0.12840f, +0.38807f, +0.65676f, +0.94235f,
    +1.25624f, +1.61805f, +2.06902f, +2.73259f
};

// Deterministic random sign bitmasks (1 bit/dim, 32 bits/word)
__constant__ uint32_t c_s1_256[8] = {
    0x9e3779b9u, 0xbf58476du, 0x94d049bbu, 0x2545f491u,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};
__constant__ uint32_t c_s2_256[8] = {
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u
};
__constant__ uint32_t c_s1_512[16] = {
    0x9e3779b9u, 0xbf58476du, 0x94d049bbu, 0x2545f491u,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u
};

// Exact QJL inner-product scale for d=256: sqrt(pi/2) / sqrt(256)
constexpr float kQjlScale256 = 0.07833213358f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v) {
  constexpr int kW = kThreads >> 5;
  __shared__ float sm[kW];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  float tot = (tid < kW) ? sm[tid] : 0.0f;
  if (wid == 0) {
#pragma unroll
    for (int o = kW >> 1; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float apply_sign_bit(float v, uint32_t word, int bit) {
  return (word & (1u << bit)) ? v : -v;
}

// Fast in-register 256-pt orthonormal FWHT (32 lanes x 8 elems/lane, 0 SMEM, 0 barriers!)
__device__ __forceinline__ void fwht_256_warp(float v[8]) {
  float a, b;
  // Intra-lane stride 1
  a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
  a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
  a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
  a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
  // Intra-lane stride 2
  a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
  a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
  a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
  a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
  // Intra-lane stride 4
  a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
  a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
  a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
  a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const float sgn = (lane & m) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], m);
      v[i] = other + sgn * v[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;  // 1 / sqrt(256)
}

// Fast in-register 512-pt orthonormal FWHT (32 lanes x 16 elems/lane, 0 SMEM, 0 barriers!)
__device__ __forceinline__ void fwht_512_warp(float v[16]) {
#pragma unroll
  for (int stride = 1; stride <= 8; stride <<= 1) {
#pragma unroll
    for (int base = 0; base < 16; base += 2 * stride) {
#pragma unroll
      for (int j = 0; j < stride; ++j) {
        const float a = v[base + j];
        const float b = v[base + j + stride];
        v[base + j] = a + b;
        v[base + j + stride] = a - b;
      }
    }
  }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const float sgn = (lane & m) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], m);
      v[i] = other + sgn * v[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= 0.0441941738f;  // 1 / sqrt(512)
}

__device__ __forceinline__ void apply_s1_256(float v[8], int lane) {
  const uint32_t w = c_s1_256[lane >> 2];
  const int b0 = (lane & 3) * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = apply_sign_bit(v[i], w, b0 + i);
}

__device__ __forceinline__ void apply_s2_256(float v[8], int lane) {
  const uint32_t w = c_s2_256[lane >> 2];
  const int b0 = (lane & 3) * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = apply_sign_bit(v[i], w, b0 + i);
}

__device__ __forceinline__ void apply_s1_512(float v[16], int lane) {
  const uint32_t w = c_s1_512[lane >> 1];
  const int b0 = (lane & 1) * 16;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = apply_sign_bit(v[i], w, b0 + i);
}

__device__ __forceinline__ uint32_t quant_tq3(float x) {
  return (x >= -1.74794f) + (x >= -1.04997f) + (x >= -0.50055f) +
         (x >=  0.0f)     + (x >=  0.50055f) + (x >=  1.04997f) + (x >= 1.74794f);
}

__device__ __forceinline__ uint32_t quant_tq4(float x) {
  return (x >= -2.40081f) + (x >= -1.84354f) + (x >= -1.43715f) + (x >= -1.09930f) +
         (x >= -0.79956f) + (x >= -0.52242f) + (x >= -0.25824f) + (x >=  0.0f) +
         (x >=  0.25824f) + (x >=  0.52242f) + (x >=  0.79956f) + (x >=  1.09930f) +
         (x >=  1.43715f) + (x >=  1.84354f) + (x >=  2.40081f);
}

__device__ __forceinline__ float get_sign_bit(const uint32_t* bits, int idx) {
  return ((bits[idx >> 5] >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

template <int kRot, int kThreads>
__device__ void inv_rot_smem(float* sh, const uint32_t* signs, int sign_base, int width) {
  static_assert(kRot == 128);
  const float scale = 0.0883883476f;  // 1 / sqrt(128)
  const int nblk = width / kRot;
  for (int b = 0; b < nblk; ++b) {
    float* p = sh + b * kRot;
    for (int h = 1; h < kRot; h <<= 1) {
      for (int idx = threadIdx.x; idx < (kRot >> 1); idx += kThreads) {
        const int g = idx / h;
        const int j = idx % h;
        const int lo = g * (2 * h) + j;
        const int hi = lo + h;
        const float u = p[lo];
        const float v = p[hi];
        p[lo] = u + v;
        p[hi] = u - v;
      }
      __syncthreads();
    }
    for (int i = threadIdx.x; i < kRot; i += kThreads) {
      p[i] = p[i] * scale * get_sign_bit(signs, sign_base + b * kRot + i);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint32_t pack_h2(__half a, __half b) {
  __half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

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

// ============================================================================
// Store Kernel: Fused Q/K inv_rot + RMSNorm + RoPE + TurboQuant KV Encode
// ============================================================================
template <int kThreads>
__global__ void qk_norm_rope_kv_store_tq4_kernel(
    const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const uint32_t* __restrict__ q_out_signs,
    const uint32_t* __restrict__ k_out_signs,
    const uint32_t* __restrict__ v_out_signs,
    int n_q, int n_kv, int hd, int rot_pairs,
    float eps, int pos0, int kv_cap, bool k_eq_v,
    int q_row_stride, int kv_row_stride,
    const int32_t* d_tree_pos,
    float* __restrict__ q_out,
    uint8_t* __restrict__ k_tq4, __half* __restrict__ k_sc, __half* __restrict__ k_qjl_sc,
    uint8_t* __restrict__ v_tq4, __half* __restrict__ v_sc) {
  const int item = blockIdx.x;
  const int row = blockIdx.y;
  const int pos = d_tree_pos ? d_tree_pos[row] : (pos0 + row);
  const int slot = (pos0 + row) % kv_cap;
  const int half = hd >> 1;
  const float* inv_freq = (hd == 512) ? c_tq_inv_freq_glob : c_tq_inv_freq_swa;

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
    // Global k_eq_v (hd=512): unit-RMSNorm -> S1*FWHT512 -> 4-bit Lloyd-Max (256 B/head + 2 B scale)
    float lss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += kThreads) {
      const float vn = sh[i] * inv;
      sh[i] = vn;
      lss += vn * vn;
    }
    const float sigma = sqrtf(fmaxf(block_sum<kThreads>(lss) / 512.0f, 1e-12f));
    const float inv_sig = 1.0f / sigma;
    __syncthreads();
    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = sh[lane * 16 + i];
      apply_s1_512(v, lane);
      fwht_512_warp(v);
      uint32_t pk0 = 0u, pk1 = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) pk0 |= (quant_tq4(v[i] * inv_sig) << (i * 4));
#pragma unroll
      for (int i = 0; i < 8; ++i) pk1 |= (quant_tq4(v[i + 8] * inv_sig) << (i * 4));
      reinterpret_cast<uint2*>(v_tq4 + kv_head_idx * 256)[lane] = make_uint2(pk0, pk1);
      if (lane == 0) v_sc[kv_head_idx] = __float2half_rn(sigma);
    }
    return;
  }

  // SWA (hd=256):
  // K: RMSNorm(k_norm) + RoPE -> S1*FWHT256 -> 3-bit LM + 1-bit QJL(FWHT256(S2*r_rot)) (128 B + 4 B)
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = sh[i] * inv * k_norm[i];
  __syncthreads();
  for (int d = threadIdx.x; d < half; d += kThreads) {
    const float x0 = sh[d];
    const float x1 = sh[d + half];
    if (d < rot_pairs) {
      float si, co;
      sincosf(static_cast<float>(pos) * inv_freq[d], &si, &co);
      sh[d] = x0 * co - x1 * si;
      sh[d + half] = x1 * co + x0 * si;
    }
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float kv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kv[i] = sh[lane * 8 + i];
    apply_s1_256(kv, lane);
    fwht_256_warp(kv);
    float ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss_k += kv[i] * kv[i];
    const float sigma_k = sqrtf(fmaxf(warp_sum(ss_k) * (1.0f / 256.0f), 1e-12f));
    const float inv_sk = 1.0f / sigma_k;

    uint32_t idx[8];
    float rr[8];
    float ss_r = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      idx[i] = quant_tq3(kv[i] * inv_sk);
      rr[i] = kv[i] - sigma_k * c_tq3[idx[i]];
      ss_r += rr[i] * rr[i];
    }
    const float gamma = sqrtf(fmaxf(warp_sum(ss_r), 0.0f));

    // QJL directly in rotated space: z = FWHT_256(S2 * r_rot)
    apply_s2_256(rr, lane);
    fwht_256_warp(rr);

    uint32_t pk = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t qbit = (rr[i] >= 0.0f) ? 8u : 0u;
      pk |= ((idx[i] | qbit) << (i * 4));
    }
    reinterpret_cast<uint32_t*>(k_tq4 + kv_head_idx * 128)[lane] = pk;
    if (lane == 0) {
      k_sc[kv_head_idx] = __float2half_rn(sigma_k);
      k_qjl_sc[kv_head_idx] = __float2half_rn(gamma * kQjlScale256);
    }
  }

  __syncthreads();
  // V: inv_rot_128 + unit-RMSNorm -> S1*FWHT256 -> 4-bit LM (128 B + 2 B)
  const float* vsrc = v_raw + static_cast<size_t>(row) * kv_row_stride + static_cast<size_t>(h) * hd;
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = vsrc[i];
  __syncthreads();
  if (v_out_signs) inv_rot_smem<128, kThreads>(sh, v_out_signs, h * hd, hd);
  float vss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += kThreads) {
    const float vv = sh[i];
    vss += vv * vv;
  }
  const float vinv = rsqrtf(block_sum<kThreads>(vss) / static_cast<float>(hd) + eps);
  for (int i = threadIdx.x; i < hd; i += kThreads) sh[i] = sh[i] * vinv;
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) vv[i] = sh[lane * 8 + i];
    apply_s1_256(vv, lane);
    fwht_256_warp(vv);
    float ss_v = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss_v += vv[i] * vv[i];
    const float sigma_v = sqrtf(fmaxf(warp_sum(ss_v) * (1.0f / 256.0f), 1e-12f));
    const float inv_sv = 1.0f / sigma_v;
    uint32_t pk = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) pk |= (quant_tq4(vv[i] * inv_sv) << (i * 4));
    reinterpret_cast<uint32_t*>(v_tq4 + kv_head_idx * 128)[lane] = pk;
    if (lane == 0) v_sc[kv_head_idx] = __float2half_rn(sigma_v);
  }
}

// ============================================================================
// Decode / Verify Attention: SWA (hd=256) — ZERO FWHT inside KV loop!
// ============================================================================
__global__ void gqa_attn_tq4_swa_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_tq4, const __half* __restrict__ k_sc, const __half* __restrict__ k_qjl_sc,
    const uint8_t* __restrict__ v_tq4, const __half* __restrict__ v_sc,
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

  // Load Q and pre-rotate ONCE per head: q_rot = FWHT(S1 * q), q_qjl = FWHT(S2 * q_rot)
  float q_rot[8], q_qjl[8];
  const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_q + qh) * kHd);
  const float4 qa = q4[lane * 2 + 0];
  const float4 qb = q4[lane * 2 + 1];
  q_rot[0] = qa.x; q_rot[1] = qa.y; q_rot[2] = qa.z; q_rot[3] = qa.w;
  q_rot[4] = qb.x; q_rot[5] = qb.y; q_rot[6] = qb.z; q_rot[7] = qb.w;
  apply_s1_256(q_rot, lane);
  fwht_256_warp(q_rot);
#pragma unroll
  for (int i = 0; i < 8; ++i) q_qjl[i] = q_rot[i];
  apply_s2_256(q_qjl, lane);
  fwht_256_warp(q_qjl);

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

  for (int t = t0 + wid; t < t1; t += kWarps) {
    if (d_tree_mask && t >= kv_end0) {
      if (!((my_mask >> (t - kv_end0)) & 1u)) continue;
    }
    const int slot = t % kv_cap;
    const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
    const uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(k_tq4 + hidx * 128) + lane);
    float dot_lm = 0.0f;
    float dot_qj = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t nib = (kw >> (i * 4)) & 15u;
      dot_lm = fmaf(q_rot[i], c_tq3[nib & 7u], dot_lm);
      dot_qj += (nib & 8u) ? q_qjl[i] : -q_qjl[i];
    }
    const float ksc = __half2float(__ldg(k_sc + hidx));
    const float qsc = __half2float(__ldg(k_qjl_sc + hidx));
    const float score = warp_sum(dot_lm) * ksc + warp_sum(dot_qj) * qsc;

    const float m_new = fmaxf(m_w, score);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
    const float p = expf(score - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

    const float pv = p * __half2float(__ldg(v_sc + hidx));
    const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(v_tq4 + hidx * 128) + lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t nib = (vw >> (i * 4)) & 15u;
      acc[i] = fmaf(pv, c_tq4[nib], acc[i] * alpha);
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
    float out_v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) v += sm_acc[w][lane * 8 + i] * ws[w];
      out_v[i] = v;
    }
    // Single inverse FWHT at the very end! (0 FWHTs inside the KV loop!)
    fwht_256_warp(out_v);
    apply_s1_256(out_v, lane);

    if (n_splits == 1) {
      const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
      float* outr = out + (static_cast<size_t>(row) * n_q + qh) * kHd;
#pragma unroll
      for (int i = 0; i < 8; ++i) outr[lane * 8 + i] = out_v[i] * inv_l;
    } else {
      float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
      if (lane == 0) { sb[0] = g_m; sb[1] = g_l; }
#pragma unroll
      for (int i = 0; i < 8; ++i) sb[2 + lane * 8 + i] = out_v[i];
    }
  }
}

// ============================================================================
// Decode / Verify Attention: Global k_eq_v (hd=512, in-register FWHT512 + RoPE)
// ============================================================================
__global__ void gqa_attn_tq4_glob_keqv_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ v_tq4, const __half* __restrict__ v_sc,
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

  // Lane l owns contiguous dims [l*16 .. l*16+15].
  // Lanes 0..3 own rotated lo (0..63), lanes 16..19 own rotated hi (256..319).
  float q_reg[16];
  const float* qr = q + (static_cast<size_t>(row) * n_q + qh) * kHd + lane * 16;
  const bool is_rot_lo = (lane < 4);
  const bool is_rot_hi = (lane >= 16 && lane < 20);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float qv = qr[j];
    const float kn = k_norm[lane * 16 + j];
    q_reg[j] = (is_rot_lo || is_rot_hi) ? qv : (qv * kn);
  }
  float kn_reg[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) kn_reg[j] = k_norm[lane * 16 + j];

  float acc[16] = {};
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
    const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_tq4 + hidx * 256) + lane);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = c_tq4[(vw.x >> (i * 4)) & 15u];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i + 8] = c_tq4[(vw.y >> (i * 4)) & 15u];
    fwht_512_warp(v);
    apply_s1_512(v, lane);

    float dot = 0.0f;
    const float tf = static_cast<float>(rope_t);
    if (is_rot_lo || is_rot_hi) {
      const int p_base = (lane & 3) * 16;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float vk = v[j] * kn_reg[j];
        const float partner = __shfl_xor_sync(0x000f000fu, vk, 16);
        float si, co;
        __sincosf(tf * c_tq_inv_freq_glob[p_base + j], &si, &co);
        const float k_rot = is_rot_lo ? (vk * co - partner * si) : (vk * co + partner * si);
        dot = fmaf(q_reg[j], k_rot, dot);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        // Keep warp uniform for __shfl_xor_sync outside branch? Wait: only lanes 0..3 and 16..19 match!
        // Use mask (0x000f000fu) inside the branch above so there is NO warp deadlock!
        dot = fmaf(q_reg[j], v[j], dot);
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
    for (int j = 0; j < 16; ++j) acc[j] = fmaf(pv, v[j], acc[j] * alpha);
  }

  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_acc[kWarps][kHd];
  if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
#pragma unroll
  for (int j = 0; j < 16; ++j) sm_acc[wid][lane * 16 + j] = acc[j];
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
      for (int j = 0; j < 16; ++j) {
        float vv = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) vv += sm_acc[w][lane * 16 + j] * ws[w];
        outr[lane * 16 + j] = vv * inv_l;
      }
    } else {
      float* sb = split_buf + static_cast<size_t>((row * n_q + qh) * n_splits + sp) * (kHd + 2);
      if (lane == 0) { sb[0] = g_m; sb[1] = g_l; }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float vv = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) vv += sm_acc[w][lane * 16 + j] * ws[w];
        sb[2 + lane * 16 + j] = vv;
      }
    }
  }
}

__global__ void tq_split_merge_kernel(const float* __restrict__ split_buf,
                                      int n_q, int hd, int n_splits, float* __restrict__ out) {
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row * n_q + qh) * n_splits;
  __shared__ float sm_w[g4x::ops::kAttnMaxSplits];
  __shared__ float sm_inv_l;
  if (tid == 0) {
    float g_m = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
      g_m = fmaxf(g_m, split_buf[(base + sp) * (hd + 2)]);
    }
    float g_l = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float* sb = split_buf + (base + sp) * (hd + 2);
      const float w = (sb[0] > -FLT_MAX) ? expf(sb[0] - g_m) : 0.0f;
      sm_w[sp] = w;
      g_l += sb[1] * w;
    }
    sm_inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  }
  __syncthreads();
  const float inv_l = sm_inv_l;
  float* outr = out + (static_cast<size_t>(row) * n_q + qh) * hd;
  for (int d = tid; d < hd; d += blockDim.x) {
    float v = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float w = sm_w[sp];
      if (w != 0.0f) {
        const float* sb = split_buf + (base + sp) * (hd + 2);
        v += sb[2 + d] * w;
      }
    }
    outr[d] = v * inv_l;
  }
}

// ============================================================================
// Prefill SWA FP16 Tensor Core FA2 (hd=256, TurboQuant KV decode in warp!)
// ============================================================================
__global__ void gqa_prefill_swa_tq4_tc_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_tq4, const __half* __restrict__ k_sc, const __half* __restrict__ k_qjl_sc,
    const uint8_t* __restrict__ v_tq4, const __half* __restrict__ v_sc,
    int R, int n_q, int n_kv, int kv_end0, int kv_cap, int window,
    float* __restrict__ out) {
  constexpr int kWarps = 4;
  constexpr int kHd = 256;
  constexpr int kPad = 8;
  constexpr int kBc = 16;

  __shared__ __half sm_k[kBc][kHd + kPad];
  __shared__ __half sm_v[kBc][kHd + kPad];
  __shared__ float sm_s[kWarps][16][16];
  __shared__ __half sm_p[16][16];
  __shared__ float sm_m[16];
  __shared__ float sm_l[16];
  __shared__ float sm_alpha[16];

  const int kvh = blockIdx.x;
  const int row0 = blockIdx.y * 8;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int d_base = wid * 64;

  if (tid < 16) {
    sm_m[tid] = -FLT_MAX;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 0.0f;
  }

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

  float o0[8] = {}, o1[8] = {}, o2[8] = {}, o3[8] = {};
  const int row_max = min(R - 1, row0 + 7);
  const int kv_end_max = kv_end0 + row_max;
  const int t_start_min = (window > 0 && (kv_end0 + row0) >= window) ? (kv_end0 + row0 - window + 1) : 0;

  for (int tb = t_start_min; tb <= kv_end_max; tb += kBc) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int tk = pass * 4 + wid;
      const int lt = tb + tk;
      if (lt <= kv_end_max) {
        const int slot = lt % kv_cap;
        const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
        const float ksc = __half2float(__ldg(k_sc + hidx));
        const float qsc = __half2float(__ldg(k_qjl_sc + hidx));
        const float vsc = __half2float(__ldg(v_sc + hidx));
        const uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(k_tq4 + hidx * 128) + lane);
        const uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(v_tq4 + hidx * 128) + lane);

        float kr[8], qz[8], vr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t knib = (kw >> (i * 4)) & 15u;
          kr[i] = c_tq3[knib & 7u] * ksc;
          qz[i] = (knib & 8u) ? qsc : -qsc;
          vr[i] = c_tq4[(vw >> (i * 4)) & 15u] * vsc;
        }
        // Unbiased QJL residual reconstruction in rotated space, then inverse S1*FWHT256
        fwht_256_warp(qz);
        apply_s2_256(qz, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) kr[i] += qz[i];
        fwht_256_warp(kr);
        apply_s1_256(kr, lane);

        fwht_256_warp(vr);
        apply_s1_256(vr, lane);

        __half* kd = &sm_k[tk][lane * 8];
        __half* vd = &sm_v[tk][lane * 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kd[i] = __float2half_rn(kr[i]);
          vd[i] = __float2half_rn(vr[i]);
        }
      } else {
        uint4 zero = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm_k[tk][lane * 8]) = zero;
        *reinterpret_cast<uint4*>(&sm_v[tk][lane * 8]) = zero;
      }
    }
    __syncthreads();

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

// ============================================================================
// Prefill Global k_eq_v Strip Conversion (32T = 1 warp/token, 0 barriers!)
// ============================================================================
__global__ void prep_glob_keqv_fp16_strip_tq4_kernel(
    const uint8_t* __restrict__ v_tq4, const __half* __restrict__ v_sc,
    const float* __restrict__ k_norm,
    int tile_off, int tile_len,
    int n_kv, int kv_cap,
    __half* __restrict__ v_fp16,
    __half* __restrict__ kr_fp16) {
  const int local_t = blockIdx.x;
  const int kvh = blockIdx.y;
  const int lane = threadIdx.x;
  const int lt = tile_off + local_t;
  const int slot = lt % kv_cap;
  const size_t hidx = static_cast<size_t>(slot) * n_kv + kvh;
  const float vsc = __half2float(__ldg(v_sc + hidx));
  const uint2 vw = __ldg(reinterpret_cast<const uint2*>(v_tq4 + hidx * 256) + lane);

  float v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = c_tq4[(vw.x >> (i * 4)) & 15u] * vsc;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i + 8] = c_tq4[(vw.y >> (i * 4)) & 15u] * vsc;
  fwht_512_warp(v);
  apply_s1_512(v, lane);

  __half* vdst = v_fp16 + (static_cast<size_t>(kvh) * tile_len + local_t) * 512;
  __half tmp[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) tmp[i] = __float2half_rn(v[i]);
  *reinterpret_cast<uint4*>(vdst + lane * 16) = *reinterpret_cast<const uint4*>(tmp);
  *reinterpret_cast<uint4*>(vdst + lane * 16 + 8) = *reinterpret_cast<const uint4*>(tmp + 8);
  __syncwarp();

  const int p0 = lane * 2;
  const int p1 = p0 + 1;
  float si0, co0, si1, co1;
  __sincosf(static_cast<float>(lt) * c_tq_inv_freq_glob[p0], &si0, &co0);
  __sincosf(static_cast<float>(lt) * c_tq_inv_freq_glob[p1], &si1, &co1);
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

__global__ void test_fwht_roundtrip_kernel(const float* __restrict__ in, float* __restrict__ out, int hd) {
  const int lane = threadIdx.x;
  if (hd == 256) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = in[lane * 8 + i];
    apply_s1_256(v, lane);
    fwht_256_warp(v);
    fwht_256_warp(v);
    apply_s1_256(v, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[lane * 8 + i] = v[i];
  } else {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = in[lane * 16 + i];
    apply_s1_512(v, lane);
    fwht_512_warp(v);
    fwht_512_warp(v);
    apply_s1_512(v, lane);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[lane * 16 + i] = v[i];
  }
}

}  // namespace

void init_tq_rope_tables() {
  if (g_tq_rope_ready) return;
  float swa[128], glob[64];
  for (int i = 0; i < 128; ++i) {
    swa[i] = static_cast<float>(std::pow(10000.0, -2.0 * i / 256.0));
  }
  for (int i = 0; i < 64; ++i) {
    glob[i] = static_cast<float>(std::pow(1000000.0, -2.0 * i / 512.0));
  }
  cudaMemcpyToSymbol(c_tq_inv_freq_swa, swa, sizeof(swa));
  cudaMemcpyToSymbol(c_tq_inv_freq_glob, glob, sizeof(glob));
  g_tq_rope_ready = true;
}

void launch_qk_norm_rope_kv_store_tq4(
    const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
    const float* d_q_norm, const float* d_k_norm,
    int R, int n_q, int n_kv, int hd, int rot_pairs,
    float eps, int pos0, int kv_cap, bool k_eq_v,
    float* d_q_out,
    uint8_t* d_k_tq4, __half* d_k_sc, __half* d_k_qjl_sc,
    uint8_t* d_v_tq4, __half* d_v_sc,
    cudaStream_t s,
    const uint32_t* d_q_out_signs,
    const uint32_t* d_k_out_signs,
    const uint32_t* d_v_out_signs,
    int q_row_stride, int kv_row_stride,
    const int32_t* d_tree_pos) {
  if (!g_tq_rope_ready) init_tq_rope_tables();
  if (q_row_stride <= 0) q_row_stride = n_q * hd;
  if (kv_row_stride <= 0) kv_row_stride = n_kv * hd;
  const dim3 grid(n_q + n_kv, R);
  const size_t smem = static_cast<size_t>(hd) * sizeof(float);
  qk_norm_rope_kv_store_tq4_kernel<128><<<grid, 128, smem, s>>>(
      d_q_raw, d_k_raw, d_v_raw, d_q_norm, d_k_norm,
      d_q_out_signs, d_k_out_signs, d_v_out_signs,
      n_q, n_kv, hd, rot_pairs, eps, pos0, kv_cap, k_eq_v,
      q_row_stride, kv_row_stride, d_tree_pos, d_q_out,
      d_k_tq4, d_k_sc, d_k_qjl_sc, d_v_tq4, d_v_sc);
}

__global__ void kv_compact_tree_tq4_kernel(
    uint8_t* __restrict__ k_tq4, __half* __restrict__ k_sc, __half* __restrict__ k_qjl_sc,
    uint8_t* __restrict__ v_tq4, __half* __restrict__ v_sc,
    int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
    const int32_t* __restrict__ path, int n_acc) {
  if (blockIdx.x != 0) return;
  const int n_bytes = hd >> 1;  // 128 B for SWA, 256 B for Global
  const int n_u4 = n_bytes >> 4;
  for (int d = 1; d <= n_acc; ++d) {
    const int src_rel = path[d];
    if (src_rel == d) continue;
    const int src_slot = (pos0 + src_rel) % kv_cap;
    const int dst_slot = (pos0 + d) % kv_cap;
    for (int h = 0; h < n_kv; ++h) {
      const size_t si = static_cast<size_t>(src_slot) * n_kv + h;
      const size_t di = static_cast<size_t>(dst_slot) * n_kv + h;
      const uint4* vs = reinterpret_cast<const uint4*>(v_tq4 + si * n_bytes);
      uint4* vd = reinterpret_cast<uint4*>(v_tq4 + di * n_bytes);
      for (int i = threadIdx.x; i < n_u4; i += blockDim.x) vd[i] = vs[i];
      if (!k_eq_v) {
        const uint4* ks = reinterpret_cast<const uint4*>(k_tq4 + si * n_bytes);
        uint4* kd = reinterpret_cast<uint4*>(k_tq4 + di * n_bytes);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) kd[i] = ks[i];
      }
      if (threadIdx.x == 0) {
        v_sc[di] = v_sc[si];
        if (!k_eq_v) { k_sc[di] = k_sc[si]; k_qjl_sc[di] = k_qjl_sc[si]; }
      }
    }
    __syncthreads();
  }
}

void launch_kv_compact_tree_tq4(
    uint8_t* d_k_tq4, __half* d_k_sc, __half* d_k_qjl_sc,
    uint8_t* d_v_tq4, __half* d_v_sc,
    int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
    const int32_t* d_path, int n_acc, cudaStream_t s) {
  if (n_acc <= 0) return;
  kv_compact_tree_tq4_kernel<<<1, 128, 0, s>>>(
      d_k_tq4, d_k_sc, d_k_qjl_sc, d_v_tq4, d_v_sc,
      n_kv, hd, pos0, kv_cap, k_eq_v, d_path, n_acc);
}

void launch_gqa_attn_tq4(
    const float* d_q,
    const uint8_t* d_k_tq4, const __half* d_k_sc, const __half* d_k_qjl_sc,
    const uint8_t* d_v_tq4, const __half* d_v_sc,
    const float* d_k_norm,
    int R, int n_q, int n_kv, int hd, int kv_end0, int kv_cap, int window, bool k_eq_v,
    float* d_out, float* d_split_buf, cudaStream_t s,
    const int32_t* d_kv_end,
    int bidir_start, int bidir_end,
    bool kv_end_fixed,
    const int32_t* d_tree_pos,
    const uint16_t* d_tree_mask,
    int tree_R) {
  if (!g_tq_rope_ready) init_tq_rope_tables();
  if (R >= 16 && d_kv_end == nullptr && bidir_end <= bidir_start && !kv_end_fixed && d_tree_mask == nullptr) {
    if (!k_eq_v && hd == 256 && n_q == 16 && n_kv == 8) {
      const dim3 grid(n_kv, (R + 7) / 8);
      gqa_prefill_swa_tq4_tc_kernel<<<grid, 128, 0, s>>>(
          d_q, d_k_tq4, d_k_sc, d_k_qjl_sc, d_v_tq4, d_v_sc,
          R, n_q, n_kv, kv_end0, kv_cap, window, d_out);
      return;
    }
  }
  int n_splits = 1;
  if (d_split_buf != nullptr && R <= spec::kMaxVerifyRows) {
    if (d_kv_end != nullptr) {
      if (k_eq_v) n_splits = (R <= 2) ? 8 : 4;
    } else {
      const int n_tok = (window > 0) ? std::min(kv_end0 + R, window) : (kv_end0 + R);
      if (k_eq_v) {
        if (n_tok >= 2048)      n_splits = (R <= 2) ? 16 : ((R <= 4) ? 8 : 4);
        else if (n_tok >= 512)  n_splits = (R <= 2) ? 8  : ((R <= 6) ? 4 : 2);
        else if (n_tok >= 256 && R == 1) n_splits = 4;
      } else {
        if (n_tok >= 512 && R <= 2) n_splits = 4;
        else if (n_tok >= 512 && R <= 4) n_splits = 2;
      }
    }
  }
  const dim3 grid(n_q, R, n_splits);
  if (k_eq_v) {
    gqa_attn_tq4_glob_keqv_kernel<<<grid, 128, 0, s>>>(
        d_q, d_v_tq4, d_v_sc, d_k_norm, n_q, n_kv, kv_end0, kv_cap, n_splits,
        d_kv_end, bidir_start, bidir_end, kv_end_fixed, d_tree_pos, d_tree_mask, tree_R, d_out, d_split_buf);
  } else {
    gqa_attn_tq4_swa_kernel<<<grid, 128, 0, s>>>(
        d_q, d_k_tq4, d_k_sc, d_k_qjl_sc, d_v_tq4, d_v_sc, n_q, n_kv, kv_end0, kv_cap, window, n_splits,
        d_kv_end, bidir_start, bidir_end, kv_end_fixed, d_tree_pos, d_tree_mask, tree_R, d_out, d_split_buf);
  }
  if (n_splits > 1) {
    tq_split_merge_kernel<<<dim3(n_q, R), 128, 0, s>>>(d_split_buf, n_q, hd, n_splits, d_out);
  }
}

void launch_prep_glob_keqv_fp16_strip_tq4(
    const uint8_t* d_v_tq4, const __half* d_v_sc,
    const float* d_k_norm,
    int tile_off, int tile_len,
    int n_kv, int kv_cap,
    __half* d_v_fp16, __half* d_kr_fp16,
    cudaStream_t s) {
  if (!g_tq_rope_ready) init_tq_rope_tables();
  prep_glob_keqv_fp16_strip_tq4_kernel<<<dim3(tile_len, n_kv), 32, 0, s>>>(
      d_v_tq4, d_v_sc, d_k_norm, tile_off, tile_len, n_kv, kv_cap, d_v_fp16, d_kr_fp16);
}

void launch_test_fwht_roundtrip(const float* d_in, float* d_out, int hd, cudaStream_t s) {
  test_fwht_roundtrip_kernel<<<1, 32, 0, s>>>(d_in, d_out, hd);
}

}  // namespace g4x::tq
