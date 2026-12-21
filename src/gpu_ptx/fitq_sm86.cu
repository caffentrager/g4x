#include "g4x/kernels.h"

#include <cuda_fp16.h>
#include <cmath>
#include <type_traits>

namespace g4x::gpu {
namespace {

constexpr unsigned full = 0xffffffffu;
constexpr int threads = 256;
constexpr int warps = threads / 32;

__device__ __forceinline__ float signed_value(float v, const uint32_t* signs, int i) {
  return signs && ((signs[i >> 5] >> (i & 31)) & 1u) ? -v : v;
}

// Each warp owns complete 32-element subtransforms. Above that size one
// thread owns both ends of a butterfly, with one barrier per stage.
template <bool Inverse>
__device__ void transform(const float* x, const uint32_t* signs, int offset,
                          int n, int rot, float norm, float* buf) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = x[i];
    if (!Inverse) v = signed_value(v, signs, offset + i);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    buf[i] = v;
  }
  __syncthreads();
  for (int h = 32; h < rot; h *= 2) {
    for (int j = threadIdx.x; j < n / 2; j += blockDim.x) {
      int i = j + (j & -h);
      float a = buf[i], b = buf[i + h];
      buf[i] = a + b;
      buf[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = buf[i] * norm;
    buf[i] = Inverse ? signed_value(v, signs, offset + i) : v;
  }
}

template <bool Inverse>
__global__ void rotate(const float* x, const uint32_t* signs, int n, int rot,
                       float norm, float* y) {
  extern __shared__ float buf[];
  size_t base = size_t(blockIdx.x) * rot;
  transform<Inverse>(x + base, signs, base % n, rot, rot, norm, buf);
  for (int i = threadIdx.x; i < rot; i += blockDim.x) y[base + i] = buf[i];
}

template <bool Inverse>
void launch_rotation(const float* x, const uint32_t* signs, int rows, int n,
                     int rot, float* y, cudaStream_t s) {
  if (rot == 1) {
    if (x != y) cudaMemcpyAsync(y, x, size_t(rows) * n * sizeof(float), cudaMemcpyDeviceToDevice, s);
    return;
  }
  rotate<Inverse><<<rows * (n / rot), rot < threads ? rot : threads, rot * sizeof(float), s>>>(
      x, signs, n, rot, float(1.0 / std::sqrt(double(rot))), y);
}

__global__ void quantize(const float* x, const uint32_t* signs, int n, int rot,
                         float norm, int8_t* q, float* scales, int32_t* sums) {
  extern __shared__ float buf[];
  __shared__ float peaks[warps];
  __shared__ int partial[warps];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  size_t base = size_t(blockIdx.x) * n;
  x += base;
  if (rot > 1) {
    transform<false>(x, signs, 0, n, rot, norm, buf);
    x = buf;
  }
  float peak = 0;
  for (int i = tid; i < n; i += threads) peak = fmaxf(peak, fabsf(x[i]));
#pragma unroll
  for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = peaks[lane % warps];
#pragma unroll
  for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  float scale = peak / 127.0f;
  int sum = 0;
  for (int i = tid; i < n; i += threads) {
    int v = scale > 0 ? __float2int_rn(x[i] / scale) : 0;
    v = max(-127, min(127, v));
    q[base + i] = int8_t(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) partial[warp] = sum;
  __syncthreads();
  if (!warp) {
    sum = __reduce_add_sync(full, lane < warps ? partial[lane] : 0);
    if (!lane) {
      scales[blockIdx.x] = scale;
      sums[blockIdx.x] = sum;
    }
  }
}

__device__ __forceinline__ float row_scale(const uint16_t* scales, int r) {
  return __half2float(__ushort_as_half(scales[r]));
}

__device__ __forceinline__ int dot4(unsigned weights, unsigned x, int acc) {
  asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(weights), "r"(x));
  return acc;
}

// Truth table 0xf8 = a | (b & c).
__device__ __forceinline__ unsigned merge(unsigned a, unsigned b, unsigned mask) {
  unsigned result;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(result) : "r"(a), "r"(b), "r"(mask));
  return result;
}

template <int Step, bool T5>
__device__ __forceinline__ unsigned decode(unsigned prev, unsigned cur, unsigned fine) {
  unsigned state = cur;
  if constexpr (Step < 3) {
    // MSB-first window ending at byte Step of cur. Row zero wraps to row 15.
    asm("shf.l.clamp.b32 %0, %1, %2, %3;"
        : "=r"(state) : "r"(cur), "r"(prev), "n"(8 * (Step + 1)));
  }
  constexpr unsigned mask = 0x0f0f0f0fu;
  unsigned a = state * kFitqK0[Step], b = state * kFitqK1[Step];
  unsigned c = merge(0, a, mask) + ((a >> 4) & mask) + (b & mask);
  // The maximum byte is 57 or 229, so no carry crosses a byte boundary.
  return T5 ? 4 * c + 7 * fine : c + 4 * fine;
}

// A half warp reads the 24 fine words in two contiguous transactions.
__device__ __forceinline__ unsigned fine_word(unsigned lo, unsigned hi, int index) {
  unsigned a = __shfl_sync(full, lo, index & 15, 16);
  unsigned b = __shfl_sync(full, hi, index & 7, 16);
  return index < 16 ? a : b;
}

template <bool T5>
__device__ __forceinline__ uint4 decode_row(const uint32_t* tile, int lr) {
  unsigned cur = __ldg(tile + lr);
  unsigned prev = __shfl_sync(full, cur, (lr + 15) & 15, 16);
  unsigned lo = __ldg(tile + 16 + lr);
  unsigned f0, f1, f2, f3;
  if constexpr (T5) {
    unsigned hi = lr < 8 ? __ldg(tile + 32 + lr) : 0;
    int group = 3 * (lr >> 1);
    unsigned a = fine_word(lo, hi, group);
    unsigned b = fine_word(lo, hi, group + 1);
    unsigned c = fine_word(lo, hi, group + 2);
    unsigned first = (lr & 1) ? c : a;
    f0 = first & 0x07070707u;
    f1 = (first >> 3) & 0x07070707u;
    f2 = (lr & 1) ? merge((a >> 6) & 0x03030303u, b >> 4, 0x04040404u)
                  : b & 0x07070707u;
    f3 = (lr & 1) ? merge((b >> 7) & 0x01010101u, c >> 5, 0x06060606u)
                  : (b >> 3) & 0x07070707u;
  } else {
    f0 = lo & 0x03030303u;
    f1 = (lo >> 2) & 0x03030303u;
    f2 = (lo >> 4) & 0x03030303u;
    f3 = (lo >> 6) & 0x03030303u;
  }
  return make_uint4(decode<0, T5>(prev, cur, f0), decode<1, T5>(prev, cur, f1),
                    decode<2, T5>(prev, cur, f2), decode<3, T5>(prev, cur, f3));
}

// Generic FITQ 1.0 code tags: 0=T4, 1=T5, 3=T6, 4=T3P5, 5=T3 (2 reserved for Q2_LM)
template <int CodeTag>
__device__ __forceinline__ constexpr int code_words() {
  if constexpr (CodeTag == 0) return 32;
  else if constexpr (CodeTag == 1) return 40;
  else if constexpr (CodeTag == 3) return 48;
  else if constexpr (CodeTag == 4) return 28;
  else return 24;
}

template <int CodeTag>
__device__ __forceinline__ constexpr int code_c256() {
  if constexpr (CodeTag == 0) return 7296;
  else if constexpr (CodeTag == 1) return 29312;
  else if constexpr (CodeTag == 3) return 28800;
  else if constexpr (CodeTag == 4) return 5376;
  else return 32347;
}

template <int Step>
__device__ __forceinline__ unsigned decode_t6_step(unsigned prev, unsigned cur, unsigned fine) {
  unsigned state = cur;
  if constexpr (Step < 3) {
    asm("shf.l.clamp.b32 %0, %1, %2, %3;"
        : "=r"(state) : "r"(cur), "r"(prev), "n"(8 * (Step + 1)));
  }
  constexpr unsigned mask = 0x0f0f0f0fu;
  unsigned a = state * kFitqK0[Step], b = state * kFitqK1[Step];
  unsigned c = merge(0, a, mask) + ((a >> 4) & mask) + (b & mask);
  return 4u * c + 3u * fine;
}

template <int CodeTag>
__device__ __forceinline__ uint4 decode_row_code(const uint32_t* tile, int lr) {
  if constexpr (CodeTag == 0) {
    return decode_row<false>(tile, lr);
  } else if constexpr (CodeTag == 1) {
    return decode_row<true>(tile, lr);
  } else if constexpr (CodeTag == 3) {
    // FITQ 1.0 T6: W=48, W_c=16, f_bits=4, sc=4, delta=3, c256=28800
    unsigned cur = __ldg(tile + lr);
    unsigned prev = __shfl_sync(full, cur, (lr + 15) & 15, 16);
    unsigned f_lo = __ldg(tile + 16 + 2 * lr);
    unsigned f_hi = __ldg(tile + 16 + 2 * lr + 1);
    unsigned f0 = f_lo & 0x0F0F0F0Fu;
    unsigned f1 = (f_lo >> 4) & 0x0F0F0F0Fu;
    unsigned f2 = f_hi & 0x0F0F0F0Fu;
    unsigned f3 = (f_hi >> 4) & 0x0F0F0F0Fu;
    return make_uint4(decode_t6_step<0>(prev, cur, f0), decode_t6_step<1>(prev, cur, f1),
                      decode_t6_step<2>(prev, cur, f2), decode_t6_step<3>(prev, cur, f3));
  } else if constexpr (CodeTag == 4) {
    // FITQ 1.0 T3P5: W=28, W_c=12, kS_c=6, L=24, f_bits=2, sc=1, delta=4, is_q2=true, c256=5376
    const uint32_t k0[4] = {kFitqK0[0], kFitqK0[1], kFitqK0[2], kFitqK0[3]};
    unsigned cw = (lr < 12) ? __ldg(tile + lr) : 0u;
    unsigned f_w = __ldg(tile + 12 + lr);
    unsigned out[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int t = lr * 4 + s;
      int s0 = (t + 1) * 6 - 24;
      if (s0 < 0) s0 += 384;
      int j = s0 >> 5;
      int off = s0 & 31;
      int j1 = (j + 1 == 12) ? 0 : (j + 1);
      unsigned hi_w = __shfl_sync(full, cw, j, 16);
      unsigned lo_w = __shfl_sync(full, cw, j1, 16);
      uint64_t comb = (static_cast<uint64_t>(hi_w) << 32) | static_cast<uint64_t>(lo_w);
      unsigned state = static_cast<unsigned>((comb >> (40 - off)) & 0xFFFFFFu);
      unsigned A = state * k0[s];
      unsigned c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      unsigned f = (f_w >> (2 * s)) & 0x03030303u;
      out[s] = c + 4u * f;
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
  } else {
    // FITQ 1.0 T3: W=24, kS=12, L=32, non-split SyAv, c256=32347
    const uint32_t ks[4] = {kSyAvK[0], kSyAvK[1], kSyAvK[2], kSyAvK[3]};
    unsigned w0 = __ldg(tile + lr);
    unsigned w1 = (lr < 8) ? __ldg(tile + 16 + lr) : 0u;
    unsigned out[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int t = lr * 4 + s;
      int s0 = (t + 1) * 12 - 32;
      if (s0 < 0) s0 += 768;
      int j = s0 >> 5;
      int off = s0 & 31;
      int j1 = (j + 1 == 24) ? 0 : (j + 1);
      unsigned hi_w = fine_word(w0, w1, j);
      unsigned lo_w = fine_word(w0, w1, j1);
      uint64_t comb = (static_cast<uint64_t>(hi_w) << 32) | static_cast<uint64_t>(lo_w);
      unsigned state = static_cast<unsigned>((comb >> (32 - off)) & 0xFFFFFFFFu);
      unsigned r1 = state * ks[s];
      out[s] = (r1 & 0x87878787u) * 0x11u + r1;
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
  }
}

  // Remove runtime dispatch helpers; all FITQ 1.0 codes compile to specialized kernels.

__device__ __forceinline__ int dot16(uint4 w, uint4 x, int acc) {
  acc = dot4(w.x, x.x, acc);
  acc = dot4(w.y, x.y, acc);
  acc = dot4(w.z, x.z, acc);
  return dot4(w.w, x.w, acc);
}

template <bool Packed>
__device__ __forceinline__ double exact4(unsigned q, float4 x, float centre,
                                         float unit, float sr, double acc) {
  float v[] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float w = float((q >> (8 * i)) & 255u) - centre;
    if constexpr (Packed) w = __fmul_rn(w, unit);
    acc += double(__fmul_rn(w, sr)) * double(v[i]);
  }
  return acc;
}

template <bool Packed>
__device__ __forceinline__ double exact16(uint4 q, const float4* x, float centre,
                                          float unit, float sr, double acc) {
  acc = exact4<Packed>(q.x, x[0], centre, unit, sr, acc);
  acc = exact4<Packed>(q.y, x[1], centre, unit, sr, acc);
  acc = exact4<Packed>(q.z, x[2], centre, unit, sr, acc);
  return exact4<Packed>(q.w, x[3], centre, unit, sr, acc);
}

// One block per 16 rows. The two half warps process adjacent K tiles,
// then combine matching rows once, after the entire K loop.
template <bool T5, bool A8, int Tiles = 0, int Warps = warps>
__global__ void packed(const uint32_t* __restrict__ streams, const uint16_t* scales,
                       float unit, int ntiles, const void* x, const float* xs,
                       const int32_t* sum, float* y, int32_t* raw) {
  static_assert(Tiles % 2 == 0, "Fixed shapes process pairs of K tiles");
  using Acc = std::conditional_t<A8, int, double>;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  __shared__ Acc partial[Warps][16];
  int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  int r = blockIdx.x * 16 + lr;
  int count = Tiles ? Tiles : ntiles;
  const uint32_t* band = streams + size_t(blockIdx.x) * count * words;
  float sr = row_scale(scales, r);
  Acc acc = 0;
#pragma unroll 4
  for (int pair = 2 * warp; pair < count; pair += 2 * Warps) {
    int col = pair + ((tid >> 4) & 1);
    // Duplicate the last tile for an odd tile count to keep all lanes
    // participating in shuffles, then discard the extra half warp's work.
    int tc = Tiles ? col : min(col, count - 1);
    uint4 w = decode_row<T5>(band + size_t(tc) * words, lr);
    if (!Tiles && col >= count) continue;
    if constexpr (A8) {
      acc = dot16(w, __ldg(static_cast<const uint4*>(x) + tc), acc);
    } else {
      acc = exact16<true>(w, static_cast<const float4*>(x) + 4 * tc,
                          c256 / 256.0f, unit, sr, acc);
    }
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if constexpr (Warps > 1) {
    if (!(tid & 16)) partial[warp][lr] = acc;
    __syncthreads();
    if (tid < 16) {
      acc = partial[0][lr];
#pragma unroll
      for (int i = 1; i < Warps; ++i) acc += partial[i][lr];
      if constexpr (A8) {
        if (raw) raw[r] = acc;
        int64_t centered = 256LL * acc - int64_t(c256) * int64_t(*sum);
        y[r] = float(centered) * (1.0f / 256.0f) * (*xs) * (sr * unit);
      } else {
        y[r] = float(acc);
      }
    }
  } else {
    if (tid < 16) {
      if constexpr (A8) {
        if (raw) raw[r] = acc;
        int64_t centered = 256LL * acc - int64_t(c256) * int64_t(*sum);
        y[r] = float(centered) * (1.0f / 256.0f) * (*xs) * (sr * unit);
      } else {
        y[r] = float(acc);
      }
    }
  }
}

template <int CodeTag, bool A8>
__global__ void packed_code_kernel(const uint32_t* __restrict__ streams, const uint16_t* scales,
                                   float unit, int ntiles, const void* x, const float* xs,
                                   const int32_t* sum, float* y, int32_t* raw) {
  using Acc = std::conditional_t<A8, int, double>;
  constexpr int kWarps = warps;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  __shared__ Acc partial[kWarps][16];
  int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  int r = blockIdx.x * 16 + lr;
  const uint32_t* band = streams + size_t(blockIdx.x) * ntiles * words;
  float sr = row_scale(scales, r);
  Acc acc = 0;
  for (int pair = 2 * warp; pair < ntiles; pair += 2 * kWarps) {
    int col = pair + ((tid >> 4) & 1);
    int tc = min(col, ntiles - 1);
    uint4 w = decode_row_code<CodeTag>(band + size_t(tc) * words, lr);
    if (col >= ntiles) continue;
    if constexpr (A8) {
      acc = dot16(w, __ldg(static_cast<const uint4*>(x) + tc), acc);
    } else {
      acc = exact16<true>(w, static_cast<const float4*>(x) + 4 * tc,
                          c256 / 256.0f, unit, sr, acc);
    }
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if (!(tid & 16)) partial[warp][lr] = acc;
  __syncthreads();
  if (tid < 16) {
    acc = partial[0][lr];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) acc += partial[i][lr];
    if constexpr (A8) {
      if (raw) raw[r] = acc;
      int64_t centered = 256LL * acc - int64_t(c256) * int64_t(*sum);
      y[r] = float(centered) * (1.0f / 256.0f) * (*xs) * (sr * unit);
    } else {
      y[r] = float(acc);
    }
  }
}

template <bool T5>
void packed_a8(const uint32_t* streams, const uint16_t* scales, float unit, int m, int k,
               const int8_t* x, const float* xs, const int32_t* sum, float* y,
               cudaStream_t s, int32_t* raw) {
  if (k == 704)
    packed<T5, true, 44, 8><<<m / 16, 256, 0, s>>>(streams, scales, unit, 44, x, xs, sum, y, raw);
  else if (k == 2816) {
    if constexpr (T5)
      packed<T5, true, 176, 16><<<m / 16, 512, 0, s>>>(streams, scales, unit, 176, x, xs, sum, y, raw);
    else
      packed<T5, true, 176, 22><<<m / 16, 704, 0, s>>>(streams, scales, unit, 176, x, xs, sum, y, raw);
  } else {
    packed<T5, true, 0, 8><<<m / 16, 256, 0, s>>>(streams, scales, unit, k / 16, x, xs, sum, y, raw);
  }
}

// A warp streams one row in aligned 512-byte stripes. The scalar fallback
// covers rows whose stride is not a multiple of 16 bytes.
template <bool A8, int K = 0>
__global__ void plain(const uint8_t* __restrict__ weights, const uint16_t* scales,
                      int m, int k, const void* x, const float* xs,
                      const int32_t* sum, float* y, int32_t* raw) {
  int r = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= m) return;
  if constexpr (K) k = K;
  const uint8_t* row = weights + size_t(r) * k;
  float sr = row_scale(scales, r);
  std::conditional_t<A8, int, double> acc = 0;
  int chunks = (k % 16 == 0) ? k / 16 : 0;
#pragma unroll 4
  for (int j = lane; j < chunks; j += 32) {
    uint4 w = __ldg(reinterpret_cast<const uint4*>(row) + j);
    if constexpr (A8) {
      acc = dot16(w, __ldg(static_cast<const uint4*>(x) + j), acc);
    } else {
      acc = exact16<false>(w, static_cast<const float4*>(x) + 4 * j, 128.f, 1.f, sr, acc);
    }
  }
  if constexpr (!K) {
    for (int i = 16 * chunks + lane; i < k; i += 32) {
      if constexpr (A8) acc += int(row[i]) * int(static_cast<const int8_t*>(x)[i]);
      else acc += double(sr * (float(row[i]) - 128.f)) * static_cast<const float*>(x)[i];
    }
  }
  if constexpr (A8) {
    acc = __reduce_add_sync(full, acc);
    if (!lane) {
      if (raw) raw[r] = acc;
      y[r] = float(int64_t(acc) - 128LL * int64_t(*sum)) * (*xs) * sr;
    }
  } else {
#pragma unroll
    for (int h = 16; h; h >>= 1) acc += __shfl_down_sync(full, acc, h);
    if (!lane) y[r] = float(acc);
  }
}

// Fused RMSNorm + Input Rotation + A8 Quantization (1 launch instead of 2)
__global__ void rms_norm_rot_in_a8_kernel(const float* __restrict__ x,
                                          const float* __restrict__ w,
                                          const uint32_t* __restrict__ signs,
                                          int k, int rot, float norm_fwht, float eps,
                                          int8_t* __restrict__ q,
                                          float* __restrict__ scales,
                                          int32_t* __restrict__ sums,
                                          float* __restrict__ norm_out) {
  extern __shared__ float buf[];
  __shared__ float sm_red[warps];
  __shared__ int sm_sum[warps];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t base = size_t(blockIdx.x) * k;
  const float* xr = x + base;

  float ss = 0.0f;
  for (int i = tid; i < k; i += threads) {
    const float v = xr[i];
    ss += v * v;
  }
#pragma unroll
  for (int h = 16; h; h >>= 1) ss += __shfl_xor_sync(full, ss, h);
  if (!lane) sm_red[warp] = ss;
  __syncthreads();
  if (!warp) {
    float tot = lane < warps ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int h = warps / 2; h; h >>= 1) tot += __shfl_xor_sync(full, tot, h);
    if (!lane) sm_red[0] = rsqrtf(tot / float(k) + eps);
  }
  __syncthreads();
  const float inv_rms = sm_red[0];

  if (rot > 1) {
    for (int i = tid; i < k; i += threads) {
      float v = xr[i] * inv_rms * (w ? w[i] : 1.0f);
      if (norm_out) norm_out[base + i] = v;
      v = signed_value(v, signs, i);
#pragma unroll
      for (int h = 1; h < 32; h *= 2) {
        float other = __shfl_xor_sync(full, v, h);
        v = (i & h) ? other - v : v + other;
      }
      buf[i] = v;
    }
    __syncthreads();
    for (int h = 32; h < rot; h *= 2) {
      for (int j = tid; j < k / 2; j += threads) {
        int i = j + (j & -h);
        float a = buf[i], b = buf[i + h];
        buf[i] = a + b;
        buf[i + h] = a - b;
      }
      __syncthreads();
    }
    float peak = 0.0f;
    for (int i = tid; i < k; i += threads) {
      const float v = buf[i] * norm_fwht;
      buf[i] = v;
      peak = fmaxf(peak, fabsf(v));
    }
#pragma unroll
    for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
    if (!lane) sm_red[warp] = peak;
    __syncthreads();
    peak = sm_red[lane % warps];
#pragma unroll
    for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
    const float scale = peak / 127.0f;
    int sum = 0;
    for (int i = tid; i < k; i += threads) {
      int v = scale > 0.0f ? __float2int_rn(buf[i] / scale) : 0;
      v = max(-127, min(127, v));
      q[base + i] = int8_t(v);
      sum += v;
    }
    sum = __reduce_add_sync(full, sum);
    if (!lane) sm_sum[warp] = sum;
    __syncthreads();
    if (!warp) {
      sum = __reduce_add_sync(full, lane < warps ? sm_sum[lane] : 0);
      if (!lane) {
        scales[blockIdx.x] = scale;
        sums[blockIdx.x] = sum;
      }
    }
  } else {
    float peak = 0.0f;
    for (int i = tid; i < k; i += threads) {
      const float v = xr[i] * inv_rms * (w ? w[i] : 1.0f);
      if (norm_out) norm_out[base + i] = v;
      buf[i] = v;
      peak = fmaxf(peak, fabsf(v));
    }
#pragma unroll
    for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
    if (!lane) sm_red[warp] = peak;
    __syncthreads();
    peak = sm_red[lane % warps];
#pragma unroll
    for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
    const float scale = peak / 127.0f;
    int sum = 0;
    for (int i = tid; i < k; i += threads) {
      int v = scale > 0.0f ? __float2int_rn(buf[i] / scale) : 0;
      v = max(-127, min(127, v));
      q[base + i] = int8_t(v);
      sum += v;
    }
    sum = __reduce_add_sync(full, sum);
    if (!lane) sm_sum[warp] = sum;
    __syncthreads();
    if (!warp) {
      sum = __reduce_add_sync(full, lane < warps ? sm_sum[lane] : 0);
      if (!lane) {
        scales[blockIdx.x] = scale;
        sums[blockIdx.x] = sum;
      }
    }
  }
}

struct Plain8MultiArgs {
  const uint8_t* u8[3];
  const uint16_t* s_row[3];
  float* y_rot[3];
  int row_off[4];
};

template <int K, int NMat>
__global__ void plain_multi_a8_kernel(Plain8MultiArgs args,
                                      const int8_t* __restrict__ x,
                                      const float* __restrict__ xs,
                                      const int32_t* __restrict__ sum) {
  const int gr = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gr >= args.row_off[NMat]) return;
  int mi = 0;
  if constexpr (NMat >= 2) {
    if (gr >= args.row_off[1]) mi = 1;
  }
  if constexpr (NMat >= 3) {
    if (gr >= args.row_off[2]) mi = 2;
  }
  const int r = gr - args.row_off[mi];
  const uint8_t* row = args.u8[mi] + size_t(r) * K;
  const float sr = row_scale(args.s_row[mi], r);
  int acc = 0;
  constexpr int chunks = K / 16;
#pragma unroll 4
  for (int j = lane; j < chunks; j += 32) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(row) + j);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + j);
    acc = dot16(w, xv, acc);
  }
  acc = __reduce_add_sync(full, acc);
  if (!lane) {
    args.y_rot[mi][r] = float(int64_t(acc) - 128LL * int64_t(*sum)) * (*xs) * sr;
  }
}

struct SubList {
  int idx[8];
};

// High-occupancy 1-band-per-block Grouped MoE Gate+Up (M=1408 -> 88 bands, K=2816 -> 176 tiles).
// Uses optimal Phase 1 warp counts (22 warps for T4, 16 warps for T5) for ~370+ GB/s GDDR6 bandwidth!
template <bool T5, int Warps>
__global__ void grouped_moe_gu_raw_kernel(GroupedMoEParams p, SubList sub,
                                          const int8_t* __restrict__ x_i8,
                                          const float* __restrict__ x_sc,
                                          const int32_t* __restrict__ x_sum,
                                          float* __restrict__ d_exp_gu_rot) {
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 176;
  __shared__ int partial[Warps][16];

  const int slot = sub.idx[blockIdx.y];
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = p.gu_streams[slot] + size_t(band_id) * kTiles * words;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_i8);

  int acc = 0;
#pragma unroll 4
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * Warps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row<T5>(band + size_t(col) * words, lr);
    acc = dot16(w, __ldg(x4 + col), acc);
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if (!(tid & 16)) partial[warp][lr] = acc;
  __syncthreads();
  if (tid < 16) {
    int tot = partial[0][lr];
#pragma unroll
    for (int i = 1; i < Warps; ++i) tot += partial[i][lr];
    const float sr = row_scale(p.gu_s_row[slot], r);
    const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(*x_sum);
    d_exp_gu_rot[size_t(slot) * 1408 + r] =
        float(centered) * (1.0f / 256.0f) * (*x_sc) * (sr * p.gu_unit[slot]);
  }
}

// Grouped inv_rot_out(64) + GELU(gate)*up + rot_in_a8(64) for all n_gpu experts in 1 launch!
__global__ void grouped_invrot_gelu_rot_a8_kernel(GroupedMoEParams p,
                                                  const float* __restrict__ d_exp_gu_rot,
                                                  int8_t* __restrict__ d_dn_x_i8,
                                                  float* __restrict__ d_dn_x_sc,
                                                  int32_t* __restrict__ d_dn_x_sum) {
  constexpr int kM = 1408;
  constexpr int kFfn = 704;
  __shared__ float sm[kM];
  __shared__ float peaks[warps];
  __shared__ int partial[warps];

  const int e = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* src = d_exp_gu_rot + size_t(e) * kM;
  const uint32_t* gu_out_signs = p.gu_out_signs[e];
  const uint32_t* dn_sign_in = p.dn_sign_in[e];

  // Step 1: inv_rot_out(64) across all 1408 elements (1408 = 44 * 32 -> 100% warp-uniform!)
  for (int i = tid; i < kM; i += threads) {
    float v = src[i];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kM / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx];
    const float b = sm[idx + 32];
    sm[idx] = signed_value((a + b) * 0.125f, gu_out_signs, idx);
    sm[idx + 32] = signed_value((a - b) * 0.125f, gu_out_signs, idx + 32);
  }
  __syncthreads();

  // Step 2: GELU(gate)*up + fwd FWHT_64 into sm[0..703]
  for (int i = tid; i < kFfn; i += threads) {
    const float g = sm[i];
    const float u = sm[kFfn + i];
    float v = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    v = signed_value(v, dn_sign_in, i);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kFfn / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx];
    const float b = sm[idx + 32];
    sm[idx] = (a + b) * 0.125f;
    sm[idx + 32] = (a - b) * 0.125f;
  }
  __syncthreads();

  // Step 3: A8 quantize sm[0..703]
  float peak = 0.0f;
  for (int i = tid; i < kFfn; i += threads) peak = fmaxf(peak, fabsf(sm[i]));
#pragma unroll
  for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = peaks[lane % warps];
#pragma unroll
  for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));

  const float scale = peak / 127.0f;
  int8_t* q_out = d_dn_x_i8 + size_t(e) * kFfn;
  int sum = 0;
  for (int i = tid; i < kFfn; i += threads) {
    int v = scale > 0.0f ? __float2int_rn(sm[i] / scale) : 0;
    v = max(-127, min(127, v));
    q_out[i] = int8_t(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) partial[warp] = sum;
  __syncthreads();
  if (!warp) {
    sum = __reduce_add_sync(full, lane < warps ? partial[lane] : 0);
    if (!lane) {
      d_dn_x_sc[e] = scale;
      d_dn_x_sum[e] = sum;
    }
  }
}

// High-occupancy 1-band-per-block Grouped MoE Down (M=2816 -> 176 bands, K=704 -> 44 tiles, 8 warps).
template <bool T5>
__global__ void grouped_moe_dn_raw_kernel(GroupedMoEParams p, SubList sub,
                                          const int8_t* __restrict__ d_dn_x_i8,
                                          const float* __restrict__ d_dn_x_sc,
                                          const int32_t* __restrict__ d_dn_x_sum,
                                          float* __restrict__ d_moe_each_rot) {
  constexpr int kWarps = 8;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 44;
  __shared__ int partial[kWarps][16];

  const int slot = sub.idx[blockIdx.y];
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = p.dn_streams[slot] + size_t(band_id) * kTiles * words;
  const uint4* x4 = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(slot) * 704);

  int acc = 0;
#pragma unroll
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row<T5>(band + size_t(tc) * words, lr);
    if (col < kTiles) acc = dot16(w, __ldg(x4 + col), acc);
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if (!(tid & 16)) partial[warp][lr] = acc;
  __syncthreads();
  if (tid < 16) {
    int tot = partial[0][lr];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
    const float sr = row_scale(p.dn_s_row[slot], r);
    const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[slot]);
    d_moe_each_rot[size_t(slot) * 2816 + r] =
        float(centered) * (1.0f / 256.0f) * d_dn_x_sc[slot] * (sr * p.dn_unit[slot]);
  }
}

template <int CodeTag>
__global__ void grouped_moe_gu_raw_code_kernel(GroupedMoEParams p, SubList sub,
                                               const int8_t* __restrict__ x_i8,
                                               const float* __restrict__ x_sc,
                                               const int32_t* __restrict__ x_sum,
                                               float* __restrict__ d_exp_gu_rot) {
  constexpr int Warps = 16;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  constexpr int kTiles = 176;
  __shared__ int partial[Warps][16];
  const int slot = sub.idx[blockIdx.y];
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = p.gu_streams[slot] + size_t(band_id) * kTiles * words;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_i8);
  int acc = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * Warps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(col) * words, lr);
    acc = dot16(w, __ldg(x4 + col), acc);
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if (!(tid & 16)) partial[warp][lr] = acc;
  __syncthreads();
  if (tid < 16) {
    int tot = partial[0][lr];
#pragma unroll
    for (int i = 1; i < Warps; ++i) tot += partial[i][lr];
    const float sr = row_scale(p.gu_s_row[slot], r);
    const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(*x_sum);
    d_exp_gu_rot[size_t(slot) * 1408 + r] =
        float(centered) * (1.0f / 256.0f) * (*x_sc) * (sr * p.gu_unit[slot]);
  }
}

template <int CodeTag>
__global__ void grouped_moe_dn_raw_code_kernel(GroupedMoEParams p, SubList sub,
                                               const int8_t* __restrict__ d_dn_x_i8,
                                               const float* __restrict__ d_dn_x_sc,
                                               const int32_t* __restrict__ d_dn_x_sum,
                                               float* __restrict__ d_moe_each_rot) {
  constexpr int kWarps = 8;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  constexpr int kTiles = 44;
  __shared__ int partial[kWarps][16];
  const int slot = sub.idx[blockIdx.y];
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = p.dn_streams[slot] + size_t(band_id) * kTiles * words;
  const uint4* x4 = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(slot) * 704);
  int acc = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(tc) * words, lr);
    if (col < kTiles) acc = dot16(w, __ldg(x4 + col), acc);
  }
  acc += __shfl_xor_sync(full, acc, 16);
  if (!(tid & 16)) partial[warp][lr] = acc;
  __syncthreads();
  if (tid < 16) {
    int tot = partial[0][lr];
#pragma unroll
    for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
    const float sr = row_scale(p.dn_s_row[slot], r);
    const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[slot]);
    d_moe_each_rot[size_t(slot) * 2816 + r] =
        float(centered) * (1.0f / 256.0f) * d_dn_x_sc[slot] * (sr * p.dn_unit[slot]);
  }
}

// 22-block parallel inv_rot_out(128) * weight[e] + sum (+ optional CPU sum) -> d_moe_sum[2816] (~4 us!)
__global__ void grouped_dn_invrot128_sum_kernel(GroupedMoEParams p,
                                                const float* __restrict__ d_moe_each_rot,
                                                const float* __restrict__ d_moe_cpu,
                                                bool has_cpu,
                                                float* __restrict__ d_moe_sum) {
  __shared__ float sm[128];
  const int tid = threadIdx.x;  // 0..127
  const int row = blockIdx.x * 128 + tid;
  float acc = has_cpu ? d_moe_cpu[row] : 0.0f;

  for (int e = 0; e < p.n_gpu; ++e) {
    float v = d_moe_each_rot[size_t(e) * 2816 + row];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (tid & h) ? other - v : v + other;
    }
    sm[tid] = v;
    __syncthreads();
    if (tid < 64) {
      const int idx = tid + (tid & -32);
      const float a = sm[idx];
      const float b = sm[idx + 32];
      sm[idx] = a + b;
      sm[idx + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
      const float a = sm[tid];
      const float b = sm[tid + 64];
      sm[tid] = a + b;
      sm[tid + 64] = a - b;
    }
    __syncthreads();
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float out_v = signed_value(sm[tid] * kInvSqrt128, p.dn_out_signs[e], row);
    acc += out_v * p.weight[e];
    __syncthreads();
  }
  d_moe_sum[row] = acc;
}

// ============================================================================
// Phase 4C: Batched Plain8 GEMM (R<=8 dp4a weight-reuse + R>=9 sm_86 INT8 Tensor Core mma.sync!)
// ============================================================================

// Exact-R high-bandwidth warp-per-row dp4a GEMM for R = 2..8 verify (100% GDDR6 sector efficiency!).
// Compile-time exact kR removes all inner branches; uint4 loads stream 512 contiguous bytes/warp at ~370-400 GB/s!
template <int kR>
__global__ void plain_mm_small_a8_kernel(const uint8_t* __restrict__ weights,
                                         const uint16_t* __restrict__ scales,
                                         int m, int k,
                                         const int8_t* __restrict__ x,
                                         const float* __restrict__ xs,
                                         const int32_t* __restrict__ xsum,
                                         float* __restrict__ y,
                                         int32_t* __restrict__ raw) {
  const int r = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= m) return;
  const uint4* wrow = reinterpret_cast<const uint4*>(weights + size_t(r) * k);
  const int chunks = k >> 4;
  int acc[kR];
#pragma unroll
  for (int t = 0; t < kR; ++t) acc[t] = 0;

  for (int j = lane; j < chunks; j += 32) {
    const uint4 w = __ldg(wrow + j);
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + size_t(t) * k) + j);
      acc[t] = dot16(w, xv, acc[t]);
    }
  }
  const float sr = row_scale(scales, r);
#pragma unroll
  for (int t = 0; t < kR; ++t) {
    const int tot = __reduce_add_sync(full, acc[t]);
    if (!lane) {
      if (raw) raw[size_t(t) * m + r] = tot;
      y[size_t(t) * m + r] = float(int64_t(tot) - 128LL * int64_t(xsum[t])) * xs[t] * sr;
    }
  }
}

// Unpack 4 packed 2-bit Q2_LM codes in bits [1:0] of each byte of `u` into exact signed int8 {-10,-3,+3,+10}.
// Max byte before XOR is 0x76 + 7 + 13 = 0x8A <= 0xFF -> zero cross-byte carry, zero LUT!
__device__ __forceinline__ uint32_t unpack_q2_lm_s8(uint32_t u) {
  const uint32_t m0 = u & 0x01010101u;
  const uint32_t m1 = (u >> 1) & 0x01010101u;
  return (0x76767676u + m0 * 7u + m1 * 13u) ^ 0x80808080u;
}

__device__ __forceinline__ int dp4a_s8_s8_q2(uint32_t a, uint32_t b, int acc) {
  asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(a), "r"(b));
  return acc;
}

// Coalesced warp-per-4-rows Q2_LM (2.25 bpw, G=64, [M/4][K/64]) Grouped MoE for R=1.
// GU: M=1408, K=2816 -> grid=(88, n_sub), block=128. DN: M=2816, K=704 -> grid=(176, n_sub), block=128.
template <bool IsGateUp>
__global__ void grouped_moe_q2_kernel(GroupedMoEParams p, SubList sub,
                                      const int8_t* __restrict__ x_i8,
                                      const float* __restrict__ x_sc,
                                      float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kNblk = kK >> 6;  // 44 or 11
  const int slot = sub.idx[blockIdx.y];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int mr = lane & 3;
  const int kl = lane >> 2;  // 0..7
  const int mg = blockIdx.x * 4 + wid;
  const int r = mg * 4 + mr;

  const uint8_t* qs = IsGateUp ? p.gu_q2_qs[slot] : p.dn_q2_qs[slot];
  const uint16_t* sc = IsGateUp ? p.gu_q2_sc[slot] : p.dn_q2_sc[slot];
  const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
  const uint4* x4 = reinterpret_cast<const uint4*>(x_i8 + (IsGateUp ? size_t(0) : (size_t(slot) * kK)));

  float acc_f = 0.0f;
  for (int gb = kl; gb < kNblk; gb += 8) {
    const size_t bi = (size_t(mg) * kNblk + size_t(gb)) * 4 + size_t(mr);
    const uint4 pk = __ldg(qs4 + bi);
    const float wd = __half2float(__ushort_as_half(__ldg(sc + bi)));
    int d = 0;
    const uint4 x0 = __ldg(x4 + gb * 4 + 0);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.x), x0.x, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.y), x0.y, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.z), x0.z, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.w), x0.w, d);
    const uint4 x1 = __ldg(x4 + gb * 4 + 1);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.x >> 2), x1.x, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.y >> 2), x1.y, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.z >> 2), x1.z, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.w >> 2), x1.w, d);
    const uint4 x2 = __ldg(x4 + gb * 4 + 2);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.x >> 4), x2.x, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.y >> 4), x2.y, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.z >> 4), x2.z, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.w >> 4), x2.w, d);
    const uint4 x3 = __ldg(x4 + gb * 4 + 3);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.x >> 6), x3.x, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.y >> 6), x3.y, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.z >> 6), x3.z, d);
    d = dp4a_s8_s8_q2(unpack_q2_lm_s8(pk.w >> 6), x3.w, d);
    acc_f = __fmaf_rn(static_cast<float>(d), wd, acc_f);
  }
  acc_f += __shfl_xor_sync(full, acc_f, 16);
  acc_f += __shfl_xor_sync(full, acc_f, 8);
  acc_f += __shfl_xor_sync(full, acc_f, 4);
  if (kl == 0) {
    const float xs = IsGateUp ? (*x_sc) : x_sc[slot];
    y_rot[size_t(slot) * kM + r] = acc_f * xs;
  }
}

// 4-warp BM=64, BN=16, BK=64 Ampere sm_86 INT8 Tensor Core GEMM for R in 9..16 verify (half the MMA/SMEM of BN=32!)
__global__ void plain_mm_tc_bn16_a8_kernel(const uint8_t* __restrict__ weights,
                                           const uint16_t* __restrict__ scales,
                                           int m, int k, int R,
                                           const int8_t* __restrict__ x,
                                           const float* __restrict__ xs,
                                           const int32_t* __restrict__ xsum,
                                           float* __restrict__ y,
                                           int32_t* __restrict__ raw) {
  constexpr int kBN = 16;
  __shared__ uint32_t sm_w[64][17];   // 4,352 B
  __shared__ uint32_t sm_x[kBN][17];  // 1,088 B

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid * 16;
  const int r0 = blockIdx.y * kBN;

  int d0[2] = {0, 0}, d1[2] = {0, 0}, d2[2] = {0, 0}, d3[2] = {0, 0};

  for (int kk = 0; kk < k; kk += 64) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = tid + s * 128;
      const int rr = idx >> 2;
      const int q4 = idx & 3;
      const int gm = m_blk + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gm < m && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(weights + size_t(gm) * k + kk) + q4);
      }
      sm_w[rr][q4 * 4 + 0] = v.x;
      sm_w[rr][q4 * 4 + 1] = v.y;
      sm_w[rr][q4 * 4 + 2] = v.z;
      sm_w[rr][q4 * 4 + 3] = v.w;
    }
    if (tid < 64) {
      const int rr = tid >> 2;
      const int q4 = tid & 3;
      const int gr = r0 + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(x + size_t(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = v.x;
      sm_x[rr][q4 * 4 + 1] = v.y;
      sm_x[rr][q4 * 4 + 2] = v.z;
      sm_x[rr][q4 * 4 + 3] = v.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const uint32_t b0 = sm_x[nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0[nt]), "+r"(d1[nt]), "+r"(d2[nt]), "+r"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
  const float sr0 = row0_ok ? row_scale(scales, m0 + g) : 0.0f;
  const float sr1 = row1_ok ? row_scale(scales, m0 + g + 8) : 0.0f;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      const int64_t bias = 128LL * int64_t(xsum[c0]);
      if (row0_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g)] = d0[nt];
        y[size_t(c0) * m + (m0 + g)] = float(int64_t(d0[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g + 8)] = d2[nt];
        y[size_t(c0) * m + (m0 + g + 8)] = float(int64_t(d2[nt]) - bias) * xsc * sr1;
      }
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      const int64_t bias = 128LL * int64_t(xsum[c1]);
      if (row0_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g)] = d1[nt];
        y[size_t(c1) * m + (m0 + g)] = float(int64_t(d1[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g + 8)] = d3[nt];
        y[size_t(c1) * m + (m0 + g + 8)] = float(int64_t(d3[nt]) - bias) * xsc * sr1;
      }
    }
  }
}

// Coalesced BK=64 Ampere sm_86 INT8 Tensor Core GEMM for R >= 9 prefill (100% cacheline efficiency + 162 TOPS!):
// Block tile: BM=64 (4 warps x 16 rows), BN=32 (4 n=8 subtiles/warp), BK=64 (2 k=32 mma steps per barrier!).
__global__ void plain_mm_tc_a8_kernel(const uint8_t* __restrict__ weights,
                                      const uint16_t* __restrict__ scales,
                                      int m, int k, int R,
                                      const int8_t* __restrict__ x,
                                      const float* __restrict__ xs,
                                      const int32_t* __restrict__ xsum,
                                      float* __restrict__ y,
                                      int32_t* __restrict__ raw) {
  constexpr int kBN = 32;
  __shared__ uint32_t sm_w[64][17];   // 64 rows x 16 u32 (64 B) + 1 pad = 4,352 B
  __shared__ uint32_t sm_x[kBN][17];  // 32 rows x 16 u32 (64 B) + 1 pad = 2,176 B

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid * 16;
  const int r0 = blockIdx.y * kBN;

  int d0[4] = {0, 0, 0, 0};
  int d1[4] = {0, 0, 0, 0};
  int d2[4] = {0, 0, 0, 0};
  int d3[4] = {0, 0, 0, 0};

  for (int kk = 0; kk < k; kk += 64) {
    // Coalesced uint4 load of W[m_blk..+63, kk..+63]: 64 rows x 4 uint4 = 256 uint4 / 128 threads = 2 uint4/thread!
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = tid + s * 128;
      const int rr = idx >> 2;     // 0..63
      const int q4 = idx & 3;      // 0..3 (each = 16 B = 4 u32)
      const int gm = m_blk + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gm < m && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(weights + size_t(gm) * k + kk) + q4);
      }
      sm_w[rr][q4 * 4 + 0] = v.x;
      sm_w[rr][q4 * 4 + 1] = v.y;
      sm_w[rr][q4 * 4 + 2] = v.z;
      sm_w[rr][q4 * 4 + 3] = v.w;
    }
    // Coalesced uint4 load of X[r0..+31, kk..+63]: 32 rows x 4 uint4 = 128 uint4 = 1 uint4/thread!
    {
      const int rr = tid >> 2;     // 0..31
      const int q4 = tid & 3;      // 0..3
      const int gr = r0 + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(x + size_t(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = v.x;
      sm_x[rr][q4 * 4 + 1] = v.y;
      sm_x[rr][q4 * 4 + 2] = v.z;
      sm_x[rr][q4 * 4 + 3] = v.w;
    }
    __syncthreads();

    // Two k=32 Tensor Core steps per barrier!
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t b0 = sm_x[nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0[nt]), "+r"(d1[nt]), "+r"(d2[nt]), "+r"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
  const float sr0 = row0_ok ? row_scale(scales, m0 + g) : 0.0f;
  const float sr1 = row1_ok ? row_scale(scales, m0 + g + 8) : 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      const int64_t bias = 128LL * int64_t(xsum[c0]);
      if (row0_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g)] = d0[nt];
        y[size_t(c0) * m + (m0 + g)] = float(int64_t(d0[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g + 8)] = d2[nt];
        y[size_t(c0) * m + (m0 + g + 8)] = float(int64_t(d2[nt]) - bias) * xsc * sr1;
      }
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      const int64_t bias = 128LL * int64_t(xsum[c1]);
      if (row0_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g)] = d1[nt];
        y[size_t(c1) * m + (m0 + g)] = float(int64_t(d1[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g + 8)] = d3[nt];
        y[size_t(c1) * m + (m0 + g + 8)] = float(int64_t(d3[nt]) - bias) * xsc * sr1;
      }
    }
  }
}

// 8-warp BM=64, BN=64, BK=64 Ampere sm_86 INT8 Tensor Core GEMM for R >= 33 prefill (2x less weight traffic!)
__global__ void plain_mm_tc_bn64_a8_kernel(const uint8_t* __restrict__ weights,
                                           const uint16_t* __restrict__ scales,
                                           int m, int k, int R,
                                           const int8_t* __restrict__ x,
                                           const float* __restrict__ xs,
                                           const int32_t* __restrict__ xsum,
                                           float* __restrict__ y,
                                           int32_t* __restrict__ raw) {
  constexpr int kBN = 64;
  __shared__ uint32_t sm_w[64][17];   // 4,352 B
  __shared__ uint32_t sm_x[kBN][17];  // 4,352 B

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps!)
  const int wid = tid >> 5;     // 0..7
  const int wid_m = wid >> 1;   // 0..3 -> 16 rows each
  const int wid_n = wid & 1;    // 0..1 -> 32 cols each
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r_blk = blockIdx.y * kBN;
  const int r0 = r_blk + wid_n * 32;

  int d0[4] = {0, 0, 0, 0};
  int d1[4] = {0, 0, 0, 0};
  int d2[4] = {0, 0, 0, 0};
  int d3[4] = {0, 0, 0, 0};

  for (int kk = 0; kk < k; kk += 64) {
    // 256 threads load 64x64B W (1 uint4/thread!) and 64x64B X (1 uint4/thread!)
    {
      const int rr = tid >> 2;  // 0..63
      const int q4 = tid & 3;   // 0..3
      const int gm = m_blk + rr;
      uint4 vw = make_uint4(0, 0, 0, 0);
      if (gm < m && (kk + q4 * 16) < k) {
        vw = __ldg(reinterpret_cast<const uint4*>(weights + size_t(gm) * k + kk) + q4);
      }
      sm_w[rr][q4 * 4 + 0] = vw.x;
      sm_w[rr][q4 * 4 + 1] = vw.y;
      sm_w[rr][q4 * 4 + 2] = vw.z;
      sm_w[rr][q4 * 4 + 3] = vw.w;

      const int gr = r_blk + rr;
      uint4 vx = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        vx = __ldg(reinterpret_cast<const uint4*>(x + size_t(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = vx.x;
      sm_x[rr][q4 * 4 + 1] = vx.y;
      sm_x[rr][q4 * 4 + 2] = vx.z;
      sm_x[rr][q4 * 4 + 3] = vx.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid_m * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid_m * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid_m * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid_m * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t b0 = sm_x[wid_n * 32 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[wid_n * 32 + nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0[nt]), "+r"(d1[nt]), "+r"(d2[nt]), "+r"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
  const float sr0 = row0_ok ? row_scale(scales, m0 + g) : 0.0f;
  const float sr1 = row1_ok ? row_scale(scales, m0 + g + 8) : 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      const int64_t bias = 128LL * int64_t(xsum[c0]);
      if (row0_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g)] = d0[nt];
        y[size_t(c0) * m + (m0 + g)] = float(int64_t(d0[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c0) * m + (m0 + g + 8)] = d2[nt];
        y[size_t(c0) * m + (m0 + g + 8)] = float(int64_t(d2[nt]) - bias) * xsc * sr1;
      }
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      const int64_t bias = 128LL * int64_t(xsum[c1]);
      if (row0_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g)] = d1[nt];
        y[size_t(c1) * m + (m0 + g)] = float(int64_t(d1[nt]) - bias) * xsc * sr0;
      }
      if (row1_ok) {
        if (raw) raw[size_t(c1) * m + (m0 + g + 8)] = d3[nt];
        y[size_t(c1) * m + (m0 + g + 8)] = float(int64_t(d3[nt]) - bias) * xsc * sr1;
      }
    }
  }
}

// Phase 7B: Ampere cp.async 2-stage pipeline helpers
__device__ __forceinline__ void cp_async16_cg_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Phase 7B: 8-warp BM=128, BN=128, BK=64 Ampere sm_86 INT8 Tensor Core GEMM
// 2-stage cp.async pipeline + XOR-swizzled 32 KiB SMEM (2x fewer W/X reloads vs BM=64, BN=64!)
__global__ void plain_mm_tc_bm128_bn128_a8_kernel(const uint8_t* __restrict__ weights,
                                                  const uint16_t* __restrict__ scales,
                                                  int m, int k, int R,
                                                  const int8_t* __restrict__ x,
                                                  const float* __restrict__ xs,
                                                  const int32_t* __restrict__ xsum,
                                                  float* __restrict__ y,
                                                  int32_t* __restrict__ raw) {
  __shared__ uint32_t sm_w[2][128][16];  // 16,384 B (4 uint4/row, XOR-swizzled)
  __shared__ uint32_t sm_x[2][128][16];  // 16,384 B

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;   // 0..3 -> 32 rows each (2 x m16)
  const int wid_n = wid & 1;    // 0..1 -> 64 cols each (8 x n8)
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  const int m_blk = blockIdx.x * 128;
  const int r_blk = blockIdx.y * 128;
  const int m_warp = m_blk + wid_m * 32;
  const int r_warp = r_blk + wid_n * 64;

  int d0[2][8] = {}, d1[2][8] = {}, d2[2][8] = {}, d3[2][8] = {};

  auto issue_load = [&](int stage, int kk) {
    const int q4 = tid & 3;
    const int rr0 = tid >> 2;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int rr = rr0 + pass * 64;
      const int q4_s = q4 ^ (rr & 3);
      const int gm = m_blk + rr;
      const int gr = r_blk + rr;
      const bool ok_w = (gm < m);
      const bool ok_x = (gr < R);
      cp_async16_cg_z(&sm_w[stage][rr][q4_s * 4],
                      ok_w ? (weights + static_cast<size_t>(gm) * k + kk + q4 * 16) : weights, ok_w);
      cp_async16_cg_z(&sm_x[stage][rr][q4_s * 4],
                      ok_x ? (x + static_cast<size_t>(gr) * k + kk + q4 * 16) : x, ok_x);
    }
    cp_async_commit();
  };

  issue_load(0, 0);

  for (int kk = 0; kk < k; kk += 64) {
    const int cur = (kk >> 6) & 1;
    if (kk + 64 < k) {
      issue_load(cur ^ 1, kk + 64);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int q_lo = ks * 2;
      const int q_hi = ks * 2 + 1;
      uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int wr0 = wid_m * 32 + mi * 16 + g;
        const int wr1 = wr0 + 8;
        const int slo = (q_lo ^ (wr0 & 3)) * 4 + tg;
        const int shi = (q_hi ^ (wr0 & 3)) * 4 + tg;
        a0[mi] = sm_w[cur][wr0][slo];
        a1[mi] = sm_w[cur][wr1][slo];
        a2[mi] = sm_w[cur][wr0][shi];
        a3[mi] = sm_w[cur][wr1][shi];
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int xr = wid_n * 64 + nt * 8 + g;
        const uint32_t b0 = sm_x[cur][xr][(q_lo ^ (xr & 3)) * 4 + tg];
        const uint32_t b1 = sm_x[cur][xr][(q_hi ^ (xr & 3)) * 4 + tg];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(d0[mi][nt]), "+r"(d1[mi][nt]), "+r"(d2[mi][nt]), "+r"(d3[mi][nt])
              : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int m0 = m_warp + mi * 16;
    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
    const float sr0 = r0_ok ? row_scale(scales, m0 + g) : 0.0f;
    const float sr1 = r1_ok ? row_scale(scales, m0 + g + 8) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = r_warp + nt * 8 + tg * 2;
      const int c1 = c0 + 1;
      if (c0 < R) {
        const float xsc = xs[c0];
        const int64_t bias = 128LL * int64_t(xsum[c0]);
        if (r0_ok) {
          if (raw) raw[size_t(c0) * m + (m0 + g)] = d0[mi][nt];
          y[size_t(c0) * m + (m0 + g)] = float(int64_t(d0[mi][nt]) - bias) * xsc * sr0;
        }
        if (r1_ok) {
          if (raw) raw[size_t(c0) * m + (m0 + g + 8)] = d2[mi][nt];
          y[size_t(c0) * m + (m0 + g + 8)] = float(int64_t(d2[mi][nt]) - bias) * xsc * sr1;
        }
      }
      if (c1 < R) {
        const float xsc = xs[c1];
        const int64_t bias = 128LL * int64_t(xsum[c1]);
        if (r0_ok) {
          if (raw) raw[size_t(c1) * m + (m0 + g)] = d1[mi][nt];
          y[size_t(c1) * m + (m0 + g)] = float(int64_t(d1[mi][nt]) - bias) * xsc * sr0;
        }
        if (r1_ok) {
          if (raw) raw[size_t(c1) * m + (m0 + g + 8)] = d3[mi][nt];
          y[size_t(c1) * m + (m0 + g + 8)] = float(int64_t(d3[mi][nt]) - bias) * xsc * sr1;
        }
      }
    }
  }
}

// ============================================================================
// Phase 4C: Batched Packed MoE (decode each 16x16 FITQ tile ONCE for up to 8 tokens!)
// ============================================================================

template <bool T5>
__global__ void batched_moe_gu_raw_kernel(const BatchedExpWork* __restrict__ work,
                                          const int32_t* __restrict__ sub_idx,
                                          const int8_t* __restrict__ x_i8,
                                          const float* __restrict__ x_sc,
                                          const int32_t* __restrict__ x_sum,
                                          float* __restrict__ d_exp_gu_rot) {
  constexpr int kWarps = 8;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 176;
  __shared__ int partial[kWarps][16];
  __shared__ int s_tok[8];

  const BatchedExpWork& wk = work[sub_idx[blockIdx.y]];
  const int cnt = wk.cnt;
  const int pair_base = wk.pair_base;
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = wk.gu_streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_i8);

  if (tid < 8) s_tok[tid] = (tid < cnt) ? wk.tok[tid] : 0;
  __syncthreads();

  auto reduce_store = [&](int a_val, int t_idx, int tok_r, float sr_u) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(x_sum[tok_r]);
      d_exp_gu_rot[size_t(pair_base + t_idx) * 1408 + r] =
          float(centered) * (1.0f / 256.0f) * x_sc[tok_r] * sr_u;
    }
    __syncthreads();
  };

  if (cnt == 1) {
    const int t0 = s_tok[0];
    const uint4* x0 = x4_base + size_t(t0) * kTiles;
    int a0 = 0;
#pragma unroll 4
    for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
      const int col = pair + ((tid >> 4) & 1);
      const uint4 w = decode_row<T5>(band + size_t(col) * words, lr);
      a0 = dot16(w, __ldg(x0 + col), a0);
    }
    const float sr_u = (tid < 16) ? (row_scale(wk.gu_s_row, r) * wk.gu_unit) : 0.0f;
    reduce_store(a0, 0, t0, sr_u);
    return;
  }

  // cnt in 2..8 (single branch -> ~40-48 regs -> 83-100% occupancy, ZERO local memory stack frame!)
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row<T5>(band + size_t(col) * words, lr);
    a0 = dot16(w, __ldg(x4_base + size_t(s_tok[0]) * kTiles + col), a0);
    a1 = dot16(w, __ldg(x4_base + size_t(s_tok[1]) * kTiles + col), a1);
    if (cnt > 2) a2 = dot16(w, __ldg(x4_base + size_t(s_tok[2]) * kTiles + col), a2);
    if (cnt > 3) a3 = dot16(w, __ldg(x4_base + size_t(s_tok[3]) * kTiles + col), a3);
    if (cnt > 4) a4 = dot16(w, __ldg(x4_base + size_t(s_tok[4]) * kTiles + col), a4);
    if (cnt > 5) a5 = dot16(w, __ldg(x4_base + size_t(s_tok[5]) * kTiles + col), a5);
    if (cnt > 6) a6 = dot16(w, __ldg(x4_base + size_t(s_tok[6]) * kTiles + col), a6);
    if (cnt > 7) a7 = dot16(w, __ldg(x4_base + size_t(s_tok[7]) * kTiles + col), a7);
  }
  const float sr_u = (tid < 16) ? (row_scale(wk.gu_s_row, r) * wk.gu_unit) : 0.0f;
  reduce_store(a0, 0, s_tok[0], sr_u);
  reduce_store(a1, 1, s_tok[1], sr_u);
  if (cnt > 2) reduce_store(a2, 2, s_tok[2], sr_u);
  if (cnt > 3) reduce_store(a3, 3, s_tok[3], sr_u);
  if (cnt > 4) reduce_store(a4, 4, s_tok[4], sr_u);
  if (cnt > 5) reduce_store(a5, 5, s_tok[5], sr_u);
  if (cnt > 6) reduce_store(a6, 6, s_tok[6], sr_u);
  if (cnt > 7) reduce_store(a7, 7, s_tok[7], sr_u);
}

// Compile-time specialized FITQ 1.0 (T6=3 / T3P5=4 / T3=5) batched Gate+Up kernel
template <int CodeTag>
__global__ void batched_moe_gu_code_kernel(const BatchedExpWork* __restrict__ work,
                                           const int32_t* __restrict__ sub_idx,
                                           const int8_t* __restrict__ x_i8,
                                           const float* __restrict__ x_sc,
                                           const int32_t* __restrict__ x_sum,
                                           float* __restrict__ d_exp_gu_rot) {
  constexpr int kWarps = 8;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  constexpr int kTiles = 176;
  __shared__ int partial[kWarps][16];
  __shared__ int s_tok[8];
  const BatchedExpWork& wk = work[sub_idx[blockIdx.y]];
  const int cnt = wk.cnt;
  const int pair_base = wk.pair_base;
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = wk.gu_streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_i8);
  if (tid < 8) s_tok[tid] = (tid < cnt) ? wk.tok[tid] : 0;
  __syncthreads();
  auto reduce_store = [&](int a_val, int t_idx, int tok_r, float sr_u) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(x_sum[tok_r]);
      d_exp_gu_rot[size_t(pair_base + t_idx) * 1408 + r] =
          float(centered) * (1.0f / 256.0f) * x_sc[tok_r] * sr_u;
    }
    __syncthreads();
  };
  if (cnt == 1) {
    const int t0 = s_tok[0];
    const uint4* x0 = x4_base + size_t(t0) * kTiles;
    int a0 = 0;
#pragma unroll
    for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
      const int col = pair + ((tid >> 4) & 1);
      const uint4 w = decode_row_code<CodeTag>(band + size_t(col) * words, lr);
      a0 = dot16(w, __ldg(x0 + col), a0);
    }
    const float sr_u = (tid < 16) ? (row_scale(wk.gu_s_row, r) * wk.gu_unit) : 0.0f;
    reduce_store(a0, 0, t0, sr_u);
    return;
  }
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(col) * words, lr);
    a0 = dot16(w, __ldg(x4_base + size_t(s_tok[0]) * kTiles + col), a0);
    a1 = dot16(w, __ldg(x4_base + size_t(s_tok[1]) * kTiles + col), a1);
    if (cnt > 2) a2 = dot16(w, __ldg(x4_base + size_t(s_tok[2]) * kTiles + col), a2);
    if (cnt > 3) a3 = dot16(w, __ldg(x4_base + size_t(s_tok[3]) * kTiles + col), a3);
    if (cnt > 4) a4 = dot16(w, __ldg(x4_base + size_t(s_tok[4]) * kTiles + col), a4);
    if (cnt > 5) a5 = dot16(w, __ldg(x4_base + size_t(s_tok[5]) * kTiles + col), a5);
    if (cnt > 6) a6 = dot16(w, __ldg(x4_base + size_t(s_tok[6]) * kTiles + col), a6);
    if (cnt > 7) a7 = dot16(w, __ldg(x4_base + size_t(s_tok[7]) * kTiles + col), a7);
  }
  const float sr_u = (tid < 16) ? (row_scale(wk.gu_s_row, r) * wk.gu_unit) : 0.0f;
  reduce_store(a0, 0, s_tok[0], sr_u);
  reduce_store(a1, 1, s_tok[1], sr_u);
  if (cnt > 2) reduce_store(a2, 2, s_tok[2], sr_u);
  if (cnt > 3) reduce_store(a3, 3, s_tok[3], sr_u);
  if (cnt > 4) reduce_store(a4, 4, s_tok[4], sr_u);
  if (cnt > 5) reduce_store(a5, 5, s_tok[5], sr_u);
  if (cnt > 6) reduce_store(a6, 6, s_tok[6], sr_u);
  if (cnt > 7) reduce_store(a7, 7, s_tok[7], sr_u);
}

__global__ void batched_invrot_gelu_rot_a8_kernel(const BatchedExpWork* __restrict__ work,
                                                  const int32_t* __restrict__ pair_to_work,
                                                  const float* __restrict__ d_exp_gu_rot,
                                                  int8_t* __restrict__ d_dn_x_i8,
                                                  float* __restrict__ d_dn_x_sc,
                                                  int32_t* __restrict__ d_dn_x_sum) {
  constexpr int kM = 1408;
  constexpr int kFfn = 704;
  __shared__ float sm[kM];
  __shared__ float peaks[warps];
  __shared__ int partial[warps];

  const int p = blockIdx.x;
  const BatchedExpWork& wk = work[pair_to_work[p]];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* src = d_exp_gu_rot + size_t(p) * kM;
  const uint32_t* gu_out_signs = wk.gu_out_signs;
  const uint32_t* dn_sign_in = wk.dn_sign_in;

  for (int i = tid; i < kM; i += threads) {
    float v = src[i];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kM / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx];
    const float b = sm[idx + 32];
    sm[idx] = signed_value((a + b) * 0.125f, gu_out_signs, idx);
    sm[idx + 32] = signed_value((a - b) * 0.125f, gu_out_signs, idx + 32);
  }
  __syncthreads();

  for (int i = tid; i < kFfn; i += threads) {
    const float g = sm[i];
    const float u = sm[kFfn + i];
    float v = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    v = signed_value(v, dn_sign_in, i);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kFfn / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx];
    const float b = sm[idx + 32];
    sm[idx] = (a + b) * 0.125f;
    sm[idx + 32] = (a - b) * 0.125f;
  }
  __syncthreads();

  float peak = 0.0f;
  for (int i = tid; i < kFfn; i += threads) peak = fmaxf(peak, fabsf(sm[i]));
#pragma unroll
  for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = peaks[lane % warps];
#pragma unroll
  for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));

  const float scale = peak / 127.0f;
  int8_t* q_out = d_dn_x_i8 + size_t(p) * kFfn;
  int sum = 0;
  for (int i = tid; i < kFfn; i += threads) {
    int v = scale > 0.0f ? __float2int_rn(sm[i] / scale) : 0;
    v = max(-127, min(127, v));
    q_out[i] = int8_t(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) partial[warp] = sum;
  __syncthreads();
  if (!warp) {
    sum = __reduce_add_sync(full, lane < warps ? partial[lane] : 0);
    if (!lane) {
      d_dn_x_sc[p] = scale;
      d_dn_x_sum[p] = sum;
    }
  }
}

template <bool T5>
__global__ void batched_moe_dn_raw_kernel(const BatchedExpWork* __restrict__ work,
                                          const int32_t* __restrict__ sub_idx,
                                          const int8_t* __restrict__ d_dn_x_i8,
                                          const float* __restrict__ d_dn_x_sc,
                                          const int32_t* __restrict__ d_dn_x_sum,
                                          float* __restrict__ d_moe_pair_rot) {
  constexpr int kWarps = 8;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 44;
  __shared__ int partial[kWarps][16];

  const BatchedExpWork& wk = work[sub_idx[blockIdx.y]];
  const int cnt = wk.cnt;
  const int pair_base = wk.pair_base;
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = wk.dn_streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(pair_base) * 704);

  auto reduce_store = [&](int a_val, int t_idx, float sr_u) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int p = pair_base + t_idx;
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[p]);
      d_moe_pair_rot[size_t(p) * 2816 + r] =
          float(centered) * (1.0f / 256.0f) * d_dn_x_sc[p] * sr_u;
    }
    __syncthreads();
  };

  if (cnt == 1) {
    int a0 = 0;
#pragma unroll
    for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
      const int col = pair + ((tid >> 4) & 1);
      const int tc = min(col, kTiles - 1);
      const uint4 w = decode_row<T5>(band + size_t(tc) * words, lr);
      if (col < kTiles) a0 = dot16(w, __ldg(x4_base + col), a0);
    }
    const float sr_u = (tid < 16) ? (row_scale(wk.dn_s_row, r) * wk.dn_unit) : 0.0f;
    reduce_store(a0, 0, sr_u);
    return;
  }

  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row<T5>(band + size_t(tc) * words, lr);
    if (col < kTiles) {
      a0 = dot16(w, __ldg(x4_base + col), a0);
      a1 = dot16(w, __ldg(x4_base + kTiles + col), a1);
      if (cnt > 2) a2 = dot16(w, __ldg(x4_base + 2 * kTiles + col), a2);
      if (cnt > 3) a3 = dot16(w, __ldg(x4_base + 3 * kTiles + col), a3);
      if (cnt > 4) a4 = dot16(w, __ldg(x4_base + 4 * kTiles + col), a4);
      if (cnt > 5) a5 = dot16(w, __ldg(x4_base + 5 * kTiles + col), a5);
      if (cnt > 6) a6 = dot16(w, __ldg(x4_base + 6 * kTiles + col), a6);
      if (cnt > 7) a7 = dot16(w, __ldg(x4_base + 7 * kTiles + col), a7);
    }
  }
  const float sr_u = (tid < 16) ? (row_scale(wk.dn_s_row, r) * wk.dn_unit) : 0.0f;
  reduce_store(a0, 0, sr_u);
  reduce_store(a1, 1, sr_u);
  if (cnt > 2) reduce_store(a2, 2, sr_u);
  if (cnt > 3) reduce_store(a3, 3, sr_u);
  if (cnt > 4) reduce_store(a4, 4, sr_u);
  if (cnt > 5) reduce_store(a5, 5, sr_u);
  if (cnt > 6) reduce_store(a6, 6, sr_u);
  if (cnt > 7) reduce_store(a7, 7, sr_u);
}

// Compile-time specialized FITQ 1.0 (T6=3 / T3P5=4 / T3=5) batched Down kernel
template <int CodeTag>
__global__ void batched_moe_dn_code_kernel(const BatchedExpWork* __restrict__ work,
                                           const int32_t* __restrict__ sub_idx,
                                           const int8_t* __restrict__ d_dn_x_i8,
                                           const float* __restrict__ d_dn_x_sc,
                                           const int32_t* __restrict__ d_dn_x_sum,
                                           float* __restrict__ d_moe_pair_rot) {
  constexpr int kWarps = 8;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  constexpr int kTiles = 44;
  __shared__ int partial[kWarps][16];
  const BatchedExpWork& wk = work[sub_idx[blockIdx.y]];
  const int cnt = wk.cnt;
  const int pair_base = wk.pair_base;
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = wk.dn_streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(pair_base) * 704);
  auto reduce_store = [&](int a_val, int t_idx, float sr_u) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int p = pair_base + t_idx;
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[p]);
      d_moe_pair_rot[size_t(p) * 2816 + r] =
          float(centered) * (1.0f / 256.0f) * d_dn_x_sc[p] * sr_u;
    }
    __syncthreads();
  };
  if (cnt == 1) {
    int a0 = 0;
#pragma unroll
    for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
      const int col = pair + ((tid >> 4) & 1);
      const int tc = min(col, kTiles - 1);
      const uint4 w = decode_row_code<CodeTag>(band + size_t(tc) * words, lr);
      if (col < kTiles) a0 = dot16(w, __ldg(x4_base + col), a0);
    }
    const float sr_u = (tid < 16) ? (row_scale(wk.dn_s_row, r) * wk.dn_unit) : 0.0f;
    reduce_store(a0, 0, sr_u);
    return;
  }
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(tc) * words, lr);
    if (col < kTiles) {
      a0 = dot16(w, __ldg(x4_base + col), a0);
      a1 = dot16(w, __ldg(x4_base + kTiles + col), a1);
      if (cnt > 2) a2 = dot16(w, __ldg(x4_base + 2 * kTiles + col), a2);
      if (cnt > 3) a3 = dot16(w, __ldg(x4_base + 3 * kTiles + col), a3);
      if (cnt > 4) a4 = dot16(w, __ldg(x4_base + 4 * kTiles + col), a4);
      if (cnt > 5) a5 = dot16(w, __ldg(x4_base + 5 * kTiles + col), a5);
      if (cnt > 6) a6 = dot16(w, __ldg(x4_base + 6 * kTiles + col), a6);
      if (cnt > 7) a7 = dot16(w, __ldg(x4_base + 7 * kTiles + col), a7);
    }
  }
  const float sr_u = (tid < 16) ? (row_scale(wk.dn_s_row, r) * wk.dn_unit) : 0.0f;
  reduce_store(a0, 0, sr_u);
  reduce_store(a1, 1, sr_u);
  if (cnt > 2) reduce_store(a2, 2, sr_u);
  if (cnt > 3) reduce_store(a3, 3, sr_u);
  if (cnt > 4) reduce_store(a4, 4, sr_u);
  if (cnt > 5) reduce_store(a5, 5, sr_u);
  if (cnt > 6) reduce_store(a6, 6, sr_u);
  if (cnt > 7) reduce_store(a7, 7, sr_u);
}

// Deterministic per-row inv_rot_out(128) * w + sum (+ optional CPU sum) for R<=8 verify!
__global__ void batched_dn_invrot128_det_kernel(const RowPairMap* __restrict__ row_map,
                                                const float* __restrict__ d_moe_pair_rot,
                                                const float* __restrict__ d_moe_cpu,
                                                bool has_cpu,
                                                float* __restrict__ d_moe_sum) {
  __shared__ float sm[128];
  const int tid = threadIdx.x;  // 0..127
  const int row = blockIdx.x * 128 + tid;
  const int tok = blockIdx.y;
  const RowPairMap& rm = row_map[tok];
  float acc = has_cpu ? d_moe_cpu[size_t(tok) * 2816 + row] : 0.0f;

  for (int k = 0; k < rm.count; ++k) {
    float v = d_moe_pair_rot[size_t(rm.pair_idx[k]) * 2816 + row];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (tid & h) ? other - v : v + other;
    }
    sm[tid] = v;
    __syncthreads();
    if (tid < 64) {
      const int idx = tid + (tid & -32);
      const float a = sm[idx], b = sm[idx + 32];
      sm[idx] = a + b;
      sm[idx + 32] = a - b;
    }
    __syncthreads();
    if (tid < 64) {
      const float a = sm[tid], b = sm[tid + 64];
      sm[tid] = a + b;
      sm[tid + 64] = a - b;
    }
    __syncthreads();
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    acc += signed_value(sm[tid] * kInvSqrt128, rm.dn_out_signs[k], row) * rm.weight[k];
    __syncthreads();
  }
  d_moe_sum[size_t(tok) * 2816 + row] = acc;
}

// Scatter inv_rot_out(128) * w via atomicAdd into d_moe_sum[tok, 2816] (for R>=9 prefill & PCIe staged experts!)
__global__ void batched_dn_invrot128_scatter_kernel(const BatchedExpWork* __restrict__ work,
                                                    const int32_t* __restrict__ pair_to_work,
                                                    const float* __restrict__ d_moe_pair_rot,
                                                    float* __restrict__ d_moe_sum) {
  __shared__ float sm[128];
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 128 + tid;
  const int p = blockIdx.y;
  const BatchedExpWork& wk = work[pair_to_work[p]];
  const int local_t = p - wk.pair_base;
  const int tok = wk.tok[local_t];
  const float w = wk.w[local_t];

  float v = d_moe_pair_rot[size_t(p) * 2816 + row];
#pragma unroll
  for (int h = 1; h < 32; h *= 2) {
    float other = __shfl_xor_sync(full, v, h);
    v = (tid & h) ? other - v : v + other;
  }
  sm[tid] = v;
  __syncthreads();
  if (tid < 64) {
    const int idx = tid + (tid & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = a + b;
    sm[idx + 32] = a - b;
  }
  __syncthreads();
  if (tid < 64) {
    const float a = sm[tid], b = sm[tid + 64];
    sm[tid] = a + b;
    sm[tid + 64] = a - b;
  }
  __syncthreads();
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float out_v = signed_value(sm[tid] * kInvSqrt128, wk.dn_out_signs, row) * w;
  atomicAdd(&d_moe_sum[size_t(tok) * 2816 + row], out_v);
}

// Single-expert staged kernels (zero work-array H2D needed for PCIe-staged cold prefill experts!)
template <bool T5>
__global__ void staged_exp_gu_kernel(const uint32_t* __restrict__ streams, const uint16_t* __restrict__ scales,
                                     float unit, const int32_t* __restrict__ toks, int cnt,
                                     const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
                                     const int32_t* __restrict__ x_sum, float* __restrict__ d_exp_gu_rot) {
  constexpr int kWarps = 8;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 176;
  __shared__ int partial[kWarps][16];
  __shared__ int s_tok[8];

  const int off = blockIdx.y * 8;
  const int n = min(8, cnt - off);
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_i8);

  if (tid < 8) s_tok[tid] = (tid < n) ? toks[off + tid] : 0;
  __syncthreads();

  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row<T5>(band + size_t(col) * words, lr);
    a0 = dot16(w, __ldg(x4_base + size_t(s_tok[0]) * kTiles + col), a0);
    if (n > 1) a1 = dot16(w, __ldg(x4_base + size_t(s_tok[1]) * kTiles + col), a1);
    if (n > 2) a2 = dot16(w, __ldg(x4_base + size_t(s_tok[2]) * kTiles + col), a2);
    if (n > 3) a3 = dot16(w, __ldg(x4_base + size_t(s_tok[3]) * kTiles + col), a3);
    if (n > 4) a4 = dot16(w, __ldg(x4_base + size_t(s_tok[4]) * kTiles + col), a4);
    if (n > 5) a5 = dot16(w, __ldg(x4_base + size_t(s_tok[5]) * kTiles + col), a5);
    if (n > 6) a6 = dot16(w, __ldg(x4_base + size_t(s_tok[6]) * kTiles + col), a6);
    if (n > 7) a7 = dot16(w, __ldg(x4_base + size_t(s_tok[7]) * kTiles + col), a7);
  }
  const float sr_u = (tid < 16) ? (row_scale(scales, r) * unit) : 0.0f;
  auto reduce_store = [&](int a_val, int t_idx) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int tok_r = s_tok[t_idx];
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(x_sum[tok_r]);
      d_exp_gu_rot[size_t(off + t_idx) * 1408 + r] =
          float(centered) * (1.0f / 256.0f) * x_sc[tok_r] * sr_u;
    }
    __syncthreads();
  };
  reduce_store(a0, 0);
  if (n > 1) reduce_store(a1, 1);
  if (n > 2) reduce_store(a2, 2);
  if (n > 3) reduce_store(a3, 3);
  if (n > 4) reduce_store(a4, 4);
  if (n > 5) reduce_store(a5, 5);
  if (n > 6) reduce_store(a6, 6);
  if (n > 7) reduce_store(a7, 7);
}

template <int CodeTag>
__global__ void staged_exp_gu_code_kernel(const uint32_t* __restrict__ streams,
                                          const uint16_t* __restrict__ scales, float unit,
                                          const int32_t* __restrict__ toks, int cnt,
                                          const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
                                          const int32_t* __restrict__ x_sum, float* __restrict__ d_exp_gu_rot) {
  constexpr int kWarps = 8;
  constexpr int kTiles = 176;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  __shared__ int partial[kWarps][16];
  __shared__ int s_tok[8];
  const int off = blockIdx.y * 8;
  const int n = min(8, cnt - off);
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_i8);
  if (tid < 8) s_tok[tid] = (tid < n) ? toks[off + tid] : 0;
  __syncthreads();
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(col) * words, lr);
    a0 = dot16(w, __ldg(x4_base + size_t(s_tok[0]) * kTiles + col), a0);
    if (n > 1) a1 = dot16(w, __ldg(x4_base + size_t(s_tok[1]) * kTiles + col), a1);
    if (n > 2) a2 = dot16(w, __ldg(x4_base + size_t(s_tok[2]) * kTiles + col), a2);
    if (n > 3) a3 = dot16(w, __ldg(x4_base + size_t(s_tok[3]) * kTiles + col), a3);
    if (n > 4) a4 = dot16(w, __ldg(x4_base + size_t(s_tok[4]) * kTiles + col), a4);
    if (n > 5) a5 = dot16(w, __ldg(x4_base + size_t(s_tok[5]) * kTiles + col), a5);
    if (n > 6) a6 = dot16(w, __ldg(x4_base + size_t(s_tok[6]) * kTiles + col), a6);
    if (n > 7) a7 = dot16(w, __ldg(x4_base + size_t(s_tok[7]) * kTiles + col), a7);
  }
  const float sr_u = (tid < 16) ? (row_scale(scales, r) * unit) : 0.0f;
  auto reduce_store = [&](int a_val, int t_idx) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int tok_r = s_tok[t_idx];
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(x_sum[tok_r]);
      d_exp_gu_rot[size_t(off + t_idx) * 1408 + r] =
          float(centered) * (1.0f / 256.0f) * x_sc[tok_r] * sr_u;
    }
    __syncthreads();
  };
  reduce_store(a0, 0);
  if (n > 1) reduce_store(a1, 1);
  if (n > 2) reduce_store(a2, 2);
  if (n > 3) reduce_store(a3, 3);
  if (n > 4) reduce_store(a4, 4);
  if (n > 5) reduce_store(a5, 5);
  if (n > 6) reduce_store(a6, 6);
  if (n > 7) reduce_store(a7, 7);
}

template <int CodeTag>
__global__ void staged_exp_dn_code_kernel(const uint32_t* __restrict__ streams,
                                          const uint16_t* __restrict__ scales, float unit, int cnt,
                                          const int8_t* __restrict__ d_dn_x_i8, const float* __restrict__ d_dn_x_sc,
                                          const int32_t* __restrict__ d_dn_x_sum, float* __restrict__ d_moe_pair_rot) {
  constexpr int kWarps = 8;
  constexpr int kTiles = 44;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  __shared__ int partial[kWarps][16];
  const int off = blockIdx.y * 8;
  const int n = min(8, cnt - off);
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(off) * 704);
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row_code<CodeTag>(band + size_t(tc) * words, lr);
    if (col < kTiles) {
      a0 = dot16(w, __ldg(x4_base + col), a0);
      if (n > 1) a1 = dot16(w, __ldg(x4_base + kTiles + col), a1);
      if (n > 2) a2 = dot16(w, __ldg(x4_base + 2 * kTiles + col), a2);
      if (n > 3) a3 = dot16(w, __ldg(x4_base + 3 * kTiles + col), a3);
      if (n > 4) a4 = dot16(w, __ldg(x4_base + 4 * kTiles + col), a4);
      if (n > 5) a5 = dot16(w, __ldg(x4_base + 5 * kTiles + col), a5);
      if (n > 6) a6 = dot16(w, __ldg(x4_base + 6 * kTiles + col), a6);
      if (n > 7) a7 = dot16(w, __ldg(x4_base + 7 * kTiles + col), a7);
    }
  }
  const float sr_u = (tid < 16) ? (row_scale(scales, r) * unit) : 0.0f;
  auto reduce_store = [&](int a_val, int t_idx) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int p = off + t_idx;
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[p]);
      d_moe_pair_rot[size_t(p) * 2816 + r] =
          float(centered) * (1.0f / 256.0f) * d_dn_x_sc[p] * sr_u;
    }
    __syncthreads();
  };
  reduce_store(a0, 0);
  if (n > 1) reduce_store(a1, 1);
  if (n > 2) reduce_store(a2, 2);
  if (n > 3) reduce_store(a3, 3);
  if (n > 4) reduce_store(a4, 4);
  if (n > 5) reduce_store(a5, 5);
  if (n > 6) reduce_store(a6, 6);
  if (n > 7) reduce_store(a7, 7);
}

__global__ void staged_exp_mid_kernel(const uint32_t* __restrict__ gu_out_signs,
                                      const uint32_t* __restrict__ dn_sign_in,
                                      const float* __restrict__ d_exp_gu_rot,
                                      int8_t* __restrict__ d_dn_x_i8,
                                      float* __restrict__ d_dn_x_sc,
                                      int32_t* __restrict__ d_dn_x_sum) {
  constexpr int kM = 1408, kFfn = 704;
  __shared__ float sm[kM];
  __shared__ float peaks[warps];
  __shared__ int partial[warps];
  const int p = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* src = d_exp_gu_rot + size_t(p) * kM;

  for (int i = tid; i < kM; i += threads) {
    float v = src[i];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kM / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = signed_value((a + b) * 0.125f, gu_out_signs, idx);
    sm[idx + 32] = signed_value((a - b) * 0.125f, gu_out_signs, idx + 32);
  }
  __syncthreads();
  for (int i = tid; i < kFfn; i += threads) {
    const float g = sm[i], u = sm[kFfn + i];
    float v = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    v = signed_value(v, dn_sign_in, i);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kFfn / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = (a + b) * 0.125f;
    sm[idx + 32] = (a - b) * 0.125f;
  }
  __syncthreads();
  float peak = 0.0f;
  for (int i = tid; i < kFfn; i += threads) peak = fmaxf(peak, fabsf(sm[i]));
#pragma unroll
  for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = peaks[lane % warps];
#pragma unroll
  for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  const float scale = peak / 127.0f;
  int8_t* q_out = d_dn_x_i8 + size_t(p) * kFfn;
  int sum = 0;
  for (int i = tid; i < kFfn; i += threads) {
    int v = scale > 0.0f ? __float2int_rn(sm[i] / scale) : 0;
    v = max(-127, min(127, v));
    q_out[i] = int8_t(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) partial[warp] = sum;
  __syncthreads();
  if (!warp) {
    sum = __reduce_add_sync(full, lane < warps ? partial[lane] : 0);
    if (!lane) { d_dn_x_sc[p] = scale; d_dn_x_sum[p] = sum; }
  }
}

template <bool T5>
__global__ void staged_exp_dn_kernel(const uint32_t* __restrict__ streams, const uint16_t* __restrict__ scales,
                                     float unit, int cnt,
                                     const int8_t* __restrict__ d_dn_x_i8, const float* __restrict__ d_dn_x_sc,
                                     const int32_t* __restrict__ d_dn_x_sum, float* __restrict__ d_moe_pair_rot) {
  constexpr int kWarps = 8;
  constexpr int words = T5 ? 40 : 32;
  constexpr int c256 = T5 ? 29312 : 7296;
  constexpr int kTiles = 44;
  __shared__ int partial[kWarps][16];

  const int off = blockIdx.y * 8;
  const int n = min(8, cnt - off);
  const int tid = threadIdx.x, warp = tid >> 5, lr = tid & 15;
  const int band_id = blockIdx.x;
  const int r = band_id * 16 + lr;
  const uint32_t* band = streams + size_t(band_id) * kTiles * words;
  const uint4* x4_base = reinterpret_cast<const uint4*>(d_dn_x_i8 + size_t(off) * 704);

  int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (int pair = 2 * warp; pair < kTiles; pair += 2 * kWarps) {
    const int col = pair + ((tid >> 4) & 1);
    const int tc = min(col, kTiles - 1);
    const uint4 w = decode_row<T5>(band + size_t(tc) * words, lr);
    if (col < kTiles) {
      a0 = dot16(w, __ldg(x4_base + col), a0);
      if (n > 1) a1 = dot16(w, __ldg(x4_base + kTiles + col), a1);
      if (n > 2) a2 = dot16(w, __ldg(x4_base + 2 * kTiles + col), a2);
      if (n > 3) a3 = dot16(w, __ldg(x4_base + 3 * kTiles + col), a3);
      if (n > 4) a4 = dot16(w, __ldg(x4_base + 4 * kTiles + col), a4);
      if (n > 5) a5 = dot16(w, __ldg(x4_base + 5 * kTiles + col), a5);
      if (n > 6) a6 = dot16(w, __ldg(x4_base + 6 * kTiles + col), a6);
      if (n > 7) a7 = dot16(w, __ldg(x4_base + 7 * kTiles + col), a7);
    }
  }
  const float sr_u = (tid < 16) ? (row_scale(scales, r) * unit) : 0.0f;
  auto reduce_store = [&](int a_val, int t_idx) {
    const int a = a_val + __shfl_xor_sync(full, a_val, 16);
    if (!(tid & 16)) partial[warp][lr] = a;
    __syncthreads();
    if (tid < 16) {
      int tot = partial[0][lr];
#pragma unroll
      for (int i = 1; i < kWarps; ++i) tot += partial[i][lr];
      const int p = off + t_idx;
      const int64_t centered = 256LL * tot - int64_t(c256) * int64_t(d_dn_x_sum[p]);
      d_moe_pair_rot[size_t(p) * 2816 + r] =
          float(centered) * (1.0f / 256.0f) * d_dn_x_sc[p] * sr_u;
    }
    __syncthreads();
  };
  reduce_store(a0, 0);
  if (n > 1) reduce_store(a1, 1);
  if (n > 2) reduce_store(a2, 2);
  if (n > 3) reduce_store(a3, 3);
  if (n > 4) reduce_store(a4, 4);
  if (n > 5) reduce_store(a5, 5);
  if (n > 6) reduce_store(a6, 6);
  if (n > 7) reduce_store(a7, 7);
}

__global__ void staged_exp_scatter_kernel(const uint32_t* __restrict__ dn_out_signs,
                                          const int32_t* __restrict__ toks, const float* __restrict__ ws,
                                          const float* __restrict__ d_moe_pair_rot,
                                          float* __restrict__ d_moe_sum) {
  __shared__ float sm[128];
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 128 + tid;
  const int p = blockIdx.y;
  float v = d_moe_pair_rot[size_t(p) * 2816 + row];
#pragma unroll
  for (int h = 1; h < 32; h *= 2) {
    float other = __shfl_xor_sync(full, v, h);
    v = (tid & h) ? other - v : v + other;
  }
  sm[tid] = v;
  __syncthreads();
  if (tid < 64) {
    const int idx = tid + (tid & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = a + b;
    sm[idx + 32] = a - b;
  }
  __syncthreads();
  if (tid < 64) {
    const float a = sm[tid], b = sm[tid + 64];
    sm[tid] = a + b;
    sm[tid + 64] = a - b;
  }
  __syncthreads();
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float out_v = signed_value(sm[tid] * kInvSqrt128, dn_out_signs, row) * ws[p];
  atomicAdd(&d_moe_sum[size_t(toks[p]) * 2816 + row], out_v);
}

// ============================================================================
// Phase 5: Fused FITQ T4/T5 -> Ampere sm_86 INT8 Tensor Core Prefill MoE
// ============================================================================
// Geometry: BM=64 (4 FITQ bands), BK=64 (4 FITQ K-tiles), BN in {32, 64}.
// 8 warps (256 threads) = 4 M-warps x 2 N-warps = 16 half-warps decoding 16 tiles/iter.
template <bool T5, bool IsGateUp, int BN>
__device__ __forceinline__ void fitq_moe_tc_core(const uint32_t* __restrict__ streams,
                                                 const uint16_t* __restrict__ scales,
                                                 float unit,
                                                 int32_t pair_base,
                                                 int32_t tok_off,
                                                 int32_t cnt,
                                                 const int32_t* __restrict__ toks,
                                                 const int8_t* __restrict__ x_i8,
                                                 const float* __restrict__ x_sc,
                                                 const int32_t* __restrict__ x_sum,
                                                 float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kTiles = kK >> 4;
  constexpr int kWords = T5 ? 40 : 32;
  constexpr int kC256 = T5 ? 29312 : 7296;
  constexpr int kNt = BN / 16;  // 2 for BN=32, 4 for BN=64

  __shared__ uint32_t sm_w[64][17];   // 4,352 B
  __shared__ uint32_t sm_x[BN][17];   // 2,176 B (BN=32) or 4,352 B (BN=64)
  __shared__ int32_t sm_tok[BN];      // 128 B or 256 B

  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;     // 0..7
  const int wid_m = wid >> 1;   // 0..3 -> 16 rows each
  const int wid_n = wid & 1;    // 0..1 -> BN/2 cols each
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3
  const int hw = tid >> 4;      // 0..15 half-warp index
  const int lr = tid & 15;      // 0..15 row within FITQ tile

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r0 = wid_n * (BN / 2);

  if constexpr (IsGateUp) {
    if (tid < BN) {
      sm_tok[tid] = (tok_off + tid < cnt) ? toks[pair_base + tok_off + tid] : -1;
    }
  } else {
    if (tid < BN) {
      sm_tok[tid] = (tok_off + tid < cnt) ? (pair_base + tok_off + tid) : -1;
    }
  }
  __syncthreads();

  int d0[kNt] = {};
  int d1[kNt] = {};
  int d2[kNt] = {};
  int d3[kNt] = {};

  const int wb = blockIdx.x * 4 + (hw >> 2);  // band index in [0..kM/16)
  const int kt = hw & 3;                      // tile offset inside BK=64
  const uint32_t* band_base = streams + size_t(wb) * kTiles * kWords;
  const int wr = (hw >> 2) * 16 + lr;         // row index inside sm_w [0..63]

  for (int kk = 0; kk < kK; kk += 64) {
    const int k_tile = kk >> 4;
    const uint4 wv = decode_row<T5>(band_base + size_t(k_tile + kt) * kWords, lr);
    sm_w[wr][kt * 4 + 0] = wv.x;
    sm_w[wr][kt * 4 + 1] = wv.y;
    sm_w[wr][kt * 4 + 2] = wv.z;
    sm_w[wr][kt * 4 + 3] = wv.w;

    const int q4 = tid & 3;
#pragma unroll
    for (int rr = tid >> 2; rr < BN; rr += 64) {
      const int xrow = sm_tok[rr];
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (xrow >= 0) {
        xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(xrow) * kK + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = xv.x;
      sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z;
      sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid_m * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid_m * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid_m * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid_m * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0[nt]), "+r"(d1[nt]), "+r"(d2[nt]), "+r"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const float sr0 = row_scale(scales, m0 + g) * unit;
  const float sr1 = row_scale(scales, m0 + g + 8) * unit;
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (tok_off + c0 < cnt) {
      const int xidx = sm_tok[c0];
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(kC256) * int64_t(x_sum[xidx]);
      float* out = y_rot + size_t(pair_base + tok_off + c0) * kM + m0 + g;
      out[0] = float(256LL * int64_t(d0[nt]) - bias) * (1.0f / 256.0f) * xsc * sr0;
      out[8] = float(256LL * int64_t(d2[nt]) - bias) * (1.0f / 256.0f) * xsc * sr1;
    }
    if (tok_off + c1 < cnt) {
      const int xidx = sm_tok[c1];
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(kC256) * int64_t(x_sum[xidx]);
      float* out = y_rot + size_t(pair_base + tok_off + c1) * kM + m0 + g;
      out[0] = float(256LL * int64_t(d1[nt]) - bias) * (1.0f / 256.0f) * xsc * sr0;
      out[8] = float(256LL * int64_t(d3[nt]) - bias) * (1.0f / 256.0f) * xsc * sr1;
    }
  }
}

template <bool T5, bool IsGateUp, int BN>
__global__ void fitq_moe_tc_grouped_kernel(const PrefillExpDesc* __restrict__ descs,
                                           const PrefillTileRef* __restrict__ tiles,
                                           const int32_t* __restrict__ toks,
                                           const int8_t* __restrict__ x_i8,
                                           const float* __restrict__ x_sc,
                                           const int32_t* __restrict__ x_sum,
                                           float* __restrict__ y_rot) {
  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  fitq_moe_tc_core<T5, IsGateUp, BN>(
      IsGateUp ? d.gu_streams : d.dn_streams,
      IsGateUp ? d.gu_s_row : d.dn_s_row,
      IsGateUp ? d.gu_unit : d.dn_unit,
      d.pair_base, ref.tok_off, d.cnt,
      toks, x_i8, x_sc, x_sum, y_rot);
}

template <bool T5, bool IsGateUp, int BN>
__global__ void fitq_moe_tc_single_kernel(const uint32_t* __restrict__ streams,
                                          const uint16_t* __restrict__ scales,
                                          float unit,
                                          int32_t cnt,
                                          const int32_t* __restrict__ toks,
                                          const int8_t* __restrict__ x_i8,
                                          const float* __restrict__ x_sc,
                                          const int32_t* __restrict__ x_sum,
                                          float* __restrict__ y_rot) {
  fitq_moe_tc_core<T5, IsGateUp, BN>(
      streams, scales, unit, 0, blockIdx.y * BN, cnt,
      toks, x_i8, x_sc, x_sum, y_rot);
}

// Phase 7D: Fused FITQ T4/T5 Down TC (BM=128, BK=64, BN in {32, 64}) + inv_rot_out(128) * w + atomicAdd!
// Eliminates d_moe_pair_rot (72.6 GB GDDR6 traffic @ 13.4K!) and prefill_exp_scatter_kernel completely!
template <bool T5, int BN>
__global__ void fitq_moe_tc_dn_fused_kernel(const PrefillExpDesc* __restrict__ descs,
                                            const PrefillTileRef* __restrict__ tiles,
                                            const int32_t* __restrict__ toks,
                                            const float* __restrict__ ws,
                                            const int8_t* __restrict__ x_i8,
                                            const float* __restrict__ x_sc,
                                            const int32_t* __restrict__ x_sum,
                                            float* __restrict__ d_moe_sum) {
  constexpr int kK = 704;
  constexpr int kTiles = 44;
  constexpr int kWords = T5 ? 40 : 32;
  constexpr int kC256 = T5 ? 29312 : 7296;
  constexpr int kNt = BN / 16;  // 2 for BN=32, 4 for BN=64
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  __shared__ union {
    uint32_t w[128][17];   // 8,704 B
    float ep[16][128];     // 8,192 B (reused for fused inv_rot_out(128)!)
  } sm;
  __shared__ uint32_t sm_x[BN][17];  // 2,176 B (BN=32) or 4,352 B (BN=64)
  __shared__ int32_t sm_dst[BN];     // 128 B or 256 B
  __shared__ float sm_wt[BN];        // 128 B or 256 B

  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  const int32_t pair_base = d.pair_base;
  const int32_t tok_off = ref.tok_off;
  const int32_t cnt = d.cnt;
  const uint32_t* streams = d.dn_streams;
  const uint16_t* scales = d.dn_s_row;
  const uint32_t* dn_out_signs = d.dn_out_signs;
  const float unit = d.dn_unit;

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;   // 0..3 -> 32 rows each (2 x m16)
  const int wid_n = wid & 1;    // 0..1 -> BN/2 cols each
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int hw = tid >> 4;      // 0..15 half-warps
  const int lr = tid & 15;

  const int m_blk = blockIdx.x * 128;
  const int r0 = wid_n * (BN / 2);

  if (tid < BN) {
    if (tok_off + tid < cnt) {
      sm_dst[tid] = toks[pair_base + tok_off + tid];
      sm_wt[tid] = ws[pair_base + tok_off + tid];
    } else {
      sm_dst[tid] = -1;
      sm_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  int d0[2][kNt] = {}, d1[2][kNt] = {}, d2[2][kNt] = {}, d3[2][kNt] = {};

  const int kt = hw & 3;
  const int wb0 = blockIdx.x * 8 + (hw >> 2);
  const int wb1 = wb0 + 4;
  const uint32_t* band0 = streams + size_t(wb0) * kTiles * kWords;
  const uint32_t* band1 = streams + size_t(wb1) * kTiles * kWords;
  const int wr0_ld = (hw >> 2) * 16 + lr;
  const int wr1_ld = wr0_ld + 64;
  const int q4 = tid & 3;

  for (int kk = 0; kk < kK; kk += 64) {
    const int k_tile = kk >> 4;
    const uint4 wv0 = decode_row<T5>(band0 + size_t(k_tile + kt) * kWords, lr);
    sm.w[wr0_ld][kt * 4 + 0] = wv0.x;
    sm.w[wr0_ld][kt * 4 + 1] = wv0.y;
    sm.w[wr0_ld][kt * 4 + 2] = wv0.z;
    sm.w[wr0_ld][kt * 4 + 3] = wv0.w;
    const uint4 wv1 = decode_row<T5>(band1 + size_t(k_tile + kt) * kWords, lr);
    sm.w[wr1_ld][kt * 4 + 0] = wv1.x;
    sm.w[wr1_ld][kt * 4 + 1] = wv1.y;
    sm.w[wr1_ld][kt * 4 + 2] = wv1.z;
    sm.w[wr1_ld][kt * 4 + 3] = wv1.w;

    if (BN == 64 || tid < 128) {
      const int rr = tid >> 2;
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (tok_off + rr < cnt) {
        xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(pair_base + tok_off + rr) * kK + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = xv.x;
      sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z;
      sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int mr = wid_m * 32 + mi * 16 + g;
        a0[mi] = sm.w[mr][ko + tg];
        a1[mi] = sm.w[mr + 8][ko + tg];
        a2[mi] = sm.w[mr][ko + 4 + tg];
        a3[mi] = sm.w[mr + 8][ko + 4 + tg];
      }
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(d0[mi][nt]), "+r"(d1[mi][nt]), "+r"(d2[mi][nt]), "+r"(d3[mi][nt])
              : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  // Fused epilogue: dequant -> sm.ep[16][128] -> FWHT_128 -> sign * weight -> atomicAdd!
  const float sr0_0 = row_scale(scales, m_blk + wid_m * 32 + g) * unit;
  const float sr1_0 = row_scale(scales, m_blk + wid_m * 32 + g + 8) * unit;
  const float sr0_1 = row_scale(scales, m_blk + wid_m * 32 + 16 + g) * unit;
  const float sr1_1 = row_scale(scales, m_blk + wid_m * 32 + 16 + g + 8) * unit;

  auto write_pair = [&](int lc, int mr0, float sr0, float sr1, int v0, int v2, int c) {
    if (tok_off + c < cnt) {
      const int xidx = pair_base + tok_off + c;
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(kC256) * int64_t(x_sum[xidx]);
      sm.ep[lc][mr0] = float(256LL * int64_t(v0) - bias) * (1.0f / 256.0f) * xsc * sr0;
      sm.ep[lc][mr0 + 8] = float(256LL * int64_t(v2) - bias) * (1.0f / 256.0f) * xsc * sr1;
    } else {
      sm.ep[lc][mr0] = 0.0f;
      sm.ep[lc][mr0 + 8] = 0.0f;
    }
  };

#pragma unroll
  for (int cb = 0; cb < BN; cb += 16) {
    if (cb >= r0 && cb < r0 + (BN / 2)) {
      const int mr0 = wid_m * 32 + g;
      const int mr1 = mr0 + 16;
      const int lc0 = tg * 2;
      const int lc1 = lc0 + 1;
      if constexpr (BN == 32) {
        write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][0], d2[0][0], cb + lc0);
        write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][0], d3[0][0], cb + lc1);
        write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][1], d2[0][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][1], d3[0][1], cb + lc1 + 8);
        write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][0], d2[1][0], cb + lc0);
        write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][0], d3[1][0], cb + lc1);
        write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][1], d2[1][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][1], d3[1][1], cb + lc1 + 8);
      } else {
        if (cb == r0) {
          write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][0], d2[0][0], cb + lc0);
          write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][0], d3[0][0], cb + lc1);
          write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][1], d2[0][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][1], d3[0][1], cb + lc1 + 8);
          write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][0], d2[1][0], cb + lc0);
          write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][0], d3[1][0], cb + lc1);
          write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][1], d2[1][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][1], d3[1][1], cb + lc1 + 8);
        } else {
          write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][2], d2[0][2], cb + lc0);
          write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][2], d3[0][2], cb + lc1);
          write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][3], d2[0][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][3], d3[0][3], cb + lc1 + 8);
          write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][2], d2[1][2], cb + lc0);
          write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][2], d3[1][2], cb + lc1);
          write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][3], d2[1][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][3], d3[1][3], cb + lc1 + 8);
        }
      }
    }
    __syncthreads();

    // Batched FWHT_128 over all 16 tokens in parallel (only 4 __syncthreads() per 16 tokens!)
    const int my_row = tid & 127;
#pragma unroll
    for (int p2 = 0; p2 < 16; p2 += 2) {
      const int lc = p2 + (tid >> 7);
      float v = sm.ep[lc][my_row];
#pragma unroll
      for (int h = 1; h < 32; h *= 2) {
        float other = __shfl_xor_sync(full, v, h);
        v = (my_row & h) ? other - v : v + other;
      }
      sm.ep[lc][my_row] = v;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const int i = j + (j & -32);
      const float a = sm.ep[lc][i], b = sm.ep[lc][i + 32];
      sm.ep[lc][i] = a + b;
      sm.ep[lc][i + 32] = a - b;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const float a = sm.ep[lc][j], b = sm.ep[lc][j + 64];
      sm.ep[lc][j] = a + b;
      sm.ep[lc][j + 64] = a - b;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int lc = idx >> 7;
      const int r128 = idx & 127;
      const int c = cb + lc;
      const int dst = sm_dst[c];
      if (dst >= 0) {
        const float out_v = signed_value(sm.ep[lc][r128] * kInvSqrt128, dn_out_signs, m_blk + r128) * sm_wt[c];
        atomicAdd(&d_moe_sum[size_t(dst) * 2816 + m_blk + r128], out_v);
      }
    }
    __syncthreads();
  }
}

// Compile-time specialized FITQ 1.0 (T6=3 / T3P5=4 / T3=5) INT8 Tensor Core Prefill MoE
template <int CodeTag, bool IsGateUp, int BN>
__device__ __forceinline__ void fitq_moe_tc_core_code(const uint32_t* __restrict__ streams,
                                                      const uint16_t* __restrict__ scales,
                                                      float unit,
                                                      int32_t pair_base,
                                                      int32_t tok_off,
                                                      int32_t cnt,
                                                      const int32_t* __restrict__ toks,
                                                      const int8_t* __restrict__ x_i8,
                                                      const float* __restrict__ x_sc,
                                                      const int32_t* __restrict__ x_sum,
                                                      float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kTiles = kK >> 4;
  constexpr int kNt = BN / 16;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();

  __shared__ uint32_t sm_w[64][17];
  __shared__ uint32_t sm_x[BN][17];
  __shared__ int32_t sm_tok[BN];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int hw = tid >> 4;
  const int lr = tid & 15;

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r0 = wid_n * (BN / 2);

  if constexpr (IsGateUp) {
    if (tid < BN) sm_tok[tid] = (tok_off + tid < cnt) ? toks[pair_base + tok_off + tid] : -1;
  } else {
    if (tid < BN) sm_tok[tid] = (tok_off + tid < cnt) ? (pair_base + tok_off + tid) : -1;
  }
  __syncthreads();

  int d0[kNt] = {}, d1[kNt] = {}, d2[kNt] = {}, d3[kNt] = {};

  const int wb = blockIdx.x * 4 + (hw >> 2);
  const int kt = hw & 3;
  const uint32_t* band_base = streams + size_t(wb) * kTiles * words;
  const int wr = (hw >> 2) * 16 + lr;

  for (int kk = 0; kk < kK; kk += 64) {
    const int k_tile = kk >> 4;
    const uint4 wv = decode_row_code<CodeTag>(band_base + size_t(k_tile + kt) * words, lr);
    sm_w[wr][kt * 4 + 0] = wv.x;
    sm_w[wr][kt * 4 + 1] = wv.y;
    sm_w[wr][kt * 4 + 2] = wv.z;
    sm_w[wr][kt * 4 + 3] = wv.w;

    const int q4 = tid & 3;
#pragma unroll
    for (int rr = tid >> 2; rr < BN; rr += 64) {
      const int xrow = sm_tok[rr];
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (xrow >= 0) xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(xrow) * kK + kk) + q4);
      sm_x[rr][q4 * 4 + 0] = xv.x;
      sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z;
      sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid_m * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid_m * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid_m * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid_m * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0[nt]), "+r"(d1[nt]), "+r"(d2[nt]), "+r"(d3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const float sr0 = row_scale(scales, m0 + g) * unit;
  const float sr1 = row_scale(scales, m0 + g + 8) * unit;
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (tok_off + c0 < cnt) {
      const int xidx = sm_tok[c0];
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(c256) * int64_t(x_sum[xidx]);
      float* out = y_rot + size_t(pair_base + tok_off + c0) * kM + m0 + g;
      out[0] = float(256LL * int64_t(d0[nt]) - bias) * (1.0f / 256.0f) * xsc * sr0;
      out[8] = float(256LL * int64_t(d2[nt]) - bias) * (1.0f / 256.0f) * xsc * sr1;
    }
    if (tok_off + c1 < cnt) {
      const int xidx = sm_tok[c1];
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(c256) * int64_t(x_sum[xidx]);
      float* out = y_rot + size_t(pair_base + tok_off + c1) * kM + m0 + g;
      out[0] = float(256LL * int64_t(d1[nt]) - bias) * (1.0f / 256.0f) * xsc * sr0;
      out[8] = float(256LL * int64_t(d3[nt]) - bias) * (1.0f / 256.0f) * xsc * sr1;
    }
  }
}

template <int CodeTag, bool IsGateUp, int BN>
__global__ void fitq_moe_tc_grouped_code_kernel(const PrefillExpDesc* __restrict__ descs,
                                                const PrefillTileRef* __restrict__ tiles,
                                                const int32_t* __restrict__ toks,
                                                const int8_t* __restrict__ x_i8,
                                                const float* __restrict__ x_sc,
                                                const int32_t* __restrict__ x_sum,
                                                float* __restrict__ y_rot) {
  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  fitq_moe_tc_core_code<CodeTag, IsGateUp, BN>(
      IsGateUp ? d.gu_streams : d.dn_streams,
      IsGateUp ? d.gu_s_row : d.dn_s_row,
      IsGateUp ? d.gu_unit : d.dn_unit,
      d.pair_base, ref.tok_off, d.cnt,
      toks, x_i8, x_sc, x_sum, y_rot);
}

template <int CodeTag, bool IsGateUp, int BN>
__global__ void fitq_moe_tc_single_code_kernel(const uint32_t* __restrict__ streams,
                                               const uint16_t* __restrict__ scales,
                                               float unit,
                                               int32_t cnt,
                                               const int32_t* __restrict__ toks,
                                               const int8_t* __restrict__ x_i8,
                                               const float* __restrict__ x_sc,
                                               const int32_t* __restrict__ x_sum,
                                               float* __restrict__ y_rot) {
  fitq_moe_tc_core_code<CodeTag, IsGateUp, BN>(
      streams, scales, unit, 0, blockIdx.y * BN, cnt,
      toks, x_i8, x_sc, x_sum, y_rot);
}

template <int CodeTag, int BN>
__global__ void fitq_moe_tc_dn_fused_code_kernel(const PrefillExpDesc* __restrict__ descs,
                                                 const PrefillTileRef* __restrict__ tiles,
                                                 const int32_t* __restrict__ toks,
                                                 const float* __restrict__ ws,
                                                 const int8_t* __restrict__ x_i8,
                                                 const float* __restrict__ x_sc,
                                                 const int32_t* __restrict__ x_sum,
                                                 float* __restrict__ d_moe_sum) {
  constexpr int kK = 704;
  constexpr int kTiles = 44;
  constexpr int kNt = BN / 16;
  constexpr int words = code_words<CodeTag>();
  constexpr int c256 = code_c256<CodeTag>();
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  __shared__ union {
    uint32_t w[128][17];
    float ep[16][128];
  } sm;
  __shared__ uint32_t sm_x[BN][17];
  __shared__ int32_t sm_dst[BN];
  __shared__ float sm_wt[BN];

  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  const int32_t pair_base = d.pair_base;
  const int32_t tok_off = ref.tok_off;
  const int32_t cnt = d.cnt;
  const uint32_t* streams = d.dn_streams;
  const uint16_t* scales = d.dn_s_row;
  const uint32_t* dn_out_signs = d.dn_out_signs;
  const float unit = d.dn_unit;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int hw = tid >> 4;
  const int lr = tid & 15;

  const int m_blk = blockIdx.x * 128;
  const int r0 = wid_n * (BN / 2);

  if (tid < BN) {
    if (tok_off + tid < cnt) {
      sm_dst[tid] = toks[pair_base + tok_off + tid];
      sm_wt[tid] = ws[pair_base + tok_off + tid];
    } else {
      sm_dst[tid] = -1;
      sm_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  int d0[2][kNt] = {}, d1[2][kNt] = {}, d2[2][kNt] = {}, d3[2][kNt] = {};

  const int kt = hw & 3;
  const int wb0 = blockIdx.x * 8 + (hw >> 2);
  const int wb1 = wb0 + 4;
  const uint32_t* band0 = streams + size_t(wb0) * kTiles * words;
  const uint32_t* band1 = streams + size_t(wb1) * kTiles * words;
  const int wr0_ld = (hw >> 2) * 16 + lr;
  const int wr1_ld = wr0_ld + 64;
  const int q4 = tid & 3;

  for (int kk = 0; kk < kK; kk += 64) {
    const int k_tile = kk >> 4;
    const uint4 wv0 = decode_row_code<CodeTag>(band0 + size_t(k_tile + kt) * words, lr);
    sm.w[wr0_ld][kt * 4 + 0] = wv0.x;
    sm.w[wr0_ld][kt * 4 + 1] = wv0.y;
    sm.w[wr0_ld][kt * 4 + 2] = wv0.z;
    sm.w[wr0_ld][kt * 4 + 3] = wv0.w;
    const uint4 wv1 = decode_row_code<CodeTag>(band1 + size_t(k_tile + kt) * words, lr);
    sm.w[wr1_ld][kt * 4 + 0] = wv1.x;
    sm.w[wr1_ld][kt * 4 + 1] = wv1.y;
    sm.w[wr1_ld][kt * 4 + 2] = wv1.z;
    sm.w[wr1_ld][kt * 4 + 3] = wv1.w;

    if (BN == 64 || tid < 128) {
      const int rr = tid >> 2;
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (tok_off + rr < cnt) {
        xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(pair_base + tok_off + rr) * kK + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = xv.x;
      sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z;
      sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int mr = wid_m * 32 + mi * 16 + g;
        a0[mi] = sm.w[mr][ko + tg];
        a1[mi] = sm.w[mr + 8][ko + tg];
        a2[mi] = sm.w[mr][ko + 4 + tg];
        a3[mi] = sm.w[mr + 8][ko + 4 + tg];
      }
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(d0[mi][nt]), "+r"(d1[mi][nt]), "+r"(d2[mi][nt]), "+r"(d3[mi][nt])
              : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  const float sr0_0 = row_scale(scales, m_blk + wid_m * 32 + g) * unit;
  const float sr1_0 = row_scale(scales, m_blk + wid_m * 32 + g + 8) * unit;
  const float sr0_1 = row_scale(scales, m_blk + wid_m * 32 + 16 + g) * unit;
  const float sr1_1 = row_scale(scales, m_blk + wid_m * 32 + 16 + g + 8) * unit;

  auto write_pair = [&](int lc, int mr0, float sr0, float sr1, int v0, int v2, int c) {
    if (tok_off + c < cnt) {
      const int xidx = pair_base + tok_off + c;
      const float xsc = x_sc[xidx];
      const int64_t bias = int64_t(c256) * int64_t(x_sum[xidx]);
      sm.ep[lc][mr0] = float(256LL * int64_t(v0) - bias) * (1.0f / 256.0f) * xsc * sr0;
      sm.ep[lc][mr0 + 8] = float(256LL * int64_t(v2) - bias) * (1.0f / 256.0f) * xsc * sr1;
    } else {
      sm.ep[lc][mr0] = 0.0f;
      sm.ep[lc][mr0 + 8] = 0.0f;
    }
  };

#pragma unroll
  for (int cb = 0; cb < BN; cb += 16) {
    if (cb >= r0 && cb < r0 + (BN / 2)) {
      const int mr0 = wid_m * 32 + g;
      const int mr1 = mr0 + 16;
      const int lc0 = tg * 2;
      const int lc1 = lc0 + 1;
      if constexpr (BN == 32) {
        write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][0], d2[0][0], cb + lc0);
        write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][0], d3[0][0], cb + lc1);
        write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][1], d2[0][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][1], d3[0][1], cb + lc1 + 8);
        write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][0], d2[1][0], cb + lc0);
        write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][0], d3[1][0], cb + lc1);
        write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][1], d2[1][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][1], d3[1][1], cb + lc1 + 8);
      } else {
        if (cb == r0) {
          write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][0], d2[0][0], cb + lc0);
          write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][0], d3[0][0], cb + lc1);
          write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][1], d2[0][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][1], d3[0][1], cb + lc1 + 8);
          write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][0], d2[1][0], cb + lc0);
          write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][0], d3[1][0], cb + lc1);
          write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][1], d2[1][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][1], d3[1][1], cb + lc1 + 8);
        } else {
          write_pair(lc0,     mr0, sr0_0, sr1_0, d0[0][2], d2[0][2], cb + lc0);
          write_pair(lc1,     mr0, sr0_0, sr1_0, d1[0][2], d3[0][2], cb + lc1);
          write_pair(lc0 + 8, mr0, sr0_0, sr1_0, d0[0][3], d2[0][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, sr0_0, sr1_0, d1[0][3], d3[0][3], cb + lc1 + 8);
          write_pair(lc0,     mr1, sr0_1, sr1_1, d0[1][2], d2[1][2], cb + lc0);
          write_pair(lc1,     mr1, sr0_1, sr1_1, d1[1][2], d3[1][2], cb + lc1);
          write_pair(lc0 + 8, mr1, sr0_1, sr1_1, d0[1][3], d2[1][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, sr0_1, sr1_1, d1[1][3], d3[1][3], cb + lc1 + 8);
        }
      }
    }
    __syncthreads();

    const int my_row = tid & 127;
#pragma unroll
    for (int p2 = 0; p2 < 16; p2 += 2) {
      const int lc = p2 + (tid >> 7);
      float v = sm.ep[lc][my_row];
#pragma unroll
      for (int h = 1; h < 32; h *= 2) {
        float other = __shfl_xor_sync(full, v, h);
        v = (my_row & h) ? other - v : v + other;
      }
      sm.ep[lc][my_row] = v;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const int i = j + (j & -32);
      const float a = sm.ep[lc][i], b = sm.ep[lc][i + 32];
      sm.ep[lc][i] = a + b;
      sm.ep[lc][i + 32] = a - b;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const float a = sm.ep[lc][j], b = sm.ep[lc][j + 64];
      sm.ep[lc][j] = a + b;
      sm.ep[lc][j + 64] = a - b;
    }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int lc = idx >> 7;
      const int r128 = idx & 127;
      const int c = cb + lc;
      const int dst = sm_dst[c];
      if (dst >= 0) {
        const float out_v = signed_value(sm.ep[lc][r128] * kInvSqrt128, dn_out_signs, m_blk + r128) * sm_wt[c];
        atomicAdd(&d_moe_sum[size_t(dst) * 2816 + m_blk + r128], out_v);
      }
    }
    __syncthreads();
  }
}

__global__ void prefill_exp_mid_kernel(const PrefillExpDesc* __restrict__ descs,
                                       const int32_t* __restrict__ pair_to_exp,
                                       const float* __restrict__ d_exp_gu_rot,
                                       int8_t* __restrict__ d_dn_x_i8,
                                       float* __restrict__ d_dn_x_sc,
                                       int32_t* __restrict__ d_dn_x_sum) {
  constexpr int kM = 1408, kFfn = 704;
  __shared__ float sm[kM];
  __shared__ float peaks[warps];
  __shared__ int partial[warps];
  const int p = blockIdx.x;
  const PrefillExpDesc& d = descs[pair_to_exp[p]];
  const uint32_t* gu_out_signs = d.gu_out_signs;
  const uint32_t* dn_sign_in = d.dn_sign_in;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* src = d_exp_gu_rot + size_t(p) * kM;

  for (int i = tid; i < kM; i += threads) {
    float v = src[i];
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kM / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = signed_value((a + b) * 0.125f, gu_out_signs, idx);
    sm[idx + 32] = signed_value((a - b) * 0.125f, gu_out_signs, idx + 32);
  }
  __syncthreads();
  for (int i = tid; i < kFfn; i += threads) {
    const float g = sm[i], u = sm[kFfn + i];
    float v = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    v = signed_value(v, dn_sign_in, i);
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
      float other = __shfl_xor_sync(full, v, h);
      v = (i & h) ? other - v : v + other;
    }
    sm[i] = v;
  }
  __syncthreads();
  for (int j = tid; j < kFfn / 2; j += threads) {
    const int idx = j + (j & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = (a + b) * 0.125f;
    sm[idx + 32] = (a - b) * 0.125f;
  }
  __syncthreads();
  float peak = 0.0f;
  for (int i = tid; i < kFfn; i += threads) peak = fmaxf(peak, fabsf(sm[i]));
#pragma unroll
  for (int h = 16; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  if (!lane) peaks[warp] = peak;
  __syncthreads();
  peak = peaks[lane % warps];
#pragma unroll
  for (int h = warps / 2; h; h >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, h));
  const float scale = peak / 127.0f;
  int8_t* q_out = d_dn_x_i8 + size_t(p) * kFfn;
  int sum = 0;
  for (int i = tid; i < kFfn; i += threads) {
    int v = scale > 0.0f ? __float2int_rn(sm[i] / scale) : 0;
    v = max(-127, min(127, v));
    q_out[i] = int8_t(v);
    sum += v;
  }
  sum = __reduce_add_sync(full, sum);
  if (!lane) partial[warp] = sum;
  __syncthreads();
  if (!warp) {
    sum = __reduce_add_sync(full, lane < warps ? partial[lane] : 0);
    if (!lane) { d_dn_x_sc[p] = scale; d_dn_x_sum[p] = sum; }
  }
}

__global__ void prefill_exp_scatter_kernel(const PrefillExpDesc* __restrict__ descs,
                                           const int32_t* __restrict__ pair_to_exp,
                                           const int32_t* __restrict__ toks,
                                           const float* __restrict__ ws,
                                           const float* __restrict__ d_moe_pair_rot,
                                           float* __restrict__ d_moe_sum) {
  __shared__ float sm[128];
  const int tid = threadIdx.x;
  const int row = blockIdx.x * 128 + tid;
  const int p = blockIdx.y;
  const uint32_t* dn_out_signs = descs[pair_to_exp[p]].dn_out_signs;
  float v = d_moe_pair_rot[size_t(p) * 2816 + row];
#pragma unroll
  for (int h = 1; h < 32; h *= 2) {
    float other = __shfl_xor_sync(full, v, h);
    v = (tid & h) ? other - v : v + other;
  }
  sm[tid] = v;
  __syncthreads();
  if (tid < 64) {
    const int idx = tid + (tid & -32);
    const float a = sm[idx], b = sm[idx + 32];
    sm[idx] = a + b;
    sm[idx + 32] = a - b;
  }
  __syncthreads();
  if (tid < 64) {
    const float a = sm[tid], b = sm[tid + 64];
    sm[tid] = a + b;
    sm[tid + 64] = a - b;
  }
  __syncthreads();
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  const float out_v = signed_value(sm[tid] * kInvSqrt128, dn_out_signs, row) * ws[p];
  atomicAdd(&d_moe_sum[size_t(toks[p]) * 2816 + row], out_v);
}

// ============================================================================
// Phase 13A: GPU-Native Q2_LM (2.25 bpw, G=64, [M/4][K/64]) Batched Verify & TC Prefill MoE
// ============================================================================
template <bool IsGateUp, int MaxCnt = 8>
__global__ void batched_moe_q2_kernel(const BatchedExpWork* __restrict__ work,
                                      const int32_t* __restrict__ sub_idx,
                                      const int8_t* __restrict__ x_i8,
                                      const float* __restrict__ x_sc,
                                      float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kNblk = kK >> 6;  // 44 or 11
  constexpr int kVec4 = kK >> 4;  // 176 or 44

  const BatchedExpWork& wk = work[sub_idx[blockIdx.y]];
  const int cnt = (MaxCnt == 1) ? 1 : wk.cnt;
  const int pair_base = wk.pair_base;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int mr = lane & 3;
  const int kl = lane >> 2;  // 0..7
  const int mg = blockIdx.x * 4 + wid;
  const int r = mg * 4 + mr;

  const uint4* qs4 = reinterpret_cast<const uint4*>(IsGateUp ? wk.gu_q2_qs : wk.dn_q2_qs);
  const uint16_t* sc = IsGateUp ? wk.gu_q2_sc : wk.dn_q2_sc;
  const uint4* x4_base = reinterpret_cast<const uint4*>(
      x_i8 + (IsGateUp ? size_t(0) : (size_t(pair_base) * kK)));

  int toks[MaxCnt];
  if constexpr (IsGateUp) {
#pragma unroll
    for (int t = 0; t < MaxCnt; ++t) toks[t] = (t < cnt) ? wk.tok[t] : 0;
  } else {
#pragma unroll
    for (int t = 0; t < MaxCnt; ++t) toks[t] = t;
  }

  float acc[MaxCnt] = {};
  for (int gb = kl; gb < kNblk; gb += 8) {
    const size_t bi = (size_t(mg) * kNblk + size_t(gb)) * 4 + size_t(mr);
    const uint4 pk = __ldg(qs4 + bi);
    const float wd = __half2float(__ushort_as_half(__ldg(sc + bi)));
    int d[MaxCnt] = {};
#pragma unroll
    for (int pl = 0; pl < 4; ++pl) {
      const int sh = pl * 2;
      const uint32_t w0 = unpack_q2_lm_s8(pk.x >> sh);
      const uint32_t w1 = unpack_q2_lm_s8(pk.y >> sh);
      const uint32_t w2 = unpack_q2_lm_s8(pk.z >> sh);
      const uint32_t w3 = unpack_q2_lm_s8(pk.w >> sh);
      const int ko = gb * 4 + pl;
      const uint4 x0 = __ldg(x4_base + size_t(toks[0]) * kVec4 + ko);
      d[0] = dp4a_s8_s8_q2(w0, x0.x, d[0]);
      d[0] = dp4a_s8_s8_q2(w1, x0.y, d[0]);
      d[0] = dp4a_s8_s8_q2(w2, x0.z, d[0]);
      d[0] = dp4a_s8_s8_q2(w3, x0.w, d[0]);
      if constexpr (MaxCnt > 1) {
#pragma unroll
        for (int t = 1; t < MaxCnt; ++t) {
          if (t < cnt) {
            const uint4 xt = __ldg(x4_base + size_t(toks[t]) * kVec4 + ko);
            d[t] = dp4a_s8_s8_q2(w0, xt.x, d[t]);
            d[t] = dp4a_s8_s8_q2(w1, xt.y, d[t]);
            d[t] = dp4a_s8_s8_q2(w2, xt.z, d[t]);
            d[t] = dp4a_s8_s8_q2(w3, xt.w, d[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MaxCnt; ++t) {
      if (MaxCnt == 1 || t < cnt) acc[t] = __fmaf_rn(static_cast<float>(d[t]), wd, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < MaxCnt; ++t) {
    if (MaxCnt > 1 && t >= cnt) break;
    float s = acc[t];
    s += __shfl_xor_sync(full, s, 16);
    s += __shfl_xor_sync(full, s, 8);
    s += __shfl_xor_sync(full, s, 4);
    if (kl == 0) {
      const int xidx = IsGateUp ? toks[t] : (pair_base + t);
      y_rot[size_t(pair_base + t) * kM + r] = s * x_sc[xidx];
    }
  }
}

template <bool IsGateUp, int BN>
__device__ __forceinline__ void q2_moe_tc_core(const uint8_t* __restrict__ qs,
                                               const uint16_t* __restrict__ scales,
                                               int32_t pair_base,
                                               int32_t tok_off,
                                               int32_t cnt,
                                               const int32_t* __restrict__ toks,
                                               const int8_t* __restrict__ x_i8,
                                               const float* __restrict__ x_sc,
                                               float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kNblk = kK >> 6;  // 44 or 11
  constexpr int kNt = BN / 16;    // 2, 4, or 8

  __shared__ uint32_t sm_w[64][17];   // 4,352 B
  __shared__ float sm_sc[64];         //   256 B
  __shared__ uint32_t sm_x[BN][17];   // 2,176 / 4,352 / 8,704 B
  __shared__ int32_t sm_tok[BN];

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r0 = wid_n * (BN / 2);

  if (tid < BN) {
    if constexpr (IsGateUp) sm_tok[tid] = (tok_off + tid < cnt) ? toks[pair_base + tok_off + tid] : -1;
    else sm_tok[tid] = (tok_off + tid < cnt) ? (pair_base + tok_off + tid) : -1;
  }
  __syncthreads();

  float f0[kNt] = {}, f1[kNt] = {}, f2[kNt] = {}, f3[kNt] = {};
  const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
  const int q4 = tid & 3;

  for (int gb = 0; gb < kNblk; ++gb) {
    const int kk = gb << 6;
    if (tid < 64) {
      const int rr = tid;
      const int gm = m_blk + rr;
      const size_t bi = (size_t(gm >> 2) * kNblk + size_t(gb)) * 4 + size_t(gm & 3);
      const uint4 pk = __ldg(qs4 + bi);
      sm_sc[rr] = __half2float(__ushort_as_half(__ldg(scales + bi)));
      sm_w[rr][0]  = unpack_q2_lm_s8(pk.x);      sm_w[rr][1]  = unpack_q2_lm_s8(pk.y);
      sm_w[rr][2]  = unpack_q2_lm_s8(pk.z);      sm_w[rr][3]  = unpack_q2_lm_s8(pk.w);
      sm_w[rr][4]  = unpack_q2_lm_s8(pk.x >> 2); sm_w[rr][5]  = unpack_q2_lm_s8(pk.y >> 2);
      sm_w[rr][6]  = unpack_q2_lm_s8(pk.z >> 2); sm_w[rr][7]  = unpack_q2_lm_s8(pk.w >> 2);
      sm_w[rr][8]  = unpack_q2_lm_s8(pk.x >> 4); sm_w[rr][9]  = unpack_q2_lm_s8(pk.y >> 4);
      sm_w[rr][10] = unpack_q2_lm_s8(pk.z >> 4); sm_w[rr][11] = unpack_q2_lm_s8(pk.w >> 4);
      sm_w[rr][12] = unpack_q2_lm_s8(pk.x >> 6); sm_w[rr][13] = unpack_q2_lm_s8(pk.y >> 6);
      sm_w[rr][14] = unpack_q2_lm_s8(pk.z >> 6); sm_w[rr][15] = unpack_q2_lm_s8(pk.w >> 6);
    }
#pragma unroll
    for (int rr = tid >> 2; rr < BN; rr += 64) {
      const int xrow = sm_tok[rr];
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (xrow >= 0) xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(xrow) * kK + kk) + q4);
      sm_x[rr][q4 * 4 + 0] = xv.x; sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z; sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

    const float sr0 = sm_sc[wid_m * 16 + g];
    const float sr1 = sm_sc[wid_m * 16 + g + 8];
    int s0[kNt] = {}, s1[kNt] = {}, s2[kNt] = {}, s3[kNt] = {};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      const uint32_t a0 = sm_w[wid_m * 16 + g][ko + tg];
      const uint32_t a1 = sm_w[wid_m * 16 + g + 8][ko + tg];
      const uint32_t a2 = sm_w[wid_m * 16 + g][ko + 4 + tg];
      const uint32_t a3 = sm_w[wid_m * 16 + g + 8][ko + 4 + tg];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(s0[nt]), "+r"(s1[nt]), "+r"(s2[nt]), "+r"(s3[nt])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      f0[nt] = __fmaf_rn(static_cast<float>(s0[nt]), sr0, f0[nt]);
      f1[nt] = __fmaf_rn(static_cast<float>(s1[nt]), sr0, f1[nt]);
      f2[nt] = __fmaf_rn(static_cast<float>(s2[nt]), sr1, f2[nt]);
      f3[nt] = __fmaf_rn(static_cast<float>(s3[nt]), sr1, f3[nt]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (tok_off + c0 < cnt) {
      const float xsc = x_sc[sm_tok[c0]];
      float* out = y_rot + size_t(pair_base + tok_off + c0) * kM + m0 + g;
      out[0] = f0[nt] * xsc;
      out[8] = f2[nt] * xsc;
    }
    if (tok_off + c1 < cnt) {
      const float xsc = x_sc[sm_tok[c1]];
      float* out = y_rot + size_t(pair_base + tok_off + c1) * kM + m0 + g;
      out[0] = f1[nt] * xsc;
      out[8] = f3[nt] * xsc;
    }
  }
}

template <int BN>
__global__ void q2_moe_tc_gu_grouped_kernel(const PrefillExpDesc* __restrict__ descs,
                                            const PrefillTileRef* __restrict__ tiles,
                                            const int32_t* __restrict__ toks,
                                            const int8_t* __restrict__ x_i8,
                                            const float* __restrict__ x_sc,
                                            float* __restrict__ y_rot) {
  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  q2_moe_tc_core<true, BN>(d.gu_q2_qs, d.gu_q2_sc, d.pair_base, ref.tok_off, d.cnt, toks, x_i8, x_sc, y_rot);
}

template <bool IsGateUp, int BN>
__global__ void q2_moe_tc_single_kernel(const uint8_t* __restrict__ qs,
                                        const uint16_t* __restrict__ scales,
                                        int32_t cnt,
                                        const int32_t* __restrict__ toks,
                                        const int8_t* __restrict__ x_i8,
                                        const float* __restrict__ x_sc,
                                        float* __restrict__ y_rot) {
  q2_moe_tc_core<IsGateUp, BN>(qs, scales, 0, blockIdx.y * BN, cnt, toks, x_i8, x_sc, y_rot);
}

template <int BN>
__global__ void q2_moe_tc_dn_fused_kernel(const PrefillExpDesc* __restrict__ descs,
                                          const PrefillTileRef* __restrict__ tiles,
                                          const int32_t* __restrict__ toks,
                                          const float* __restrict__ ws,
                                          const int8_t* __restrict__ x_i8,
                                          const float* __restrict__ x_sc,
                                          float* __restrict__ d_moe_sum) {
  constexpr int kK = 704;
  constexpr int kNblk = 11;
  constexpr int kNt = BN / 16;  // 2 or 4
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  __shared__ union {
    uint32_t w[128][17];   // 8,704 B
    float ep[16][128];     // 8,192 B
  } sm;
  __shared__ float sm_sc[128];
  __shared__ uint32_t sm_x[BN][17];
  __shared__ int32_t sm_dst[BN];
  __shared__ float sm_wt[BN];

  const PrefillTileRef ref = tiles[blockIdx.y];
  const PrefillExpDesc& d = descs[ref.exp_idx];
  const int32_t pair_base = d.pair_base;
  const int32_t tok_off = ref.tok_off;
  const int32_t cnt = d.cnt;
  const uint4* qs4 = reinterpret_cast<const uint4*>(d.dn_q2_qs);
  const uint16_t* scales = d.dn_q2_sc;
  const uint32_t* dn_out_signs = d.dn_out_signs;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int m_blk = blockIdx.x * 128;
  const int r0 = wid_n * (BN / 2);

  if (tid < BN) {
    if (tok_off + tid < cnt) {
      sm_dst[tid] = toks[pair_base + tok_off + tid];
      sm_wt[tid] = ws[pair_base + tok_off + tid];
    } else {
      sm_dst[tid] = -1;
      sm_wt[tid] = 0.0f;
    }
  }
  __syncthreads();

  float f0[2][kNt] = {}, f1[2][kNt] = {}, f2[2][kNt] = {}, f3[2][kNt] = {};
  const int q4 = tid & 3;

  for (int gb = 0; gb < kNblk; ++gb) {
    const int kk = gb << 6;
    if (tid < 128) {
      const int rr = tid;
      const int gm = m_blk + rr;
      const size_t bi = (size_t(gm >> 2) * kNblk + size_t(gb)) * 4 + size_t(gm & 3);
      const uint4 pk = __ldg(qs4 + bi);
      sm_sc[rr] = __half2float(__ushort_as_half(__ldg(scales + bi)));
      sm.w[rr][0]  = unpack_q2_lm_s8(pk.x);      sm.w[rr][1]  = unpack_q2_lm_s8(pk.y);
      sm.w[rr][2]  = unpack_q2_lm_s8(pk.z);      sm.w[rr][3]  = unpack_q2_lm_s8(pk.w);
      sm.w[rr][4]  = unpack_q2_lm_s8(pk.x >> 2); sm.w[rr][5]  = unpack_q2_lm_s8(pk.y >> 2);
      sm.w[rr][6]  = unpack_q2_lm_s8(pk.z >> 2); sm.w[rr][7]  = unpack_q2_lm_s8(pk.w >> 2);
      sm.w[rr][8]  = unpack_q2_lm_s8(pk.x >> 4); sm.w[rr][9]  = unpack_q2_lm_s8(pk.y >> 4);
      sm.w[rr][10] = unpack_q2_lm_s8(pk.z >> 4); sm.w[rr][11] = unpack_q2_lm_s8(pk.w >> 4);
      sm.w[rr][12] = unpack_q2_lm_s8(pk.x >> 6); sm.w[rr][13] = unpack_q2_lm_s8(pk.y >> 6);
      sm.w[rr][14] = unpack_q2_lm_s8(pk.z >> 6); sm.w[rr][15] = unpack_q2_lm_s8(pk.w >> 6);
    }
    if (BN == 64 || tid < 128) {
      const int rr = tid >> 2;
      uint4 xv = make_uint4(0, 0, 0, 0);
      if (tok_off + rr < cnt) {
        xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + size_t(pair_base + tok_off + rr) * kK + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = xv.x; sm_x[rr][q4 * 4 + 1] = xv.y;
      sm_x[rr][q4 * 4 + 2] = xv.z; sm_x[rr][q4 * 4 + 3] = xv.w;
    }
    __syncthreads();

    int s0[2][kNt] = {}, s1[2][kNt] = {}, s2[2][kNt] = {}, s3[2][kNt] = {};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 8;
      uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int mr = wid_m * 32 + mi * 16 + g;
        a0[mi] = sm.w[mr][ko + tg];
        a1[mi] = sm.w[mr + 8][ko + tg];
        a2[mi] = sm.w[mr][ko + 4 + tg];
        a3[mi] = sm.w[mr + 8][ko + 4 + tg];
      }
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const uint32_t b0 = sm_x[r0 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[r0 + nt * 8 + g][ko + 4 + tg];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+r"(s0[mi][nt]), "+r"(s1[mi][nt]), "+r"(s2[mi][nt]), "+r"(s3[mi][nt])
              : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const float sr0 = sm_sc[wid_m * 32 + mi * 16 + g];
      const float sr1 = sm_sc[wid_m * 32 + mi * 16 + g + 8];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        f0[mi][nt] = __fmaf_rn(static_cast<float>(s0[mi][nt]), sr0, f0[mi][nt]);
        f1[mi][nt] = __fmaf_rn(static_cast<float>(s1[mi][nt]), sr0, f1[mi][nt]);
        f2[mi][nt] = __fmaf_rn(static_cast<float>(s2[mi][nt]), sr1, f2[mi][nt]);
        f3[mi][nt] = __fmaf_rn(static_cast<float>(s3[mi][nt]), sr1, f3[mi][nt]);
      }
    }
    __syncthreads();
  }

  auto write_pair = [&](int lc, int mr0, float v0, float v2, int c) {
    if (tok_off + c < cnt) {
      const float xsc = x_sc[pair_base + tok_off + c];
      sm.ep[lc][mr0] = v0 * xsc;
      sm.ep[lc][mr0 + 8] = v2 * xsc;
    } else {
      sm.ep[lc][mr0] = 0.0f;
      sm.ep[lc][mr0 + 8] = 0.0f;
    }
  };

#pragma unroll
  for (int cb = 0; cb < BN; cb += 16) {
    if (cb >= r0 && cb < r0 + (BN / 2)) {
      const int mr0 = wid_m * 32 + g;
      const int mr1 = mr0 + 16;
      const int lc0 = tg * 2;
      const int lc1 = lc0 + 1;
      if constexpr (BN == 32) {
        write_pair(lc0,     mr0, f0[0][0], f2[0][0], cb + lc0);
        write_pair(lc1,     mr0, f1[0][0], f3[0][0], cb + lc1);
        write_pair(lc0 + 8, mr0, f0[0][1], f2[0][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr0, f1[0][1], f3[0][1], cb + lc1 + 8);
        write_pair(lc0,     mr1, f0[1][0], f2[1][0], cb + lc0);
        write_pair(lc1,     mr1, f1[1][0], f3[1][0], cb + lc1);
        write_pair(lc0 + 8, mr1, f0[1][1], f2[1][1], cb + lc0 + 8);
        write_pair(lc1 + 8, mr1, f1[1][1], f3[1][1], cb + lc1 + 8);
      } else {
        if (cb == r0) {
          write_pair(lc0,     mr0, f0[0][0], f2[0][0], cb + lc0);
          write_pair(lc1,     mr0, f1[0][0], f3[0][0], cb + lc1);
          write_pair(lc0 + 8, mr0, f0[0][1], f2[0][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, f1[0][1], f3[0][1], cb + lc1 + 8);
          write_pair(lc0,     mr1, f0[1][0], f2[1][0], cb + lc0);
          write_pair(lc1,     mr1, f1[1][0], f3[1][0], cb + lc1);
          write_pair(lc0 + 8, mr1, f0[1][1], f2[1][1], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, f1[1][1], f3[1][1], cb + lc1 + 8);
        } else {
          write_pair(lc0,     mr0, f0[0][2], f2[0][2], cb + lc0);
          write_pair(lc1,     mr0, f1[0][2], f3[0][2], cb + lc1);
          write_pair(lc0 + 8, mr0, f0[0][3], f2[0][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr0, f1[0][3], f3[0][3], cb + lc1 + 8);
          write_pair(lc0,     mr1, f0[1][2], f2[1][2], cb + lc0);
          write_pair(lc1,     mr1, f1[1][2], f3[1][2], cb + lc1);
          write_pair(lc0 + 8, mr1, f0[1][3], f2[1][3], cb + lc0 + 8);
          write_pair(lc1 + 8, mr1, f1[1][3], f3[1][3], cb + lc1 + 8);
        }
      }
    }
    __syncthreads();

    const int my_row = tid & 127;
#pragma unroll
    for (int p2 = 0; p2 < 16; p2 += 2) {
      const int lc = p2 + (tid >> 7);
      float v = sm.ep[lc][my_row];
#pragma unroll
      for (int h = 1; h < 32; h *= 2) {
        float other = __shfl_xor_sync(full, v, h);
        v = (my_row & h) ? other - v : v + other;
      }
      sm.ep[lc][my_row] = v;
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const int i = j + (j & -32);
      const float a = sm.ep[lc][i], b = sm.ep[lc][i + 32];
      sm.ep[lc][i] = a + b;
      sm.ep[lc][i + 32] = a - b;
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < 16 * 64; idx += 256) {
      const int lc = idx >> 6;
      const int j = idx & 63;
      const float a = sm.ep[lc][j], b = sm.ep[lc][j + 64];
      sm.ep[lc][j] = a + b;
      sm.ep[lc][j + 64] = a - b;
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int lc = idx >> 7;
      const int r128 = idx & 127;
      const int c = cb + lc;
      const int dst = sm_dst[c];
      if (dst >= 0) {
        const float out_v = signed_value(sm.ep[lc][r128] * kInvSqrt128, dn_out_signs, m_blk + r128) * sm_wt[c];
        atomicAdd(&d_moe_sum[size_t(dst) * 2816 + m_blk + r128], out_v);
      }
    }
    __syncthreads();
  }
}

template <bool IsGateUp>
__global__ void staged_exp_q2_kernel(const uint8_t* __restrict__ qs,
                                     const uint16_t* __restrict__ sc,
                                     const int32_t* __restrict__ toks, int cnt,
                                     const int8_t* __restrict__ x_i8,
                                     const float* __restrict__ x_sc,
                                     float* __restrict__ y_rot) {
  constexpr int kM = IsGateUp ? 1408 : 2816;
  constexpr int kK = IsGateUp ? 2816 : 704;
  constexpr int kNblk = kK >> 6;
  constexpr int kVec4 = kK >> 4;
  const int off = blockIdx.y * 8;
  const int n = min(8, cnt - off);
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int mr = lane & 3;
  const int kl = lane >> 2;
  const int mg = blockIdx.x * 4 + wid;
  const int r = mg * 4 + mr;

  const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
  const uint4* x4_base = reinterpret_cast<const uint4*>(
      x_i8 + (IsGateUp ? size_t(0) : (size_t(off) * kK)));

  int t_idx[8] = {};
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < n) t_idx[t] = IsGateUp ? toks[off + t] : t;
  }

  float acc[8] = {};
  for (int gb = kl; gb < kNblk; gb += 8) {
    const size_t bi = (size_t(mg) * kNblk + size_t(gb)) * 4 + size_t(mr);
    const uint4 pk = __ldg(qs4 + bi);
    const float wd = __half2float(__ushort_as_half(__ldg(sc + bi)));
    int d[8] = {};
#pragma unroll
    for (int pl = 0; pl < 4; ++pl) {
      const int sh = pl * 2;
      const uint32_t w0 = unpack_q2_lm_s8(pk.x >> sh);
      const uint32_t w1 = unpack_q2_lm_s8(pk.y >> sh);
      const uint32_t w2 = unpack_q2_lm_s8(pk.z >> sh);
      const uint32_t w3 = unpack_q2_lm_s8(pk.w >> sh);
      const int ko = gb * 4 + pl;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < n) {
          const uint4 xt = __ldg(x4_base + size_t(t_idx[t]) * kVec4 + ko);
          d[t] = dp4a_s8_s8_q2(w0, xt.x, d[t]);
          d[t] = dp4a_s8_s8_q2(w1, xt.y, d[t]);
          d[t] = dp4a_s8_s8_q2(w2, xt.z, d[t]);
          d[t] = dp4a_s8_s8_q2(w3, xt.w, d[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < n) acc[t] = __fmaf_rn(static_cast<float>(d[t]), wd, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= n) break;
    float s = acc[t];
    s += __shfl_xor_sync(full, s, 16);
    s += __shfl_xor_sync(full, s, 8);
    s += __shfl_xor_sync(full, s, 4);
    if (kl == 0) {
      const int xidx = IsGateUp ? t_idx[t] : (off + t);
      y_rot[size_t(off + t) * kM + r] = s * x_sc[xidx];
    }
  }
}

}  // namespace

void launch_rot_in_f32(const float* x, const uint32_t* signs, int rows, int k,
                       int rot, float* out, cudaStream_t s) {
  launch_rotation<false>(x, signs, rows, k, rot, out, s);
}

void launch_rot_in_a8(const float* x, const uint32_t* signs, int rows, int k,
                      int rot, int8_t* q, float* scales, int32_t* sums,
                      float* tmp, cudaStream_t s) {
  if (k > 8192 && rot > 1) {
    launch_rot_in_f32(x, signs, rows, k, rot, tmp, s);
    x = tmp;
    rot = 1;
  }
  quantize<<<rows, threads, rot == 1 ? 0 : k * sizeof(float), s>>>(
      x, signs, k, rot, float(1.0 / std::sqrt(double(rot))), q, scales, sums);
}

void launch_inv_rot_out(const float* x, const uint32_t* signs, int rows, int m,
                        int rot, float* out, cudaStream_t s) {
  launch_rotation<true>(x, signs, rows, m, rot, out, s);
}

static inline uint8_t code_type_to_tag(CodeType code) {
  switch (code) {
    case CodeType::T4: return 0;
    case CodeType::T5: return 1;
    case CodeType::T6: return 3;
    case CodeType::T3P5: return 4;
    case CodeType::T3: return 5;
    default: return 0;
  }
}

void launch_packed_gemv_a8(CodeType code, const uint32_t* streams, const uint16_t* scales,
                           float unit, int m, int k, const int8_t* x, const float* xs,
                           const int32_t* sum, float* y, cudaStream_t s, int32_t* raw) {
  switch (code) {
    case CodeType::T4: packed_a8<false>(streams, scales, unit, m, k, x, xs, sum, y, s, raw); break;
    case CodeType::T5: packed_a8<true>(streams, scales, unit, m, k, x, xs, sum, y, s, raw); break;
    case CodeType::T6:
      packed_code_kernel<3, true><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, xs, sum, y, raw);
      break;
    case CodeType::T3P5:
      packed_code_kernel<4, true><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, xs, sum, y, raw);
      break;
    case CodeType::T3:
      packed_code_kernel<5, true><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, xs, sum, y, raw);
      break;
    default: break;
  }
}

void launch_packed_gemv_f32(CodeType code, const uint32_t* streams, const uint16_t* scales,
                            float unit, int m, int k, const float* x, float* y, cudaStream_t s) {
  switch (code) {
    case CodeType::T4:
      packed<false, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
      break;
    case CodeType::T5:
      packed<true, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
      break;
    case CodeType::T6:
      packed_code_kernel<3, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
      break;
    case CodeType::T3P5:
      packed_code_kernel<4, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
      break;
    case CodeType::T3:
      packed_code_kernel<5, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
      break;
    default: break;
  }
}

void launch_plain8_gemv_a8(const uint8_t* weights, const uint16_t* scales, int m, int k,
                           const int8_t* x, const float* xs, const int32_t* sum, float* y,
                           cudaStream_t s, int32_t* raw) {
  int blocks = (m + warps - 1) / warps;
  if (k == 2816)
    plain<true, 2816><<<blocks, threads, 0, s>>>(weights, scales, m, k, x, xs, sum, y, raw);
  else if (k == 2112)
    plain<true, 2112><<<blocks, threads, 0, s>>>(weights, scales, m, k, x, xs, sum, y, raw);
  else if (k == 4096)
    plain<true, 4096><<<blocks, threads, 0, s>>>(weights, scales, m, k, x, xs, sum, y, raw);
  else if (k == 8192)
    plain<true, 8192><<<blocks, threads, 0, s>>>(weights, scales, m, k, x, xs, sum, y, raw);
  else
    plain<true><<<blocks, threads, 0, s>>>(weights, scales, m, k, x, xs, sum, y, raw);
}

void launch_plain8_gemv_f32(const uint8_t* weights, const uint16_t* scales, int m, int k,
                            const float* x, float* y, cudaStream_t s) {
  plain<false><<<(m + warps - 1) / warps, threads, 0, s>>>(
      weights, scales, m, k, x, nullptr, nullptr, y, nullptr);
}

void launch_rms_norm_rot_in_a8(const float* d_x, const float* d_w, const uint32_t* d_sign_in,
                               int R, int K, int rot_in, float eps,
                               int8_t* d_x_i8, float* d_x_scale, int32_t* d_x_sum,
                               float* d_norm_out, cudaStream_t s) {
  const float norm_fwht = float(1.0 / std::sqrt(double(rot_in)));
  rms_norm_rot_in_a8_kernel<<<R, threads, size_t(K) * sizeof(float), s>>>(
      d_x, d_w, d_sign_in, K, rot_in, norm_fwht, eps, d_x_i8, d_x_scale, d_x_sum, d_norm_out);
}

void launch_plain8_multi_gemv_a8(const Plain8MatDesc* mats, int n_mats, int K,
                                 const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                 cudaStream_t s) {
  Plain8MultiArgs args{};
  args.row_off[0] = 0;
  for (int i = 0; i < n_mats; ++i) {
    args.u8[i] = mats[i].u8;
    args.s_row[i] = mats[i].s_row;
    args.y_rot[i] = mats[i].y_rot;
    args.row_off[i + 1] = args.row_off[i] + mats[i].M;
  }
  const int blocks = (args.row_off[n_mats] + warps - 1) / warps;
  if (K == 2816 && n_mats == 3) {
    plain_multi_a8_kernel<2816, 3><<<blocks, threads, 0, s>>>(args, d_x_i8, d_x_scale, d_x_sum);
  } else if (K == 2816 && n_mats == 2) {
    plain_multi_a8_kernel<2816, 2><<<blocks, threads, 0, s>>>(args, d_x_i8, d_x_scale, d_x_sum);
  } else {
    for (int i = 0; i < n_mats; ++i) {
      launch_plain8_gemv_a8(mats[i].u8, mats[i].s_row, mats[i].M, K, d_x_i8, d_x_scale, d_x_sum, mats[i].y_rot, s);
    }
  }
}

void launch_grouped_moe_a8(const GroupedMoEParams& p,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_exp_gu, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                           float* d_moe_each, float* d_moe_sum, cudaStream_t s) {
  (void)d_moe_sum;
  if (p.n_gpu <= 0) return;

  // Stage 1: Gate+Up (1 band per block -> 88 x n_sub blocks at optimal 22/16 warps -> ~370+ GB/s!)
  SubList gu_t4{}, gu_t5{}, gu_q2{}, gu_t6{}, gu_t3p5{}, gu_t3{};
  int n_gu4 = 0, n_gu5 = 0, n_guq = 0, n_gu6 = 0, n_gu35 = 0, n_gu3 = 0;
  for (int i = 0; i < p.n_gpu; ++i) {
    switch (p.gu_code[i]) {
      case 0: gu_t4.idx[n_gu4++] = i; break;
      case 1: gu_t5.idx[n_gu5++] = i; break;
      case 2: gu_q2.idx[n_guq++] = i; break;
      case 3: gu_t6.idx[n_gu6++] = i; break;
      case 4: gu_t3p5.idx[n_gu35++] = i; break;
      case 5: gu_t3.idx[n_gu3++] = i; break;
      default: break;
    }
  }
  if (n_gu4 > 0) {
    grouped_moe_gu_raw_kernel<false, 22><<<dim3(88, n_gu4), 704, 0, s>>>(p, gu_t4, d_x_i8, d_x_scale, d_x_sum, d_exp_gu);
  }
  if (n_gu5 > 0) {
    grouped_moe_gu_raw_kernel<true, 16><<<dim3(88, n_gu5), 512, 0, s>>>(p, gu_t5, d_x_i8, d_x_scale, d_x_sum, d_exp_gu);
  }
  if (n_gu6 > 0) {
    grouped_moe_gu_raw_code_kernel<3><<<dim3(88, n_gu6), 512, 0, s>>>(p, gu_t6, d_x_i8, d_x_scale, d_x_sum, d_exp_gu);
  }
  if (n_gu35 > 0) {
    grouped_moe_gu_raw_code_kernel<4><<<dim3(88, n_gu35), 512, 0, s>>>(p, gu_t3p5, d_x_i8, d_x_scale, d_x_sum, d_exp_gu);
  }
  if (n_gu3 > 0) {
    grouped_moe_gu_raw_code_kernel<5><<<dim3(88, n_gu3), 512, 0, s>>>(p, gu_t3, d_x_i8, d_x_scale, d_x_sum, d_exp_gu);
  }
  if (n_guq > 0) {
    grouped_moe_q2_kernel<true><<<dim3(88, n_guq), 128, 0, s>>>(p, gu_q2, d_x_i8, d_x_scale, d_exp_gu);
  }

  // Stage 2: inv_rot_out(64) + GELU(gate)*up + rot_in_a8(64) for all n_gpu experts in 1 launch!
  grouped_invrot_gelu_rot_a8_kernel<<<p.n_gpu, 256, 0, s>>>(p, d_exp_gu, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);

  // Stage 3: Down (1 band per block -> 176 x n_sub blocks at optimal 8 warps!)
  SubList dn_t4{}, dn_t5{}, dn_q2{}, dn_t6{}, dn_t3p5{}, dn_t3{};
  int n_dn4 = 0, n_dn5 = 0, n_dnq = 0, n_dn6 = 0, n_dn35 = 0, n_dn3 = 0;
  for (int i = 0; i < p.n_gpu; ++i) {
    switch (p.dn_code[i]) {
      case 0: dn_t4.idx[n_dn4++] = i; break;
      case 1: dn_t5.idx[n_dn5++] = i; break;
      case 2: dn_q2.idx[n_dnq++] = i; break;
      case 3: dn_t6.idx[n_dn6++] = i; break;
      case 4: dn_t3p5.idx[n_dn35++] = i; break;
      case 5: dn_t3.idx[n_dn3++] = i; break;
      default: break;
    }
  }
  if (n_dn4 > 0) {
    grouped_moe_dn_raw_kernel<false><<<dim3(176, n_dn4), 256, 0, s>>>(p, dn_t4, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_each);
  }
  if (n_dn5 > 0) {
    grouped_moe_dn_raw_kernel<true><<<dim3(176, n_dn5), 256, 0, s>>>(p, dn_t5, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_each);
  }
  if (n_dn6 > 0) {
    grouped_moe_dn_raw_code_kernel<3><<<dim3(176, n_dn6), 256, 0, s>>>(p, dn_t6, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_each);
  }
  if (n_dn35 > 0) {
    grouped_moe_dn_raw_code_kernel<4><<<dim3(176, n_dn35), 256, 0, s>>>(p, dn_t3p5, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_each);
  }
  if (n_dn3 > 0) {
    grouped_moe_dn_raw_code_kernel<5><<<dim3(176, n_dn3), 256, 0, s>>>(p, dn_t3, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_each);
  }
  if (n_dnq > 0) {
    grouped_moe_q2_kernel<false><<<dim3(176, n_dnq), 128, 0, s>>>(p, dn_q2, d_dn_x_i8, d_dn_x_sc, d_moe_each);
  }
}

void launch_grouped_dn_invrot_sum(const GroupedMoEParams& p, const float* d_moe_each,
                                  const float* d_moe_cpu, bool has_cpu,
                                  float* d_moe_sum, cudaStream_t s) {
  grouped_dn_invrot128_sum_kernel<<<22, 128, 0, s>>>(p, d_moe_each, d_moe_cpu, has_cpu, d_moe_sum);
}

void launch_plain8_mm_a8(const uint8_t* d_u8, const uint16_t* d_s_row, int M, int K, int R,
                         const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                         float* d_y_rot, cudaStream_t s, int32_t* d_acc_out) {
  if (R <= 1) {
    launch_plain8_gemv_a8(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, s, d_acc_out);
    return;
  }
  if (R <= 8) {
    // 100% coalesced warp-per-row uint4 dp4a (exact compile-time R -> ~380 GB/s!)
    const int blocks = (M + warps - 1) / warps;
    switch (R) {
      case 2: plain_mm_small_a8_kernel<2><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      case 3: plain_mm_small_a8_kernel<3><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      case 4: plain_mm_small_a8_kernel<4><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      case 5: plain_mm_small_a8_kernel<5><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      case 6: plain_mm_small_a8_kernel<6><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      case 7: plain_mm_small_a8_kernel<7><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
      default: plain_mm_small_a8_kernel<8><<<blocks, threads, 0, s>>>(d_u8, d_s_row, M, K, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out); break;
    }
    return;
  }
  // R >= 96 and K % 64 == 0: 8-warp BM=128, BN=128, BK=64 cp.async 2-stage Tensor Core GEMM!
  if (R >= 96 && (K % 64) == 0) {
    const dim3 grid((M + 127) / 128, (R + 127) / 128);
    plain_mm_tc_bm128_bn128_a8_kernel<<<grid, 256, 0, s>>>(d_u8, d_s_row, M, K, R, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out);
    return;
  }
  // R >= 33: 8-warp BM=64, BN=64, BK=64 Ampere sm_86 INT8 Tensor Core GEMM (2x less weight traffic!)
  if (R >= 33) {
    const dim3 grid((M + 63) / 64, (R + 63) / 64);
    plain_mm_tc_bn64_a8_kernel<<<grid, 256, 0, s>>>(d_u8, d_s_row, M, K, R, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out);
    return;
  }
  // R in 9..16 and K % 64 == 0: 4-warp BM=64, BN=16, BK=64 (half the MMA/SMEM of BN=32!)
  if (R <= 16 && (K % 64) == 0) {
    const dim3 grid((M + 63) / 64, 1);
    plain_mm_tc_bn16_a8_kernel<<<grid, 128, 0, s>>>(d_u8, d_s_row, M, K, R, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out);
    return;
  }
  // R in 9..32: 4-warp BM=64, BN=32, BK=64 Ampere sm_86 INT8 Tensor Core GEMM
  const dim3 grid((M + 63) / 64, (R + 31) / 32);
  plain_mm_tc_a8_kernel<<<grid, 128, 0, s>>>(d_u8, d_s_row, M, K, R, d_x_i8, d_x_scale, d_x_sum, d_y_rot, d_acc_out);
}

void launch_batched_moe_a8(const BatchedExpWork* d_work, const int32_t* d_gu_t4_idx, int n_gu4,
                           const int32_t* d_gu_t5_idx, int n_gu5,
                           const int32_t* d_dn_t4_idx, int n_dn4,
                           const int32_t* d_dn_t5_idx, int n_dn5,
                           const int32_t* d_pair_to_work, int total_pairs, int R,
                           const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                           float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                           float* d_moe_pair_rot,
                           const RowPairMap* d_row_map,
                           const float* d_moe_cpu, bool has_cpu,
                           float* d_moe_sum, cudaStream_t s,
                           const int32_t* d_gu_q2_idx, int n_gu_q2,
                           const int32_t* d_dn_q2_idx, int n_dn_q2,
                           const int32_t* d_gu_q2_1_idx, int n_gu_q2_1,
                           const int32_t* d_dn_q2_1_idx, int n_dn_q2_1,
                           const int32_t* d_gu_t6_idx, int n_gu6,
                           const int32_t* d_gu_t3p5_idx, int n_gu35,
                           const int32_t* d_gu_t3_idx, int n_gu3,
                           const int32_t* d_dn_t6_idx, int n_dn6,
                           const int32_t* d_dn_t3p5_idx, int n_dn35,
                           const int32_t* d_dn_t3_idx, int n_dn3) {
  if (total_pairs > 0) {
    if (n_gu4 > 0) {
      batched_moe_gu_raw_kernel<false><<<dim3(88, n_gu4), 256, 0, s>>>(
          d_work, d_gu_t4_idx, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
    }
    if (n_gu5 > 0) {
      batched_moe_gu_raw_kernel<true><<<dim3(88, n_gu5), 256, 0, s>>>(
          d_work, d_gu_t5_idx, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
    }
    if (n_gu6 > 0 && d_gu_t6_idx != nullptr) {
      batched_moe_gu_code_kernel<3><<<dim3(88, n_gu6), 256, 0, s>>>(
          d_work, d_gu_t6_idx, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
    }
    if (n_gu35 > 0 && d_gu_t3p5_idx != nullptr) {
      batched_moe_gu_code_kernel<4><<<dim3(88, n_gu35), 256, 0, s>>>(
          d_work, d_gu_t3p5_idx, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
    }
    if (n_gu3 > 0 && d_gu_t3_idx != nullptr) {
      batched_moe_gu_code_kernel<5><<<dim3(88, n_gu3), 256, 0, s>>>(
          d_work, d_gu_t3_idx, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
    }
    if (n_gu_q2_1 > 0 && d_gu_q2_1_idx != nullptr) {
      batched_moe_q2_kernel<true, 1><<<dim3(88, n_gu_q2_1), 128, 0, s>>>(
          d_work, d_gu_q2_1_idx, d_x_i8, d_x_scale, d_exp_gu_rot);
    }
    if (n_gu_q2 > 0 && d_gu_q2_idx != nullptr) {
      batched_moe_q2_kernel<true, 8><<<dim3(88, n_gu_q2), 128, 0, s>>>(
          d_work, d_gu_q2_idx, d_x_i8, d_x_scale, d_exp_gu_rot);
    }
    batched_invrot_gelu_rot_a8_kernel<<<total_pairs, 256, 0, s>>>(
        d_work, d_pair_to_work, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);
    if (n_dn4 > 0) {
      batched_moe_dn_raw_kernel<false><<<dim3(176, n_dn4), 256, 0, s>>>(
          d_work, d_dn_t4_idx, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    }
    if (n_dn5 > 0) {
      batched_moe_dn_raw_kernel<true><<<dim3(176, n_dn5), 256, 0, s>>>(
          d_work, d_dn_t5_idx, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    }
    if (n_dn6 > 0 && d_dn_t6_idx != nullptr) {
      batched_moe_dn_code_kernel<3><<<dim3(176, n_dn6), 256, 0, s>>>(
          d_work, d_dn_t6_idx, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    }
    if (n_dn35 > 0 && d_dn_t3p5_idx != nullptr) {
      batched_moe_dn_code_kernel<4><<<dim3(176, n_dn35), 256, 0, s>>>(
          d_work, d_dn_t3p5_idx, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    }
    if (n_dn3 > 0 && d_dn_t3_idx != nullptr) {
      batched_moe_dn_code_kernel<5><<<dim3(176, n_dn3), 256, 0, s>>>(
          d_work, d_dn_t3_idx, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    }
    if (n_dn_q2_1 > 0 && d_dn_q2_1_idx != nullptr) {
      batched_moe_q2_kernel<false, 1><<<dim3(176, n_dn_q2_1), 128, 0, s>>>(
          d_work, d_dn_q2_1_idx, d_dn_x_i8, d_dn_x_sc, d_moe_pair_rot);
    }
    if (n_dn_q2 > 0 && d_dn_q2_idx != nullptr) {
      batched_moe_q2_kernel<false, 8><<<dim3(176, n_dn_q2), 128, 0, s>>>(
          d_work, d_dn_q2_idx, d_dn_x_i8, d_dn_x_sc, d_moe_pair_rot);
    }
  }
  if (d_row_map != nullptr) {
    batched_dn_invrot128_det_kernel<<<dim3(22, R), 128, 0, s>>>(
        d_row_map, d_moe_pair_rot, d_moe_cpu, has_cpu, d_moe_sum);
  } else if (total_pairs > 0) {
    batched_dn_invrot128_scatter_kernel<<<dim3(22, total_pairs), 128, 0, s>>>(
        d_work, d_pair_to_work, d_moe_pair_rot, d_moe_sum);
  }
}

template <int CodeTag>
static inline void launch_fitq_tc_single_tag(bool is_gate_up,
                                             const uint32_t* d_streams, const uint16_t* d_s_row, float unit,
                                             const int32_t* d_toks, int cnt,
                                             const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                             float* d_y_rot, cudaStream_t s) {
  const int m_blks = is_gate_up ? 22 : 44;
  if (cnt <= 32) {
    const dim3 grid(m_blks, 1);
    if (is_gate_up) fitq_moe_tc_single_code_kernel<CodeTag, true, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    else            fitq_moe_tc_single_code_kernel<CodeTag, false, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
  } else if (cnt >= 96) {
    const dim3 grid(m_blks, (cnt + 127) / 128);
    if (is_gate_up) fitq_moe_tc_single_code_kernel<CodeTag, true, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    else            fitq_moe_tc_single_code_kernel<CodeTag, false, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
  } else {
    const dim3 grid(m_blks, (cnt + 63) / 64);
    if (is_gate_up) fitq_moe_tc_single_code_kernel<CodeTag, true, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    else            fitq_moe_tc_single_code_kernel<CodeTag, false, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
  }
}

void launch_fitq_moe_tc_single_a8(CodeType code, bool is_gate_up,
                                  const uint32_t* d_streams, const uint16_t* d_s_row, float unit,
                                  const int32_t* d_toks, int cnt,
                                  const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                  float* d_y_rot, cudaStream_t s) {
  if (cnt <= 0) return;
  if (code == CodeType::T6) { launch_fitq_tc_single_tag<3>(is_gate_up, d_streams, d_s_row, unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_y_rot, s); return; }
  if (code == CodeType::T3P5) { launch_fitq_tc_single_tag<4>(is_gate_up, d_streams, d_s_row, unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_y_rot, s); return; }
  if (code == CodeType::T3) { launch_fitq_tc_single_tag<5>(is_gate_up, d_streams, d_s_row, unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_y_rot, s); return; }
  const int m_blks = is_gate_up ? 22 : 44;
  const bool t5 = (code == CodeType::T5);
  if (cnt <= 32) {
    const dim3 grid(m_blks, 1);
    if (is_gate_up) {
      if (t5) fitq_moe_tc_single_kernel<true, true, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, true, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    } else {
      if (t5) fitq_moe_tc_single_kernel<true, false, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, false, 32><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    }
  } else if (cnt >= 96) {
    const dim3 grid(m_blks, (cnt + 127) / 128);
    if (is_gate_up) {
      if (t5) fitq_moe_tc_single_kernel<true, true, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, true, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    } else {
      if (t5) fitq_moe_tc_single_kernel<true, false, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, false, 128><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    }
  } else {
    const dim3 grid(m_blks, (cnt + 63) / 64);
    if (is_gate_up) {
      if (t5) fitq_moe_tc_single_kernel<true, true, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, true, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    } else {
      if (t5) fitq_moe_tc_single_kernel<true, false, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
      else    fitq_moe_tc_single_kernel<false, false, 64><<<grid, 256, 0, s>>>(d_streams, d_s_row, unit, cnt, d_toks, d_x_i8, d_x_scale, d_x_sum, d_y_rot);
    }
  }
}

void launch_q2_moe_tc_single_a8(bool is_gate_up,
                                const uint8_t* d_q2_qs, const uint16_t* d_q2_sc,
                                const int32_t* d_toks, int cnt,
                                const int8_t* d_x_i8, const float* d_x_scale,
                                float* d_y_rot, cudaStream_t s) {
  if (cnt <= 0) return;
  const int m_blks = is_gate_up ? 22 : 44;
  if (cnt <= 32) {
    const dim3 grid(m_blks, 1);
    if (is_gate_up) q2_moe_tc_single_kernel<true, 32><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
    else            q2_moe_tc_single_kernel<false, 32><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
  } else if (cnt >= 96) {
    const dim3 grid(m_blks, (cnt + 127) / 128);
    if (is_gate_up) q2_moe_tc_single_kernel<true, 128><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
    else            q2_moe_tc_single_kernel<false, 128><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
  } else {
    const dim3 grid(m_blks, (cnt + 63) / 64);
    if (is_gate_up) q2_moe_tc_single_kernel<true, 64><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
    else            q2_moe_tc_single_kernel<false, 64><<<grid, 256, 0, s>>>(d_q2_qs, d_q2_sc, cnt, d_toks, d_x_i8, d_x_scale, d_y_rot);
  }
}

template <int CodeTag>
static inline void launch_pf_gu_code(const PrefillExpDesc* d_descs, const PrefillCodeTileGroup& g,
                                     const int32_t* d_toks, const int8_t* d_x_i8, const float* d_x_scale,
                                     const int32_t* d_x_sum, float* d_exp_gu_rot, cudaStream_t s) {
  if (g.n_gu32 > 0 && g.gu32)   fitq_moe_tc_grouped_code_kernel<CodeTag, true, 32><<<dim3(22, g.n_gu32), 256, 0, s>>>(d_descs, g.gu32, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (g.n_gu64 > 0 && g.gu64)   fitq_moe_tc_grouped_code_kernel<CodeTag, true, 64><<<dim3(22, g.n_gu64), 256, 0, s>>>(d_descs, g.gu64, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (g.n_gu128 > 0 && g.gu128) fitq_moe_tc_grouped_code_kernel<CodeTag, true, 128><<<dim3(22, g.n_gu128), 256, 0, s>>>(d_descs, g.gu128, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
}

template <int CodeTag>
static inline void launch_pf_dn_code(const PrefillExpDesc* d_descs, const PrefillCodeTileGroup& g,
                                     const int32_t* d_toks, const float* d_ws, const int8_t* d_dn_x_i8,
                                     const float* d_dn_x_sc, const int32_t* d_dn_x_sum,
                                     float* d_moe_sum, cudaStream_t s) {
  if (g.n_dn32 > 0 && g.dn32) fitq_moe_tc_dn_fused_code_kernel<CodeTag, 32><<<dim3(22, g.n_dn32), 256, 0, s>>>(d_descs, g.dn32, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
  if (g.n_dn64 > 0 && g.dn64) fitq_moe_tc_dn_fused_code_kernel<CodeTag, 64><<<dim3(22, g.n_dn64), 256, 0, s>>>(d_descs, g.dn64, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
}

void launch_prefill_moe_tc_a8(const PrefillExpDesc* d_descs,
                              const PrefillTileRef* d_gu_t4_32, int n_gu4_32,
                              const PrefillTileRef* d_gu_t4_64, int n_gu4_64,
                              const PrefillTileRef* d_gu_t4_128, int n_gu4_128,
                              const PrefillTileRef* d_gu_t5_32, int n_gu5_32,
                              const PrefillTileRef* d_gu_t5_64, int n_gu5_64,
                              const PrefillTileRef* d_gu_t5_128, int n_gu5_128,
                              const PrefillTileRef* d_dn_t4_32, int n_dn4_32,
                              const PrefillTileRef* d_dn_t4_64, int n_dn4_64,
                              const PrefillTileRef* d_dn_t4_128, int n_dn4_128,
                              const PrefillTileRef* d_dn_t5_32, int n_dn5_32,
                              const PrefillTileRef* d_dn_t5_64, int n_dn5_64,
                              const PrefillTileRef* d_dn_t5_128, int n_dn5_128,
                              const int32_t* d_toks, const float* d_ws,
                              const int32_t* d_pair_to_exp, int total_pairs,
                              const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                              float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                              float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s,
                              const PrefillTileRef* d_gu_q2_32, int n_gu_q2_32,
                              const PrefillTileRef* d_gu_q2_64, int n_gu_q2_64,
                              const PrefillTileRef* d_gu_q2_128, int n_gu_q2_128,
                              const PrefillTileRef* d_dn_q2_32, int n_dn_q2_32,
                              const PrefillTileRef* d_dn_q2_64, int n_dn_q2_64,
                              const PrefillCodeTileGroup* extra_codes) {
  if (total_pairs <= 0) return;
  if (n_gu4_32 > 0)    fitq_moe_tc_grouped_kernel<false, true, 32><<<dim3(22, n_gu4_32), 256, 0, s>>>(d_descs, d_gu_t4_32, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (n_gu4_64 > 0)    fitq_moe_tc_grouped_kernel<false, true, 64><<<dim3(22, n_gu4_64), 256, 0, s>>>(d_descs, d_gu_t4_64, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (n_gu4_128 > 0)   fitq_moe_tc_grouped_kernel<false, true, 128><<<dim3(22, n_gu4_128), 256, 0, s>>>(d_descs, d_gu_t4_128, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (n_gu5_32 > 0)    fitq_moe_tc_grouped_kernel<true, true, 32><<<dim3(22, n_gu5_32), 256, 0, s>>>(d_descs, d_gu_t5_32, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (n_gu5_64 > 0)    fitq_moe_tc_grouped_kernel<true, true, 64><<<dim3(22, n_gu5_64), 256, 0, s>>>(d_descs, d_gu_t5_64, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (n_gu5_128 > 0)   fitq_moe_tc_grouped_kernel<true, true, 128><<<dim3(22, n_gu5_128), 256, 0, s>>>(d_descs, d_gu_t5_128, d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot);
  if (extra_codes != nullptr) {
    launch_pf_gu_code<3>(d_descs, extra_codes[0], d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot, s);
    launch_pf_gu_code<4>(d_descs, extra_codes[1], d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot, s);
    launch_pf_gu_code<5>(d_descs, extra_codes[2], d_toks, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot, s);
  }
  if (n_gu_q2_32 > 0)  q2_moe_tc_gu_grouped_kernel<32><<<dim3(22, n_gu_q2_32), 256, 0, s>>>(d_descs, d_gu_q2_32, d_toks, d_x_i8, d_x_scale, d_exp_gu_rot);
  if (n_gu_q2_64 > 0)  q2_moe_tc_gu_grouped_kernel<64><<<dim3(22, n_gu_q2_64), 256, 0, s>>>(d_descs, d_gu_q2_64, d_toks, d_x_i8, d_x_scale, d_exp_gu_rot);
  if (n_gu_q2_128 > 0) q2_moe_tc_gu_grouped_kernel<128><<<dim3(22, n_gu_q2_128), 256, 0, s>>>(d_descs, d_gu_q2_128, d_toks, d_x_i8, d_x_scale, d_exp_gu_rot);

  prefill_exp_mid_kernel<<<total_pairs, 256, 0, s>>>(d_descs, d_pair_to_exp, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);

  // Phase 7D: Fused BM=128 down TC + inv_rot_out(128) * weight + atomicAdd!
  // Zero d_moe_pair_rot traffic (saves 72.6 GB GDDR6 @ 13.4K!) and eliminates scatter launch!
  if (n_dn4_32 > 0)   fitq_moe_tc_dn_fused_kernel<false, 32><<<dim3(22, n_dn4_32), 256, 0, s>>>(d_descs, d_dn_t4_32, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
  if (n_dn4_64 > 0)   fitq_moe_tc_dn_fused_kernel<false, 64><<<dim3(22, n_dn4_64), 256, 0, s>>>(d_descs, d_dn_t4_64, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
  if (n_dn5_32 > 0)   fitq_moe_tc_dn_fused_kernel<true, 32><<<dim3(22, n_dn5_32), 256, 0, s>>>(d_descs, d_dn_t5_32, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
  if (n_dn5_64 > 0)   fitq_moe_tc_dn_fused_kernel<true, 64><<<dim3(22, n_dn5_64), 256, 0, s>>>(d_descs, d_dn_t5_64, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum);
  if (extra_codes != nullptr) {
    launch_pf_dn_code<3>(d_descs, extra_codes[0], d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum, s);
    launch_pf_dn_code<4>(d_descs, extra_codes[1], d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum, s);
    launch_pf_dn_code<5>(d_descs, extra_codes[2], d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_sum, s);
  }
  if (n_dn_q2_32 > 0) q2_moe_tc_dn_fused_kernel<32><<<dim3(22, n_dn_q2_32), 256, 0, s>>>(d_descs, d_dn_q2_32, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_moe_sum);
  if (n_dn_q2_64 > 0) q2_moe_tc_dn_fused_kernel<64><<<dim3(22, n_dn_q2_64), 256, 0, s>>>(d_descs, d_dn_q2_64, d_toks, d_ws, d_dn_x_i8, d_dn_x_sc, d_moe_sum);
  // Fallback safety if any caller passes BN=128 down tiles
  if (n_dn4_128 > 0 || n_dn5_128 > 0) {
    if (n_dn4_128 > 0) fitq_moe_tc_grouped_kernel<false, false, 128><<<dim3(44, n_dn4_128), 256, 0, s>>>(d_descs, d_dn_t4_128, d_toks, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    if (n_dn5_128 > 0) fitq_moe_tc_grouped_kernel<true, false, 128><<<dim3(44, n_dn5_128), 256, 0, s>>>(d_descs, d_dn_t5_128, d_toks, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot);
    prefill_exp_scatter_kernel<<<dim3(22, total_pairs), 128, 0, s>>>(d_descs, d_pair_to_exp, d_toks, d_ws, d_moe_pair_rot, d_moe_sum);
  }
}

void launch_staged_q2_expert_batch_a8(const uint8_t* gu_q2_qs, const uint16_t* gu_q2_sc,
                                      const uint32_t* gu_out_signs,
                                      const uint8_t* dn_q2_qs, const uint16_t* dn_q2_sc,
                                      const uint32_t* dn_out_signs, const uint32_t* dn_sign_in,
                                      const int32_t* d_toks, const float* d_ws, int cnt,
                                      const int8_t* d_x_i8, const float* d_x_scale,
                                      float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                                      float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s) {
  if (cnt <= 0) return;
  if (cnt >= 9) {
    launch_q2_moe_tc_single_a8(true, gu_q2_qs, gu_q2_sc, d_toks, cnt, d_x_i8, d_x_scale, d_exp_gu_rot, s);
    staged_exp_mid_kernel<<<cnt, 256, 0, s>>>(gu_out_signs, dn_sign_in, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);
    launch_q2_moe_tc_single_a8(false, dn_q2_qs, dn_q2_sc, d_toks, cnt, d_dn_x_i8, d_dn_x_sc, d_moe_pair_rot, s);
    staged_exp_scatter_kernel<<<dim3(22, cnt), 128, 0, s>>>(dn_out_signs, d_toks, d_ws, d_moe_pair_rot, d_moe_sum);
    return;
  }
  const int n_slices = (cnt + 7) / 8;
  staged_exp_q2_kernel<true><<<dim3(88, n_slices), 128, 0, s>>>(gu_q2_qs, gu_q2_sc, d_toks, cnt, d_x_i8, d_x_scale, d_exp_gu_rot);
  staged_exp_mid_kernel<<<cnt, 256, 0, s>>>(gu_out_signs, dn_sign_in, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);
  staged_exp_q2_kernel<false><<<dim3(176, n_slices), 128, 0, s>>>(dn_q2_qs, dn_q2_sc, d_toks, cnt, d_dn_x_i8, d_dn_x_sc, d_moe_pair_rot);
  staged_exp_scatter_kernel<<<dim3(22, cnt), 128, 0, s>>>(dn_out_signs, d_toks, d_ws, d_moe_pair_rot, d_moe_sum);
}

void launch_staged_expert_batch_a8(CodeType gu_code, const uint32_t* gu_streams, const uint16_t* gu_s_row,
                                   const uint32_t* gu_out_signs, float gu_unit,
                                   CodeType dn_code, const uint32_t* dn_streams, const uint16_t* dn_s_row,
                                   const uint32_t* dn_out_signs, const uint32_t* dn_sign_in, float dn_unit,
                                   const int32_t* d_toks, const float* d_ws, int cnt,
                                   const int8_t* d_x_i8, const float* d_x_scale, const int32_t* d_x_sum,
                                   float* d_exp_gu_rot, int8_t* d_dn_x_i8, float* d_dn_x_sc, int32_t* d_dn_x_sum,
                                   float* d_moe_pair_rot, float* d_moe_sum, cudaStream_t s) {
  if (cnt <= 0) return;
  if (cnt >= 9) {
    launch_fitq_moe_tc_single_a8(gu_code, true, gu_streams, gu_s_row, gu_unit, d_toks, cnt,
                                 d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot, s);
    staged_exp_mid_kernel<<<cnt, 256, 0, s>>>(gu_out_signs, dn_sign_in, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);
    launch_fitq_moe_tc_single_a8(dn_code, false, dn_streams, dn_s_row, dn_unit, d_toks, cnt,
                                 d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot, s);
    staged_exp_scatter_kernel<<<dim3(22, cnt), 128, 0, s>>>(dn_out_signs, d_toks, d_ws, d_moe_pair_rot, d_moe_sum);
    return;
  }
  const int n_slices = (cnt + 7) / 8;
  switch (gu_code) {
    case CodeType::T4:   staged_exp_gu_kernel<false><<<dim3(88, n_slices), 256, 0, s>>>(gu_streams, gu_s_row, gu_unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot); break;
    case CodeType::T5:   staged_exp_gu_kernel<true><<<dim3(88, n_slices), 256, 0, s>>>(gu_streams, gu_s_row, gu_unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot); break;
    case CodeType::T6:   staged_exp_gu_code_kernel<3><<<dim3(88, n_slices), 256, 0, s>>>(gu_streams, gu_s_row, gu_unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot); break;
    case CodeType::T3P5: staged_exp_gu_code_kernel<4><<<dim3(88, n_slices), 256, 0, s>>>(gu_streams, gu_s_row, gu_unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot); break;
    default:             staged_exp_gu_code_kernel<5><<<dim3(88, n_slices), 256, 0, s>>>(gu_streams, gu_s_row, gu_unit, d_toks, cnt, d_x_i8, d_x_scale, d_x_sum, d_exp_gu_rot); break;
  }
  staged_exp_mid_kernel<<<cnt, 256, 0, s>>>(gu_out_signs, dn_sign_in, d_exp_gu_rot, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum);
  switch (dn_code) {
    case CodeType::T4:   staged_exp_dn_kernel<false><<<dim3(176, n_slices), 256, 0, s>>>(dn_streams, dn_s_row, dn_unit, cnt, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot); break;
    case CodeType::T5:   staged_exp_dn_kernel<true><<<dim3(176, n_slices), 256, 0, s>>>(dn_streams, dn_s_row, dn_unit, cnt, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot); break;
    case CodeType::T6:   staged_exp_dn_code_kernel<3><<<dim3(176, n_slices), 256, 0, s>>>(dn_streams, dn_s_row, dn_unit, cnt, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot); break;
    case CodeType::T3P5: staged_exp_dn_code_kernel<4><<<dim3(176, n_slices), 256, 0, s>>>(dn_streams, dn_s_row, dn_unit, cnt, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot); break;
    default:             staged_exp_dn_code_kernel<5><<<dim3(176, n_slices), 256, 0, s>>>(dn_streams, dn_s_row, dn_unit, cnt, d_dn_x_i8, d_dn_x_sc, d_dn_x_sum, d_moe_pair_rot); break;
  }
  staged_exp_scatter_kernel<<<dim3(22, cnt), 128, 0, s>>>(dn_out_signs, d_toks, d_ws, d_moe_pair_rot, d_moe_sum);
}

// ============================================================================
// Phase 8: Mid-Riser Rotated-Q4 (Q4_0_MR, 4.50 bpw, block=32) Dense Kernels
// ============================================================================

__device__ __forceinline__ int dp4a_s8_s8(uint32_t a, uint32_t b, int acc) {
  asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(a), "r"(b));
  return acc;
}

// Unpack 4 packed nibbles into signed int8 (2*q - 15) in {-15, -13, ..., -1, +1, ..., +15}.
// Max byte before xor is 30 + 0x71 = 0x8F <= 0xFF -> zero cross-byte carry!
__device__ __forceinline__ uint32_t unpack_q4_lo_s8(uint32_t pk) {
  return (((pk << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u;
}
__device__ __forceinline__ uint32_t unpack_q4_hi_s8(uint32_t pk) {
  return (((pk >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u;
}

template <int kNblk = 0>
__global__ void q4_gemv_a8_kernel(const uint8_t* __restrict__ qs,
                                  const uint16_t* __restrict__ sc,
                                  int M, int K,
                                  const int8_t* __restrict__ x_i8,
                                  const float* __restrict__ x_sc,
                                  float* __restrict__ y_rot) {
  const int r = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const int nblk = kNblk ? kNblk : (K >> 5);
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
    d = dp4a_s8_s8(unpack_q4_lo_s8(qv.x), xlo.x, d);
    d = dp4a_s8_s8(unpack_q4_lo_s8(qv.y), xlo.y, d);
    d = dp4a_s8_s8(unpack_q4_lo_s8(qv.z), xlo.z, d);
    d = dp4a_s8_s8(unpack_q4_lo_s8(qv.w), xlo.w, d);
    d = dp4a_s8_s8(unpack_q4_hi_s8(qv.x), xhi.x, d);
    d = dp4a_s8_s8(unpack_q4_hi_s8(qv.y), xhi.y, d);
    d = dp4a_s8_s8(unpack_q4_hi_s8(qv.z), xhi.z, d);
    d = dp4a_s8_s8(unpack_q4_hi_s8(qv.w), xhi.w, d);
    acc_f = __fmaf_rn(static_cast<float>(d), wd, acc_f);
  }
#pragma unroll
  for (int h = 16; h > 0; h >>= 1) acc_f += __shfl_xor_sync(full, acc_f, h);
  if (lane == 0) y_rot[r] = acc_f * (*x_sc);
}

template <int kR>
__global__ void q4_mm_small_a8_kernel(const uint8_t* __restrict__ qs,
                                      const uint16_t* __restrict__ sc,
                                      int M, int K,
                                      const int8_t* __restrict__ x_i8,
                                      const float* __restrict__ x_sc,
                                      float* __restrict__ y_rot) {
  const int r = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const int nblk = K >> 5;
  const uint4* wq_row = reinterpret_cast<const uint4*>(qs + static_cast<size_t>(r) * (nblk << 4));
  const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;

  float acc_f[kR];
#pragma unroll
  for (int t = 0; t < kR; ++t) acc_f[t] = 0.0f;

  for (int b = lane; b < nblk; b += 32) {
    const uint4 qv = __ldg(wq_row + b);
    const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
    const uint32_t wl0 = unpack_q4_lo_s8(qv.x);
    const uint32_t wl1 = unpack_q4_lo_s8(qv.y);
    const uint32_t wl2 = unpack_q4_lo_s8(qv.z);
    const uint32_t wl3 = unpack_q4_lo_s8(qv.w);
    const uint32_t wh0 = unpack_q4_hi_s8(qv.x);
    const uint32_t wh1 = unpack_q4_hi_s8(qv.y);
    const uint32_t wh2 = unpack_q4_hi_s8(qv.z);
    const uint32_t wh3 = unpack_q4_hi_s8(qv.w);
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      const uint4* xt = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(t) * K);
      const uint4 xlo = __ldg(xt + 2 * b);
      const uint4 xhi = __ldg(xt + 2 * b + 1);
      int d = 0;
      d = dp4a_s8_s8(wl0, xlo.x, d);
      d = dp4a_s8_s8(wl1, xlo.y, d);
      d = dp4a_s8_s8(wl2, xlo.z, d);
      d = dp4a_s8_s8(wl3, xlo.w, d);
      d = dp4a_s8_s8(wh0, xhi.x, d);
      d = dp4a_s8_s8(wh1, xhi.y, d);
      d = dp4a_s8_s8(wh2, xhi.z, d);
      d = dp4a_s8_s8(wh3, xhi.w, d);
      acc_f[t] = __fmaf_rn(static_cast<float>(d), wd, acc_f[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kR; ++t) {
    float s = acc_f[t];
#pragma unroll
    for (int h = 16; h > 0; h >>= 1) s += __shfl_xor_sync(full, s, h);
    if (lane == 0) y_rot[static_cast<size_t>(t) * M + r] = s * x_sc[t];
  }
}

// 4-warp BM=64, BN=16, BK=64 Ampere sm_86 s8 Tensor Core GEMM for Q4_0_MR (R in 9..16 verify).
__global__ void q4_mm_tc_bn16_a8_kernel(const uint8_t* __restrict__ qs,
                                        const uint16_t* __restrict__ sc,
                                        int m, int k, int R,
                                        const int8_t* __restrict__ x,
                                        const float* __restrict__ xs,
                                        float* __restrict__ y) {
  constexpr int kBN = 16;
  __shared__ uint32_t sm_wq[64][9];   // 2,304 B
  __shared__ uint32_t sm_x[kBN][17];  // 1,088 B

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid * 16;
  const int r0 = blockIdx.y * kBN;
  const int nblk = k >> 5;
  const int half_k = k >> 1;

  float f0[2] = {}, f1[2] = {}, f2[2] = {}, f3[2] = {};

  for (int kk = 0; kk < k; kk += 64) {
    {
      const int rr = tid >> 1;
      const int q2 = tid & 1;
      const int gm = m_blk + rr;
      const int kb = kk + q2 * 32;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gm < m && kb < k) {
        v = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(gm) * half_k + (kb >> 1)));
      }
      sm_wq[rr][q2 * 4 + 0] = v.x;
      sm_wq[rr][q2 * 4 + 1] = v.y;
      sm_wq[rr][q2 * 4 + 2] = v.z;
      sm_wq[rr][q2 * 4 + 3] = v.w;
    }
    if (tid < 64) {
      const int rr = tid >> 2;
      const int q4 = tid & 3;
      const int gr = r0 + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = v.x;
      sm_x[rr][q4 * 4 + 1] = v.y;
      sm_x[rr][q4 * 4 + 2] = v.z;
      sm_x[rr][q4 * 4 + 3] = v.w;
    }
    __syncthreads();

    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      if (bidx >= nblk) break;
      const uint32_t pk0 = sm_wq[wid * 16 + g][ks * 4 + tg];
      const uint32_t pk1 = sm_wq[wid * 16 + g + 8][ks * 4 + tg];
      const uint32_t a0 = unpack_q4_lo_s8(pk0);
      const uint32_t a2 = unpack_q4_hi_s8(pk0);
      const uint32_t a1 = unpack_q4_lo_s8(pk1);
      const uint32_t a3 = unpack_q4_hi_s8(pk1);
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

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      if (row0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[nt] * xsc;
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      if (row0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[nt] * xsc;
    }
  }
}

// 4-warp BM=64, BN=32, BK=64 Ampere sm_86 s8 Tensor Core GEMM for Q4_0_MR (handles R in 9..32 & K%64!=0).
__global__ void q4_mm_tc_a8_kernel(const uint8_t* __restrict__ qs,
                                   const uint16_t* __restrict__ sc,
                                   int m, int k, int R,
                                   const int8_t* __restrict__ x,
                                   const float* __restrict__ xs,
                                   float* __restrict__ y) {
  constexpr int kBN = 32;
  __shared__ uint32_t sm_wq[64][9];   // 64 rows x 8 u32 (32 B = 2 Q4 blocks) + 1 pad = 2,304 B
  __shared__ uint32_t sm_x[kBN][17];  // 32 rows x 16 u32 (64 B) + 1 pad = 2,176 B

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid * 16;
  const int r0 = blockIdx.y * kBN;
  const int nblk = k >> 5;
  const int half_k = k >> 1;

  float f0[4] = {}, f1[4] = {}, f2[4] = {}, f3[4] = {};

  for (int kk = 0; kk < k; kk += 64) {
    // Load Wq[m_blk..+63, kk/2..+31]: 64 rows x 2 uint4 = 128 uint4 = 1 uint4/thread
    {
      const int rr = tid >> 1;  // 0..63
      const int q2 = tid & 1;   // 0..1
      const int gm = m_blk + rr;
      const int kb = kk + q2 * 32;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gm < m && kb < k) {
        v = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(gm) * half_k + (kb >> 1)));
      }
      sm_wq[rr][q2 * 4 + 0] = v.x;
      sm_wq[rr][q2 * 4 + 1] = v.y;
      sm_wq[rr][q2 * 4 + 2] = v.z;
      sm_wq[rr][q2 * 4 + 3] = v.w;
    }
    // Load X[r0..+31, kk..+63]: 32 rows x 4 uint4 = 128 uint4 = 1 uint4/thread
    {
      const int rr = tid >> 2;  // 0..31
      const int q4 = tid & 3;   // 0..3
      const int gr = r0 + rr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = v.x;
      sm_x[rr][q4 * 4 + 1] = v.y;
      sm_x[rr][q4 * 4 + 2] = v.z;
      sm_x[rr][q4 * 4 + 3] = v.w;
    }
    __syncthreads();

    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      if (bidx >= nblk) break;
      const uint32_t pk0 = sm_wq[wid * 16 + g][ks * 4 + tg];
      const uint32_t pk1 = sm_wq[wid * 16 + g + 8][ks * 4 + tg];
      const uint32_t a0 = unpack_q4_lo_s8(pk0);
      const uint32_t a2 = unpack_q4_hi_s8(pk0);
      const uint32_t a1 = unpack_q4_lo_s8(pk1);
      const uint32_t a3 = unpack_q4_hi_s8(pk1);
      const float sr0 = r0_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g) * nblk + bidx))) : 0.0f;
      const float sr1 = r1_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g + 8) * nblk + bidx))) : 0.0f;
      const int ko = ks * 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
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

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      if (row0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[nt] * xsc;
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      if (row0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[nt] * xsc;
    }
  }
}

// 8-warp BM=64, BN=64, BK=64 Ampere sm_86 s8 Tensor Core GEMM for Q4_0_MR (R in 33..64, K%64==0).
__global__ void q4_mm_tc_bn64_a8_kernel(const uint8_t* __restrict__ qs,
                                        const uint16_t* __restrict__ sc,
                                        int m, int k, int R,
                                        const int8_t* __restrict__ x,
                                        const float* __restrict__ xs,
                                        float* __restrict__ y) {
  constexpr int kBN = 64;
  __shared__ uint32_t sm_wq[64][9];   // 2,304 B
  __shared__ uint32_t sm_x[kBN][17];  // 4,352 B

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r_blk = blockIdx.y * kBN;
  const int r0 = r_blk + wid_n * 32;
  const int nblk = k >> 5;
  const int half_k = k >> 1;

  float f0[4] = {}, f1[4] = {}, f2[4] = {}, f3[4] = {};

  for (int kk = 0; kk < k; kk += 64) {
    if (tid < 128) {
      const int rr = tid >> 1;  // 0..63
      const int q2 = tid & 1;   // 0..1
      const int gm = m_blk + rr;
      uint4 vw = make_uint4(0, 0, 0, 0);
      if (gm < m) {
        vw = __ldg(reinterpret_cast<const uint4*>(qs + static_cast<size_t>(gm) * half_k + (kk >> 1)) + q2);
      }
      sm_wq[rr][q2 * 4 + 0] = vw.x;
      sm_wq[rr][q2 * 4 + 1] = vw.y;
      sm_wq[rr][q2 * 4 + 2] = vw.z;
      sm_wq[rr][q2 * 4 + 3] = vw.w;
    }
    {
      const int rr = tid >> 2;  // 0..63
      const int q4 = tid & 3;   // 0..3
      const int gr = r_blk + rr;
      uint4 vx = make_uint4(0, 0, 0, 0);
      if (gr < R) {
        vx = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = vx.x;
      sm_x[rr][q4 * 4 + 1] = vx.y;
      sm_x[rr][q4 * 4 + 2] = vx.z;
      sm_x[rr][q4 * 4 + 3] = vx.w;
    }
    __syncthreads();

    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      const uint32_t pk0 = sm_wq[wid_m * 16 + g][ks * 4 + tg];
      const uint32_t pk1 = sm_wq[wid_m * 16 + g + 8][ks * 4 + tg];
      const uint32_t a0 = unpack_q4_lo_s8(pk0);
      const uint32_t a2 = unpack_q4_hi_s8(pk0);
      const uint32_t a1 = unpack_q4_lo_s8(pk1);
      const uint32_t a3 = unpack_q4_hi_s8(pk1);
      const float sr0 = r0_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g) * nblk + bidx))) : 0.0f;
      const float sr1 = r1_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g + 8) * nblk + bidx))) : 0.0f;
      const int ko = ks * 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t b0 = sm_x[wid_n * 32 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[wid_n * 32 + nt * 8 + g][ko + 4 + tg];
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

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      if (row0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[nt] * xsc;
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      if (row0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[nt] * xsc;
    }
  }
}

// Phase 15: Zero-spill 8-warp BM=128, BN=64, BK=64 Ampere sm_86 s8 Tensor Core GEMM for Q4_0_MR.
// 2-stage cp.async pipeline + XOR-swizzled 16 KiB SMEM (exact 2 blk/SM, 0 stack / 0 spill!).
__global__ __launch_bounds__(256, 2) void q4_mm_tc_bm128_bn64_a8_kernel(
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ sc,
    int m, int k, int R,
    const int8_t* __restrict__ x,
    const float* __restrict__ xs,
    float* __restrict__ y) {
  __shared__ uint32_t sm_wq[2][128][8];  // 8,192 B (2 uint4/row, XOR-swizzled)
  __shared__ uint32_t sm_x[2][64][16];   // 8,192 B (4 uint4/row, XOR-swizzled)

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;   // 0..3 -> 32 rows each (2 x m16)
  const int wid_n = wid & 1;    // 0..1 -> 32 cols each (4 x n8)
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int tg = lane & 3;      // 0..3

  const int m_blk = blockIdx.x * 128;
  const int r_blk = blockIdx.y * 64;
  const int m_warp = m_blk + wid_m * 32;
  const int r_warp = r_blk + wid_n * 32;
  const int nblk = k >> 5;
  const int half_k = k >> 1;

  float f0[2][4] = {}, f1[2][4] = {}, f2[2][4] = {}, f3[2][4] = {};

  auto issue_load = [&](int stage, int kk) {
    {
      const int rr = tid >> 1;  // 0..127
      const int q2 = tid & 1;
      const int q2_s = q2 ^ ((rr >> 2) & 1);
      const int gm = m_blk + rr;
      const bool ok_w = (gm < m);
      cp_async16_cg_z(&sm_wq[stage][rr][q2_s * 4],
                      ok_w ? (qs + static_cast<size_t>(gm) * half_k + (kk >> 1) + q2 * 16) : qs, ok_w);
    }
    {
      const int rr = tid >> 2;  // 0..63
      const int q4 = tid & 3;
      const int q4_s = q4 ^ (rr & 3);
      const int gr = r_blk + rr;
      const bool ok_x = (gr < R);
      cp_async16_cg_z(&sm_x[stage][rr][q4_s * 4],
                      ok_x ? (x + static_cast<size_t>(gr) * k + kk + q4 * 16) : x, ok_x);
    }
    cp_async_commit();
  };

  issue_load(0, 0);

  for (int kk = 0; kk < k; kk += 64) {
    const int cur = (kk >> 6) & 1;
    if (kk + 64 < k) {
      issue_load(cur ^ 1, kk + 64);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      const int q_lo = ks * 2;
      const int q_hi = ks * 2 + 1;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int wr0 = wid_m * 32 + mi * 16 + g;
        const int wr1 = wr0 + 8;
        const int s_col = (ks ^ ((wr0 >> 2) & 1)) * 4 + tg;
        const uint32_t pk0 = sm_wq[cur][wr0][s_col];
        const uint32_t pk1 = sm_wq[cur][wr1][s_col];
        const uint32_t a0 = unpack_q4_lo_s8(pk0);
        const uint32_t a2 = unpack_q4_hi_s8(pk0);
        const uint32_t a1 = unpack_q4_lo_s8(pk1);
        const uint32_t a3 = unpack_q4_hi_s8(pk1);
        const int gm0 = m_blk + wr0;
        const int gm1 = m_blk + wr1;
        const float sr0 = (gm0 < m) ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(gm0) * nblk + bidx))) : 0.0f;
        const float sr1 = (gm1 < m) ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(gm1) * nblk + bidx))) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int xr = wid_n * 32 + nt * 8 + g;
          const uint32_t b0 = sm_x[cur][xr][(q_lo ^ (xr & 3)) * 4 + tg];
          const uint32_t b1 = sm_x[cur][xr][(q_hi ^ (xr & 3)) * 4 + tg];
          int t0, t1, t2, t3;
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
              : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
          f0[mi][nt] = __fmaf_rn(static_cast<float>(t0), sr0, f0[mi][nt]);
          f1[mi][nt] = __fmaf_rn(static_cast<float>(t1), sr0, f1[mi][nt]);
          f2[mi][nt] = __fmaf_rn(static_cast<float>(t2), sr1, f2[mi][nt]);
          f3[mi][nt] = __fmaf_rn(static_cast<float>(t3), sr1, f3[mi][nt]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int m0 = m_warp + mi * 16;
    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = r_warp + nt * 8 + tg * 2;
      const int c1 = c0 + 1;
      if (c0 < R) {
        const float xsc = xs[c0];
        if (r0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[mi][nt] * xsc;
        if (r1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[mi][nt] * xsc;
      }
      if (c1 < R) {
        const float xsc = xs[c1];
        if (r0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[mi][nt] * xsc;
        if (r1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[mi][nt] * xsc;
      }
    }
  }
}

void launch_q4_gemv_a8(const uint8_t* d_qs, const uint16_t* d_sc, int M, int K,
                       const int8_t* d_x_i8, const float* d_x_scale,
                       float* d_y_rot, cudaStream_t s) {
  const int blocks = (M + warps - 1) / warps;
  const int nblk = K >> 5;
  switch (nblk) {
    case 66:  q4_gemv_a8_kernel<66><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 88:  q4_gemv_a8_kernel<88><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 128: q4_gemv_a8_kernel<128><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 256: q4_gemv_a8_kernel<256><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    default:  q4_gemv_a8_kernel<0><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
  }
}

void launch_q4_mm_a8(const uint8_t* d_qs, const uint16_t* d_sc, int M, int K, int R,
                     const int8_t* d_x_i8, const float* d_x_scale,
                     float* d_y_rot, cudaStream_t s) {
  if (R <= 1) {
    launch_q4_gemv_a8(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot, s);
    return;
  }
  if (R <= 8) {
    const int blocks = (M + warps - 1) / warps;
    switch (R) {
      case 2: q4_mm_small_a8_kernel<2><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 3: q4_mm_small_a8_kernel<3><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 4: q4_mm_small_a8_kernel<4><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 5: q4_mm_small_a8_kernel<5><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 6: q4_mm_small_a8_kernel<6><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 7: q4_mm_small_a8_kernel<7><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      default: q4_mm_small_a8_kernel<8><<<blocks, threads, 0, s>>>(d_qs, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    }
    return;
  }
  if (R >= 65 && (K % 64) == 0) {
    const dim3 grid((M + 127) / 128, (R + 63) / 64);
    q4_mm_tc_bm128_bn64_a8_kernel<<<grid, 256, 0, s>>>(d_qs, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
    return;
  }
  if (R >= 33 && (K % 64) == 0) {
    const dim3 grid((M + 63) / 64, (R + 63) / 64);
    q4_mm_tc_bn64_a8_kernel<<<grid, 256, 0, s>>>(d_qs, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
    return;
  }
  if (R <= 16 && (K % 64) == 0) {
    const dim3 grid((M + 63) / 64, 1);
    q4_mm_tc_bn16_a8_kernel<<<grid, 128, 0, s>>>(d_qs, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
    return;
  }
  const dim3 grid((M + 63) / 64, (R + 31) / 32);
  q4_mm_tc_a8_kernel<<<grid, 128, 0, s>>>(d_qs, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
}

// ============================================================================
// Phase 8B: Rotated-Q6 (Q6_0, 6.50 bpw, block=32, ~33 dB SQNR) Dense Kernels
// ============================================================================

__device__ __forceinline__ uint32_t unpack_q6_s8(uint32_t lo4, uint32_t hi2) {
  const uint32_t u = (lo4 & 0x0F0F0F0Fu) | ((hi2 << 4) & 0x30303030u);
  return (u + 0x60606060u) ^ 0x80808080u;
}

template <int kNblk = 0>
__global__ void q6_gemv_a8_kernel(const uint8_t* __restrict__ ql,
                                  const uint8_t* __restrict__ qh,
                                  const uint16_t* __restrict__ sc,
                                  int M, int K,
                                  const int8_t* __restrict__ x_i8,
                                  const float* __restrict__ x_sc,
                                  float* __restrict__ y_rot) {
  const int r = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const int nblk = kNblk ? kNblk : (K >> 5);
  const uint4* wql_row = reinterpret_cast<const uint4*>(ql + static_cast<size_t>(r) * (nblk << 4));
  const uint2* wqh_row = reinterpret_cast<const uint2*>(qh + static_cast<size_t>(r) * (nblk << 3));
  const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_i8);

  float acc_f = 0.0f;
#pragma unroll 4
  for (int b = lane; b < nblk; b += 32) {
    const uint4 lv = __ldg(wql_row + b);
    const uint2 hv = __ldg(wqh_row + b);
    const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
    const uint4 xlo = __ldg(x4 + 2 * b);
    const uint4 xhi = __ldg(x4 + 2 * b + 1);
    int d = 0;
    d = dp4a_s8_s8(unpack_q6_s8(lv.x, hv.x), xlo.x, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.y, hv.y), xlo.y, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.z, hv.x >> 2), xlo.z, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.w, hv.y >> 2), xlo.w, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.x >> 4, hv.x >> 4), xhi.x, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.y >> 4, hv.y >> 4), xhi.y, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.z >> 4, hv.x >> 6), xhi.z, d);
    d = dp4a_s8_s8(unpack_q6_s8(lv.w >> 4, hv.y >> 6), xhi.w, d);
    acc_f = __fmaf_rn(static_cast<float>(d), wd, acc_f);
  }
#pragma unroll
  for (int h = 16; h > 0; h >>= 1) acc_f += __shfl_xor_sync(full, acc_f, h);
  if (lane == 0) y_rot[r] = acc_f * (*x_sc);
}

template <int kR>
__global__ void q6_mm_small_a8_kernel(const uint8_t* __restrict__ ql,
                                      const uint8_t* __restrict__ qh,
                                      const uint16_t* __restrict__ sc,
                                      int M, int K,
                                      const int8_t* __restrict__ x_i8,
                                      const float* __restrict__ x_sc,
                                      float* __restrict__ y_rot) {
  const int r = blockIdx.x * warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const int nblk = K >> 5;
  const uint4* wql_row = reinterpret_cast<const uint4*>(ql + static_cast<size_t>(r) * (nblk << 4));
  const uint2* wqh_row = reinterpret_cast<const uint2*>(qh + static_cast<size_t>(r) * (nblk << 3));
  const uint16_t* ws_row = sc + static_cast<size_t>(r) * nblk;

  float acc_f[kR];
#pragma unroll
  for (int t = 0; t < kR; ++t) acc_f[t] = 0.0f;

  for (int b = lane; b < nblk; b += 32) {
    const uint4 lv = __ldg(wql_row + b);
    const uint2 hv = __ldg(wqh_row + b);
    const float wd = __half2float(__ushort_as_half(__ldg(ws_row + b)));
    const uint32_t w0 = unpack_q6_s8(lv.x, hv.x);
    const uint32_t w1 = unpack_q6_s8(lv.y, hv.y);
    const uint32_t w2 = unpack_q6_s8(lv.z, hv.x >> 2);
    const uint32_t w3 = unpack_q6_s8(lv.w, hv.y >> 2);
    const uint32_t w4 = unpack_q6_s8(lv.x >> 4, hv.x >> 4);
    const uint32_t w5 = unpack_q6_s8(lv.y >> 4, hv.y >> 4);
    const uint32_t w6 = unpack_q6_s8(lv.z >> 4, hv.x >> 6);
    const uint32_t w7 = unpack_q6_s8(lv.w >> 4, hv.y >> 6);
#pragma unroll
    for (int t = 0; t < kR; ++t) {
      const uint4* xt = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(t) * K);
      const uint4 xlo = __ldg(xt + 2 * b);
      const uint4 xhi = __ldg(xt + 2 * b + 1);
      int d = 0;
      d = dp4a_s8_s8(w0, xlo.x, d);
      d = dp4a_s8_s8(w1, xlo.y, d);
      d = dp4a_s8_s8(w2, xlo.z, d);
      d = dp4a_s8_s8(w3, xlo.w, d);
      d = dp4a_s8_s8(w4, xhi.x, d);
      d = dp4a_s8_s8(w5, xhi.y, d);
      d = dp4a_s8_s8(w6, xhi.z, d);
      d = dp4a_s8_s8(w7, xhi.w, d);
      acc_f[t] = __fmaf_rn(static_cast<float>(d), wd, acc_f[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kR; ++t) {
    float s = acc_f[t];
#pragma unroll
    for (int h = 16; h > 0; h >>= 1) s += __shfl_xor_sync(full, s, h);
    if (lane == 0) y_rot[static_cast<size_t>(t) * M + r] = s * x_sc[t];
  }
}

__global__ void q6_mm_tc_a8_kernel(const uint8_t* __restrict__ ql,
                                   const uint8_t* __restrict__ qh,
                                   const uint16_t* __restrict__ sc,
                                   int m, int k, int R,
                                   const int8_t* __restrict__ x,
                                   const float* __restrict__ xs,
                                   float* __restrict__ y) {
  constexpr int kBN = 32;
  __shared__ uint32_t sm_ql[64][9];   // 2,304 B
  __shared__ uint32_t sm_qh[64][5];   // 1,280 B
  __shared__ uint32_t sm_x[kBN][17];  // 2,176 B

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int sh = (tg & 2);

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid * 16;
  const int r0 = blockIdx.y * kBN;
  const int nblk = k >> 5;
  const int half_k = k >> 1;
  const int qtr_k = k >> 2;

  float f0[4] = {}, f1[4] = {}, f2[4] = {}, f3[4] = {};

  for (int kk = 0; kk < k; kk += 64) {
    {
      const int rr = tid >> 1;  // 0..63
      const int q2 = tid & 1;   // 0..1
      const int gm = m_blk + rr;
      const int kb = kk + q2 * 32;
      uint4 vl = make_uint4(0, 0, 0, 0);
      uint2 vh = make_uint2(0, 0);
      if (gm < m && kb < k) {
        vl = __ldg(reinterpret_cast<const uint4*>(ql + static_cast<size_t>(gm) * half_k + (kb >> 1)));
        vh = __ldg(reinterpret_cast<const uint2*>(qh + static_cast<size_t>(gm) * qtr_k + (kb >> 2)));
      }
      sm_ql[rr][q2 * 4 + 0] = vl.x;
      sm_ql[rr][q2 * 4 + 1] = vl.y;
      sm_ql[rr][q2 * 4 + 2] = vl.z;
      sm_ql[rr][q2 * 4 + 3] = vl.w;
      sm_qh[rr][q2 * 2 + 0] = vh.x;
      sm_qh[rr][q2 * 2 + 1] = vh.y;
    }
    {
      const int rr = tid >> 2;  // 0..31
      const int q4 = tid & 3;   // 0..3
      const int gr = r0 + rr;
      uint4 vx = make_uint4(0, 0, 0, 0);
      if (gr < R && (kk + q4 * 16) < k) {
        vx = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = vx.x;
      sm_x[rr][q4 * 4 + 1] = vx.y;
      sm_x[rr][q4 * 4 + 2] = vx.z;
      sm_x[rr][q4 * 4 + 3] = vx.w;
    }
    __syncthreads();

    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      if (bidx >= nblk) break;
      const uint32_t lv0 = sm_ql[wid * 16 + g][ks * 4 + tg];
      const uint32_t hv0 = sm_qh[wid * 16 + g][ks * 2 + (tg & 1)];
      const uint32_t lv1 = sm_ql[wid * 16 + g + 8][ks * 4 + tg];
      const uint32_t hv1 = sm_qh[wid * 16 + g + 8][ks * 2 + (tg & 1)];
      const uint32_t a0 = unpack_q6_s8(lv0, hv0 >> sh);
      const uint32_t a2 = unpack_q6_s8(lv0 >> 4, hv0 >> (4 + sh));
      const uint32_t a1 = unpack_q6_s8(lv1, hv1 >> sh);
      const uint32_t a3 = unpack_q6_s8(lv1 >> 4, hv1 >> (4 + sh));
      const float sr0 = r0_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g) * nblk + bidx))) : 0.0f;
      const float sr1 = r1_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g + 8) * nblk + bidx))) : 0.0f;
      const int ko = ks * 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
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

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      if (row0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[nt] * xsc;
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      if (row0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[nt] * xsc;
    }
  }
}

__global__ void q6_mm_tc_bn64_a8_kernel(const uint8_t* __restrict__ ql,
                                        const uint8_t* __restrict__ qh,
                                        const uint16_t* __restrict__ sc,
                                        int m, int k, int R,
                                        const int8_t* __restrict__ x,
                                        const float* __restrict__ xs,
                                        float* __restrict__ y) {
  constexpr int kBN = 64;
  __shared__ uint32_t sm_ql[64][9];   // 2,304 B
  __shared__ uint32_t sm_qh[64][5];   // 1,280 B
  __shared__ uint32_t sm_x[kBN][17];  // 4,352 B

  const int tid = threadIdx.x;  // 0..255 (8 warps = 4 M-warps x 2 N-warps)
  const int wid = tid >> 5;
  const int wid_m = wid >> 1;
  const int wid_n = wid & 1;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const int sh = (tg & 2);

  const int m_blk = blockIdx.x * 64;
  const int m0 = m_blk + wid_m * 16;
  const int r_blk = blockIdx.y * kBN;
  const int r0 = r_blk + wid_n * 32;
  const int nblk = k >> 5;
  const int half_k = k >> 1;
  const int qtr_k = k >> 2;

  float f0[4] = {}, f1[4] = {}, f2[4] = {}, f3[4] = {};

  for (int kk = 0; kk < k; kk += 64) {
    if (tid < 128) {
      const int rr = tid >> 1;  // 0..63
      const int q2 = tid & 1;   // 0..1
      const int gm = m_blk + rr;
      uint4 vl = make_uint4(0, 0, 0, 0);
      uint2 vh = make_uint2(0, 0);
      if (gm < m) {
        vl = __ldg(reinterpret_cast<const uint4*>(ql + static_cast<size_t>(gm) * half_k + (kk >> 1)) + q2);
        vh = __ldg(reinterpret_cast<const uint2*>(qh + static_cast<size_t>(gm) * qtr_k + (kk >> 2)) + q2);
      }
      sm_ql[rr][q2 * 4 + 0] = vl.x;
      sm_ql[rr][q2 * 4 + 1] = vl.y;
      sm_ql[rr][q2 * 4 + 2] = vl.z;
      sm_ql[rr][q2 * 4 + 3] = vl.w;
      sm_qh[rr][q2 * 2 + 0] = vh.x;
      sm_qh[rr][q2 * 2 + 1] = vh.y;
    }
    {
      const int rr = tid >> 2;  // 0..63
      const int q4 = tid & 3;   // 0..3
      const int gr = r_blk + rr;
      uint4 vx = make_uint4(0, 0, 0, 0);
      if (gr < R) {
        vx = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * k + kk) + q4);
      }
      sm_x[rr][q4 * 4 + 0] = vx.x;
      sm_x[rr][q4 * 4 + 1] = vx.y;
      sm_x[rr][q4 * 4 + 2] = vx.z;
      sm_x[rr][q4 * 4 + 3] = vx.w;
    }
    __syncthreads();

    const bool r0_ok = (m0 + g) < m;
    const bool r1_ok = (m0 + g + 8) < m;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int bidx = (kk >> 5) + ks;
      const uint32_t lv0 = sm_ql[wid_m * 16 + g][ks * 4 + tg];
      const uint32_t hv0 = sm_qh[wid_m * 16 + g][ks * 2 + (tg & 1)];
      const uint32_t lv1 = sm_ql[wid_m * 16 + g + 8][ks * 4 + tg];
      const uint32_t hv1 = sm_qh[wid_m * 16 + g + 8][ks * 2 + (tg & 1)];
      const uint32_t a0 = unpack_q6_s8(lv0, hv0 >> sh);
      const uint32_t a2 = unpack_q6_s8(lv0 >> 4, hv0 >> (4 + sh));
      const uint32_t a1 = unpack_q6_s8(lv1, hv1 >> sh);
      const uint32_t a3 = unpack_q6_s8(lv1 >> 4, hv1 >> (4 + sh));
      const float sr0 = r0_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g) * nblk + bidx))) : 0.0f;
      const float sr1 = r1_ok ? __half2float(__ushort_as_half(__ldg(sc + static_cast<size_t>(m0 + g + 8) * nblk + bidx))) : 0.0f;
      const int ko = ks * 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t b0 = sm_x[wid_n * 32 + nt * 8 + g][ko + tg];
        const uint32_t b1 = sm_x[wid_n * 32 + nt * 8 + g][ko + 4 + tg];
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

  const bool row0_ok = (m0 + g) < m;
  const bool row1_ok = (m0 + g + 8) < m;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c0 = r0 + nt * 8 + tg * 2;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xsc = xs[c0];
      if (row0_ok) y[static_cast<size_t>(c0) * m + (m0 + g)] = f0[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c0) * m + (m0 + g + 8)] = f2[nt] * xsc;
    }
    if (c1 < R) {
      const float xsc = xs[c1];
      if (row0_ok) y[static_cast<size_t>(c1) * m + (m0 + g)] = f1[nt] * xsc;
      if (row1_ok) y[static_cast<size_t>(c1) * m + (m0 + g + 8)] = f3[nt] * xsc;
    }
  }
}

void launch_q6_gemv_a8(const uint8_t* d_ql, const uint8_t* d_qh, const uint16_t* d_sc,
                       int M, int K,
                       const int8_t* d_x_i8, const float* d_x_scale,
                       float* d_y_rot, cudaStream_t s) {
  const int blocks = (M + warps - 1) / warps;
  const int nblk = K >> 5;
  switch (nblk) {
    case 66:  q6_gemv_a8_kernel<66><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 88:  q6_gemv_a8_kernel<88><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 128: q6_gemv_a8_kernel<128><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    case 256: q6_gemv_a8_kernel<256><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    default:  q6_gemv_a8_kernel<0><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
  }
}

void launch_q6_mm_a8(const uint8_t* d_ql, const uint8_t* d_qh, const uint16_t* d_sc,
                     int M, int K, int R,
                     const int8_t* d_x_i8, const float* d_x_scale,
                     float* d_y_rot, cudaStream_t s) {
  if (R <= 1) {
    launch_q6_gemv_a8(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot, s);
    return;
  }
  if (R <= 8) {
    const int blocks = (M + warps - 1) / warps;
    switch (R) {
      case 2: q6_mm_small_a8_kernel<2><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 3: q6_mm_small_a8_kernel<3><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 4: q6_mm_small_a8_kernel<4><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 5: q6_mm_small_a8_kernel<5><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 6: q6_mm_small_a8_kernel<6><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      case 7: q6_mm_small_a8_kernel<7><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
      default: q6_mm_small_a8_kernel<8><<<blocks, threads, 0, s>>>(d_ql, d_qh, d_sc, M, K, d_x_i8, d_x_scale, d_y_rot); break;
    }
    return;
  }
  if (R >= 33 && (K % 64) == 0) {
    const dim3 grid((M + 63) / 64, (R + 63) / 64);
    q6_mm_tc_bn64_a8_kernel<<<grid, 256, 0, s>>>(d_ql, d_qh, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
    return;
  }
  const dim3 grid((M + 63) / 64, (R + 31) / 32);
  q6_mm_tc_a8_kernel<<<grid, 128, 0, s>>>(d_ql, d_qh, d_sc, M, K, R, d_x_i8, d_x_scale, d_y_rot);
}

}  // namespace g4x::gpu
