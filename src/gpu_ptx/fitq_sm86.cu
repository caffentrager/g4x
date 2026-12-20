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
    uint4 w = reinterpret_cast<const uint4*>(row)[j];
    if constexpr (A8) {
      acc = dot16(w, static_cast<const uint4*>(x)[j], acc);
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

void launch_packed_gemv_a8(CodeType code, const uint32_t* streams, const uint16_t* scales,
                           float unit, int m, int k, const int8_t* x, const float* xs,
                           const int32_t* sum, float* y, cudaStream_t s, int32_t* raw) {
  if (code == CodeType::T4) packed_a8<false>(streams, scales, unit, m, k, x, xs, sum, y, s, raw);
  if (code == CodeType::T5) packed_a8<true>(streams, scales, unit, m, k, x, xs, sum, y, s, raw);
}

void launch_packed_gemv_f32(CodeType code, const uint32_t* streams, const uint16_t* scales,
                            float unit, int m, int k, const float* x, float* y, cudaStream_t s) {
  if (code == CodeType::T4)
    packed<false, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
  if (code == CodeType::T5)
    packed<true, false><<<m / 16, threads, 0, s>>>(streams, scales, unit, k / 16, x, nullptr, nullptr, y, nullptr);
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

}  // namespace g4x::gpu
