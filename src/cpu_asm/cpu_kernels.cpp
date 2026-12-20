#include "g4x/kernels.h"
#include "cpu_asm/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

namespace g4x::cpu {
namespace {

// Scratch belongs to the dispatching thread and is reused across GEMVs.
thread_local std::vector<float> rotated;
thread_local std::vector<int8_t> quantized;

inline __m256 apply_signs(__m256 x, const uint32_t* signs, int i) {
  if (!signs) return x;
  const __m256i bits = _mm256_set1_epi32(signs[i >> 5] >> (i & 31));
  const __m256i shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
  const __m256i mask = _mm256_and_si256(_mm256_sllv_epi32(bits, shifts), _mm256_set1_epi32(INT32_MIN));
  return _mm256_xor_ps(x, _mm256_castsi256_ps(mask));
}

// For each pair (a,b), put a+b in the lower slot and a-b in the upper.
template <int Upper>
inline __m256 butterfly(__m256 x, __m256 swapped) {
  return _mm256_blend_ps(_mm256_add_ps(x, swapped), _mm256_sub_ps(swapped, x), Upper);
}

template <bool Inverse>
void rotate(const float* x, float* y, const uint32_t* signs, int n, int block) {
  if (block == 1) {
    if (x != y) std::memcpy(y, x, sizeof(float) * n);
    return;
  }
  assert(block >= 8 && (block & (block - 1)) == 0 && n % block == 0);
  const __m256 norm = _mm256_set1_ps(static_cast<float>(1.0 / std::sqrt(double(block))));
  for (int off = 0; off < n; off += block) {
    float* p = y + off;
    for (int i = 0; i < block; i += 8) {
      __m256 v = _mm256_loadu_ps(x + off + i);
      if constexpr (!Inverse) v = apply_signs(v, signs, off + i);
      v = butterfly<0xaa>(v, _mm256_permute_ps(v, 0xb1));
      v = butterfly<0xcc>(v, _mm256_permute_ps(v, 0x4e));
      v = butterfly<0xf0>(v, _mm256_permute2f128_ps(v, v, 0x01));
      _mm256_storeu_ps(p + i, v);
    }
    for (int h = 8; h < block; h *= 2) {
      for (int i = 0; i < block; i += 2 * h) {
        for (int j = i; j < i + h; j += 8) {
          const __m256 a = _mm256_loadu_ps(p + j);
          const __m256 b = _mm256_loadu_ps(p + j + h);
          _mm256_storeu_ps(p + j, _mm256_add_ps(a, b));
          _mm256_storeu_ps(p + j + h, _mm256_sub_ps(a, b));
        }
      }
    }
    for (int i = 0; i < block; i += 8) {
      __m256 v = _mm256_mul_ps(_mm256_loadu_ps(p + i), norm);
      if constexpr (Inverse) v = apply_signs(v, signs, off + i);
      _mm256_storeu_ps(p + i, v);
    }
  }
}

float abs_max(const float* x, int n) {
  __m256 peak = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + i)));
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, peak);
  float amax = *std::max_element(lanes, lanes + 8);
  for (; i < n; ++i) amax = std::max(amax, std::abs(x[i]));
  return amax;
}

int32_t quantize(const float* x, int8_t* q, int n, float scale) {
  if (scale == 0.0f) {
    std::memset(q, 0, n);
    return 0;
  }
  __m256i sums = _mm256_setzero_si256();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    // Divide before rounding to match nearbyintf(x / scale) at half-way cases.
    const __m256 v = _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(scale));
    __m256i a = _mm256_cvtps_epi32(v);
    a = _mm256_max_epi32(a, _mm256_set1_epi32(-127));
    a = _mm256_min_epi32(a, _mm256_set1_epi32(127));
    sums = _mm256_add_epi32(sums, a);
    const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    _mm_storeu_si64(q + i, _mm_packs_epi16(words, words));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
  s = _mm_hadd_epi32(s, s);
  int32_t sum = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s));
  for (; i < n; ++i) {
    q[i] = static_cast<int8_t>(std::clamp(std::nearbyintf(x[i] / scale), -127.0f, 127.0f));
    sum += q[i];
  }
  return sum;
}

template <class Fn>
void parallel_bands(SpinPool& pool, int M, Fn fn) {
  struct Work {
    int bands;
    Fn run;
  } work{M / 16, fn};
  pool.parallel_for([](void* ctx, int tid, int threads) {
    const auto& w = *static_cast<Work*>(ctx);
    const int begin = w.bands * tid / threads;
    const int end = w.bands * (tid + 1) / threads;
    for (int b = begin; b < end; ++b) w.run(b);
  }, &work);
}

}  // namespace

void rot_in_a8(const float* x, const uint32_t* sign_in, int K, int rot_in,
               float* x_rot_f32, int8_t* x_i8, float* x_scale, int32_t* x_sum) {
  if (!x_rot_f32 && !x_i8) return;
  if (!x_rot_f32) {
    rotated.resize(K);
    x_rot_f32 = rotated.data();
  }
  rotate<false>(x, x_rot_f32, sign_in, K, rot_in);
  if (!x_i8) return;
  const float amax = abs_max(x_rot_f32, K);
  const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
  const int32_t sum = quantize(x_rot_f32, x_i8, K, scale);
  if (x_scale) *x_scale = scale;
  if (x_sum) *x_sum = sum;
}

void inv_rot_out(float* y, const uint32_t* out_signs, int M, int rot_out) {
  rotate<true>(y, y, out_signs, M, rot_out);
}

void packed_gemv_a8_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, const int8_t* x_i8, float x_scale, int32_t x_sum,
                               int32_t* acc_out, float* y_rot_out) {
  assert(code == CodeType::T4 || code == CodeType::T5);
  assert(M % 16 == 0 && K > 0 && K % 16 == 0);
  const CodeSpec* cs = code_spec(code);
  const size_t stride = static_cast<size_t>(K / 16) * cs->W;
  const int64_t bias = static_cast<int64_t>(cs->c256) * x_sum;
  const auto band = code == CodeType::T4 ? g4x_zen3_t4_band_a8 : g4x_zen3_t5_band_a8;
  parallel_bands(pool, M, [=](int b) {
    alignas(32) int32_t local[16];
    const int r = 16 * b;
    int32_t* acc = acc_out ? acc_out + r : local;
    band(streams + b * stride, x_i8, K, acc);
    if (!y_rot_out) return;
    for (int i = 0; i < 16; ++i) {
      const int64_t centered = 256LL * acc[i] - bias;
      const float sr = _cvtsh_ss(s_row[r + i]);
      y_rot_out[r + i] = static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * (sr * unit);
    }
  });
}

void packed_gemv_f32_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                                float unit, int M, int K, const float* x_rot, float* y_rot_out) {
  assert(code == CodeType::T4 || code == CodeType::T5);
  assert(M % 16 == 0 && K > 0 && K % 16 == 0);
  const CodeSpec* cs = code_spec(code);
  const size_t stride = static_cast<size_t>(K / 16) * cs->W;
  double sum = 0.0;
  for (int i = 0; i < K; ++i) sum += x_rot[i];
  const float bias = cs->centre * static_cast<float>(sum);
  const auto band = code == CodeType::T4 ? g4x_zen3_t4_band_f32 : g4x_zen3_t5_band_f32;
  parallel_bands(pool, M, [=](int b) {
    alignas(32) float dot[16];
    band(streams + b * stride, x_rot, K, dot);
    const int r = 16 * b;
    for (int i = 0; i < 16; ++i) {
      const float sr = _cvtsh_ss(s_row[r + i]);
      y_rot_out[r + i] = (dot[i] - bias) * (sr * unit);
    }
  });
}

void packed_gemv_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                    const uint32_t* sign_in, const uint32_t* out_signs,
                    float unit, int rot_in, int rot_out, int M, int K,
                    const float* x, float* y, bool exact_f32) {
  if (exact_f32) {
    rotated.resize(K);
    rot_in_a8(x, sign_in, K, rot_in, rotated.data(), nullptr, nullptr, nullptr);
    packed_gemv_f32_pre_rot_mt(pool, code, streams, s_row, unit, M, K, rotated.data(), y);
  } else {
    quantized.resize(K);
    float scale = 0.0f;
    int32_t sum = 0;
    rot_in_a8(x, sign_in, K, rot_in, nullptr, quantized.data(), &scale, &sum);
    packed_gemv_a8_pre_rot_mt(pool, code, streams, s_row, unit, M, K, quantized.data(), scale, sum, nullptr, y);
  }
  inv_rot_out(y, out_signs, M, rot_out);
}

void packed_gemm_a8_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, int cnt,
                               const int8_t* const* x_i8_ptrs, const float* x_scales, const int32_t* x_sums,
                               float* const* y_rot_ptrs) {
  assert(code == CodeType::T4 || code == CodeType::T5);
  assert(M % 16 == 0 && K > 0 && K % 16 == 0 && cnt > 0);
  const CodeSpec* cs = code_spec(code);
  const size_t stride = static_cast<size_t>(K / 16) * cs->W;
  const int64_t c256 = static_cast<int64_t>(cs->c256);
  const auto band1 = (code == CodeType::T4) ? g4x_zen3_t4_band_a8 : g4x_zen3_t5_band_a8;
  const auto band2 = (code == CodeType::T4) ? g4x_zen3_t4_band_a8_2x : g4x_zen3_t5_band_a8_2x;
  const auto band4 = (code == CodeType::T4) ? g4x_zen3_t4_band_a8_4x : g4x_zen3_t5_band_a8_4x;
  // Each core sweeps its band range, decoding each 16x16 FITQ tile ONCE for up to 4 tokens!
  parallel_bands(pool, M, [=](int b) {
    alignas(32) int32_t local[64];
    const int r = 16 * b;
    const uint32_t* band_ptr = streams + b * stride;
    float srf[16];
    for (int i = 0; i < 16; ++i) srf[i] = _cvtsh_ss(s_row[r + i]) * unit;
    auto write_tok = [&](int t, const int32_t* acc16) {
      const int64_t bias = c256 * x_sums[t];
      const float xsc = x_scales[t] * (1.0f / 256.0f);
      float* dst = y_rot_ptrs[t] + r;
      for (int i = 0; i < 16; ++i) {
        dst[i] = static_cast<float>(256LL * acc16[i] - bias) * xsc * srf[i];
      }
    };
    int t = 0;
    while (t + 4 <= cnt) {
      band4(band_ptr, x_i8_ptrs + t, K, local);
      write_tok(t + 0, local + 0);
      write_tok(t + 1, local + 16);
      write_tok(t + 2, local + 32);
      write_tok(t + 3, local + 48);
      t += 4;
    }
    if (t + 2 <= cnt) {
      band2(band_ptr, x_i8_ptrs + t, K, local);
      write_tok(t + 0, local + 0);
      write_tok(t + 1, local + 16);
      t += 2;
    }
    if (t < cnt) {
      band1(band_ptr, x_i8_ptrs[t], K, local);
      write_tok(t, local);
    }
  });
}

}  // namespace g4x::cpu
