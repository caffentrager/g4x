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

static inline int32_t hsum_epi32_avx2(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

void q2_lm_gemm_a8_pre_rot_mt(SpinPool& pool, const uint8_t* qs, const uint16_t* sc,
                              int M, int K, int cnt,
                              const int8_t* const* x_i8_ptrs, const float* x_scales,
                              float* const* y_rot_ptrs) {
  assert(M % 16 == 0 && K > 0 && K % 64 == 0 && cnt > 0);
  const int nblk = K / 64;
  // Precompute per-64-element activation sums ONCE per token (max nblk=44 -> stack friendly!)
  std::vector<int32_t> blk_xsum(static_cast<size_t>(cnt) * static_cast<size_t>(nblk));
  for (int t = 0; t < cnt; ++t) {
    const int8_t* x = x_i8_ptrs[t];
    int32_t* dst = blk_xsum.data() + static_cast<size_t>(t) * nblk;
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int b = 0; b < nblk; ++b) {
      const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + b * 64));
      const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + b * 64 + 32));
      const __m256i s0 = _mm256_maddubs_epi16(ones8, x0);
      const __m256i s1 = _mm256_maddubs_epi16(ones8, x1);
      dst[b] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16));
    }
  }

  const size_t qs_row_bytes = static_cast<size_t>(K / 4);
  const int32_t* xsum_ptr = blk_xsum.data();

  parallel_bands(pool, M, [=](int band) {
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m256i lut = _mm256_setr_epi8(
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int r0 = band * 16;
    for (int r = r0; r < r0 + 16; ++r) {
      const uint8_t* wq = qs + static_cast<size_t>(r) * qs_row_bytes;
      const uint16_t* ws = sc + static_cast<size_t>(r) * nblk;

      int t = 0;
      while (t + 4 <= cnt) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int8_t* xp0 = x_i8_ptrs[t + 0];
        const int8_t* xp1 = x_i8_ptrs[t + 1];
        const int8_t* xp2 = x_i8_ptrs[t + 2];
        const int8_t* xp3 = x_i8_ptrs[t + 3];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t + 0) * nblk;
        const int32_t* xs1 = xsum_ptr + static_cast<size_t>(t + 1) * nblk;
        const int32_t* xs2 = xsum_ptr + static_cast<size_t>(t + 2) * nblk;
        const int32_t* xs3 = xsum_ptr + static_cast<size_t>(t + 3) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq + b * 16));
          const __m128i c0 = _mm_and_si128(raw, mask3);
          const __m128i c1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask3);
          const __m128i c2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask3);
          const __m128i c3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask3);
          const __m256i w01 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c1, c0));
          const __m256i w23 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c3, c2));
          const float sb = _cvtsh_ss(ws[b]);
          const int boff = b * 64;

          auto dot_blk = [&](const int8_t* xp, int32_t xsb) -> float {
            const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + boff));
            const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + boff + 32));
            const __m256i d = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01),
                                               _mm256_maddubs_epi16(w23, x23));
            const int32_t du = hsum_epi32_avx2(_mm256_madd_epi16(d, ones16));
            return static_cast<float>(du - 10 * xsb) * sb;
          };
          acc0 += dot_blk(xp0, xs0[b]);
          acc1 += dot_blk(xp1, xs1[b]);
          acc2 += dot_blk(xp2, xs2[b]);
          acc3 += dot_blk(xp3, xs3[b]);
        }
        y_rot_ptrs[t + 0][r] = acc0 * x_scales[t + 0];
        y_rot_ptrs[t + 1][r] = acc1 * x_scales[t + 1];
        y_rot_ptrs[t + 2][r] = acc2 * x_scales[t + 2];
        y_rot_ptrs[t + 3][r] = acc3 * x_scales[t + 3];
        t += 4;
      }
      if (t + 2 <= cnt) {
        float acc0 = 0.0f, acc1 = 0.0f;
        const int8_t* xp0 = x_i8_ptrs[t + 0];
        const int8_t* xp1 = x_i8_ptrs[t + 1];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t + 0) * nblk;
        const int32_t* xs1 = xsum_ptr + static_cast<size_t>(t + 1) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq + b * 16));
          const __m128i c0 = _mm_and_si128(raw, mask3);
          const __m128i c1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask3);
          const __m128i c2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask3);
          const __m128i c3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask3);
          const __m256i w01 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c1, c0));
          const __m256i w23 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c3, c2));
          const float sb = _cvtsh_ss(ws[b]);
          const int boff = b * 64;
          const __m256i x01a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + boff));
          const __m256i x23a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + boff + 32));
          const __m256i da = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01a), _mm256_maddubs_epi16(w23, x23a));
          acc0 += static_cast<float>(hsum_epi32_avx2(_mm256_madd_epi16(da, ones16)) - 10 * xs0[b]) * sb;

          const __m256i x01b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp1 + boff));
          const __m256i x23b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp1 + boff + 32));
          const __m256i db = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01b), _mm256_maddubs_epi16(w23, x23b));
          acc1 += static_cast<float>(hsum_epi32_avx2(_mm256_madd_epi16(db, ones16)) - 10 * xs1[b]) * sb;
        }
        y_rot_ptrs[t + 0][r] = acc0 * x_scales[t + 0];
        y_rot_ptrs[t + 1][r] = acc1 * x_scales[t + 1];
        t += 2;
      }
      if (t < cnt) {
        float acc0 = 0.0f;
        const int8_t* xp0 = x_i8_ptrs[t];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq + b * 16));
          const __m128i c0 = _mm_and_si128(raw, mask3);
          const __m128i c1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask3);
          const __m128i c2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask3);
          const __m128i c3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask3);
          const __m256i w01 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c1, c0));
          const __m256i w23 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(c3, c2));
          const int boff = b * 64;
          const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + boff));
          const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp0 + boff + 32));
          const __m256i d = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01), _mm256_maddubs_epi16(w23, x23));
          acc0 += static_cast<float>(hsum_epi32_avx2(_mm256_madd_epi16(d, ones16)) - 10 * xs0[b]) * _cvtsh_ss(ws[b]);
        }
        y_rot_ptrs[t][r] = acc0 * x_scales[t];
      }
    }
  });
}

void q2_lm_gemv_a8_pre_rot_mt(SpinPool& pool, const uint8_t* qs, const uint16_t* sc,
                              int M, int K, const int8_t* x_i8, float x_scale, float* y_rot_out) {
  q2_lm_gemm_a8_pre_rot_mt(pool, qs, sc, M, K, 1, &x_i8, &x_scale, &y_rot_out);
}

}  // namespace g4x::cpu
