#include "g4x/kernels.h"
#include "cpu_asm/thread_pool.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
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

// Fast AVX2 generic FITQ 1.0 band kernels (supports T2/T2P5/T3/T3P5/T6 with bit-exact acc_diff == 0).
// Uses cvtepu8_epi16 + cvtepi8_epi16 + vpmaddwd to guarantee zero int16 saturation for q up to 255.
inline void dot_tile_16x16_avx2_1x(const uint8_t q[256], const int8_t* x16, __m256i acc[8]) {
  const __m256i xv16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x16)));
  for (int i = 0; i < 8; ++i) {
    const __m256i q0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + (2 * i) * 16)));
    const __m256i q1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + (2 * i + 1) * 16)));
    const __m256i p0 = _mm256_madd_epi16(q0, xv16);
    const __m256i p1 = _mm256_madd_epi16(q1, xv16);
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
    const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
    acc[i] = _mm256_add_epi32(acc[i], _mm256_set_m128i(s1, s0));
  }
}

inline void finish_band_acc_avx2(const __m256i acc[8], int32_t out[16]) {
  for (int i = 0; i < 8; ++i) {
    // Low 128b holds 4 int32 partial sums for row 2*i; high 128b holds 4 int32 partial sums for row 2*i+1
    __m128i lo = _mm256_castsi256_si128(acc[i]);
    __m128i hi = _mm256_extracti128_si256(acc[i], 1);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 0, 3, 2)));
    hi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(2, 3, 0, 1)));
    out[2 * i + 0] = _mm_cvtsi128_si32(lo);
    out[2 * i + 1] = _mm_cvtsi128_si32(hi);
  }
}

// Precomputed ring-window LUTs for FITQ 1.0 T3P5 (W_c=12, kS_c=6, L=24) and T3 (W=24, kS=12, L=32)
struct RingLutEntry {
  uint8_t j;
  uint8_t j1;
  uint8_t sh;
  uint8_t pad;
};

constexpr std::array<RingLutEntry, 64> make_t3p5_lut() {
  std::array<RingLutEntry, 64> lut{};
  for (int t = 0; t < 64; ++t) {
    int s0 = (t + 1) * 6 - 24;
    if (s0 < 0) s0 += 384;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const int j1 = (j == 11) ? 0 : (j + 1);
    lut[static_cast<size_t>(t)] = {
        static_cast<uint8_t>(j), static_cast<uint8_t>(j1),
        static_cast<uint8_t>(40 - off), 0};
  }
  return lut;
}

constexpr std::array<RingLutEntry, 64> make_t3_lut() {
  std::array<RingLutEntry, 64> lut{};
  for (int t = 0; t < 64; ++t) {
    int s0 = (t + 1) * 12 - 32;
    if (s0 < 0) s0 += 768;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const int j1 = (j == 23) ? 0 : (j + 1);
    lut[static_cast<size_t>(t)] = {
        static_cast<uint8_t>(j), static_cast<uint8_t>(j1),
        static_cast<uint8_t>(32 - off), 0};
  }
  return lut;
}

inline constexpr auto kT3P5Lut = make_t3p5_lut();
inline constexpr auto kT3Lut = make_t3_lut();

// Direct 256-bit AVX2 2-row (8-step = 32-byte) FITQ 1.0 decoders (zero q[256] stack round-trip).
template <CodeType C>
inline __m256i decode_pair_vec(const uint32_t* tw, int g) {
  if constexpr (C == CodeType::T6) {
    const __m256i v_win = _mm256_setr_epi8(
        7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
        11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    const __m256i v_k0 = _mm256_setr_epi32(
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]),
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]));
    const __m256i v_k1 = _mm256_setr_epi32(
        static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
        static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]),
        static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
        static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]));
    const __m256i v_nib = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_t6_sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);

    __m256i st_raw;
    if (g == 0) {
      const __m128i lo = _mm_alignr_epi8(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + 12)), 12);
      st_raw = _mm256_broadcastsi128_si256(lo);
    } else {
      st_raw = _mm256_broadcastsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + 2 * g - 1)));
    }
    const __m256i state = _mm256_shuffle_epi8(st_raw, v_win);
    const __m256i a = _mm256_mullo_epi32(state, v_k0);
    const __m256i b = _mm256_mullo_epi32(state, v_k1);
    const __m256i c = _mm256_add_epi8(
        _mm256_add_epi8(_mm256_and_si256(a, v_nib),
                        _mm256_and_si256(_mm256_srli_epi32(a, 4), v_nib)),
        _mm256_and_si256(b, v_nib));

    const uint32_t* wf = tw + 16;
    const __m128i f4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wf + 4 * g));
    const __m256i fv = _mm256_set_m128i(
        _mm_shuffle_epi32(f4, _MM_SHUFFLE(3, 3, 2, 2)),
        _mm_shuffle_epi32(f4, _MM_SHUFFLE(1, 1, 0, 0)));
    const __m256i f = _mm256_and_si256(_mm256_srlv_epi32(fv, v_t6_sh), v_nib);
    const __m256i f3 = _mm256_add_epi8(_mm256_add_epi8(f, f), f);
    const __m256i c4 = _mm256_slli_epi32(c, 2);
    return _mm256_add_epi8(c4, f3);
  } else if constexpr (C == CodeType::T3P5) {
    const __m256i v_k0 = _mm256_setr_epi32(
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]),
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]));
    const __m256i v_nib = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_t4_words = _mm256_setr_epi8(
        0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
        4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i v_t4_shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i v_m2 = _mm256_set1_epi32(0x03030303);

    uint32_t st[8];
    const int base_t = 8 * g;
    for (int k = 0; k < 8; ++k) {
      const RingLutEntry e = kT3P5Lut[static_cast<size_t>(base_t + k)];
      const uint64_t comb = (static_cast<uint64_t>(tw[e.j]) << 32) | static_cast<uint64_t>(tw[e.j1]);
      st[k] = static_cast<uint32_t>((comb >> e.sh) & 0xFFFFFFu);
    }
    const __m256i state = _mm256_setr_epi32(
        static_cast<int>(st[0]), static_cast<int>(st[1]),
        static_cast<int>(st[2]), static_cast<int>(st[3]),
        static_cast<int>(st[4]), static_cast<int>(st[5]),
        static_cast<int>(st[6]), static_cast<int>(st[7]));
    const __m256i a = _mm256_mullo_epi32(state, v_k0);
    const __m256i c = _mm256_add_epi8(
        _mm256_and_si256(a, v_nib),
        _mm256_and_si256(_mm256_srli_epi32(a, 4), v_nib));

    const uint32_t* wf = tw + 12;
    uint64_t fw = 0;
    std::memcpy(&fw, wf + 2 * g, sizeof(fw));
    const __m256i f_raw = _mm256_set1_epi64x(static_cast<long long>(fw));
    const __m256i f_shuf = _mm256_shuffle_epi8(f_raw, v_t4_words);
    const __m256i f = _mm256_and_si256(_mm256_srlv_epi32(f_shuf, v_t4_shifts), v_m2);
    return _mm256_add_epi8(c, _mm256_slli_epi32(f, 2));
  } else {
    static_assert(C == CodeType::T3);
    const __m256i v_syav_k = _mm256_setr_epi32(
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]),
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]));
    const __m256i v_smask = _mm256_set1_epi32(static_cast<int>(0x87878787u));

    uint32_t st[8];
    const int base_t = 8 * g;
    for (int k = 0; k < 8; ++k) {
      const RingLutEntry e = kT3Lut[static_cast<size_t>(base_t + k)];
      const uint64_t comb = (static_cast<uint64_t>(tw[e.j]) << 32) | static_cast<uint64_t>(tw[e.j1]);
      st[k] = static_cast<uint32_t>(comb >> e.sh);
    }
    const __m256i state = _mm256_setr_epi32(
        static_cast<int>(st[0]), static_cast<int>(st[1]),
        static_cast<int>(st[2]), static_cast<int>(st[3]),
        static_cast<int>(st[4]), static_cast<int>(st[5]),
        static_cast<int>(st[6]), static_cast<int>(st[7]));
    const __m256i r1 = _mm256_mullo_epi32(state, v_syav_k);
    const __m256i m = _mm256_and_si256(r1, v_smask);
    const __m256i m17 = _mm256_add_epi32(_mm256_slli_epi32(m, 4), m);
    return _mm256_add_epi32(m17, r1);
  }
}

template <CodeType C, int NX>
void fitq_band_a8_vec(const uint32_t* band_streams, const int8_t* const* x_ptrs, int K, int32_t* out) {
  constexpr int W = (C == CodeType::T6) ? 48 : ((C == CodeType::T3P5) ? 28 : 24);
  constexpr bool kUseU8Madd = (C == CodeType::T3P5);
  const __m256i v_ones = _mm256_set1_epi16(1);

  __m256i acc[NX][8];
  for (int t = 0; t < NX; ++t) {
    for (int g = 0; g < 8; ++g) acc[t][g] = _mm256_setzero_si256();
  }

  const int ntiles = K / 16;
  for (int tc = 0; tc < ntiles; ++tc) {
    const uint32_t* tw = band_streams + static_cast<size_t>(tc) * W;
    if (tc + 1 < ntiles) {
      const char* pf = reinterpret_cast<const char*>(tw + W);
      _mm_prefetch(pf, _MM_HINT_T0);
      _mm_prefetch(pf + 64, _MM_HINT_T0);
      if constexpr (C == CodeType::T6) _mm_prefetch(pf + 128, _MM_HINT_T0);
    }
    if constexpr (kUseU8Madd) {
      __m256i xv[NX];
      for (int t = 0; t < NX; ++t) {
        xv[t] = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_ptrs[t] + tc * 16)));
      }
      for (int g = 0; g < 8; ++g) {
        const __m256i qv = decode_pair_vec<C>(tw, g);
        for (int t = 0; t < NX; ++t) {
          const __m256i p16 = _mm256_maddubs_epi16(qv, xv[t]);
          acc[t][g] = _mm256_add_epi32(acc[t][g], _mm256_madd_epi16(p16, v_ones));
        }
      }
    } else {
      __m256i xv16[NX];
      for (int t = 0; t < NX; ++t) {
        xv16[t] = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_ptrs[t] + tc * 16)));
      }
      for (int g = 0; g < 8; ++g) {
        const __m256i qv = decode_pair_vec<C>(tw, g);
        const __m256i q0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(qv));
        const __m256i q1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(qv, 1));
        for (int t = 0; t < NX; ++t) {
          const __m256i p0 = _mm256_madd_epi16(q0, xv16[t]);
          const __m256i p1 = _mm256_madd_epi16(q1, xv16[t]);
          acc[t][g] = _mm256_add_epi32(acc[t][g], _mm256_hadd_epi32(p0, p1));
        }
      }
    }
  }

  for (int t = 0; t < NX; ++t) {
    if constexpr (!kUseU8Madd) {
      for (int g = 0; g < 8; ++g) {
        acc[t][g] = _mm256_permute4x64_epi64(acc[t][g], 0xD8);
      }
    }
    finish_band_acc_avx2(acc[t], out + t * 16);
  }
}

void generic_fitq_band_a8_1x(CodeType code, int W, const uint32_t* band_streams,
                             const int8_t* x_i8, int K, int32_t out[16]) {
  const int8_t* xp[1] = {x_i8};
  if (code == CodeType::T3P5) { fitq_band_a8_vec<CodeType::T3P5, 1>(band_streams, xp, K, out); return; }
  if (code == CodeType::T6)   { fitq_band_a8_vec<CodeType::T6, 1>(band_streams, xp, K, out); return; }
  if (code == CodeType::T3)   { fitq_band_a8_vec<CodeType::T3, 1>(band_streams, xp, K, out); return; }
  __m256i acc[8];
  for (int i = 0; i < 8; ++i) acc[i] = _mm256_setzero_si256();
  alignas(32) uint8_t q[256];
  const int ntiles = K / 16;
  for (int tc = 0; tc < ntiles; ++tc) {
    decode_ring_256_ref(band_streams + static_cast<size_t>(tc) * W, code, q);
    dot_tile_16x16_avx2_1x(q, x_i8 + tc * 16, acc);
  }
  finish_band_acc_avx2(acc, out);
}

void generic_fitq_band_a8_nx(CodeType code, int W, const uint32_t* band_streams,
                             const int8_t* const* x_ptrs, int nx, int K, int32_t* out) {
  if (code == CodeType::T3P5) {
    if (nx == 4) { fitq_band_a8_vec<CodeType::T3P5, 4>(band_streams, x_ptrs, K, out); return; }
    if (nx == 2) { fitq_band_a8_vec<CodeType::T3P5, 2>(band_streams, x_ptrs, K, out); return; }
    if (nx == 1) { fitq_band_a8_vec<CodeType::T3P5, 1>(band_streams, x_ptrs, K, out); return; }
  } else if (code == CodeType::T6) {
    if (nx == 4) { fitq_band_a8_vec<CodeType::T6, 4>(band_streams, x_ptrs, K, out); return; }
    if (nx == 2) { fitq_band_a8_vec<CodeType::T6, 2>(band_streams, x_ptrs, K, out); return; }
    if (nx == 1) { fitq_band_a8_vec<CodeType::T6, 1>(band_streams, x_ptrs, K, out); return; }
  } else if (code == CodeType::T3) {
    if (nx == 4) { fitq_band_a8_vec<CodeType::T3, 4>(band_streams, x_ptrs, K, out); return; }
    if (nx == 2) { fitq_band_a8_vec<CodeType::T3, 2>(band_streams, x_ptrs, K, out); return; }
    if (nx == 1) { fitq_band_a8_vec<CodeType::T3, 1>(band_streams, x_ptrs, K, out); return; }
  }
  __m256i acc[4][8];
  for (int t = 0; t < nx; ++t) {
    for (int i = 0; i < 8; ++i) acc[t][i] = _mm256_setzero_si256();
  }
  alignas(32) uint8_t q[256];
  const int ntiles = K / 16;
  for (int tc = 0; tc < ntiles; ++tc) {
    decode_ring_256_ref(band_streams + static_cast<size_t>(tc) * W, code, q);
    for (int t = 0; t < nx; ++t) {
      dot_tile_16x16_avx2_1x(q, x_ptrs[t] + tc * 16, acc[t]);
    }
  }
  for (int t = 0; t < nx; ++t) finish_band_acc_avx2(acc[t], out + t * 16);
}

void generic_fitq_band_f32(CodeType code, int W, const uint32_t* band_streams,
                           const float* x_rot, int K, float out[16]) {
  double acc[16] = {};
  uint8_t q[256];
  const int ntiles = K / 16;
  for (int tc = 0; tc < ntiles; ++tc) {
    decode_ring_256_ref(band_streams + static_cast<size_t>(tc) * W, code, q);
    const float* x = x_rot + tc * 16;
    for (int lr = 0; lr < 16; ++lr) {
      double s = 0.0;
      for (int lc = 0; lc < 16; ++lc) s += static_cast<double>(q[lr * 16 + lc]) * static_cast<double>(x[lc]);
      acc[lr] += s;
    }
  }
  for (int lr = 0; lr < 16; ++lr) out[lr] = static_cast<float>(acc[lr]);
}

void packed_gemv_a8_pre_rot_mt(SpinPool& pool, CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, const int8_t* x_i8, float x_scale, int32_t x_sum,
                               int32_t* acc_out, float* y_rot_out) {
  assert(M % 16 == 0 && K > 0 && K % 16 == 0);
  const CodeSpec* cs = code_spec(code);
  assert(cs != nullptr);
  const int W = cs->W;
  const size_t stride = static_cast<size_t>(K / 16) * W;
  const int64_t bias = static_cast<int64_t>(cs->c256) * x_sum;
  const bool use_nasm = (code == CodeType::T4 || code == CodeType::T5);
  const auto band = (code == CodeType::T4) ? g4x_zen3_t4_band_a8 : g4x_zen3_t5_band_a8;
  parallel_bands(pool, M, [=](int b) {
    alignas(32) int32_t local[16];
    const int r = 16 * b;
    int32_t* acc = acc_out ? acc_out + r : local;
    if (use_nasm) {
      band(streams + b * stride, x_i8, K, acc);
    } else {
      generic_fitq_band_a8_1x(code, W, streams + b * stride, x_i8, K, acc);
    }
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
  assert(M % 16 == 0 && K > 0 && K % 16 == 0);
  const CodeSpec* cs = code_spec(code);
  assert(cs != nullptr);
  const int W = cs->W;
  const size_t stride = static_cast<size_t>(K / 16) * W;
  double sum = 0.0;
  for (int i = 0; i < K; ++i) sum += x_rot[i];
  const float bias = cs->centre * static_cast<float>(sum);
  const bool use_nasm = (code == CodeType::T4 || code == CodeType::T5);
  const auto band = (code == CodeType::T4) ? g4x_zen3_t4_band_f32 : g4x_zen3_t5_band_f32;
  parallel_bands(pool, M, [=](int b) {
    alignas(32) float dot[16];
    if (use_nasm) {
      band(streams + b * stride, x_rot, K, dot);
    } else {
      generic_fitq_band_f32(code, W, streams + b * stride, x_rot, K, dot);
    }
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
  assert(M % 16 == 0 && K > 0 && K % 16 == 0 && cnt > 0);
  const CodeSpec* cs = code_spec(code);
  assert(cs != nullptr);
  const int W = cs->W;
  const size_t stride = static_cast<size_t>(K / 16) * W;
  const int64_t c256 = static_cast<int64_t>(cs->c256);
  const bool use_nasm = (code == CodeType::T4 || code == CodeType::T5);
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
      if (use_nasm) band4(band_ptr, x_i8_ptrs + t, K, local);
      else generic_fitq_band_a8_nx(code, W, band_ptr, x_i8_ptrs + t, 4, K, local);
      write_tok(t + 0, local + 0);
      write_tok(t + 1, local + 16);
      write_tok(t + 2, local + 32);
      write_tok(t + 3, local + 48);
      t += 4;
    }
    if (t + 2 <= cnt) {
      if (use_nasm) band2(band_ptr, x_i8_ptrs + t, K, local);
      else generic_fitq_band_a8_nx(code, W, band_ptr, x_i8_ptrs + t, 2, K, local);
      write_tok(t + 0, local + 0);
      write_tok(t + 1, local + 16);
      t += 2;
    }
    if (t < cnt) {
      if (use_nasm) band1(band_ptr, x_i8_ptrs[t], K, local);
      else generic_fitq_band_a8_1x(code, W, band_ptr, x_i8_ptrs[t], K, local);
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
  // Precompute per-64-element activation sums ONCE per token (stack-allocated for cnt<=16, nblk<=44).
  alignas(32) int32_t blk_xsum_stack[16 * 44];
  std::vector<int32_t> blk_xsum_heap;
  int32_t* xsum_ptr = blk_xsum_stack;
  if (cnt > 16 || nblk > 44) {
    blk_xsum_heap.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nblk));
    xsum_ptr = blk_xsum_heap.data();
  }
  {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int t = 0; t < cnt; ++t) {
      const int8_t* x = x_i8_ptrs[t];
      int32_t* dst = xsum_ptr + static_cast<size_t>(t) * nblk;
      for (int b = 0; b < nblk; ++b) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + b * 64));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + b * 64 + 32));
        const __m256i s0 = _mm256_maddubs_epi16(ones8, x0);
        const __m256i s1 = _mm256_maddubs_epi16(ones8, x1);
        dst[b] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16));
      }
    }
  }

  // Intel Ultra-Low-Bit AVX2 [M/4][K/64][4 rows x 16 B] 4-row vectorized kernel:
  // loads 2 rows (128 int2 weights) per 256-bit ymm load, shares decoded weights across cnt tokens,
  // and shares broadcast activation slices across 4 rows with zero int16 overflow (max |sum|=20320).
  parallel_bands(pool, M, [=](int band) {
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i lut256 = _mm256_setr_epi8(
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i ones16 = _mm256_set1_epi16(1);

    auto dot4_one_tok = [&](const __m256i w01_0, const __m256i w01_1,
                            const __m256i w01_2, const __m256i w01_3,
                            const __m256i w23_0, const __m256i w23_1,
                            const __m256i w23_2, const __m256i w23_3,
                            const int8_t* xp_blk, int32_t xsb,
                            const __m128 sb4, __m128& acc) {
      const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp_blk)));
      const __m256i x1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp_blk + 16)));
      const __m256i x2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp_blk + 32)));
      const __m256i x3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp_blk + 48)));

      const __m256i d01 = _mm256_add_epi16(
          _mm256_add_epi16(_mm256_maddubs_epi16(w01_0, x0), _mm256_maddubs_epi16(w01_1, x1)),
          _mm256_add_epi16(_mm256_maddubs_epi16(w01_2, x2), _mm256_maddubs_epi16(w01_3, x3)));
      const __m256i d23 = _mm256_add_epi16(
          _mm256_add_epi16(_mm256_maddubs_epi16(w23_0, x0), _mm256_maddubs_epi16(w23_1, x1)),
          _mm256_add_epi16(_mm256_maddubs_epi16(w23_2, x2), _mm256_maddubs_epi16(w23_3, x3)));

      const __m256i p01 = _mm256_madd_epi16(d01, ones16);
      const __m256i p23 = _mm256_madd_epi16(d23, ones16);
      const __m256i h = _mm256_hadd_epi32(p01, p23);
      const __m256i h2 = _mm256_hadd_epi32(h, h);
      const __m128i sum4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2),
                                              _mm256_extracti128_si256(h2, 1));
      const __m128i diff4 = _mm_sub_epi32(sum4, _mm_set1_epi32(10 * xsb));
      acc = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(diff4), sb4), acc);
    };

    const int mg0 = band * 4;
    for (int mg = mg0; mg < mg0 + 4; ++mg) {
      const int r0 = mg * 4;
      const uint8_t* wq_mg = qs + static_cast<size_t>(mg) * nblk * 64;
      const uint16_t* ws_mg = sc + static_cast<size_t>(mg) * nblk * 4;

      int t = 0;
      while (t + 4 <= cnt) {
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
        const int8_t* xp0 = x_i8_ptrs[t + 0];
        const int8_t* xp1 = x_i8_ptrs[t + 1];
        const int8_t* xp2 = x_i8_ptrs[t + 2];
        const int8_t* xp3 = x_i8_ptrs[t + 3];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t + 0) * nblk;
        const int32_t* xs1 = xsum_ptr + static_cast<size_t>(t + 1) * nblk;
        const int32_t* xs2 = xsum_ptr + static_cast<size_t>(t + 2) * nblk;
        const int32_t* xs3 = xsum_ptr + static_cast<size_t>(t + 3) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64));
          const __m256i raw23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64 + 32));
          const __m256i w01_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw01, mask3));
          const __m256i w01_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 2), mask3));
          const __m256i w01_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 4), mask3));
          const __m256i w01_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 6), mask3));
          const __m256i w23_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw23, mask3));
          const __m256i w23_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 2), mask3));
          const __m256i w23_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 4), mask3));
          const __m256i w23_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 6), mask3));
          const __m128 sb4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ws_mg + b * 4)));
          const int boff = b * 64;
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp0 + boff, xs0[b], sb4, acc0);
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp1 + boff, xs1[b], sb4, acc1);
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp2 + boff, xs2[b], sb4, acc2);
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp3 + boff, xs3[b], sb4, acc3);
        }
        _mm_storeu_ps(y_rot_ptrs[t + 0] + r0, _mm_mul_ps(acc0, _mm_set1_ps(x_scales[t + 0])));
        _mm_storeu_ps(y_rot_ptrs[t + 1] + r0, _mm_mul_ps(acc1, _mm_set1_ps(x_scales[t + 1])));
        _mm_storeu_ps(y_rot_ptrs[t + 2] + r0, _mm_mul_ps(acc2, _mm_set1_ps(x_scales[t + 2])));
        _mm_storeu_ps(y_rot_ptrs[t + 3] + r0, _mm_mul_ps(acc3, _mm_set1_ps(x_scales[t + 3])));
        t += 4;
      }
      if (t + 2 <= cnt) {
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        const int8_t* xp0 = x_i8_ptrs[t + 0];
        const int8_t* xp1 = x_i8_ptrs[t + 1];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t + 0) * nblk;
        const int32_t* xs1 = xsum_ptr + static_cast<size_t>(t + 1) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64));
          const __m256i raw23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64 + 32));
          const __m256i w01_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw01, mask3));
          const __m256i w01_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 2), mask3));
          const __m256i w01_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 4), mask3));
          const __m256i w01_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 6), mask3));
          const __m256i w23_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw23, mask3));
          const __m256i w23_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 2), mask3));
          const __m256i w23_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 4), mask3));
          const __m256i w23_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 6), mask3));
          const __m128 sb4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ws_mg + b * 4)));
          const int boff = b * 64;
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp0 + boff, xs0[b], sb4, acc0);
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp1 + boff, xs1[b], sb4, acc1);
        }
        _mm_storeu_ps(y_rot_ptrs[t + 0] + r0, _mm_mul_ps(acc0, _mm_set1_ps(x_scales[t + 0])));
        _mm_storeu_ps(y_rot_ptrs[t + 1] + r0, _mm_mul_ps(acc1, _mm_set1_ps(x_scales[t + 1])));
        t += 2;
      }
      if (t < cnt) {
        __m128 acc0 = _mm_setzero_ps();
        const int8_t* xp0 = x_i8_ptrs[t];
        const int32_t* xs0 = xsum_ptr + static_cast<size_t>(t) * nblk;
        for (int b = 0; b < nblk; ++b) {
          const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64));
          const __m256i raw23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64 + 32));
          const __m256i w01_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw01, mask3));
          const __m256i w01_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 2), mask3));
          const __m256i w01_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 4), mask3));
          const __m256i w01_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 6), mask3));
          const __m256i w23_0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(raw23, mask3));
          const __m256i w23_1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 2), mask3));
          const __m256i w23_2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 4), mask3));
          const __m256i w23_3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 6), mask3));
          const __m128 sb4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ws_mg + b * 4)));
          dot4_one_tok(w01_0, w01_1, w01_2, w01_3, w23_0, w23_1, w23_2, w23_3, xp0 + b * 64, xs0[b], sb4, acc0);
        }
        _mm_storeu_ps(y_rot_ptrs[t] + r0, _mm_mul_ps(acc0, _mm_set1_ps(x_scales[t])));
      }
    }
  });
}

void q2_lm_gemv_a8_pre_rot_mt(SpinPool& pool, const uint8_t* qs, const uint16_t* sc,
                              int M, int K, const int8_t* x_i8, float x_scale, float* y_rot_out) {
  q2_lm_gemm_a8_pre_rot_mt(pool, qs, sc, M, K, 1, &x_i8, &x_scale, &y_rot_out);
}

void case_find_outlier_blocks(const int8_t* x_i8, int K, int out_blks[4]) {
  const int nblk = K / 64;
  int best_b[4] = {0, 1, 2, 3};
  uint32_t best_e[4] = {0, 0, 0, 0};
  const __m256i zero = _mm256_setzero_si256();
  for (int b = 0; b < nblk; ++b) {
    const __m256i a0 = _mm256_abs_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_i8 + b * 64)));
    const __m256i a1 = _mm256_abs_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_i8 + b * 64 + 32)));
    const __m256i s0 = _mm256_sad_epu8(a0, zero);
    const __m256i s1 = _mm256_sad_epu8(a1, zero);
    const __m256i s = _mm256_add_epi64(s0, s1);
    const __m128i lo = _mm256_castsi256_si128(s);
    const __m128i hi = _mm256_extracti128_si256(s, 1);
    const __m128i sum2 = _mm_add_epi64(lo, hi);
    const uint32_t e = static_cast<uint32_t>(_mm_cvtsi128_si64(sum2) + _mm_extract_epi64(sum2, 1));
    for (int k = 0; k < 4; ++k) {
      if (e > best_e[k]) {
        for (int t = 3; t > k; --t) { best_e[t] = best_e[t - 1]; best_b[t] = best_b[t - 1]; }
        best_e[k] = e;
        best_b[k] = b;
        break;
      }
    }
  }
  for (int k = 0; k < 4; ++k) out_blks[k] = best_b[k];
}

float case_estimate_q2_gate_act(const uint8_t* gu_q2_qs, const uint16_t* gu_q2_sc,
                                int M_gate, int K, const int8_t* x_i8, float x_scale,
                                const int outlier_blks[4]) {
  static constexpr int kSamples = 16;  // 16 [M4] superblocks = 64 gate channels (~0.41% of gate_up FLOPs)
  const int nblk = K / 64;
  const int n_mg = M_gate / 4;
  if (n_mg <= 0 || nblk <= 0) return 1.0f;
  const int step = std::max(1, n_mg / kSamples);

  const __m256i mask3 = _mm256_set1_epi8(3);
  const __m256i lut256 = _mm256_setr_epi8(
      0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m256i ones8 = _mm256_set1_epi8(1);
  const __m256i ones16 = _mm256_set1_epi16(1);

  __m256i x0s[4], x1s[4], x2s[4], x3s[4];
  int32_t xsb[4];
  for (int bi = 0; bi < 4; ++bi) {
    const int boff = outlier_blks[bi] * 64;
    const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + boff));
    const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + boff + 16));
    const __m128i m2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + boff + 32));
    const __m128i m3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + boff + 48));
    x0s[bi] = _mm256_broadcastsi128_si256(m0);
    x1s[bi] = _mm256_broadcastsi128_si256(m1);
    x2s[bi] = _mm256_broadcastsi128_si256(m2);
    x3s[bi] = _mm256_broadcastsi128_si256(m3);
    const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_i8 + boff));
    const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_i8 + boff + 32));
    xsb[bi] = hsum_epi32_avx2(_mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(ones8, y0), _mm256_maddubs_epi16(ones8, y1)), ones16));
  }

  float act_sq = 0.0f;
  int n_ch = 0;
  for (int si = 0; si < kSamples && si * step < n_mg; ++si) {
    const int mg = si * step;
    const uint8_t* wq_mg = gu_q2_qs + static_cast<size_t>(mg) * nblk * 64;
    const uint16_t* ws_mg = gu_q2_sc + static_cast<size_t>(mg) * nblk * 4;
    __m128 acc = _mm_setzero_ps();
    for (int bi = 0; bi < 4; ++bi) {
      const int b = outlier_blks[bi];
      const __m256i raw01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64));
      const __m256i raw23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq_mg + b * 64 + 32));
      const __m256i d01 = _mm256_add_epi16(
          _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(raw01, mask3)), x0s[bi]),
                           _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 2), mask3)), x1s[bi])),
          _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 4), mask3)), x2s[bi]),
                           _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw01, 6), mask3)), x3s[bi])));
      const __m256i d23 = _mm256_add_epi16(
          _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(raw23, mask3)), x0s[bi]),
                           _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 2), mask3)), x1s[bi])),
          _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 4), mask3)), x2s[bi]),
                           _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(raw23, 6), mask3)), x3s[bi])));
      const __m256i h = _mm256_hadd_epi32(_mm256_madd_epi16(d01, ones16), _mm256_madd_epi16(d23, ones16));
      const __m256i h2 = _mm256_hadd_epi32(h, h);
      const __m128i sum4 = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
      const __m128i diff4 = _mm_sub_epi32(sum4, _mm_set1_epi32(10 * xsb[bi]));
      const __m128 sb4 = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ws_mg + b * 4)));
      acc = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(diff4), sb4), acc);
    }
    alignas(16) float g4[4];
    _mm_store_ps(g4, _mm_mul_ps(acc, _mm_set1_ps(x_scale)));
    for (int j = 0; j < 4; ++j) {
      const float g = g4[j];
      const float a = 0.5f * g * (1.0f + std::tanh(0.79788456f * (g + 0.044715f * g * g * g)));
      act_sq += a * a;
      ++n_ch;
    }
  }
  return (n_ch > 0) ? std::sqrt(act_sq / static_cast<float>(n_ch)) : 1.0f;
}

}  // namespace g4x::cpu
