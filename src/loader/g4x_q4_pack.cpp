#include "loader/g4x_q4_pack.h"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cpu_asm/thread_pool.h"
#include "g4x/spec.h"

namespace g4x {
namespace {

constexpr uint64_t align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }

constexpr char kMagic[8] = {'G', '4', 'X', 'Q', 'P', '2', '\0', '\0'};
constexpr uint32_t kVersion = 2u;
constexpr uint32_t kQuantQ4Mr = 1u;
constexpr uint32_t kQuantQ6 = 2u;
constexpr uint32_t kExpectedEntries = 1u + static_cast<uint32_t>(spec::kNumLayers) * 8u;  // 241

struct alignas(64) Q4PackHeader {
  char magic[8];
  uint32_t version;
  uint32_t quant_kind;
  uint64_t src_file_size;
  uint64_t src_fingerprint;
  uint32_t num_entries;
  uint32_t pad0;
  uint64_t total_bytes;
  uint64_t reserved[2];
};
static_assert(sizeof(Q4PackHeader) == 64, "Q4PackHeader must be 64 bytes");

struct alignas(64) Q4PackEntry {
  char name[88];
  uint32_t kind;  // 1=Q4_0_MR, 2=Q6_0
  uint32_t pad0;
  int32_t M;
  int32_t K;
  uint64_t qs_offset;
  uint64_t qh_offset;
  uint64_t sc_offset;
};
static_assert(sizeof(Q4PackEntry) == 128, "Q4PackEntry must be 128 bytes");

uint64_t fnv1a_64_update(uint64_t h, const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t compute_src_fingerprint(const FitqFile& ff) {
  const uint8_t* p = ff.raw_base();
  const uint64_t sz = ff.file_size();
  if (!p || sz == 0) return 0;
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_64_update(h, reinterpret_cast<const uint8_t*>(&sz), sizeof(sz));
  const size_t n0 = static_cast<size_t>(std::min<uint64_t>(65536ULL, sz));
  h = fnv1a_64_update(h, p, n0);
  if (sz > 131072ULL) {
    const uint64_t mid = (sz / 2ULL) - 32768ULL;
    h = fnv1a_64_update(h, p + mid, 65536ULL);
    h = fnv1a_64_update(h, p + (sz - 65536ULL), 65536ULL);
  }
  return h;
}

inline uint16_t f32_to_f16_bits(float x) {
  if (x > 65504.0f) x = 65504.0f;
  if (x < -65504.0f) x = -65504.0f;
  const __m128 v = _mm_set_ss(x);
  return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
}

inline float f16_bits_to_f32_fast(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline int clamp_q(int q, int lo, int hi) { return (q < lo) ? lo : ((q > hi) ? hi : q); }

struct BuildItem {
  std::string name;
  uint32_t kind = kQuantQ4Mr;
  std::vector<const TensorRecord*> recs;
  int32_t M = 0;
  int32_t K = 0;
  uint64_t qs_offset = 0;
  uint64_t qh_offset = 0;
  uint64_t sc_offset = 0;
};

struct RowTask {
  uint32_t kind = kQuantQ4Mr;
  const uint8_t* u8 = nullptr;
  const uint16_t* s_row = nullptr;
  const FitqFile* ff = nullptr;
  const TensorRecord* packed_rec = nullptr;
  uint8_t* qs_dst = nullptr;
  uint8_t* qh_dst = nullptr;
  uint16_t* sc_dst = nullptr;
  int M = 0;
  int K = 0;
};

void pack_f32_row_q4_mr(const float* wrow, int K, uint8_t* qrow, uint16_t* scrow) {
  static constexpr float kAlphas[7] = {0.70f, 0.76f, 0.82f, 0.87f, 0.92f, 0.96f, 1.00f};
  const int nblk = K >> 5;
  for (int b = 0; b < nblk; ++b) {
    const float* w = wrow + (b << 5);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float av = std::fabs(w[i]);
      if (av > amax) amax = av;
    }
    uint8_t* qb = qrow + (b << 4);
    if (amax == 0.0f) {
      scrow[b] = 0u;
      std::memset(qb, 0, 16);
      continue;
    }
    const float base_d = amax / 15.0f;
    const uint16_t fallback_h = f32_to_f16_bits(base_d);
    const float fallback_d = f16_bits_to_f32_fast(fallback_h);
    float best_err = 1e38f;
    uint16_t best_h = fallback_h;
    int best_q[32] = {};
    for (int ai = 0; ai < 7; ++ai) {
      const float dt = base_d * kAlphas[ai];
      if (dt <= 0.0f) continue;
      const float invt = 0.5f / dt;
      float sum_wv = 0.0f, sum_vv = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const int q = clamp_q(static_cast<int>(std::floor(w[i] * invt + 8.0f)), 0, 15);
        const float vq = static_cast<float>(2 * q - 15);
        sum_wv += w[i] * vq;
        sum_vv += vq * vq;
      }
      if (sum_vv <= 0.0f) continue;
      float d_opt = std::fabs(sum_wv / sum_vv);
      if (!std::isfinite(d_opt) || d_opt <= 0.0f) d_opt = base_d;
      uint16_t dh = f32_to_f16_bits(d_opt);
      float d_f16 = f16_bits_to_f32_fast(dh);
      if (d_f16 <= 0.0f) {
        dh = fallback_h;
        d_f16 = fallback_d;
        if (d_f16 <= 0.0f) continue;
      }
      const float inv2 = 0.5f / d_f16;
      int q2[32];
      float err = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const int q = clamp_q(static_cast<int>(std::floor(w[i] * inv2 + 8.0f)), 0, 15);
        q2[i] = q;
        const float diff = w[i] - static_cast<float>(2 * q - 15) * d_f16;
        err += diff * diff;
      }
      if (err < best_err) {
        best_err = err;
        best_h = dh;
        for (int i = 0; i < 32; ++i) best_q[i] = q2[i];
      }
    }
    if (best_err >= 1e37f) {
      best_h = fallback_h;
      const float invf = (fallback_d > 0.0f) ? (0.5f / fallback_d) : 0.0f;
      for (int i = 0; i < 32; ++i) {
        best_q[i] = clamp_q(static_cast<int>(std::floor(w[i] * invf + 8.0f)), 0, 15);
      }
    }
    scrow[b] = best_h;
    for (int j = 0; j < 16; ++j) {
      qb[j] = static_cast<uint8_t>((best_q[j] & 0x0F) | ((best_q[16 + j] & 0x0F) << 4));
    }
  }
}

void pack_f32_row_q6(const float* wrow, int K, uint8_t* qlrow, uint8_t* qhrow, uint16_t* scrow) {
  const int nblk = K >> 5;
  for (int b = 0; b < nblk; ++b) {
    const float* w = wrow + (b << 5);
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float av = std::fabs(w[i]);
      if (av > amax) amax = av;
    }
    uint8_t* qlb = qlrow + (b << 4);
    uint8_t* qhb = qhrow + (b << 3);
    if (amax == 0.0f) {
      scrow[b] = 0u;
      std::memset(qlb, 0, 16);
      std::memset(qhb, 0, 8);
      continue;
    }
    const float d0 = amax / 31.5f;
    const float inv0 = 1.0f / d0;
    float sum_wq = 0.0f, sum_qq = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int q = clamp_q(static_cast<int>(std::lrintf(w[i] * inv0)), -32, 31);
      sum_wq += w[i] * static_cast<float>(q);
      sum_qq += static_cast<float>(q * q);
    }
    float d_opt = (sum_qq > 0.0f) ? std::fabs(sum_wq / sum_qq) : d0;
    if (!std::isfinite(d_opt) || d_opt <= 0.0f) d_opt = d0;
    uint16_t dh = f32_to_f16_bits(d_opt);
    float d_f16 = f16_bits_to_f32_fast(dh);
    if (d_f16 <= 0.0f) {
      dh = f32_to_f16_bits(d0);
      d_f16 = f16_bits_to_f32_fast(dh);
    }
    const float inv = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
    int u[32];
    for (int i = 0; i < 32; ++i) {
      const int q = clamp_q(static_cast<int>(std::lrintf(w[i] * inv)), -32, 31);
      u[i] = q + 32;
    }
    scrow[b] = dh;
    for (int j = 0; j < 16; ++j) {
      qlb[j] = static_cast<uint8_t>((u[j] & 0x0F) | ((u[16 + j] & 0x0F) << 4));
    }
    for (int j = 0; j < 8; ++j) {
      qhb[j] = static_cast<uint8_t>(((u[j] >> 4) & 3) |
                                    (((u[8 + j] >> 4) & 3) << 2) |
                                    (((u[16 + j] >> 4) & 3) << 4) |
                                    (((u[24 + j] >> 4) & 3) << 6));
    }
  }
}

void pack_packed_bands(const FitqFile& ff, const TensorRecord& rec, uint32_t kind,
                       int b0, int b1, int K,
                       uint8_t* qs_dst, uint8_t* qh_dst, uint16_t* sc_dst) {
  const CodeSpec* cs = code_spec(rec.code);
  const auto* streams = reinterpret_cast<const uint32_t*>(ff.part_ptr(rec.streams));
  const auto* s_row = reinterpret_cast<const uint16_t*>(ff.part_ptr(rec.s_row));
  const int tc_n = K / 16;
  const float unit = rec.unit;
  const float centre = cs->centre;
  std::vector<float> band_w(static_cast<size_t>(16) * K);
  uint8_t q[256];
  for (int tr = b0; tr < b1; ++tr) {
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tw = streams + static_cast<size_t>(tr * tc_n + tc) * cs->W;
      decode_ring_256_ref(tw, rec.code, q);
      for (int lr = 0; lr < 16; ++lr) {
        const float sr_u = f16_bits_to_f32_fast(s_row[tr * 16 + lr]) * unit;
        float* dst = band_w.data() + static_cast<size_t>(lr) * K + tc * 16;
        for (int lc = 0; lc < 16; ++lc) {
          dst[lc] = (static_cast<float>(q[lr * 16 + lc]) - centre) * sr_u;
        }
      }
    }
    for (int lr = 0; lr < 16; ++lr) {
      const int r = tr * 16 + lr;
      const float* wrow = band_w.data() + static_cast<size_t>(lr) * K;
      if (kind == kQuantQ6) {
        pack_f32_row_q6(wrow, K,
                        qs_dst + static_cast<size_t>(r) * (K >> 1),
                        qh_dst + static_cast<size_t>(r) * (K >> 2),
                        sc_dst + static_cast<size_t>(r) * (K >> 5));
      } else {
        pack_f32_row_q4_mr(wrow, K,
                           qs_dst + static_cast<size_t>(r) * (K >> 1),
                           sc_dst + static_cast<size_t>(r) * (K >> 5));
      }
    }
  }
}

}  // namespace

void pack_plain8_rows_q4_mr(const uint8_t* u8, const uint16_t* s_row, int n_rows, int K,
                            uint8_t* qs_out, uint16_t* sc_out) {
  static constexpr float kAlphas[7] = {0.70f, 0.76f, 0.82f, 0.87f, 0.92f, 0.96f, 1.00f};
  const int nblk = K >> 5;
  const int half_k = K >> 1;

  for (int r = 0; r < n_rows; ++r) {
    const float sr = f16_bits_to_f32_fast(s_row[r]);
    const uint8_t* wrow = u8 + static_cast<size_t>(r) * K;
    uint8_t* qrow = qs_out + static_cast<size_t>(r) * half_k;
    uint16_t* scrow = sc_out + static_cast<size_t>(r) * nblk;

    for (int b = 0; b < nblk; ++b) {
      float w[32];
      float amax = 0.0f;
      const uint8_t* wb = wrow + (b << 5);
      for (int i = 0; i < 32; ++i) {
        const float v = sr * static_cast<float>(static_cast<int>(wb[i]) - 128);
        w[i] = v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
      }

      uint8_t* qb = qrow + (b << 4);
      if (amax == 0.0f) {
        scrow[b] = 0u;
        std::memset(qb, 0, 16);
        continue;
      }

      const float base_d = amax / 15.0f;
      const uint16_t fallback_h = f32_to_f16_bits(base_d);
      const float fallback_d = f16_bits_to_f32_fast(fallback_h);
      float best_err = 1e38f;
      uint16_t best_h = fallback_h;
      int best_q[32] = {};

      for (int ai = 0; ai < 7; ++ai) {
        const float dt = base_d * kAlphas[ai];
        if (dt <= 0.0f) continue;
        const float invt = 0.5f / dt;
        float sum_wv = 0.0f;
        float sum_vv = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const int q = clamp_q(static_cast<int>(std::floor(w[i] * invt + 8.0f)), 0, 15);
          const float vq = static_cast<float>(2 * q - 15);
          sum_wv += w[i] * vq;
          sum_vv += vq * vq;
        }
        if (sum_vv <= 0.0f) continue;
        float d_opt = std::fabs(sum_wv / sum_vv);
        if (!std::isfinite(d_opt) || d_opt <= 0.0f) d_opt = base_d;
        uint16_t dh = f32_to_f16_bits(d_opt);
        float d_f16 = f16_bits_to_f32_fast(dh);
        if (d_f16 <= 0.0f) {
          dh = fallback_h;
          d_f16 = fallback_d;
          if (d_f16 <= 0.0f) continue;
        }
        const float inv2 = 0.5f / d_f16;
        int q2[32];
        float err = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const int q = clamp_q(static_cast<int>(std::floor(w[i] * inv2 + 8.0f)), 0, 15);
          q2[i] = q;
          const float diff = w[i] - static_cast<float>(2 * q - 15) * d_f16;
          err += diff * diff;
        }
        if (err < best_err) {
          best_err = err;
          best_h = dh;
          for (int i = 0; i < 32; ++i) best_q[i] = q2[i];
        }
      }

      if (best_err >= 1e37f) {
        best_h = fallback_h;
        const float invf = (fallback_d > 0.0f) ? (0.5f / fallback_d) : 0.0f;
        for (int i = 0; i < 32; ++i) {
          best_q[i] = clamp_q(static_cast<int>(std::floor(w[i] * invf + 8.0f)), 0, 15);
        }
      }

      scrow[b] = best_h;
      for (int j = 0; j < 16; ++j) {
        qb[j] = static_cast<uint8_t>((best_q[j] & 0x0F) | ((best_q[16 + j] & 0x0F) << 4));
      }
    }
  }
}

void pack_plain8_rows_q6(const uint8_t* u8, const uint16_t* s_row, int n_rows, int K,
                         uint8_t* ql_out, uint8_t* qh_out, uint16_t* sc_out) {
  const int nblk = K >> 5;
  const int half_k = K >> 1;
  const int qtr_k = K >> 2;

  for (int r = 0; r < n_rows; ++r) {
    const float sr = f16_bits_to_f32_fast(s_row[r]);
    const uint8_t* wrow = u8 + static_cast<size_t>(r) * K;
    uint8_t* qlrow = ql_out + static_cast<size_t>(r) * half_k;
    uint8_t* qhrow = qh_out + static_cast<size_t>(r) * qtr_k;
    uint16_t* scrow = sc_out + static_cast<size_t>(r) * nblk;

    for (int b = 0; b < nblk; ++b) {
      float w[32];
      float amax = 0.0f;
      const uint8_t* wb = wrow + (b << 5);
      for (int i = 0; i < 32; ++i) {
        const float v = sr * static_cast<float>(static_cast<int>(wb[i]) - 128);
        w[i] = v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
      }

      uint8_t* qlb = qlrow + (b << 4);
      uint8_t* qhb = qhrow + (b << 3);
      if (amax == 0.0f) {
        scrow[b] = 0u;
        std::memset(qlb, 0, 16);
        std::memset(qhb, 0, 8);
        continue;
      }

      const float d0 = amax / 31.5f;
      const float inv0 = 1.0f / d0;
      float sum_wq = 0.0f, sum_qq = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const int q = clamp_q(static_cast<int>(std::lrintf(w[i] * inv0)), -32, 31);
        sum_wq += w[i] * static_cast<float>(q);
        sum_qq += static_cast<float>(q * q);
      }
      float d_opt = (sum_qq > 0.0f) ? std::fabs(sum_wq / sum_qq) : d0;
      if (!std::isfinite(d_opt) || d_opt <= 0.0f) d_opt = d0;
      uint16_t dh = f32_to_f16_bits(d_opt);
      float d_f16 = f16_bits_to_f32_fast(dh);
      if (d_f16 <= 0.0f) {
        dh = f32_to_f16_bits(d0);
        d_f16 = f16_bits_to_f32_fast(dh);
      }
      const float inv = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
      int u[32];
      for (int i = 0; i < 32; ++i) {
        const int q = clamp_q(static_cast<int>(std::lrintf(w[i] * inv)), -32, 31);
        u[i] = q + 32;
      }

      scrow[b] = dh;
      for (int j = 0; j < 16; ++j) {
        qlb[j] = static_cast<uint8_t>((u[j] & 0x0F) | ((u[16 + j] & 0x0F) << 4));
      }
      for (int j = 0; j < 8; ++j) {
        qhb[j] = static_cast<uint8_t>(((u[j] >> 4) & 3) |
                                      (((u[8 + j] >> 4) & 3) << 2) |
                                      (((u[16 + j] >> 4) & 3) << 4) |
                                      (((u[24 + j] >> 4) & 3) << 6));
      }
    }
  }
}

Q4Sidecar::~Q4Sidecar() { close(); }

void Q4Sidecar::close() {
  if (base_ != nullptr) {
    munmap(base_, static_cast<size_t>(file_size_));
    base_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  views_.clear();
  by_name_.clear();
}

bool Q4Sidecar::try_open_valid(const FitqFile& ff, const std::string& sidecar_path, std::string* reason) {
  close();
  const int fd = ::open(sidecar_path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (reason) *reason = "not found";
    return false;
  }
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Q4PackHeader))) {
    ::close(fd);
    if (reason) *reason = "too small";
    return false;
  }
  const uint64_t fsz = static_cast<uint64_t>(st.st_size);
  void* mapped = mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    ::close(fd);
    if (reason) *reason = "mmap failed";
    return false;
  }
  const auto* hdr = static_cast<const Q4PackHeader*>(mapped);
  const uint64_t fp = compute_src_fingerprint(ff);
  const bool hdr_ok = (std::memcmp(hdr->magic, kMagic, sizeof(kMagic)) == 0) &&
                      (hdr->version == kVersion) &&
                      (hdr->quant_kind == kQuantQ6) &&
                      (hdr->src_file_size == ff.file_size()) &&
                      (hdr->src_fingerprint == fp) &&
                      (hdr->num_entries == kExpectedEntries) &&
                      (hdr->total_bytes == fsz);
  if (!hdr_ok) {
    munmap(mapped, static_cast<size_t>(fsz));
    ::close(fd);
    if (reason) *reason = "header/version/fingerprint mismatch";
    return false;
  }
  const uint64_t table_end = sizeof(Q4PackHeader) + static_cast<uint64_t>(hdr->num_entries) * sizeof(Q4PackEntry);
  if (table_end > fsz) {
    munmap(mapped, static_cast<size_t>(fsz));
    ::close(fd);
    if (reason) *reason = "truncated table";
    return false;
  }
  const auto* entries = reinterpret_cast<const Q4PackEntry*>(static_cast<const uint8_t*>(mapped) + sizeof(Q4PackHeader));
  views_.reserve(hdr->num_entries);
  by_name_.reserve(hdr->num_entries * 2);
  for (uint32_t i = 0; i < hdr->num_entries; ++i) {
    const Q4PackEntry& e = entries[i];
    if (e.M <= 0 || e.K <= 0 || (e.K % 32) != 0 || (e.kind != kQuantQ4Mr && e.kind != kQuantQ6)) {
      munmap(mapped, static_cast<size_t>(fsz));
      ::close(fd);
      views_.clear();
      by_name_.clear();
      if (reason) *reason = "invalid shape/kind";
      return false;
    }
    const uint64_t qs_bytes = static_cast<uint64_t>(e.M) * static_cast<uint64_t>(e.K >> 1);
    const uint64_t qh_bytes = (e.kind == kQuantQ6)
                                  ? (static_cast<uint64_t>(e.M) * static_cast<uint64_t>(e.K >> 2))
                                  : 0ULL;
    const uint64_t sc_bytes = static_cast<uint64_t>(e.M) * static_cast<uint64_t>(e.K >> 5) * sizeof(uint16_t);
    const bool qh_ok = (e.kind != kQuantQ6) ||
                       ((e.qh_offset & 63ULL) == 0 && e.qh_offset >= table_end && e.qh_offset + qh_bytes <= fsz);
    if ((e.qs_offset & 63ULL) != 0 || (e.sc_offset & 63ULL) != 0 || !qh_ok ||
        e.qs_offset < table_end || e.sc_offset < table_end ||
        e.qs_offset + qs_bytes > fsz || e.sc_offset + sc_bytes > fsz) {
      munmap(mapped, static_cast<size_t>(fsz));
      ::close(fd);
      views_.clear();
      by_name_.clear();
      if (reason) *reason = "invalid bounds/alignment";
      return false;
    }
    EntryView v;
    v.kind = e.kind;
    v.M = e.M;
    v.K = e.K;
    v.ql = static_cast<const uint8_t*>(mapped) + e.qs_offset;
    v.qh = (e.kind == kQuantQ6) ? (static_cast<const uint8_t*>(mapped) + e.qh_offset) : nullptr;
    v.sc = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(mapped) + e.sc_offset);
    char nm[sizeof(e.name) + 1];
    std::memcpy(nm, e.name, sizeof(e.name));
    nm[sizeof(e.name)] = '\0';
    by_name_.emplace(nm, views_.size());
    views_.push_back(v);
  }
  base_ = static_cast<uint8_t*>(mapped);
  file_size_ = fsz;
  fd_ = fd;
  return true;
}

bool Q4Sidecar::open_or_build(const FitqFile& ff, const std::string& sidecar_path,
                              cpu::SpinPool& pool, bool force_rebuild, bool verbose,
                              std::string* err) {
  built_ = false;
  build_sec_ = 0.0;
  std::string reason;
  if (!force_rebuild && try_open_valid(ff, sidecar_path, &reason)) {
    if (verbose) {
      std::printf("[g4x] Loaded Q4/Q6 sidecar v2: %s (%.1f MiB, instant mmap)\n",
                  sidecar_path.c_str(), file_size_ / (1024.0 * 1024.0));
    }
    return true;
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (verbose) {
    std::printf("[g4x] Building persistent Q4/Q6 sidecar v2 (%s): %s ...\n",
                force_rebuild ? "forced rebuild" : reason.c_str(), sidecar_path.c_str());
    std::fflush(stdout);
  }

  std::vector<BuildItem> items;
  items.reserve(kExpectedEntries);
  auto add_item = [&](const std::string& key, uint32_t kind, const std::vector<std::string>& src_names) -> bool {
    BuildItem it;
    it.name = key;
    it.kind = kind;
    for (const auto& sn : src_names) {
      const auto* r = ff.find(sn);
      if (!r || (r->kind != StorageKind::Plain8 && r->kind != StorageKind::Packed)) {
        if (err) *err = "q4_pack: missing plain8/packed dense tensor: " + sn;
        return false;
      }
      const int m = static_cast<int>(r->shape[0]);
      const int k = static_cast<int>(r->shape[1]);
      if (m <= 0 || k <= 0 || (k % 32) != 0) {
        if (err) *err = "q4_pack: unsupported shape for " + sn;
        return false;
      }
      if (it.K == 0) it.K = k;
      else if (it.K != k) {
        if (err) *err = "q4_pack: mismatched K in concat " + key;
        return false;
      }
      it.M += m;
      it.recs.push_back(r);
    }
    items.push_back(std::move(it));
    return true;
  };

  if (!add_item("lm_head", kQuantQ4Mr, {"lm_head.weight"})) return false;
  for (int l = 0; l < spec::kNumLayers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    const std::string lp = "L" + std::to_string(l) + ".";
    const std::vector<std::string> qkv_names = spec::is_global_layer(l)
        ? std::vector<std::string>{p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight"}
        : std::vector<std::string>{p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"};
    const std::vector<std::string> o_names = {p + "self_attn.o_proj.weight"};
    const std::vector<std::string> gu_names = {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"};
    const std::vector<std::string> dn_names = {p + "mlp.down_proj.weight"};

    // Q4_0_MR entries
    if (!add_item(lp + "qkv", kQuantQ4Mr, qkv_names)) return false;
    if (!add_item(lp + "o", kQuantQ4Mr, o_names)) return false;
    if (!add_item(lp + "mlp_gu", kQuantQ4Mr, gu_names)) return false;
    if (!add_item(lp + "mlp_dn", kQuantQ4Mr, dn_names)) return false;
    // Q6_0 entries
    if (!add_item(lp + "qkv.q6", kQuantQ6, qkv_names)) return false;
    if (!add_item(lp + "o.q6", kQuantQ6, o_names)) return false;
    if (!add_item(lp + "mlp_gu.q6", kQuantQ6, gu_names)) return false;
    if (!add_item(lp + "mlp_dn.q6", kQuantQ6, dn_names)) return false;
  }

  uint64_t off = align64(sizeof(Q4PackHeader) + static_cast<uint64_t>(items.size()) * sizeof(Q4PackEntry));
  for (auto& it : items) {
    const uint64_t qs_bytes = static_cast<uint64_t>(it.M) * static_cast<uint64_t>(it.K >> 1);
    const uint64_t sc_bytes = static_cast<uint64_t>(it.M) * static_cast<uint64_t>(it.K >> 5) * sizeof(uint16_t);
    it.qs_offset = off;
    off += align64(qs_bytes);
    if (it.kind == kQuantQ6) {
      const uint64_t qh_bytes = static_cast<uint64_t>(it.M) * static_cast<uint64_t>(it.K >> 2);
      it.qh_offset = off;
      off += align64(qh_bytes);
    }
    it.sc_offset = off;
    off += align64(sc_bytes);
  }
  const uint64_t total_bytes = off;

  const std::string tmp_path = sidecar_path + ".tmp";
  const int wfd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (wfd < 0) {
    if (err) *err = "q4_pack: failed to create temp file " + tmp_path;
    return false;
  }
  if (ftruncate(wfd, static_cast<off_t>(total_bytes)) != 0) {
    ::close(wfd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "q4_pack: ftruncate failed";
    return false;
  }
  void* wmap = mmap(nullptr, static_cast<size_t>(total_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, wfd, 0);
  if (wmap == MAP_FAILED) {
    ::close(wfd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "q4_pack: mmap write failed";
    return false;
  }
  auto* wbytes = static_cast<uint8_t*>(wmap);

  Q4PackHeader hdr{};
  std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
  hdr.version = kVersion;
  hdr.quant_kind = kQuantQ6;
  hdr.src_file_size = ff.file_size();
  hdr.src_fingerprint = compute_src_fingerprint(ff);
  hdr.num_entries = static_cast<uint32_t>(items.size());
  hdr.total_bytes = total_bytes;
  std::memcpy(wbytes, &hdr, sizeof(hdr));

  auto* entries = reinterpret_cast<Q4PackEntry*>(wbytes + sizeof(Q4PackHeader));
  std::vector<RowTask> tasks;
  for (size_t i = 0; i < items.size(); ++i) {
    const BuildItem& it = items[i];
    Q4PackEntry e{};
    std::strncpy(e.name, it.name.c_str(), sizeof(e.name) - 1);
    e.kind = it.kind;
    e.M = it.M;
    e.K = it.K;
    e.qs_offset = it.qs_offset;
    e.qh_offset = it.qh_offset;
    e.sc_offset = it.sc_offset;
    entries[i] = e;

    int row_off = 0;
    for (const auto* r : it.recs) {
      const int m = static_cast<int>(r->shape[0]);
      RowTask rt;
      rt.kind = it.kind;
      if (r->kind == StorageKind::Packed) {
        rt.ff = &ff;
        rt.packed_rec = r;
      } else {
        rt.u8 = ff.part_ptr(r->u8);
        rt.s_row = reinterpret_cast<const uint16_t*>(ff.part_ptr(r->s_row));
      }
      rt.qs_dst = wbytes + it.qs_offset + static_cast<size_t>(row_off) * (it.K >> 1);
      rt.qh_dst = (it.kind == kQuantQ6) ? (wbytes + it.qh_offset + static_cast<size_t>(row_off) * (it.K >> 2)) : nullptr;
      rt.sc_dst = reinterpret_cast<uint16_t*>(wbytes + it.sc_offset) + static_cast<size_t>(row_off) * (it.K >> 5);
      rt.M = m;
      rt.K = it.K;
      tasks.push_back(rt);
      row_off += m;
    }
  }

  struct PackCtx {
    const std::vector<RowTask>* tasks;
  };
  PackCtx pctx{&tasks};
  pool.parallel_for([](void* c, int tid, int nth) {
    const auto& tasks_ref = *static_cast<const PackCtx*>(c)->tasks;
    for (const auto& rt : tasks_ref) {
      if (rt.packed_rec != nullptr) {
        const int nb = rt.M / 16;
        const int b0 = (nb * tid) / nth;
        const int b1 = (nb * (tid + 1)) / nth;
        if (b1 > b0) {
          pack_packed_bands(*rt.ff, *rt.packed_rec, rt.kind, b0, b1, rt.K,
                            rt.qs_dst, rt.qh_dst, rt.sc_dst);
        }
        continue;
      }
      const int r0 = (rt.M * tid) / nth;
      const int r1 = (rt.M * (tid + 1)) / nth;
      if (r1 <= r0) continue;
      if (rt.kind == kQuantQ6) {
        pack_plain8_rows_q6(
            rt.u8 + static_cast<size_t>(r0) * rt.K,
            rt.s_row + r0,
            r1 - r0,
            rt.K,
            rt.qs_dst + static_cast<size_t>(r0) * (rt.K >> 1),
            rt.qh_dst + static_cast<size_t>(r0) * (rt.K >> 2),
            rt.sc_dst + static_cast<size_t>(r0) * (rt.K >> 5));
      } else {
        pack_plain8_rows_q4_mr(
            rt.u8 + static_cast<size_t>(r0) * rt.K,
            rt.s_row + r0,
            r1 - r0,
            rt.K,
            rt.qs_dst + static_cast<size_t>(r0) * (rt.K >> 1),
            rt.sc_dst + static_cast<size_t>(r0) * (rt.K >> 5));
      }
    }
  }, &pctx);

  if (msync(wmap, static_cast<size_t>(total_bytes), MS_SYNC) != 0) {
    munmap(wmap, static_cast<size_t>(total_bytes));
    ::close(wfd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "q4_pack: msync failed";
    return false;
  }
  munmap(wmap, static_cast<size_t>(total_bytes));
  if (::close(wfd) != 0) {
    ::unlink(tmp_path.c_str());
    if (err) *err = "q4_pack: close failed";
    return false;
  }
  if (::rename(tmp_path.c_str(), sidecar_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    if (err) *err = "q4_pack: atomic rename failed";
    return false;
  }

  build_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  built_ = true;
  if (!try_open_valid(ff, sidecar_path, &reason)) {
    if (err) *err = "q4_pack: built sidecar failed validation: " + reason;
    return false;
  }
  if (verbose) {
    std::printf("[g4x] Built Q4/Q6 sidecar v2 in %.2fs: %s (%.1f MiB, persisted for instant future loads)\n",
                build_sec_, sidecar_path.c_str(), file_size_ / (1024.0 * 1024.0));
  }
  return true;
}

bool Q4Sidecar::find(const std::string& name, Q4PackView& out) const {
  auto it = by_name_.find(name);
  if (it == by_name_.end()) return false;
  const EntryView& v = views_[it->second];
  if (v.kind != kQuantQ4Mr) return false;
  out.M = v.M;
  out.K = v.K;
  out.qs = v.ql;
  out.sc = v.sc;
  return true;
}

bool Q4Sidecar::find_q6(const std::string& name, Q6PackView& out) const {
  auto it = by_name_.find(name + ".q6");
  if (it == by_name_.end()) return false;
  const EntryView& v = views_[it->second];
  if (v.kind != kQuantQ6) return false;
  out.M = v.M;
  out.K = v.K;
  out.ql = v.ql;
  out.qh = v.qh;
  out.sc = v.sc;
  return true;
}

}  // namespace g4x
