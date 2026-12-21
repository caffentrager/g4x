#include "loader/g4x_cold_q2.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu_asm/thread_pool.h"

namespace g4x {
namespace {

struct alignas(8) ColdQ2Header {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t n_experts;
  uint32_t group_size;
  uint64_t fitq_file_size;
  uint64_t total_bytes;
  uint64_t src_fingerprint;
  uint8_t pad[16];
};
static_assert(sizeof(ColdQ2Header) == ColdQ2Sidecar::kHeaderBytes);

uint64_t compute_fitq_fingerprint(const FitqFile& ff) {
  const uint8_t* p = ff.raw_base();
  const uint64_t sz = ff.file_size();
  if (!p || sz == 0) return 0;
  auto upd = [](uint64_t h, const uint8_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(d[i]);
      h *= 1099511628211ULL;
    }
    return h;
  };
  uint64_t h = 14695981039346656037ULL;
  h = upd(h, reinterpret_cast<const uint8_t*>(&sz), sizeof(sz));
  h = upd(h, p, static_cast<size_t>(std::min<uint64_t>(65536ULL, sz)));
  if (sz > 131072ULL) {
    h = upd(h, p + (sz / 2ULL) - 32768ULL, 65536ULL);
    h = upd(h, p + (sz - 65536ULL), 65536ULL);
  }
  return h;
}

inline uint16_t f32_to_fp16_bits(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  const uint32_t round_bit = (mant & 0x1000u) ? 1u : 0u;
  const uint32_t hm = (mant >> 13) + round_bit;
  if (hm >= 0x400u) {
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hm);
}

void quantize_packed_matrix_q2(const TensorRecord* rec, const FitqFile& ff,
                               int M, int K,
                               uint8_t* qs_out, uint16_t* sc_out,
                               double* sig_acc, double* err_acc, double* dot_acc, double* rec_acc) {
  static constexpr int kCentroids[4] = {-10, -3, 3, 10};
  const CodeSpec* cs = code_spec(rec->code);
  const auto* streams = reinterpret_cast<const uint32_t*>(ff.part_ptr(rec->streams));
  const auto* s_row = reinterpret_cast<const uint16_t*>(ff.part_ptr(rec->s_row));
  const float unit = rec->unit;
  const float centre = cs->centre;
  const int n_tiles_k = K / 16;
  const int n_blk_k = K / 64;
  const size_t band_stride = static_cast<size_t>(n_tiles_k) * cs->W;

  uint8_t qtile[256];

  double s_e = 0.0, e_e = 0.0, d_e = 0.0, r_e = 0.0;

  for (int b = 0; b < M / 16; ++b) {
    const uint32_t* band_ptr = streams + static_cast<size_t>(b) * band_stride;
    std::vector<float> band_w(static_cast<size_t>(16) * K);
    for (int tb = 0; tb < n_tiles_k; ++tb) {
      decode_ring_256_ref(band_ptr + static_cast<size_t>(tb) * cs->W, rec->code, qtile);
      for (int lr = 0; lr < 16; ++lr) {
        const float scale_r = fp16_bits_to_f32(s_row[b * 16 + lr]);
        float* dst = band_w.data() + static_cast<size_t>(lr) * K + static_cast<size_t>(tb) * 16;
        for (int lc = 0; lc < 16; ++lc) {
          dst[lc] = ((static_cast<float>(qtile[lr * 16 + lc]) - centre) * unit) * scale_r;
        }
      }
    }

    for (int lr = 0; lr < 16; ++lr) {
      const int r = b * 16 + lr;
      const int mg = r >> 2;
      const int mr = r & 3;
      const float* w_row = band_w.data() + static_cast<size_t>(lr) * K;
      for (int gb = 0; gb < n_blk_k; ++gb) {
        const size_t blk_base = static_cast<size_t>(mg) * n_blk_k + static_cast<size_t>(gb);
        uint8_t* pk = qs_out + (blk_base * 4 + static_cast<size_t>(mr)) * 16;
        uint16_t* sc_dst = sc_out + blk_base * 4 + static_cast<size_t>(mr);
        const float* wg = w_row + gb * 64;
        double ss = 0.0;
        for (int j = 0; j < 64; ++j) ss += static_cast<double>(wg[j]) * wg[j];
        const float sigma = static_cast<float>(std::sqrt(ss / 64.0));
        if (sigma < 1e-12f) {
          *sc_dst = 0;
          std::memset(pk, 0x55, 16);  // code 1 everywhere (harmless since sc=0)
          continue;
        }
        const float inv_s = 1.0f / sigma;
        uint8_t code[64];
        double num = 0.0, den = 0.0;
        for (int j = 0; j < 64; ++j) {
          const float u = wg[j] * inv_s;
          const uint8_t c = static_cast<uint8_t>((u >= -0.98160f) + (u >= 0.0f) + (u >= 0.98160f));
          code[j] = c;
          const double qv = static_cast<double>(kCentroids[c]);
          num += static_cast<double>(wg[j]) * qv;
          den += qv * qv;
        }
        const float alpha_f = (den > 0.0) ? static_cast<float>(num / den) : 0.0f;
        const uint16_t alpha_h = f32_to_fp16_bits(alpha_f);
        const float alpha_q = fp16_bits_to_f32(alpha_h);
        *sc_dst = alpha_h;

        for (int j = 0; j < 16; ++j) {
          pk[j] = static_cast<uint8_t>(code[j] | (code[j + 16] << 2) | (code[j + 32] << 4) | (code[j + 48] << 6));
        }

        if (sig_acc) {
          for (int j = 0; j < 64; ++j) {
            const double w0 = wg[j];
            const double w1 = static_cast<double>(kCentroids[code[j]]) * alpha_q;
            const double d = w0 - w1;
            s_e += w0 * w0;
            e_e += d * d;
            d_e += w0 * w1;
            r_e += w1 * w1;
          }
        }
      }
    }
  }

  if (sig_acc) {
    *sig_acc += s_e;
    *err_acc += e_e;
    *dot_acc += d_e;
    *rec_acc += r_e;
  }
}

}  // namespace

void ColdQ2Sidecar::close() {
  if (base_) {
    ::munmap(base_, static_cast<size_t>(file_size_));
    base_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
}

ColdQ2ExpertView ColdQ2Sidecar::expert_view(int layer, int exp) const {
  ColdQ2ExpertView v;
  if (!base_ || layer < 0 || layer >= kLayers || exp < 0 || exp >= kExperts) return v;
  const size_t idx = static_cast<size_t>(layer) * kExperts + static_cast<size_t>(exp);
  const uint8_t* p = base_ + kHeaderBytes + idx * kExpertBytes;
  v.gu_qs = p;
  v.gu_sc = reinterpret_cast<const uint16_t*>(p + kGuQsBytes);
  v.dn_qs = p + kGuQsBytes + kGuScBytes;
  v.dn_sc = reinterpret_cast<const uint16_t*>(p + kGuQsBytes + kGuScBytes + kDnQsBytes);
  return v;
}

bool ColdQ2Sidecar::open_or_build(const std::string& model_dir, const FitqFile& ff, cpu::SpinPool& pool,
                                  bool rebuild, bool verbose, std::string* err) {
  close();
  const std::string path = model_dir + "/model.fitq.g4x_cold_q2";
  const uint64_t expected_total = kHeaderBytes + static_cast<uint64_t>(kLayers) * kExperts * kExpertBytes;

  auto try_mmap = [&]() -> bool {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != expected_total) {
      ::close(fd);
      return false;
    }
    void* m = ::mmap(nullptr, static_cast<size_t>(expected_total), PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      return false;
    }
    ColdQ2Header hdr{};
    std::memcpy(&hdr, m, sizeof(hdr));
    const uint64_t fp = compute_fitq_fingerprint(ff);
    if (std::memcmp(hdr.magic, "G4XCQ2\0\0", 8) != 0 ||
        hdr.version != 3 || hdr.n_layers != kLayers || hdr.n_experts != kExperts ||
        hdr.group_size != kGroupSize || hdr.fitq_file_size != ff.file_size() ||
        hdr.src_fingerprint != fp || hdr.total_bytes != expected_total) {
      ::munmap(m, static_cast<size_t>(expected_total));
      ::close(fd);
      return false;
    }
    ::madvise(m, static_cast<size_t>(expected_total), MADV_RANDOM);
    base_ = static_cast<uint8_t*>(m);
    file_size_ = expected_total;
    fd_ = fd;
    return true;
  };

  if (!rebuild && try_mmap()) {
    if (verbose) {
      std::printf("[g4x ColdQ2] Loaded Q2_LM (2.25 bpw) sidecar: %s (%.1f MiB, instant mmap)\n",
                  path.c_str(), file_size_ / (1024.0 * 1024.0));
    }
    return true;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const std::string tmp_path = path + ".tmp";
  const int out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (out_fd < 0) {
    if (err) *err = "cold_q2: failed to create " + tmp_path;
    return false;
  }
  if (::ftruncate(out_fd, static_cast<off_t>(expected_total)) != 0) {
    ::close(out_fd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "cold_q2: ftruncate failed";
    return false;
  }
  void* out_m = ::mmap(nullptr, static_cast<size_t>(expected_total), PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
  if (out_m == MAP_FAILED) {
    ::close(out_fd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "cold_q2: mmap RW failed";
    return false;
  }

  auto* dst_base = static_cast<uint8_t*>(out_m);
  ColdQ2Header hdr{};
  std::memcpy(hdr.magic, "G4XCQ2\0\0", 8);
  hdr.version = 3;
  hdr.n_layers = kLayers;
  hdr.n_experts = kExperts;
  hdr.group_size = kGroupSize;
  hdr.fitq_file_size = ff.file_size();
  hdr.total_bytes = expected_total;
  hdr.src_fingerprint = compute_fitq_fingerprint(ff);
  std::memcpy(dst_base, &hdr, sizeof(hdr));

  struct BuildCtx {
    const FitqFile* ff;
    uint8_t* dst;
    std::atomic<int> err_flag{0};
    double sig[16]{};
    double err[16]{};
    double dot[16]{};
    double rec[16]{};
  } ctx{&ff, dst_base};

  pool.parallel_for([](void* raw, int tid, int nth) {
    auto& c = *static_cast<BuildCtx*>(raw);
    const int total = kLayers * kExperts;
    double s_e = 0.0, e_e = 0.0, d_e = 0.0, r_e = 0.0;
    for (int idx = tid; idx < total; idx += nth) {
      if (c.err_flag.load(std::memory_order_relaxed)) break;
      const int l = idx / kExperts;
      const int e = idx % kExperts;
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".experts." + std::to_string(e);
      const TensorRecord* gu = c.ff->find(p + ".gate_up");
      const TensorRecord* dn = c.ff->find(p + ".down");
      if (!gu || !dn || gu->kind != StorageKind::Packed || dn->kind != StorageKind::Packed) {
        c.err_flag.store(1, std::memory_order_relaxed);
        break;
      }
      uint8_t* ep = c.dst + kHeaderBytes + static_cast<size_t>(idx) * kExpertBytes;
      const bool sample_stats = ((e & 7) == 0);  // Sample 1/8 of experts for fast exact SQNR estimate
      quantize_packed_matrix_q2(
          gu, *c.ff, kGuM, kGuK,
          ep, reinterpret_cast<uint16_t*>(ep + kGuQsBytes),
          sample_stats ? &s_e : nullptr, sample_stats ? &e_e : nullptr,
          sample_stats ? &d_e : nullptr, sample_stats ? &r_e : nullptr);
      quantize_packed_matrix_q2(
          dn, *c.ff, kDnM, kDnK,
          ep + kGuQsBytes + kGuScBytes,
          reinterpret_cast<uint16_t*>(ep + kGuQsBytes + kGuScBytes + kDnQsBytes),
          sample_stats ? &s_e : nullptr, sample_stats ? &e_e : nullptr,
          sample_stats ? &d_e : nullptr, sample_stats ? &r_e : nullptr);
    }
    if (tid < 16) {
      c.sig[tid] = s_e;
      c.err[tid] = e_e;
      c.dot[tid] = d_e;
      c.rec[tid] = r_e;
    }
  }, &ctx);

  if (ctx.err_flag.load() != 0) {
    ::munmap(out_m, static_cast<size_t>(expected_total));
    ::close(out_fd);
    ::unlink(tmp_path.c_str());
    if (err) *err = "cold_q2: missing packed expert record while building sidecar";
    return false;
  }

  ::msync(out_m, static_cast<size_t>(expected_total), MS_SYNC);
  ::munmap(out_m, static_cast<size_t>(expected_total));
  ::close(out_fd);
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    if (err) *err = "cold_q2: rename failed";
    return false;
  }

  double s_tot = 0, e_tot = 0, d_tot = 0, r_tot = 0;
  for (int i = 0; i < 16; ++i) {
    s_tot += ctx.sig[i]; e_tot += ctx.err[i]; d_tot += ctx.dot[i]; r_tot += ctx.rec[i];
  }
  const double sqnr = 10.0 * std::log10((s_tot + 1e-18) / (e_tot + 1e-18));
  const double cos_v = d_tot / (std::sqrt(s_tot * r_tot) + 1e-18);
  const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (!try_mmap()) {
    if (err) *err = "cold_q2: failed to mmap freshly built sidecar";
    return false;
  }
  if (verbose) {
    std::printf("[g4x ColdQ2] Built Q2_LM (2.25 bpw) sidecar in %.2fs: %.2f GiB | mean SQNR=%.2f dB cos=%.5f\n",
                build_s, file_size_ / (1024.0 * 1024.0 * 1024.0), sqnr, cos_v);
  }
  return true;
}

}  // namespace g4x
