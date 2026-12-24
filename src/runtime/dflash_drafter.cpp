#include "runtime/dflash_drafter.h"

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
#include <fstream>
#include <map>
#include <vector>

#include "g4x/fitq_format.h"
#include "g4x/kernels.h"
#include "gpu_ptx/dflash_kernels.h"
#include "loader/json_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x DFlash FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
  }
}

inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

inline float bf16_to_f32_h(uint16_t b) {
  float f = 0.0f;
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_f16_h(float x) {
  if (x > 65504.0f) x = 65504.0f;
  if (x < -65504.0f) x = -65504.0f;
  const __m128 v = _mm_set_ss(x);
  return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
}

inline float f16_to_f32_h(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline int clamp_q(int q, int lo, int hi) { return (q < lo) ? lo : ((q > hi) ? hi : q); }

// MSE-optimal mid-riser Q4_0_MR packer (exact bit-for-bit layout of g4x_q4_pack / launch_q4_mm_a8!)
double pack_bf16_q4_mr(const uint16_t* src_bf16, int M, int K, uint8_t* qs_out, uint16_t* sc_out) {
  static constexpr float kAlphas[7] = {0.70f, 0.76f, 0.82f, 0.87f, 0.92f, 0.96f, 1.00f};
  const int nblk = K >> 5;
  const int half_k = K >> 1;
  double sig2 = 0.0, err2 = 0.0;

  for (int r = 0; r < M; ++r) {
    const uint16_t* wrow = src_bf16 + static_cast<size_t>(r) * K;
    uint8_t* qrow = qs_out + static_cast<size_t>(r) * half_k;
    uint16_t* scrow = sc_out + static_cast<size_t>(r) * nblk;
    for (int b = 0; b < nblk; ++b) {
      float w[32];
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const float v = bf16_to_f32_h(wrow[b * 32 + i]);
        w[i] = v;
        sig2 += static_cast<double>(v) * v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
      }
      uint8_t* qb = qrow + b * 16;
      if (amax == 0.0f) {
        scrow[b] = 0u;
        std::memset(qb, 0, 16);
        continue;
      }
      const float base_d = amax / 15.0f;
      const uint16_t fb_h = f32_to_f16_h(base_d);
      const float fb_d = f16_to_f32_h(fb_h);
      float best_err = 1e38f;
      uint16_t best_h = fb_h;
      int best_q[32] = {};
      for (int ai = 0; ai < 7; ++ai) {
        const float dt = base_d * kAlphas[ai];
        if (dt <= 0.0f) continue;
        const float invt = 0.5f / dt;
        float swv = 0.0f, svv = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const int q = clamp_q(static_cast<int>(std::floor(w[i] * invt + 8.0f)), 0, 15);
          const float vq = static_cast<float>(2 * q - 15);
          swv += w[i] * vq;
          svv += vq * vq;
        }
        if (svv <= 0.0f) continue;
        float d_opt = std::fabs(swv / svv);
        if (!std::isfinite(d_opt) || d_opt <= 0.0f) d_opt = base_d;
        uint16_t dh = f32_to_f16_h(d_opt);
        float d_f16 = f16_to_f32_h(dh);
        if (d_f16 <= 0.0f) { dh = fb_h; d_f16 = fb_d; if (d_f16 <= 0.0f) continue; }
        const float inv2 = 0.5f / d_f16;
        int q2[32];
        float err = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const int q = clamp_q(static_cast<int>(std::floor(w[i] * inv2 + 8.0f)), 0, 15);
          q2[i] = q;
          const float diff = w[i] - d_f16 * static_cast<float>(2 * q - 15);
          err += diff * diff;
        }
        if (err < best_err) {
          best_err = err;
          best_h = dh;
          std::memcpy(best_q, q2, sizeof(best_q));
        }
      }
      scrow[b] = best_h;
      err2 += static_cast<double>(best_err);
      for (int j = 0; j < 16; ++j) {
        qb[j] = static_cast<uint8_t>(best_q[j] | (best_q[j + 16] << 4));
      }
    }
  }
  return (err2 > 0.0 && sig2 > 0.0) ? (10.0 * std::log10(sig2 / err2)) : 99.9;
}

struct SafetensorEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off0 = 0, off1 = 0;
};

struct DfSidecarHeader {
  char magic[8];  // "G4XDF1\0\0"
  uint32_t version;
  uint32_t n_entries;
  uint64_t src_bytes;
  uint64_t total_bytes;
};

struct DfSidecarEntry {
  char name[64];
  int32_t M;
  int32_t K;
  uint32_t kind;  // 0=F32, 1=Q4_0_MR
  uint32_t pad0;
  uint64_t off_a; // qs or f32
  uint64_t off_b; // sc (for Q4)
  float sqnr_db;
  uint32_t pad1;
};

struct PackSpec {
  std::string name;
  std::vector<std::string> src_names;  // 1 tensor or concatenated along M
  bool is_q4 = false;
  int M = 0, K = 0;
};

bool build_or_load_sidecar(const std::string& model_dir, bool rebuild,
                           std::vector<uint8_t>& blob_out,
                           std::vector<DfSidecarEntry>& entries_out,
                           std::string* err) {
  const std::string st_path = model_dir + "/model.safetensors";
  const std::string sc_path = model_dir + "/model.safetensors.g4x_q4";
  struct stat st_sb{};
  if (stat(st_path.c_str(), &st_sb) != 0) {
    if (err) *err = "dflash: cannot stat " + st_path;
    return false;
  }

  // Fast warm load from persistent sidecar if valid
  if (!rebuild) {
    struct stat sc_sb{};
    if (stat(sc_path.c_str(), &sc_sb) == 0 && sc_sb.st_size >= static_cast<off_t>(sizeof(DfSidecarHeader))) {
      std::ifstream f(sc_path, std::ios::binary);
      DfSidecarHeader hdr{};
      f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      if (f && std::memcmp(hdr.magic, "G4XDF1", 6) == 0 && hdr.version == 1 &&
          hdr.src_bytes == static_cast<uint64_t>(st_sb.st_size) &&
          hdr.total_bytes == static_cast<uint64_t>(sc_sb.st_size)) {
        entries_out.resize(hdr.n_entries);
        f.read(reinterpret_cast<char*>(entries_out.data()),
               static_cast<std::streamsize>(hdr.n_entries * sizeof(DfSidecarEntry)));
        const size_t data_off = static_cast<size_t>(f.tellg());
        blob_out.resize(static_cast<size_t>(hdr.total_bytes) - data_off);
        f.read(reinterpret_cast<char*>(blob_out.data()), static_cast<std::streamsize>(blob_out.size()));
        if (f) {
          for (auto& e : entries_out) {
            e.off_a -= data_off;
            if (e.kind == 1) e.off_b -= data_off;
          }
          std::printf("[g4x DFlash] Loaded Q4_0_MR sidecar: %s (%.1f MiB)\n",
                      sc_path.c_str(), hdr.total_bytes / (1024.0 * 1024.0));
          return true;
        }
      }
    }
  }

  // One-time build from model.safetensors
  const auto tb0 = std::chrono::steady_clock::now();
  const int fd = open(st_path.c_str(), O_RDONLY);
  if (fd < 0) { if (err) *err = "dflash: failed to open safetensors"; return false; }
  void* mp = mmap(nullptr, static_cast<size_t>(st_sb.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (mp == MAP_FAILED) { if (err) *err = "dflash: mmap failed"; return false; }
  const auto* base = static_cast<const uint8_t*>(mp);
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  const std::string hjson(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
  const uint8_t* data_base = base + 8 + hlen;

  json_min::Value root;
  std::string jerr;
  if (!json_min::Parser(hjson).parse(root, &jerr) || !root.is_object()) {
    munmap(mp, static_cast<size_t>(st_sb.st_size));
    if (err) *err = "dflash: safetensors JSON parse failed: " + jerr;
    return false;
  }
  std::map<std::string, SafetensorEntry> st_map;
  for (const auto& kv : root.obj_val) {
    if (kv.first == "__metadata__") continue;
    const auto* dt = kv.second.find("dtype");
    const auto* sh = kv.second.find("shape");
    const auto* of = kv.second.find("data_offsets");
    if (!dt || !sh || !of) continue;
    SafetensorEntry e;
    e.dtype = dt->str_val;
    for (const auto& d : sh->arr_val) e.shape.push_back(d.int_val);
    e.off0 = static_cast<uint64_t>(of->arr_val[0].int_val);
    e.off1 = static_cast<uint64_t>(of->arr_val[1].int_val);
    st_map[kv.first] = std::move(e);
  }

  std::vector<PackSpec> specs;
  specs.push_back({"fc", {"fc.weight"}, true, 2816, 16896});
  specs.push_back({"hidden_norm", {"hidden_norm.weight"}, false, 2816, 1});
  specs.push_back({"norm", {"norm.weight"}, false, 2816, 1});
  for (int l = 0; l < 5; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    specs.push_back({"L" + std::to_string(l) + ".attn_norm", {p + "input_layernorm.weight"}, false, 2816, 1});
    specs.push_back({"L" + std::to_string(l) + ".post_norm", {p + "post_attention_layernorm.weight"}, false, 2816, 1});
    specs.push_back({"L" + std::to_string(l) + ".q_norm", {p + "self_attn.q_norm.weight"}, false, 128, 1});
    specs.push_back({"L" + std::to_string(l) + ".k_norm", {p + "self_attn.k_norm.weight"}, false, 128, 1});
    specs.push_back({"L" + std::to_string(l) + ".qkv",
                     {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
                     true, 6144, 2816});
    specs.push_back({"L" + std::to_string(l) + ".o", {p + "self_attn.o_proj.weight"}, true, 2816, 4096});
    specs.push_back({"L" + std::to_string(l) + ".mlp_gu",
                     {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, true, 11264, 2816});
    specs.push_back({"L" + std::to_string(l) + ".mlp_dn", {p + "mlp.down_proj.weight"}, true, 2816, 5632});
  }

  entries_out.clear();
  blob_out.clear();
  size_t blob_bytes = 0;
  for (const auto& sp : specs) {
    if (sp.is_q4) {
      blob_bytes += align64(static_cast<size_t>(sp.M) * (sp.K >> 1));
      blob_bytes += align64(static_cast<size_t>(sp.M) * (sp.K >> 5) * 2);
    } else {
      blob_bytes += align64(static_cast<size_t>(sp.M) * 4);
    }
  }
  blob_out.assign(blob_bytes, 0);
  size_t cur = 0;
  const size_t data_base_file = sizeof(DfSidecarHeader) + specs.size() * sizeof(DfSidecarEntry);

  double fc_sqnr = 0.0, l_sqnr_min = 999.0;
  for (const auto& sp : specs) {
    DfSidecarEntry en{};
    std::snprintf(en.name, sizeof(en.name), "%s", sp.name.c_str());
    en.M = sp.M; en.K = sp.K;
    if (sp.is_q4) {
      en.kind = 1;
      const size_t qs_nb = static_cast<size_t>(sp.M) * (sp.K >> 1);
      const size_t sc_nb = static_cast<size_t>(sp.M) * (sp.K >> 5) * 2;
      en.off_a = cur;
      uint8_t* qs_dst = blob_out.data() + cur;
      cur += align64(qs_nb);
      en.off_b = cur;
      uint16_t* sc_dst = reinterpret_cast<uint16_t*>(blob_out.data() + cur);
      cur += align64(sc_nb);

      int row_off = 0;
      double sqnr_sum = 0.0;
      for (const auto& sn : sp.src_names) {
        auto it = st_map.find(sn);
        if (it == st_map.end() || it->second.dtype != "BF16") {
          munmap(mp, static_cast<size_t>(st_sb.st_size));
          if (err) *err = "dflash: missing/non-BF16 tensor " + sn;
          return false;
        }
        const int rm = static_cast<int>(it->second.shape[0]);
        const int rk = static_cast<int>(it->second.shape[1]);
        if (rk != sp.K) {
          munmap(mp, static_cast<size_t>(st_sb.st_size));
          if (err) *err = "dflash: K mismatch on " + sn;
          return false;
        }
        const auto* bf = reinterpret_cast<const uint16_t*>(data_base + it->second.off0);
        sqnr_sum += pack_bf16_q4_mr(bf, rm, rk,
                                    qs_dst + static_cast<size_t>(row_off) * (sp.K >> 1),
                                    sc_dst + static_cast<size_t>(row_off) * (sp.K >> 5));
        row_off += rm;
      }
      en.sqnr_db = static_cast<float>(sqnr_sum / static_cast<double>(sp.src_names.size()));
      if (sp.name == "fc") fc_sqnr = en.sqnr_db;
      else if (en.sqnr_db < l_sqnr_min) l_sqnr_min = en.sqnr_db;
    } else {
      en.kind = 0;
      auto it = st_map.find(sp.src_names[0]);
      if (it == st_map.end() || it->second.dtype != "BF16") {
        munmap(mp, static_cast<size_t>(st_sb.st_size));
        if (err) *err = "dflash: missing norm " + sp.src_names[0];
        return false;
      }
      en.off_a = cur;
      auto* dst = reinterpret_cast<float*>(blob_out.data() + cur);
      const auto* bf = reinterpret_cast<const uint16_t*>(data_base + it->second.off0);
      for (int i = 0; i < sp.M; ++i) dst[i] = bf16_to_f32_h(bf[i]);
      cur += align64(static_cast<size_t>(sp.M) * 4);
      en.sqnr_db = 99.9f;
    }
    entries_out.push_back(en);
  }
  munmap(mp, static_cast<size_t>(st_sb.st_size));

  // Persist sidecar atomically
  const std::string tmp_path = sc_path + ".tmp";
  {
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    DfSidecarHeader hdr{};
    std::memcpy(hdr.magic, "G4XDF1", 6);
    hdr.version = 1;
    hdr.n_entries = static_cast<uint32_t>(entries_out.size());
    hdr.src_bytes = static_cast<uint64_t>(st_sb.st_size);
    hdr.total_bytes = data_base_file + blob_out.size();
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<DfSidecarEntry> file_entries = entries_out;
    for (auto& e : file_entries) {
      e.off_a += data_base_file;
      if (e.kind == 1) e.off_b += data_base_file;
    }
    f.write(reinterpret_cast<const char*>(file_entries.data()),
            static_cast<std::streamsize>(file_entries.size() * sizeof(DfSidecarEntry)));
    f.write(reinterpret_cast<const char*>(blob_out.data()), static_cast<std::streamsize>(blob_out.size()));
    f.flush();
  }
  rename(tmp_path.c_str(), sc_path.c_str());

  const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
  std::printf("[g4x DFlash] Built Q4_0_MR sidecar in %.2fs: %.1f MiB | fc SQNR=%.2f dB | min layer SQNR=%.2f dB\n",
              build_s, (data_base_file + blob_out.size()) / (1024.0 * 1024.0), fc_sqnr, l_sqnr_min);
  return true;
}

}  // namespace

void DFlashDrafter::unload() {
  if (d_w_slab_) { cudaFree(d_w_slab_); d_w_slab_ = nullptr; }
  if (d_kv_slab_) { cudaFree(d_kv_slab_); d_kv_slab_ = nullptr; }
  if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
  if (h_toks_) { cudaFreeHost(h_toks_); h_toks_ = nullptr; }
  if (h_emb_tmp_) { cudaFreeHost(h_emb_tmp_); h_emb_tmp_ = nullptr; }
  loaded_ = false;
  vram_bytes_ = 0;
  kv_len_ = 0;
}

int DFlashDrafter::vram_reserve_mib(int max_ctx) {
  // Four fixed SWA rings and one full-context layer, with FP16 scales.
  const size_t cap = static_cast<size_t>(std::max(2048, max_ctx));
  auto kv_bytes = [](size_t n) {
    return 2 * (align64(n * kKvDim) + align64(n * kNumKv * sizeof(__half)));
  };
  const size_t kv = 4 * kv_bytes(kSwaKvCap) + kv_bytes(cap);
  return 320 + static_cast<int>((kv + (1ULL << 20) - 1) >> 20);
}

bool DFlashDrafter::load(const std::string& model_dir, int max_ctx, bool rebuild_q4, std::string* err) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();
  max_ctx_ = std::max(2048, max_ctx);

  // Parse config.json for target_layer_ids
  std::ifstream cf(model_dir + "/config.json");
  if (!cf) {
    if (err) *err = "dflash: cannot open config.json";
    return false;
  }
  const std::string cs((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
  json_min::Value cv;
  if (!json_min::parse(cs, cv, err)) return false;
  const auto* dc = cv.find("dflash_config");
  const auto* tl = dc ? dc->find("target_layer_ids") : nullptr;
  if (!tl || !tl->is_array() || tl->arr_val.size() != 6) {
    if (err) *err = "dflash: expected exactly 6 target_layer_ids";
    return false;
  }
  target_layer_ids_.clear();
  bool seen[spec::kNumLayers] = {};
  for (const auto& id : tl->arr_val) {
    if (!id.is_int() || id.int_val < 0 || id.int_val >= spec::kNumLayers || seen[id.int_val]) {
      if (err) *err = "dflash: invalid or duplicate target layer";
      return false;
    }
    seen[id.int_val] = true;
    target_layer_ids_.push_back(static_cast<int>(id.int_val));
  }

  std::vector<uint8_t> blob;
  std::vector<DfSidecarEntry> entries;
  if (!build_or_load_sidecar(model_dir, rebuild_q4, blob, entries, err)) return false;

  cuda_chk(cudaMalloc(&d_w_slab_, blob.size()), "dflash w_slab alloc");
  cuda_chk(cudaMemcpy(d_w_slab_, blob.data(), blob.size(), cudaMemcpyHostToDevice), "dflash w_slab H2D");
  auto* wbase = static_cast<uint8_t*>(d_w_slab_);

  auto find_e = [&](const std::string& name) -> const DfSidecarEntry& {
    for (const auto& e : entries) if (name == e.name) return e;
    std::fprintf(stderr, "[g4x DFlash FATAL] missing entry %s\n", name.c_str());
    std::abort();
  };
  auto bind_q4 = [&](const std::string& name) -> DevQ4 {
    const auto& e = find_e(name);
    return {wbase + e.off_a, reinterpret_cast<uint16_t*>(wbase + e.off_b), e.M, e.K};
  };
  auto bind_f32 = [&](const std::string& name) -> float* {
    return reinterpret_cast<float*>(wbase + find_e(name).off_a);
  };

  fc_ = bind_q4("fc");
  d_hidden_norm_ = bind_f32("hidden_norm");
  d_out_norm_ = bind_f32("norm");
  for (int l = 0; l < kNumLayers; ++l) {
    Layer& lw = layers_[l];
    const std::string p = "L" + std::to_string(l) + ".";
    lw.is_causal = (l < 4);
    lw.window = (l < 4) ? kSwaWindow : 0;
    lw.kv_cap = (l < 4) ? kSwaKvCap : max_ctx_;
    lw.d_attn_norm = bind_f32(p + "attn_norm");
    lw.d_post_attn_norm = bind_f32(p + "post_norm");
    lw.d_q_norm = bind_f32(p + "q_norm");
    lw.d_k_norm = bind_f32(p + "k_norm");
    lw.qkv = bind_q4(p + "qkv");
    lw.o_proj = bind_q4(p + "o");
    lw.mlp_gu = bind_q4(p + "mlp_gu");
    lw.mlp_down = bind_q4(p + "mlp_dn");
  }

  // Single contiguous INT8 KV cache slab (~50.5 MiB @ 16K ctx)
  size_t kv_bytes = 0;
  for (int l = 0; l < kNumLayers; ++l) {
    const size_t cap = static_cast<size_t>(layers_[l].kv_cap);
    kv_bytes += 2 * align64(cap * kNumKv * kHd);
    kv_bytes += 2 * align64(cap * kNumKv * sizeof(__half));
  }
  cuda_chk(cudaMalloc(&d_kv_slab_, kv_bytes), "dflash kv_slab alloc");
  auto* kbase = static_cast<uint8_t*>(d_kv_slab_);
  size_t ko = 0;
  for (int l = 0; l < kNumLayers; ++l) {
    Layer& lw = layers_[l];
    const size_t cap = static_cast<size_t>(lw.kv_cap);
    lw.d_k_i8 = reinterpret_cast<int8_t*>(kbase + ko); ko += align64(cap * kNumKv * kHd);
    lw.d_v_i8 = reinterpret_cast<int8_t*>(kbase + ko); ko += align64(cap * kNumKv * kHd);
    lw.d_k_sc = reinterpret_cast<__half*>(kbase + ko); ko += align64(cap * kNumKv * sizeof(__half));
    lw.d_v_sc = reinterpret_cast<__half*>(kbase + ko); ko += align64(cap * kNumKv * sizeof(__half));
  }

  // Scratch slab (~14 MiB total)
  size_t so = 0;
  auto take = [&](size_t nb) -> size_t { const size_t o = so; so += align64(nb); return o; };
  const size_t o_tap = take(static_cast<size_t>(kInjectMicro) * 6 * kDim * 4);
  const size_t o_ch  = take(static_cast<size_t>(kInjectMicro) * kDim * 4);
  const size_t o_ckv = take(static_cast<size_t>(kInjectMicro) * 2 * kKvDim * 4);
  const size_t o_h   = take(kBlockSize * kDim * 4);
  const size_t o_qkv = take(kBlockSize * (kQDim + 2 * kKvDim) * 4);
  const size_t o_q   = take(kBlockSize * kQDim * 4);
  const size_t o_kn  = take(kBlockSize * kKvDim * 4);
  const size_t o_vn  = take(kBlockSize * kKvDim * 4);
  const size_t o_att = take(kBlockSize * kQDim * 4);
  const size_t o_tmp = take(kBlockSize * kDim * 4);
  const size_t o_gu  = take(kBlockSize * 2 * kFfn * 4);
  const size_t o_oh  = take(kBlockSize * kDim * 4);
  const size_t o_xi8 = take(static_cast<size_t>(kInjectMicro) * 6 * kDim);
  const size_t o_xsc = take(static_cast<size_t>(kInjectMicro) * 4);
  const size_t o_tk  = take(kBlockSize * 4);
  cuda_chk(cudaMalloc(&d_scratch_, so), "dflash scratch alloc");
  auto* sb = static_cast<uint8_t*>(d_scratch_);
  d_tap_tmp_ = reinterpret_cast<float*>(sb + o_tap);
  d_ctx_h_   = reinterpret_cast<float*>(sb + o_ch);
  d_ctx_kv_  = reinterpret_cast<float*>(sb + o_ckv);
  d_h_       = reinterpret_cast<float*>(sb + o_h);
  d_qkv_     = reinterpret_cast<float*>(sb + o_qkv);
  d_q_       = reinterpret_cast<float*>(sb + o_q);
  d_k_noise_ = reinterpret_cast<float*>(sb + o_kn);
  d_v_noise_ = reinterpret_cast<float*>(sb + o_vn);
  d_att_     = reinterpret_cast<float*>(sb + o_att);
  d_tmp_     = reinterpret_cast<float*>(sb + o_tmp);
  d_gu_      = reinterpret_cast<float*>(sb + o_gu);
  d_out_h_   = reinterpret_cast<float*>(sb + o_oh);
  d_xi8_     = reinterpret_cast<int8_t*>(sb + o_xi8);
  d_xsc_     = reinterpret_cast<float*>(sb + o_xsc);
  d_toks_    = reinterpret_cast<int32_t*>(sb + o_tk);

  cuda_chk(cudaMallocHost(&h_toks_, kBlockSize * 4), "dflash pin h_toks");
  cuda_chk(cudaMallocHost(&h_emb_tmp_, kBlockSize * kDim * 4), "dflash pin h_emb_tmp");

  vram_bytes_ = blob.size() + kv_bytes + so;
  load_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  kv_len_ = 0;
  loaded_ = true;
  std::printf("[g4x] DFlash Drafter loaded in %.2fs | vram=%.1f MiB (w=%.1f kv=%.1f scr=%.1f) | block=%d | layers={%d,%d,%d,%d,%d,%d}\n",
              load_sec_, vram_bytes_ / (1024.0 * 1024.0),
              blob.size() / (1024.0 * 1024.0), kv_bytes / (1024.0 * 1024.0), so / (1024.0 * 1024.0),
              kBlockSize,
              target_layer_ids_.size() > 0 ? target_layer_ids_[0] : -1,
              target_layer_ids_.size() > 1 ? target_layer_ids_[1] : -1,
              target_layer_ids_.size() > 2 ? target_layer_ids_[2] : -1,
              target_layer_ids_.size() > 3 ? target_layer_ids_[3] : -1,
              target_layer_ids_.size() > 4 ? target_layer_ids_[4] : -1,
              target_layer_ids_.size() > 5 ? target_layer_ids_[5] : -1);
  return true;
}

void DFlashDrafter::reset_kv() {
  kv_len_ = 0;
}

void DFlashDrafter::run_inject_tap(const float* d_tap_rows, int n_rows, int pos0, cudaStream_t s) {
  for (int off = 0; off < n_rows; off += kInjectMicro) {
    const int R = std::min(kInjectMicro, n_rows - off);
    const float* tap_ptr = d_tap_rows + static_cast<size_t>(off) * (6 * kDim);
    // 1. fc(cat_taps[R, 16896]) -> d_ctx_h_[R, 2816] -> hidden_norm -> quant
    dflash::launch_quant_a8(tap_ptr, R, 6 * kDim, d_xi8_, d_xsc_, s);
    gpu::launch_q4_mm_a8(fc_.qs, fc_.sc, fc_.M, fc_.K, R, d_xi8_, d_xsc_, d_ctx_h_, s);
    dflash::launch_rms_norm_quant_a8(d_ctx_h_, d_hidden_norm_, R, kDim, kEps, d_xi8_, d_xsc_, s);

    // 2. Inject K/V directly from K/V slice of concatenated qkv ([Q(4096); K(1024); V(1024)])
    for (int l = 0; l < kNumLayers; ++l) {
      const Layer& lw = layers_[l];
      const uint8_t* kv_qs = lw.qkv.qs + static_cast<size_t>(kQDim) * (kDim >> 1);
      const uint16_t* kv_sc = lw.qkv.sc + static_cast<size_t>(kQDim) * (kDim >> 5);
      gpu::launch_q4_mm_a8(kv_qs, kv_sc, 2 * kKvDim, kDim, R, d_xi8_, d_xsc_, d_ctx_kv_, s);
      dflash::launch_k_norm_rope_kv_inject_i8(
          d_ctx_kv_, d_ctx_kv_ + kKvDim, 2 * kKvDim, lw.d_k_norm, R, kNumKv, kHd, kEps,
          pos0 + off, lw.kv_cap, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, s);
    }
  }
  kv_len_ = std::max(kv_len_, pos0 + n_rows);
}

void DFlashDrafter::inject_from_device(const Gemma4Engine& target, const float* d_tap_rows, int n_rows, int pos0) {
  if (!loaded_ || !d_tap_rows || n_rows <= 0) return;
  run_inject_tap(d_tap_rows, n_rows, pos0, target.main_stream());
}

void DFlashDrafter::inject_from_host(const Gemma4Engine& target, const float* h_tap_rows, int n_rows, int pos0) {
  if (!loaded_ || !h_tap_rows || n_rows <= 0) return;
  cudaStream_t s = target.main_stream();
  for (int off = 0; off < n_rows; off += kInjectMicro) {
    const int R = std::min(kInjectMicro, n_rows - off);
    const size_t bytes = static_cast<size_t>(R) * 6 * kDim * sizeof(float);
    cuda_chk(cudaMemcpyAsync(d_tap_tmp_, h_tap_rows + static_cast<size_t>(off) * 6 * kDim,
                             bytes, cudaMemcpyHostToDevice, s), "dflash H2D prefill tap");
    run_inject_tap(d_tap_tmp_, R, pos0 + off, s);
  }
}

void DFlashDrafter::run_noise_backbone(const Gemma4Engine& target, int32_t anchor, int pos0, int K, cudaStream_t s) {
  const float emb_scale = std::sqrt(static_cast<float>(kDim));
  h_toks_[0] = anchor;
  for (int i = 1; i < K; ++i) h_toks_[i] = kMaskTokenId;

  if (target.emb_u8_dev() && target.emb_scale_dev()) {
    cuda_chk(cudaMemcpyAsync(d_toks_, h_toks_, static_cast<size_t>(K) * 4, cudaMemcpyHostToDevice, s), "dflash H2D toks");
    dflash::launch_embed_block_i8(target.emb_u8_dev(), target.emb_scale_dev(), d_toks_, K, kDim, emb_scale, d_h_, s);
  } else {
    for (int i = 0; i < K; ++i) {
      float* dst = h_emb_tmp_ + static_cast<size_t>(i) * kDim;
      int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), h_toks_[i], kDim, dst);
      for (int c = 0; c < kDim; ++c) dst[c] *= emb_scale;
    }
    cuda_chk(cudaMemcpyAsync(d_h_, h_emb_tmp_, static_cast<size_t>(K) * kDim * 4, cudaMemcpyHostToDevice, s), "dflash H2D emb");
  }

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHd));
  for (int l = 0; l < kNumLayers; ++l) {
    const Layer& lw = layers_[l];
    // 1. Attention
    dflash::launch_rms_norm_quant_a8(d_h_, lw.d_attn_norm, K, kDim, kEps, d_xi8_, d_xsc_, s);
    gpu::launch_q4_mm_a8(lw.qkv.qs, lw.qkv.sc, lw.qkv.M, lw.qkv.K, K, d_xi8_, d_xsc_, d_qkv_, s);
    dflash::launch_qk_norm_rope_noise(d_qkv_, lw.qkv.M, lw.d_q_norm, lw.d_k_norm,
                                      K, kNumQ, kNumKv, kHd, kEps, pos0, d_q_, d_k_noise_, d_v_noise_, s);
    dflash::launch_dflash_attn_i8(d_q_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc,
                                  d_k_noise_, d_v_noise_, K, pos0, lw.kv_cap, lw.window, lw.is_causal,
                                  kNumQ, kNumKv, kHd, attn_scale, d_att_, s);
    dflash::launch_quant_a8(d_att_, K, kQDim, d_xi8_, d_xsc_, s);
    gpu::launch_q4_mm_a8(lw.o_proj.qs, lw.o_proj.sc, lw.o_proj.M, lw.o_proj.K, K, d_xi8_, d_xsc_, d_tmp_, s);
    dflash::launch_res_add(d_h_, d_tmp_, K * kDim, s);

    // 2. SwiGLU MLP
    dflash::launch_rms_norm_quant_a8(d_h_, lw.d_post_attn_norm, K, kDim, kEps, d_xi8_, d_xsc_, s);
    gpu::launch_q4_mm_a8(lw.mlp_gu.qs, lw.mlp_gu.sc, lw.mlp_gu.M, lw.mlp_gu.K, K, d_xi8_, d_xsc_, d_gu_, s);
    dflash::launch_silu_mul_quant_a8(d_gu_, K, kFfn, d_xi8_, d_xsc_, s);
    gpu::launch_q4_mm_a8(lw.mlp_down.qs, lw.mlp_down.sc, lw.mlp_down.M, lw.mlp_down.K, K, d_xi8_, d_xsc_, d_tmp_, s);
    dflash::launch_res_add(d_h_, d_tmp_, K * kDim, s);
  }

  // Final RMSNorm ONLY on noise rows 1..K-1 (K-1 rows -> draft tokens!)
  dflash::launch_rms_norm_f32(d_h_ + kDim, d_out_norm_, K - 1, kDim, kEps, d_out_h_, s);
}

int DFlashDrafter::draft_tokens(const Gemma4Engine& target, int32_t anchor, int pos0, int block_size,
                                std::vector<int32_t>& out_tokens, double* draft_ms_out) {
  out_tokens.clear();
  const int K = std::clamp(block_size, 2, kBlockSize);
  if (!loaded_ || K <= 1) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  run_noise_backbone(target, anchor, pos0, K, s);
  out_tokens.resize(static_cast<size_t>(K - 1));
  target.run_lm_head_batch_argmax(d_out_h_, K - 1, out_tokens.data());
  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return K - 1;
}

int DFlashDrafter::draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, int pos0, int block_size,
                                           const SamplingParams& sp, uint64_t& rng_state,
                                           const std::vector<int32_t>& history,
                                           int32_t eos_id, int32_t turn_end_id,
                                           std::vector<int32_t>& out_tokens,
                                           std::vector<SparseDist>& out_q_dists,
                                           double* draft_ms_out) {
  out_tokens.clear();
  out_q_dists.clear();
  const int K = std::clamp(block_size, 2, kBlockSize);
  if (!loaded_ || K <= 1) return 0;
  float* h_logits_buf = target.h_batch_logits_buf();
  if (!h_logits_buf) return 0;

  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  run_noise_backbone(target, anchor, pos0, K, s);
  target.run_lm_head_batch_logits(d_out_h_, K - 1, h_logits_buf, spec::kFinalLogitSoftcap);

  std::vector<int32_t> hist_tail;
  if (sp.repeat_last_n > 0 && !history.empty()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t start = (history.size() > keep_n) ? (history.size() - keep_n) : 0;
    hist_tail.assign(history.begin() + static_cast<ptrdiff_t>(start), history.end());
  }
  hist_tail.reserve(hist_tail.size() + static_cast<size_t>(K));

  for (int i = 0; i < K - 1; ++i) {
    SparseDist q_dist;
    build_sparse_dist(h_logits_buf + static_cast<size_t>(i) * spec::kVocabSize,
                      spec::kVocabSize, sp, hist_tail.data(), hist_tail.size(), q_dist);
    if (q_dist.items.empty()) break;
    const int32_t sampled = sample_from_dist(q_dist, rng_state);
    out_tokens.push_back(sampled);
    out_q_dists.push_back(std::move(q_dist));
    hist_tail.push_back(sampled);
    if (sampled == eos_id || sampled == turn_end_id) break;
  }
  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

}  // namespace g4x
