#include "runtime/eagle3_drafter.h"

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

#include "gpu_ptx/eagle3_kernels.h"
#include "gpu_ptx/mtp_kernels.h"
#include "loader/json_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x EAGLE3 FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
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

// Symmetric GGML Q4_0 packer (q in 0..15 representing q - 8, lo nibbles 0..15, hi nibbles 16..31).
double pack_bf16_q4_0(const uint16_t* src_bf16, int M, int K, uint8_t* qs_out, uint16_t* sc_out) {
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
        std::memset(qb, 0x88, 16);
        continue;
      }
      const float d0 = amax / 7.0f;
      const uint16_t dh = f32_to_f16_h(d0);
      const float d = f16_to_f32_h(dh);
      if (d <= 0.0f) {
        scrow[b] = 0u;
        std::memset(qb, 0x88, 16);
        continue;
      }
      const float inv = 1.0f / d;
      int q[32];
      for (int i = 0; i < 32; ++i) {
        int qi = static_cast<int>(std::lrintf(w[i] * inv)) + 8;
        if (qi < 0) qi = 0;
        else if (qi > 15) qi = 15;
        q[i] = qi;
        const float diff = w[i] - d * static_cast<float>(qi - 8);
        err2 += static_cast<double>(diff) * diff;
      }
      scrow[b] = dh;
      for (int j = 0; j < 16; ++j) {
        qb[j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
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

struct E3SidecarHeader {
  char magic[8];  // "G4XE31\0\0"
  uint32_t version;
  uint32_t n_entries;
  uint64_t src_bytes;
  uint64_t total_bytes;
};

struct E3SidecarEntry {
  char name[64];
  int32_t M;
  int32_t K;
  uint32_t kind;  // 0=F32, 1=Q4_0, 2=I32
  uint32_t pad0;
  uint64_t off_a;
  uint64_t off_b;
  float sqnr_db;
  uint32_t pad1;
};

bool parse_safetensors_hdr(const char* path, std::map<std::string, SafetensorEntry>& out,
                           uint64_t* data_base_out, uint64_t* file_sz_out, std::string* err) {
  struct stat st {};
  if (::stat(path, &st) != 0) {
    if (err) *err = std::string("eagle3: cannot stat ") + path;
    return false;
  }
  *file_sz_out = static_cast<uint64_t>(st.st_size);
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = std::string("eagle3: cannot open ") + path;
    return false;
  }
  uint64_t hdr_len = 0;
  if (!in.read(reinterpret_cast<char*>(&hdr_len), 8) || hdr_len == 0 || hdr_len > (64ULL << 20)) {
    if (err) *err = "eagle3: invalid safetensors header length";
    return false;
  }
  std::string hstr(static_cast<size_t>(hdr_len), '\0');
  if (!in.read(hstr.data(), static_cast<std::streamsize>(hdr_len))) {
    if (err) *err = "eagle3: truncated safetensors header";
    return false;
  }
  json_min::Value root;
  if (!json_min::parse(hstr, root, err) || !root.is_object()) return false;
  out.clear();
  for (const auto& [k, v] : root.obj_val) {
    if (k == "__metadata__" || !v.is_object()) continue;
    SafetensorEntry e;
    if (const auto* dt = v.find("dtype"); dt && dt->is_string()) e.dtype = dt->str_val;
    if (const auto* sh = v.find("shape"); sh && sh->is_array()) {
      for (const auto& sv : sh->arr_val) e.shape.push_back(sv.int_val);
    }
    if (const auto* od = v.find("data_offsets"); od && od->is_array() && od->arr_val.size() == 2) {
      e.off0 = static_cast<uint64_t>(od->arr_val[0].int_val);
      e.off1 = static_cast<uint64_t>(od->arr_val[1].int_val);
    }
    out[k] = std::move(e);
  }
  *data_base_out = 8ULL + hdr_len;
  return true;
}

}  // namespace

void Eagle3Drafter::unload() {
  if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
  if (d_k_i8_) { cudaFree(d_k_i8_); d_k_i8_ = nullptr; }
  if (d_k_sc_) { cudaFree(d_k_sc_); d_k_sc_ = nullptr; }
  if (d_v_i8_) { cudaFree(d_v_i8_); d_v_i8_ = nullptr; }
  if (d_v_sc_) { cudaFree(d_v_sc_); d_v_sc_ = nullptr; }
  if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
  if (h_tok_out_) { cudaFreeHost(h_tok_out_); h_tok_out_ = nullptr; }
  if (h_prob_out_) { cudaFreeHost(h_prob_out_); h_prob_out_ = nullptr; }
  if (h_toks_in_) { cudaFreeHost(h_toks_in_); h_toks_in_ = nullptr; }
  if (h_rep_ids_) { cudaFreeHost(h_rep_ids_); h_rep_ids_ = nullptr; }
  if (h_stoch_pkt_) { cudaFreeHost(h_stoch_pkt_); h_stoch_pkt_ = nullptr; }
  h_d2t_vocab_.clear();
  vocab_to_draft_.clear();
  h_prefill_carry_.clear();
  target_layer_ids_.clear();
  has_pending_h_ = false;
  prefill_carry_valid_ = false;
  loaded_ = false;
  vram_bytes_ = 0;
}

void Eagle3Drafter::reset_kv() {
  has_pending_h_ = false;
  prefill_carry_valid_ = false;
  kv_max_written_ = 0;
  stoch_acc_ema_ = 0.45f;
}

bool Eagle3Drafter::load(const std::string& model_dir, int max_ctx, bool rebuild_q4,
                         std::string* err) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  // 1. Parse config.json
  const std::string cfg_path = model_dir + "/config.json";
  std::ifstream cf(cfg_path, std::ios::binary);
  if (!cf) {
    if (err) *err = "eagle3: cannot open " + cfg_path;
    return false;
  }
  const std::string cstr((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
  json_min::Value cj;
  if (!json_min::parse(cstr, cj, err) || !cj.is_object()) return false;

  if (const auto* dv = cj.find("draft_vocab_size"); dv && dv->is_number()) draft_vocab_ = static_cast<int>(dv->int_val);
  target_layer_ids_.clear();
  const auto* al = cj.find("eagle_aux_hidden_state_layer_ids");
  if (!al || !al->is_array() || al->arr_val.size() != 3) {
    if (err) *err = "eagle3: expected exactly 3 aux hidden state layers";
    return false;
  }
  // vLLM indexes after-layer states from one (zero denotes embeddings).
  bool seen[spec::kNumLayers] = {};
  for (const auto& lv : al->arr_val) {
    if (!lv.is_int() || lv.int_val < 1 || lv.int_val > spec::kNumLayers || seen[lv.int_val - 1]) {
      if (err) *err = "eagle3: invalid or duplicate target layer";
      return false;
    }
    const int lid = static_cast<int>(lv.int_val) - 1;
    seen[lid] = true;
    target_layer_ids_.push_back(lid);
  }
  n_taps_ = static_cast<int>(target_layer_ids_.size());
  if (const auto* tc = cj.find("transformer_layer_config"); tc && tc->is_object()) {
    if (const auto* re = tc->find("rms_norm_eps"); re && re->is_number()) rms_eps_ = static_cast<float>(re->as_double());
    if (const auto* rp = tc->find("rope_parameters"); rp && rp->is_object()) {
      if (const auto* rt = rp->find("rope_theta"); rt && rt->is_number()) rope_theta_ = static_cast<float>(rt->as_double());
    }
  }

  // 2. Build or reload persistent Q4_0 sidecar
  const std::string st_path = model_dir + "/model.safetensors";
  const std::string sc_path = model_dir + "/model.safetensors.g4x_e3q4";
  struct stat st_src {};
  if (::stat(st_path.c_str(), &st_src) != 0) {
    if (err) *err = "eagle3: missing " + st_path;
    return false;
  }
  const uint64_t src_bytes = static_cast<uint64_t>(st_src.st_size);

  bool need_build = rebuild_q4;
  if (!need_build) {
    struct stat st_sc {};
    if (::stat(sc_path.c_str(), &st_sc) != 0) {
      need_build = true;
    } else {
      std::ifstream sf(sc_path, std::ios::binary);
      E3SidecarHeader hdr{};
      if (!sf.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) ||
          std::memcmp(hdr.magic, "G4XE31\0\0", 8) != 0 ||
          hdr.version != 1 || hdr.src_bytes != src_bytes ||
          hdr.total_bytes != static_cast<uint64_t>(st_sc.st_size)) {
        need_build = true;
      }
    }
  }

  struct Spec { std::string name; int M, K; uint32_t kind; };
  const std::vector<Spec> specs = {
      {"fc.weight",                                kDim,        n_taps_ * kDim, 1},
      {"layers.0.self_attn.q_proj.weight",         kQDim,       2 * kDim,       1},
      {"layers.0.self_attn.k_proj.weight",         kKvDim,      2 * kDim,       1},
      {"layers.0.self_attn.v_proj.weight",         kKvDim,      2 * kDim,       1},
      {"layers.0.self_attn.o_proj.weight",         kDim,        kQDim,          1},
      {"layers.0.mlp.gate_proj.weight",            kInter,      kDim,           1},
      {"layers.0.mlp.up_proj.weight",              kInter,      kDim,           1},
      {"layers.0.mlp.down_proj.weight",            kDim,        kInter,         1},
      {"lm_head.weight",                           draft_vocab_, kDim,          1},
      {"layers.0.input_layernorm.weight",          kDim,        1,              0},
      {"layers.0.hidden_norm.weight",              kDim,        1,              0},
      {"layers.0.post_attention_layernorm.weight", kDim,        1,              0},
      {"norm.weight",                              kDim,        1,              0},
      {"d2t",                                      draft_vocab_, 1,             2},
  };

  if (need_build) {
    std::fprintf(stderr, "[g4x EAGLE3] Building persistent Q4_0 sidecar: %s ...\n", sc_path.c_str());
    std::map<std::string, SafetensorEntry> entries;
    uint64_t data_base = 0, file_sz = 0;
    if (!parse_safetensors_hdr(st_path.c_str(), entries, &data_base, &file_sz, err)) return false;
    const int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "eagle3: open safetensors failed"; return false; }
    void* mp = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mp == MAP_FAILED) { if (err) *err = "eagle3: mmap safetensors failed"; return false; }
    const uint8_t* base = static_cast<const uint8_t*>(mp);

    std::vector<E3SidecarEntry> idx(specs.size());
    size_t cur = align64(sizeof(E3SidecarHeader) + specs.size() * sizeof(E3SidecarEntry));
    std::vector<uint8_t> blob;
    blob.resize(cur, 0);

    for (size_t i = 0; i < specs.size(); ++i) {
      const auto& sp = specs[i];
      auto it = entries.find(sp.name);
      if (it == entries.end()) {
        ::munmap(mp, file_sz);
        if (err) *err = "eagle3: missing tensor " + sp.name;
        return false;
      }
      const auto& te = it->second;
      E3SidecarEntry& se = idx[i];
      std::memset(&se, 0, sizeof(se));
      std::strncpy(se.name, sp.name.c_str(), 63);
      se.M = sp.M; se.K = sp.K; se.kind = sp.kind;
      se.off_a = cur;
      const uint8_t* src = base + data_base + te.off0;
      if (sp.kind == 1) {
        const size_t qb = static_cast<size_t>(sp.M) * (sp.K / 2);
        const size_t sb = static_cast<size_t>(sp.M) * (sp.K / 32) * sizeof(uint16_t);
        const size_t aq = align64(qb), as = align64(sb);
        se.off_b = cur + aq;
        blob.resize(cur + aq + as, 0);
        se.sqnr_db = static_cast<float>(pack_bf16_q4_0(
            reinterpret_cast<const uint16_t*>(src), sp.M, sp.K,
            blob.data() + se.off_a, reinterpret_cast<uint16_t*>(blob.data() + se.off_b)));
        cur += aq + as;
      } else if (sp.kind == 0) {
        const size_t nb = static_cast<size_t>(sp.M) * sizeof(float);
        const size_t an = align64(nb);
        blob.resize(cur + an, 0);
        float* dst = reinterpret_cast<float*>(blob.data() + se.off_a);
        const uint16_t* sbf = reinterpret_cast<const uint16_t*>(src);
        for (int k = 0; k < sp.M; ++k) dst[k] = bf16_to_f32_h(sbf[k]);
        se.sqnr_db = 99.9f;
        cur += an;
      } else {
        // d2t: I64 offsets -> I32 absolute target vocab IDs (i + d2t[i])
        const size_t nb = static_cast<size_t>(sp.M) * sizeof(int32_t);
        const size_t an = align64(nb);
        blob.resize(cur + an, 0);
        int32_t* dst = reinterpret_cast<int32_t*>(blob.data() + se.off_a);
        const int64_t* s64 = reinterpret_cast<const int64_t*>(src);
        for (int k = 0; k < sp.M; ++k) dst[k] = static_cast<int32_t>(k + s64[k]);
        se.sqnr_db = 99.9f;
        cur += an;
      }
    }
    ::munmap(mp, file_sz);

    E3SidecarHeader hdr{};
    std::memcpy(hdr.magic, "G4XE31\0\0", 8);
    hdr.version = 1;
    hdr.n_entries = static_cast<uint32_t>(specs.size());
    hdr.src_bytes = src_bytes;
    hdr.total_bytes = blob.size();
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + sizeof(hdr), idx.data(), idx.size() * sizeof(E3SidecarEntry));

    std::ofstream out(sc_path, std::ios::binary);
    if (!out || !out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()))) {
      if (err) *err = "eagle3: failed writing sidecar " + sc_path;
      return false;
    }
    std::fprintf(stderr, "[g4x EAGLE3] Built sidecar: %.1f MiB\n", blob.size() / (1024.0 * 1024.0));
  }

  // 3. Read sidecar into single contiguous VRAM slab
  const int sfd = ::open(sc_path.c_str(), O_RDONLY);
  if (sfd < 0) { if (err) *err = "eagle3: cannot open sidecar"; return false; }
  struct stat st_sc {};
  ::fstat(sfd, &st_sc);
  const size_t sc_sz = static_cast<size_t>(st_sc.st_size);
  void* smp = ::mmap(nullptr, sc_sz, PROT_READ, MAP_PRIVATE, sfd, 0);
  ::close(sfd);
  if (smp == MAP_FAILED) { if (err) *err = "eagle3: mmap sidecar failed"; return false; }

  const uint8_t* sbase = static_cast<const uint8_t*>(smp);
  const auto* hdr = reinterpret_cast<const E3SidecarHeader*>(sbase);
  const auto* entries = reinterpret_cast<const E3SidecarEntry*>(sbase + sizeof(E3SidecarHeader));
  const size_t hdr_pad = align64(sizeof(E3SidecarHeader) + hdr->n_entries * sizeof(E3SidecarEntry));
  const size_t slab_bytes = hdr->total_bytes - hdr_pad;

  cuda_chk(cudaMalloc(&d_slab_, slab_bytes), "alloc eagle3 slab");
  cuda_chk(cudaMemcpy(d_slab_, sbase + hdr_pad, slab_bytes, cudaMemcpyHostToDevice), "upload eagle3 slab");
  uint8_t* db = static_cast<uint8_t*>(d_slab_);

  auto bind_q4 = [&](const E3SidecarEntry& e, DevQ4& dst) {
    dst.M = e.M; dst.K = e.K;
    dst.qs = db + (e.off_a - hdr_pad);
    dst.sc = reinterpret_cast<__half*>(db + (e.off_b - hdr_pad));
  };
  for (uint32_t i = 0; i < hdr->n_entries; ++i) {
    const auto& e = entries[i];
    const std::string nm(e.name);
    if (nm == "fc.weight") bind_q4(e, fc_);
    else if (nm == "layers.0.self_attn.q_proj.weight") bind_q4(e, q_proj_);
    else if (nm == "layers.0.self_attn.k_proj.weight") bind_q4(e, k_proj_);
    else if (nm == "layers.0.self_attn.v_proj.weight") bind_q4(e, v_proj_);
    else if (nm == "layers.0.self_attn.o_proj.weight") bind_q4(e, o_proj_);
    else if (nm == "layers.0.mlp.gate_proj.weight") bind_q4(e, gate_proj_);
    else if (nm == "layers.0.mlp.up_proj.weight") bind_q4(e, up_proj_);
    else if (nm == "layers.0.mlp.down_proj.weight") bind_q4(e, down_proj_);
    else if (nm == "lm_head.weight") bind_q4(e, lm_head_);
    else if (nm == "layers.0.input_layernorm.weight") d_in_norm_ = reinterpret_cast<float*>(db + (e.off_a - hdr_pad));
    else if (nm == "layers.0.hidden_norm.weight") d_h_norm_ = reinterpret_cast<float*>(db + (e.off_a - hdr_pad));
    else if (nm == "layers.0.post_attention_layernorm.weight") d_post_attn_norm_ = reinterpret_cast<float*>(db + (e.off_a - hdr_pad));
    else if (nm == "norm.weight") d_final_norm_ = reinterpret_cast<float*>(db + (e.off_a - hdr_pad));
    else if (nm == "d2t") {
      d_d2t_vocab_ = reinterpret_cast<int32_t*>(db + (e.off_a - hdr_pad));
      h_d2t_vocab_.resize(static_cast<size_t>(e.M));
      std::memcpy(h_d2t_vocab_.data(), sbase + e.off_a, static_cast<size_t>(e.M) * sizeof(int32_t));
    }
  }
  ::munmap(smp, sc_sz);

  vocab_to_draft_.assign(kVocab, -1);
  for (int i = 0; i < static_cast<int>(h_d2t_vocab_.size()); ++i) {
    const int32_t tid = h_d2t_vocab_[static_cast<size_t>(i)];
    if (tid >= 0 && tid < kVocab) vocab_to_draft_[static_cast<size_t>(tid)] = i;
  }

  // 4. Allocate compact INT8 KV cache (single layer ring buffer)
  kv_cap_ = std::max(512, std::min(max_ctx, 8192));
  const size_t kv_bytes_i8 = static_cast<size_t>(kv_cap_) * kKvDim * sizeof(int8_t);
  const size_t kv_bytes_sc = static_cast<size_t>(kv_cap_) * kNumKv * sizeof(__half);
  cuda_chk(cudaMalloc(&d_k_i8_, kv_bytes_i8), "alloc e3 k_i8");
  cuda_chk(cudaMalloc(&d_k_sc_, kv_bytes_sc), "alloc e3 k_sc");
  cuda_chk(cudaMalloc(&d_v_i8_, kv_bytes_i8), "alloc e3 v_i8");
  cuda_chk(cudaMalloc(&d_v_sc_, kv_bytes_sc), "alloc e3 v_sc");

  // 5. Allocate scratch slab
  size_t off = 0;
  auto carve = [&](size_t bytes) -> size_t { const size_t p = off; off += align64(bytes); return p; };
  const size_t o_pend  = carve(kDim * sizeof(float));
  const size_t o_hcur  = carve(kDim * sizeof(float));
  const size_t o_hnxt  = carve(kDim * sizeof(float));
  const size_t o_emb   = carve(static_cast<size_t>(kMaxChunk) * kDim * sizeof(float));
  const size_t o_res   = carve(kDim * sizeof(float));
  const size_t o_mid   = carve(kDim * sizeof(float));
  const size_t o_q     = carve(kQDim * sizeof(float));
  const size_t o_k     = carve(static_cast<size_t>(kMaxChunk) * kKvDim * sizeof(float));
  const size_t o_v     = carve(static_cast<size_t>(kMaxChunk) * kKvDim * sizeof(float));
  const size_t o_attn  = carve(kQDim * sizeof(float));
  const size_t o_o     = carve(kDim * sizeof(float));
  const size_t o_gate  = carve(kInter * sizeof(float));
  const size_t o_up    = carve(kInter * sizeof(float));
  const size_t o_down  = carve(kDim * sizeof(float));
  const size_t o_tap   = carve(static_cast<size_t>(kMaxChunk) * 3 * kDim * sizeof(float));
  const size_t o_htmp  = carve(static_cast<size_t>(kMaxChunk) * kDim * sizeof(float));
  const size_t o_xq    = carve(static_cast<size_t>(kMaxChunk) * 3 * kDim * sizeof(int8_t));
  const size_t o_xd    = carve(static_cast<size_t>(kMaxChunk) * 3 * (kDim / 32) * sizeof(float));
  const size_t o_xs    = carve(static_cast<size_t>(kMaxChunk) * 3 * (kDim / 32) * sizeof(int32_t));
  const size_t o_bv    = carve(eagle3::kE3LmMaxBlocks * sizeof(float));
  const size_t o_bi    = carve(eagle3::kE3LmMaxBlocks * sizeof(int32_t));
  const size_t o_bl    = carve(eagle3::kE3LmMaxBlocks * sizeof(float));
  const size_t o_otok  = carve(sizeof(int32_t));
  const size_t o_oprb  = carve(sizeof(float));
  const size_t o_tin   = carve((kMaxChunk + 1) * sizeof(int32_t));
  const size_t o_log   = carve(static_cast<size_t>(draft_vocab_) * sizeof(float));
  const size_t o_sbm   = carve(256 * sizeof(float));
  const size_t o_smx   = carve(sizeof(float));
  const size_t o_spkt  = carve(sizeof(mtp::StochCandPacket));
  const size_t o_rep   = carve(4096 * sizeof(int32_t));

  cuda_chk(cudaMalloc(&d_scratch_, off), "alloc e3 scratch");
  uint8_t* sb = static_cast<uint8_t*>(d_scratch_);
  d_pending_h_ = reinterpret_cast<float*>(sb + o_pend);
  d_h_cur_     = reinterpret_cast<float*>(sb + o_hcur);
  d_h_next_    = reinterpret_cast<float*>(sb + o_hnxt);
  d_emb_       = reinterpret_cast<float*>(sb + o_emb);
  d_res_       = reinterpret_cast<float*>(sb + o_res);
  d_mid_       = reinterpret_cast<float*>(sb + o_mid);
  d_q_         = reinterpret_cast<float*>(sb + o_q);
  d_k_         = reinterpret_cast<float*>(sb + o_k);
  d_v_         = reinterpret_cast<float*>(sb + o_v);
  d_attn_      = reinterpret_cast<float*>(sb + o_attn);
  d_o_         = reinterpret_cast<float*>(sb + o_o);
  d_gate_      = reinterpret_cast<float*>(sb + o_gate);
  d_up_        = reinterpret_cast<float*>(sb + o_up);
  d_down_      = reinterpret_cast<float*>(sb + o_down);
  d_tap_tmp_   = reinterpret_cast<float*>(sb + o_tap);
  d_h_tmp_     = reinterpret_cast<float*>(sb + o_htmp);
  d_xq_        = reinterpret_cast<int8_t*>(sb + o_xq);
  d_xd_        = reinterpret_cast<float*>(sb + o_xd);
  d_xs_        = reinterpret_cast<int32_t*>(sb + o_xs);
  d_blk_val_   = reinterpret_cast<float*>(sb + o_bv);
  d_blk_idx_   = reinterpret_cast<int32_t*>(sb + o_bi);
  d_blk_lse_   = reinterpret_cast<float*>(sb + o_bl);
  d_out_tok_   = reinterpret_cast<int32_t*>(sb + o_otok);
  d_out_prob_  = reinterpret_cast<float*>(sb + o_oprb);
  d_tok_in_    = reinterpret_cast<int32_t*>(sb + o_tin);
  d_logits_    = reinterpret_cast<float*>(sb + o_log);
  d_stoch_bmax_= reinterpret_cast<float*>(sb + o_sbm);
  d_stoch_max_ = reinterpret_cast<float*>(sb + o_smx);
  d_stoch_pkt_ = sb + o_spkt;
  d_rep_ids_   = reinterpret_cast<int32_t*>(sb + o_rep);

  cuda_chk(cudaHostAlloc(&h_tok_out_, sizeof(int32_t), cudaHostAllocDefault), "h_tok_out");
  cuda_chk(cudaHostAlloc(&h_prob_out_, sizeof(float), cudaHostAllocDefault), "h_prob_out");
  cuda_chk(cudaHostAlloc(&h_toks_in_, (kMaxChunk + 1) * sizeof(int32_t), cudaHostAllocDefault), "h_toks_in");
  cuda_chk(cudaHostAlloc(&h_rep_ids_, 4096 * sizeof(int32_t), cudaHostAllocDefault), "h_rep_ids");
  cuda_chk(cudaHostAlloc(&h_stoch_pkt_, sizeof(mtp::StochCandPacket), cudaHostAllocDefault), "h_stoch_pkt");

  h_prefill_carry_.assign(kDim, 0.0f);
  h_emb_fallback_.assign(static_cast<size_t>(kMaxChunk) * kDim, 0.0f);
  vram_bytes_ = slab_bytes + 2 * (kv_bytes_i8 + kv_bytes_sc) + off;
  load_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  loaded_ = true;

  std::fprintf(stderr,
               "[g4x] EAGLE-3 Drafter loaded in %.2fs | vram=%.1f MiB (weights=%.1f MiB kv=%.1f MiB cap=%d vocab=%d taps=[%d,%d,%d])\n",
               load_sec_, vram_bytes_ / (1024.0 * 1024.0), slab_bytes / (1024.0 * 1024.0),
               2.0 * (kv_bytes_i8 + kv_bytes_sc) / (1024.0 * 1024.0),
               kv_cap_, draft_vocab_, target_layer_ids_[0], target_layer_ids_[1], target_layer_ids_[2]);
  return true;
}

void Eagle3Drafter::run_project_tap_batch(const float* d_tap_in, int R, float* d_h_out, cudaStream_t s) {
  eagle3::launch_quantize_q8_1_batch(d_tap_in, R, 3 * kDim, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_mm_batch(fc_.qs, fc_.sc, kDim, 3 * kDim, R, d_xq_, d_xd_, d_xs_, d_h_out, s);
}

void Eagle3Drafter::run_inject_pairs(const Gemma4Engine& target, const int32_t* h_toks,
                                     const float* d_h_rows, int R, int kv_pos0, cudaStream_t s,
                                     int tok_slot_off) {
  if (R <= 0) return;
  if (target.emb_u8_dev() && target.emb_scale_dev()) {
    for (int i = 0; i < R; ++i) h_toks_in_[tok_slot_off + i] = h_toks[i];
    cuda_chk(cudaMemcpyAsync(d_tok_in_ + tok_slot_off, h_toks_in_ + tok_slot_off,
                             static_cast<size_t>(R) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, s), "e3 inj toks");
    mtp::launch_embed_lookup_i8_scaled_batch(target.emb_u8_dev(), target.emb_scale_dev(),
                                             d_tok_in_ + tok_slot_off, R, kDim, 1.0f, d_emb_, kDim, s);
  } else {
    for (int i = 0; i < R; ++i) {
      int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), h_toks[i], kDim,
                             h_emb_fallback_.data() + static_cast<size_t>(i) * kDim);
    }
    cuda_chk(cudaMemcpyAsync(d_emb_, h_emb_fallback_.data(),
                             static_cast<size_t>(R) * kDim * sizeof(float),
                             cudaMemcpyHostToDevice, s), "e3 inj emb fallback");
    cuda_chk(cudaStreamSynchronize(s), "e3 inj emb fallback sync");
  }
  eagle3::launch_norm_concat_q8_1_batch(d_emb_, d_h_rows, d_in_norm_, d_h_norm_,
                                        R, kDim, rms_eps_, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_mm_batch(k_proj_.qs, k_proj_.sc, kKvDim, 2 * kDim, R, d_xq_, d_xd_, d_xs_, d_k_, s);
  eagle3::launch_q4_0_mm_batch(v_proj_.qs, v_proj_.sc, kKvDim, 2 * kDim, R, d_xq_, d_xd_, d_xs_, d_v_, s);
  eagle3::launch_rope_kv_write_i8_batch(d_k_, d_v_, R, kNumKv, kHd, kv_pos0, kv_cap_, rope_theta_,
                                        d_k_i8_, d_k_sc_, d_v_i8_, d_v_sc_, s);
  kv_max_written_ = std::max(kv_max_written_, kv_pos0 + R);
}

void Eagle3Drafter::inject_prefill_from_host(const Gemma4Engine& target, const int32_t* tokens,
                                             const float* h_tap, int R, int pos0) {
  if (!loaded_ || R <= 0) return;
  cudaStream_t s = target.main_stream();
  if (pos0 == 0) {
    prefill_carry_valid_ = false;
    has_pending_h_ = false;
    kv_max_written_ = 0;
  }

  // Project all R tap rows -> d_h_tmp_ in chunks of kMaxChunk.
  // For chunk pos0==0: pair (tokens[i+1], h[i]) -> kv_pos = i for i=0..R-2; save h[R-1] in carry.
  // For continuation chunks: pair (tokens[0], carry) -> kv_pos = pos0-1, then (tokens[i+1], h[i]) -> pos0+i.
  for (int i0 = 0; i0 < R; i0 += kMaxChunk) {
    const int rc = std::min(kMaxChunk, R - i0);
    cuda_chk(cudaMemcpyAsync(d_tap_tmp_, h_tap + static_cast<size_t>(i0) * 3 * kDim,
                             static_cast<size_t>(rc) * 3 * kDim * sizeof(float),
                             cudaMemcpyHostToDevice, s), "e3 pf tap H2D");
    run_project_tap_batch(d_tap_tmp_, rc, d_h_tmp_, s);

    if (prefill_carry_valid_) {
      cuda_chk(cudaMemcpyAsync(d_pending_h_, h_prefill_carry_.data(),
                               kDim * sizeof(float), cudaMemcpyHostToDevice, s), "e3 carry H2D");
      run_inject_pairs(target, tokens + i0, d_pending_h_, 1, pos0 + i0 - 1, s, /*tok_slot_off=*/0);
    }
    if (rc >= 2) {
      run_inject_pairs(target, tokens + i0 + 1, d_h_tmp_, rc - 1, pos0 + i0, s, /*tok_slot_off=*/1);
    }
    cuda_chk(cudaMemcpyAsync(h_prefill_carry_.data(),
                             d_h_tmp_ + static_cast<size_t>(rc - 1) * kDim,
                             kDim * sizeof(float), cudaMemcpyDeviceToHost, s), "e3 carry D2H");
    cuda_chk(cudaStreamSynchronize(s), "e3 pf sync");
    prefill_carry_valid_ = true;
  }
  cuda_chk(cudaMemcpyAsync(d_pending_h_, h_prefill_carry_.data(),
                           kDim * sizeof(float), cudaMemcpyHostToDevice, s), "e3 pend H2D");
  cuda_chk(cudaStreamSynchronize(s), "e3 pend sync");
  has_pending_h_ = true;
}

void Eagle3Drafter::inject_verified_from_device(const Gemma4Engine& target,
                                                const int32_t* h_accepted_drafts,
                                                const float* d_tap_rows, int acc, int pos0) {
  if (!loaded_) return;
  cudaStream_t s = target.main_stream();
  const int n_rows = acc + 1;
  // Project tap rows 0..acc (up to kMaxChunk)
  run_project_tap_batch(d_tap_rows, n_rows, d_h_tmp_, s);
  if (acc > 0 && h_accepted_drafts != nullptr) {
    // Draft i was verified at target position pos0+1+i; its pair is (draft[i], h_verify[i]) at slot pos0+i.
    // Offset by 1 so any preceding async H2D from slot 0 is never clobbered.
    run_inject_pairs(target, h_accepted_drafts, d_h_tmp_, acc, pos0, s, /*tok_slot_off=*/1);
  }
  cuda_chk(cudaMemcpyAsync(d_pending_h_, d_h_tmp_ + static_cast<size_t>(acc) * kDim,
                           kDim * sizeof(float), cudaMemcpyDeviceToDevice, s), "e3 save pending_h");
  has_pending_h_ = true;
}

void Eagle3Drafter::run_single_step_core(const Gemma4Engine& target, const int32_t* d_tok_id, int32_t h_tok_id,
                                         const float* d_h_in, int kv_pos, bool need_lm_head,
                                         cudaStream_t s) {
  if (target.emb_u8_dev() && target.emb_scale_dev()) {
    mtp::launch_embed_lookup_i8_scaled(target.emb_u8_dev(), target.emb_scale_dev(),
                                       d_tok_id, kDim, 1.0f, d_emb_, s);
  } else {
    int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), h_tok_id, kDim, h_emb_fallback_.data());
    cuda_chk(cudaMemcpyAsync(d_emb_, h_emb_fallback_.data(), kDim * sizeof(float),
                             cudaMemcpyHostToDevice, s), "e3 step emb fallback");
  }
  eagle3::launch_norm_concat_q8_1(d_emb_, d_h_in, d_in_norm_, d_h_norm_,
                                  kDim, rms_eps_, d_res_, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_gemv(q_proj_.qs, q_proj_.sc, kQDim, 2 * kDim, d_xq_, d_xd_, d_xs_, d_q_, s);
  eagle3::launch_q4_0_gemv(k_proj_.qs, k_proj_.sc, kKvDim, 2 * kDim, d_xq_, d_xd_, d_xs_, d_k_, s);
  eagle3::launch_q4_0_gemv(v_proj_.qs, v_proj_.sc, kKvDim, 2 * kDim, d_xq_, d_xd_, d_xs_, d_v_, s);
  eagle3::launch_rope_kv_write_i8(d_q_, d_k_, d_v_, kNumQ, kNumKv, kHd, kv_pos, kv_cap_, rope_theta_,
                                  d_k_i8_, d_k_sc_, d_v_i8_, d_v_sc_, s);
  kv_max_written_ = std::max(kv_max_written_, kv_pos + 1);
  const int min_kv_pos = std::max(0, kv_max_written_ - kv_cap_);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHd));
  eagle3::launch_causal_gqa_i8(d_q_, d_k_i8_, d_k_sc_, d_v_i8_, d_v_sc_,
                               kv_pos, kv_cap_, kNumQ, kNumKv, kHd, scale, d_attn_, s, min_kv_pos);
  eagle3::launch_quantize_q8_1_batch(d_attn_, 1, kQDim, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_gemv(o_proj_.qs, o_proj_.sc, kDim, kQDim, d_xq_, d_xd_, d_xs_, d_o_, s);
  eagle3::launch_res_norm_q8_1(d_res_, d_o_, d_post_attn_norm_, kDim, rms_eps_,
                               d_mid_, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_gemv(gate_proj_.qs, gate_proj_.sc, kInter, kDim, d_xq_, d_xd_, d_xs_, d_gate_, s);
  eagle3::launch_q4_0_gemv(up_proj_.qs, up_proj_.sc, kInter, kDim, d_xq_, d_xd_, d_xs_, d_up_, s);
  eagle3::launch_silu_mul_q8_1(d_gate_, d_up_, kInter, d_xq_, d_xd_, d_xs_, s);
  eagle3::launch_q4_0_gemv(down_proj_.qs, down_proj_.sc, kDim, kInter, d_xq_, d_xd_, d_xs_, d_down_, s);
  eagle3::launch_res_add_norm_q8_1(d_mid_, d_down_, d_final_norm_, kDim, rms_eps_,
                                   d_h_next_, d_xq_, d_xd_, d_xs_, s);
  if (need_lm_head) {
    eagle3::launch_q4_0_lm_head_argmax_prob(lm_head_.qs, lm_head_.sc, draft_vocab_, kDim,
                                            d_d2t_vocab_, d_xq_, d_xd_, d_xs_,
                                            d_blk_val_, d_blk_idx_, d_blk_lse_,
                                            d_out_tok_, d_out_prob_, s);
  }
}

int Eagle3Drafter::draft_tokens(const Gemma4Engine& target, int32_t anchor, int pos0,
                                int max_k, float p_min,
                                std::vector<int32_t>& out_tokens, double* draft_ms_out) {
  out_tokens.clear();
  if (!loaded_ || !has_pending_h_ || max_k <= 0 || pos0 <= 0) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();

  int32_t cur_tok = anchor;
  float cum_prob = 1.0f;
  const int lim = std::min(max_k, 15);
  for (int k = 0; k < lim; ++k) {
    h_toks_in_[0] = cur_tok;
    cuda_chk(cudaMemcpyAsync(d_tok_in_, h_toks_in_, sizeof(int32_t), cudaMemcpyHostToDevice, s), "e3 tok H2D");
    const float* h_in = (k == 0) ? d_pending_h_ : d_h_cur_;
    const int kv_pos = (pos0 - 1) + k;
    run_single_step_core(target, d_tok_in_, cur_tok, h_in, kv_pos, true, s);
    cuda_chk(cudaMemcpyAsync(h_tok_out_, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "e3 tok D2H");
    cuda_chk(cudaMemcpyAsync(h_prob_out_, d_out_prob_, sizeof(float), cudaMemcpyDeviceToHost, s), "e3 prob D2H");
    cuda_chk(cudaStreamSynchronize(s), "e3 step sync");

    const int32_t tid = *h_tok_out_;
    const float p = *h_prob_out_;
    cum_prob *= p;
    out_tokens.push_back(tid);
    if (p_min > 0.0f && k >= 1 && cum_prob < p_min) break;
    if (k + 1 < lim) {
      std::swap(d_h_cur_, d_h_next_);
      cur_tok = tid;
    }
  }
  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

int Eagle3Drafter::draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, int pos0,
                                           int max_k, const SamplingParams& sp, uint64_t& rng_state,
                                           const std::vector<int32_t>& history,
                                           int32_t eos_id, int32_t turn_end_id,
                                           std::vector<int32_t>& out_tokens,
                                           std::vector<SparseDist>& out_q_dists,
                                           double* draft_ms_out) {
  out_tokens.clear();
  out_q_dists.clear();
  if (!loaded_ || !has_pending_h_ || max_k <= 0 || pos0 <= 0) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();

  const int eff_max_k = (stoch_acc_ema_ < 0.30f) ? std::min(max_k, 3)
                      : (stoch_acc_ema_ < 0.45f) ? std::min(max_k, 4)
                                                 : std::min(max_k, 5);
  const float step1_thr = (stoch_acc_ema_ < 0.30f) ? 0.44f : 0.36f;

  // Maintain recent draft-vocab history tail for repeat / presence / frequency penalties
  std::vector<int32_t> hist_tail;
  if (sp.repeat_last_n > 0 && !history.empty()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t start = (history.size() > keep_n) ? (history.size() - keep_n) : 0;
    hist_tail.assign(history.begin() + static_cast<ptrdiff_t>(start), history.end());
  }
  hist_tail.reserve(hist_tail.size() + static_cast<size_t>(eff_max_k));

  std::vector<int32_t> rep_draft;
  int32_t cur_tok = anchor;
  for (int k = 0; k < eff_max_k; ++k) {
    h_toks_in_[0] = cur_tok;
    cuda_chk(cudaMemcpyAsync(d_tok_in_, h_toks_in_, sizeof(int32_t), cudaMemcpyHostToDevice, s), "e3 tok H2D");
    const float* h_in = (k == 0) ? d_pending_h_ : d_h_cur_;
    const int kv_pos = (pos0 - 1) + k;
    run_single_step_core(target, d_tok_in_, cur_tok, h_in, kv_pos, false, s);
    eagle3::launch_q4_0_lm_head_logits(lm_head_.qs, lm_head_.sc, draft_vocab_, kDim,
                                       d_xq_, d_xd_, d_xs_, d_logits_, s);

    bool rep_gpu_ok = (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f);
    if (rep_gpu_ok && sp.has_penalties() && !hist_tail.empty()) {
      const size_t start = (hist_tail.size() > static_cast<size_t>(sp.repeat_last_n))
                               ? (hist_tail.size() - static_cast<size_t>(sp.repeat_last_n))
                               : 0;
      rep_draft.clear();
      rep_draft.reserve(hist_tail.size() - start);
      for (size_t i = start; i < hist_tail.size(); ++i) {
        const int32_t t = hist_tail[i];
        if (t >= 0 && t < kVocab) {
          const int32_t di = vocab_to_draft_[static_cast<size_t>(t)];
          if (di >= 0) rep_draft.push_back(di);
        }
      }
      std::sort(rep_draft.begin(), rep_draft.end());
      rep_draft.erase(std::unique(rep_draft.begin(), rep_draft.end()), rep_draft.end());
      if (rep_draft.size() <= 4096) {
        if (!rep_draft.empty()) {
          const int nr = static_cast<int>(rep_draft.size());
          std::memcpy(h_rep_ids_, rep_draft.data(), static_cast<size_t>(nr) * sizeof(int32_t));
          cuda_chk(cudaMemcpyAsync(d_rep_ids_, h_rep_ids_, static_cast<size_t>(nr) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s), "e3 rep H2D");
          mtp::launch_apply_repeat_penalty(d_logits_, draft_vocab_, d_rep_ids_, nr,
                                           sp.repeat_penalty, s, sp.presence_penalty);
        }
      } else {
        rep_gpu_ok = false;
      }
    }

    SparseDist qd;
    if (rep_gpu_ok) {
      mtp::launch_logits_compact_cutoff(d_logits_, draft_vocab_, sp.temperature > 0.0f ? sp.temperature : 1.0f,
                                        d_stoch_bmax_, d_stoch_max_,
                                        static_cast<mtp::StochCandPacket*>(d_stoch_pkt_), s, sp.min_p);
      cuda_chk(cudaMemcpyAsync(h_stoch_pkt_, d_stoch_pkt_, sizeof(mtp::StochCandPacket),
                               cudaMemcpyDeviceToHost, s), "e3 pkt D2H");
      cuda_chk(cudaStreamSynchronize(s), "e3 st sync");

      auto* pkt = static_cast<mtp::StochCandPacket*>(h_stoch_pkt_);
      if (pkt->count > 0 && pkt->count <= mtp::kStochMaxCand) {
        for (int i = 0; i < pkt->count; ++i) {
          const int32_t di = pkt->ids[i];
          pkt->ids[i] = (di >= 0 && di < draft_vocab_) ? h_d2t_vocab_[static_cast<size_t>(di)] : 0;
        }
        build_sparse_dist_from_cands(pkt->vals, pkt->ids, pkt->count, sp, qd);
      } else if (pkt->count > mtp::kStochMaxCand) {
        std::vector<float> h_lg(static_cast<size_t>(draft_vocab_));
        cuda_chk(cudaMemcpyAsync(h_lg.data(), d_logits_, static_cast<size_t>(draft_vocab_) * sizeof(float),
                                 cudaMemcpyDeviceToHost, s), "e3 logits fallback D2H");
        cuda_chk(cudaStreamSynchronize(s), "e3 logits fallback sync");
        build_sparse_dist(h_lg.data(), draft_vocab_, sp, nullptr, 0, qd);
        for (auto& it : qd.items) it.id = h_d2t_vocab_[static_cast<size_t>(it.id)];
      } else {
        break;
      }
    } else {
      std::vector<float> h_lg(static_cast<size_t>(draft_vocab_));
      cuda_chk(cudaMemcpyAsync(h_lg.data(), d_logits_, static_cast<size_t>(draft_vocab_) * sizeof(float),
                               cudaMemcpyDeviceToHost, s), "e3 logits full D2H");
      cuda_chk(cudaStreamSynchronize(s), "e3 logits full sync");
      const size_t keep_n = static_cast<size_t>(std::max(0, sp.repeat_last_n));
      const size_t start = (hist_tail.size() > keep_n) ? (hist_tail.size() - keep_n) : 0;
      std::vector<int32_t> draft_hist;
      draft_hist.reserve(hist_tail.size() - start);
      for (size_t i = start; i < hist_tail.size(); ++i) {
        const int32_t t = hist_tail[i];
        if (t >= 0 && t < kVocab && vocab_to_draft_[static_cast<size_t>(t)] >= 0) {
          draft_hist.push_back(vocab_to_draft_[static_cast<size_t>(t)]);
        }
      }
      build_sparse_dist(h_lg.data(), draft_vocab_, sp, draft_hist.data(), draft_hist.size(), qd);
      for (auto& it : qd.items) it.id = h_d2t_vocab_[static_cast<size_t>(it.id)];
    }

    if (qd.items.empty()) break;
    const int32_t chosen = sample_from_dist(qd, rng_state);
    const float chosen_p = qd.prob_of(chosen);

    out_tokens.push_back(chosen);
    out_q_dists.push_back(std::move(qd));
    hist_tail.push_back(chosen);

    if (chosen == eos_id || chosen == turn_end_id) break;
    if (k == 0 && chosen_p < step1_thr && eff_max_k > 1) break;
    if (k + 1 < eff_max_k) {
      std::swap(d_h_cur_, d_h_next_);
      cur_tok = chosen;
    }
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

}  // namespace g4x
