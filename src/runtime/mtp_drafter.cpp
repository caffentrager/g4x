#include "runtime/mtp_drafter.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

#include "g4x/fitq_format.h"
#include "g4x/gemma4_ops.h"
#include "g4x/spec.h"
#include "gpu_ptx/mtp_kernels.h"
#include "gpu_ptx/turboquant_kv.h"
#include "loader/gguf_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x MTP FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
  }
}

inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

// Host conversion helpers for supporting F16/BF16/F32/Q8_0/Q4_K/Q2_K GGUF MTP drafters.
inline float f16_to_f32_h(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint16_t f32_to_f16_h(float x) {
  if (x > 65504.0f) x = 65504.0f;
  if (x < -65504.0f) x = -65504.0f;
  const __m128 v = _mm_set_ss(x);
  return static_cast<uint16_t>(
      _mm_extract_epi16(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
}

inline float bf16_to_f32_h(uint16_t b) {
  float f = 0.0f;
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  std::memcpy(&f, &u, 4);
  return f;
}

inline bool is_supported_weight_type(GgmlType t) {
  return t == GgmlType::Q4_0 || t == GgmlType::Q8_0 || t == GgmlType::Q4_K ||
         t == GgmlType::Q2_K || t == GgmlType::F16 || t == GgmlType::BF16 ||
         t == GgmlType::F32;
}

inline size_t ggml_row_bytes(GgmlType t, int K) {
  switch (t) {
    case GgmlType::Q4_0: return static_cast<size_t>(K / 32) * 18ULL;
    case GgmlType::Q8_0: return static_cast<size_t>(K / 32) * 34ULL;
    case GgmlType::Q2_K: return static_cast<size_t>(K / 256) * 84ULL;
    case GgmlType::Q4_K: return static_cast<size_t>(K / 256) * 144ULL;
    case GgmlType::F16:
    case GgmlType::BF16: return static_cast<size_t>(K) * 2ULL;
    case GgmlType::F32:  return static_cast<size_t>(K) * 4ULL;
    default: return 0;
  }
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
  if (j < 4) {
    *sc = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Exact GGML row dequantization verified against llama.cpp/ggml/src/ggml-quants.c.
void dequant_row_to_f32(const uint8_t* src, GgmlType t, int K, float* y) {
  switch (t) {
    case GgmlType::F32: {
      std::memcpy(y, src, static_cast<size_t>(K) * sizeof(float));
      break;
    }
    case GgmlType::F16: {
      for (int i = 0; i < K; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, src + i * 2, 2);
        y[i] = f16_to_f32_h(h);
      }
      break;
    }
    case GgmlType::BF16: {
      for (int i = 0; i < K; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, src + i * 2, 2);
        y[i] = bf16_to_f32_h(b);
      }
      break;
    }
    case GgmlType::Q8_0: {
      const int nb = K / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + b * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, p, 2);
        const float d = f16_to_f32_h(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * static_cast<float>(qs[i]);
      }
      break;
    }
    case GgmlType::Q4_K: {
      const int nb = K / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 144;
        uint16_t dh = 0, dminh = 0;
        std::memcpy(&dh, blk + 0, 2);
        std::memcpy(&dminh, blk + 2, 2);
        const float d = f16_to_f32_h(dh);
        const float min = f16_to_f32_h(dminh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        int is = 0;
        uint8_t sc = 0, m = 0;
        for (int j = 0; j < 256; j += 64) {
          get_scale_min_k4(is + 0, scales, &sc, &m);
          const float d1 = d * sc;
          const float m1 = min * m;
          get_scale_min_k4(is + 1, scales, &sc, &m);
          const float d2 = d * sc;
          const float m2 = min * m;
          for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
          for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
          q += 32;
          is += 2;
        }
      }
      break;
    }
    case GgmlType::Q2_K: {
      const int nb = K / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 84;
        const uint8_t* scales = blk + 0;
        const uint8_t* q = blk + 16;
        uint16_t dh = 0, dminh = 0;
        std::memcpy(&dh, blk + 80, 2);
        std::memcpy(&dminh, blk + 82, 2);
        const float d = f16_to_f32_h(dh);
        const float min = f16_to_f32_h(dminh);
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (sc & 0xF);
            float ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * (sc & 0xF);
            ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
          }
          q += 32;
        }
      }
      break;
    }
    default:
      std::fprintf(stderr, "[g4x MTP FATAL] unsupported dequant type %u\n",
                   static_cast<unsigned>(t));
      std::abort();
  }
}

void pack_f32_row_to_q4_0(const float* row, int K, uint8_t* qs_dst, uint16_t* sc_dst) {
  const int nblk = K >> 5;
  for (int b = 0; b < nblk; ++b) {
    const float* w = row + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float av = std::fabs(w[i]);
      if (av > amax) amax = av;
    }
    uint8_t* qb = qs_dst + b * 16;
    if (amax == 0.0f) {
      sc_dst[b] = 0u;
      std::memset(qb, 0x88, 16);
      continue;
    }
    const uint16_t dh = f32_to_f16_h(amax / 7.0f);
    const float d = f16_to_f32_h(dh);
    if (d <= 0.0f) {
      sc_dst[b] = 0u;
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
    }
    sc_dst[b] = dh;
    for (int j = 0; j < 16; ++j) {
      qb[j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
    }
  }
}

// Convert one row of any supported GGML weight format into split-Q4_0 (qs[K/2], sc[K/32]).
void convert_row_to_q4_0(const uint8_t* src_row, GgmlType t, int K,
                         uint8_t* qs_dst, uint16_t* sc_dst, float* f32_tmp) {
  if (t == GgmlType::Q4_0) {
    const int nblk = K >> 5;
    for (int b = 0; b < nblk; ++b) {
      const uint8_t* p = src_row + b * 18;
      std::memcpy(sc_dst + b, p, 2);
      std::memcpy(qs_dst + b * 16, p + 2, 16);
    }
    return;
  }
  dequant_row_to_f32(src_row, t, K, f32_tmp);
  pack_f32_row_to_q4_0(f32_tmp, K, qs_dst, sc_dst);
}

void convert_matrix_to_q4_0(const uint8_t* src, GgmlType t, int M, int K,
                            std::vector<uint8_t>& qs_out, std::vector<uint16_t>& sc_out) {
  const size_t nblk_row = static_cast<size_t>(K >> 5);
  const size_t src_row_bytes = ggml_row_bytes(t, K);
  qs_out.resize(static_cast<size_t>(M) * (K >> 1));
  sc_out.resize(static_cast<size_t>(M) * nblk_row);
  std::vector<float> f32_tmp;
  if (t != GgmlType::Q4_0) f32_tmp.resize(static_cast<size_t>(K));
  for (int r = 0; r < M; ++r) {
    convert_row_to_q4_0(src + static_cast<size_t>(r) * src_row_bytes, t, K,
                        qs_out.data() + static_cast<size_t>(r) * (K >> 1),
                        sc_out.data() + static_cast<size_t>(r) * nblk_row,
                        f32_tmp.data());
  }
}

}  // namespace

void MtpDrafter::unload() {
  if (graph_loop_exec_) { cudaGraphExecDestroy(graph_loop_exec_); graph_loop_exec_ = nullptr; }
  if (graph_loop_) { cudaGraphDestroy(graph_loop_); graph_loop_ = nullptr; }
  if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
  if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
  if (graph_stoch_exec_) { cudaGraphExecDestroy(graph_stoch_exec_); graph_stoch_exec_ = nullptr; }
  if (graph_stoch_) { cudaGraphDestroy(graph_stoch_); graph_stoch_ = nullptr; }
  for (int i = 0; i < 2; ++i) {
    if (graph_tree_exec_[i]) { cudaGraphExecDestroy(graph_tree_exec_[i]); graph_tree_exec_[i] = nullptr; }
    if (graph_tree_[i]) { cudaGraphDestroy(graph_tree_[i]); graph_tree_[i] = nullptr; }
  }
  cap_tree_kv_swa_ = nullptr;
  cap_tree_kv_glob_ = nullptr;
  cap_tree_emb_u8_ = nullptr;
  cap_kv_swa_ = nullptr;
  cap_kv_glob_ = nullptr;
  cap_loop_kv_swa_ = nullptr;
  cap_loop_kv_glob_ = nullptr;
  cap_loop_emb_u8_ = nullptr;
  cond_graph_failed_ = false;
  cap_stoch_kv_swa_ = nullptr;
  cap_stoch_kv_glob_ = nullptr;
  cap_stoch_d_logits_ = nullptr;
  cap_stoch_h_logits_ = nullptr;
  cap_stoch_emb_u8_ = nullptr;
  if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
  if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
  d_loop_state_ = nullptr;
  d_cur_tok_ = nullptr;
  d_rep_ids_ = nullptr;
  d_max_out_ = nullptr;
  d_short_to_vocab_ = nullptr;
  d_front_h_[0] = d_front_h_[1] = nullptr;
  h_short_to_vocab_.clear();
  vocab_to_short_.clear();
  v_eff_ = kVocab;
  if (h_emb_) { cudaFreeHost(h_emb_); h_emb_ = nullptr; }
  if (h_tok_) { cudaFreeHost(h_tok_); h_tok_ = nullptr; }
  if (h_prob_) { cudaFreeHost(h_prob_); h_prob_ = nullptr; }
  if (h_pos_seen_) { cudaFreeHost(h_pos_seen_); h_pos_seen_ = nullptr; }
  if (h_loop_state_) { cudaFreeHost(h_loop_state_); h_loop_state_ = nullptr; }
  if (h_cur_tok_) { cudaFreeHost(h_cur_tok_); h_cur_tok_ = nullptr; }
  if (h_rep_ids_) { cudaFreeHost(h_rep_ids_); h_rep_ids_ = nullptr; }
  if (h_stoch_pkt_) { cudaFreeHost(h_stoch_pkt_); h_stoch_pkt_ = nullptr; }
  loaded_ = false;
  vram_bytes_ = 0;
}

bool MtpDrafter::load(const char* gguf_path, std::string* err,
                      const std::vector<int32_t>* shortlist_ids) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  GgufFile gf;
  if (!gf.open(gguf_path, err)) return false;

  if (shortlist_ids) {
    for (int32_t tid : *shortlist_ids) {
      if (tid < 0 || tid >= kVocab) {
        if (err) *err = "mtp: shortlist token ID out of range";
        return false;
      }
    }
  }
  const bool use_shortlist = (shortlist_ids != nullptr && !shortlist_ids->empty() &&
                              shortlist_ids->size() < kVocab);
  if (use_shortlist) {
    v_eff_ = static_cast<int>(shortlist_ids->size());
    h_short_to_vocab_ = *shortlist_ids;
    vocab_to_short_.assign(static_cast<size_t>(kVocab), -1);
    for (int i = 0; i < v_eff_; ++i) {
      const int32_t tid = h_short_to_vocab_[static_cast<size_t>(i)];
      vocab_to_short_[static_cast<size_t>(tid)] = i;
    }
  } else {
    v_eff_ = kVocab;
  }

  auto req_t = [&](const std::string& name, GgmlType expect) -> const GgufTensor* {
    const auto* t = gf.find(name);
    if (!t) {
      if (err) *err = "mtp: missing tensor " + name;
      return nullptr;
    }
    if (t->type != expect) {
      if (err) *err = "mtp: unexpected type for " + name;
      return nullptr;
    }
    return t;
  };

  auto req_weight = [&](const std::string& name, int K) -> const GgufTensor* {
    const auto* t = gf.find(name);
    if (!t) {
      if (err) *err = "mtp: missing tensor " + name;
      return nullptr;
    }
    if (!is_supported_weight_type(t->type)) {
      if (err) *err = "mtp: unsupported weight type " +
                      std::to_string(static_cast<unsigned>(t->type)) + " for " + name;
      return nullptr;
    }
    if ((t->type == GgmlType::Q2_K || t->type == GgmlType::Q4_K) && (K % 256 != 0)) {
      if (err) *err = "mtp: K not divisible by 256 for K-quant tensor " + name;
      return nullptr;
    }
    return t;
  };

  // Validate required tensors and compute exact contiguous VRAM slab size
  struct PlanItem {
    const GgufTensor* t1 = nullptr;
    const GgufTensor* t2 = nullptr;  // non-null for concatenated [gate; up]
    bool is_q4 = false;
    int M = 0, K = 0;
    size_t qs_off = 0, sc_off = 0, f32_off = 0;
  };
  std::vector<PlanItem> plan;
  size_t slab_bytes = 0;

  auto add_q4 = [&](const std::string& name, int M, int K, int* idx_out) -> bool {
    const auto* t = req_weight(name, K);
    if (!t) return false;
    if (t->ndim != 2 || t->dims[0] != static_cast<uint64_t>(K) || t->dims[1] != static_cast<uint64_t>(M)) {
      if (err) *err = "mtp: shape mismatch for " + name;
      return false;
    }
    PlanItem pi;
    pi.t1 = t; pi.is_q4 = true; pi.M = M; pi.K = K;
    pi.qs_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(M) * (K / 2));
    pi.sc_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(M) * (K / 32) * sizeof(uint16_t));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };
  auto add_q4_cat = [&](const std::string& n1, const std::string& n2, int M_each, int K, int* idx_out) -> bool {
    const auto* t1 = req_weight(n1, K);
    const auto* t2 = req_weight(n2, K);
    if (!t1 || !t2) return false;
    for (const auto* t : {t1, t2}) {
      if (t->ndim != 2 || t->dims[0] != static_cast<uint64_t>(K) ||
          t->dims[1] != static_cast<uint64_t>(M_each)) {
        if (err) *err = "mtp: shape mismatch for " + t->name;
        return false;
      }
    }
    PlanItem pi;
    pi.t1 = t1; pi.t2 = t2; pi.is_q4 = true; pi.M = 2 * M_each; pi.K = K;
    pi.qs_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(pi.M) * (K / 2));
    pi.sc_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(pi.M) * (K / 32) * sizeof(uint16_t));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };
  auto add_f32 = [&](const std::string& name, int elems, int* idx_out) -> bool {
    const auto* t = req_t(name, GgmlType::F32);
    if (!t) return false;
    PlanItem pi;
    if (t->dims[0] != static_cast<uint64_t>(elems)) {
      if (err) *err = "mtp: length mismatch for " + name;
      return false;
    }
    pi.t1 = t; pi.is_q4 = false; pi.M = elems;
    pi.f32_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(elems) * sizeof(float));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };

  int i_pre = -1, i_post = -1, i_head = -1, i_onorm = -1;
  if (!add_q4("nextn.pre_projection.weight", kDim, 2 * kBackbone, &i_pre)) return false;
  if (!add_q4("nextn.post_projection.weight", kBackbone, kDim, &i_post)) return false;
  {
    const auto* t = req_weight("token_embd.weight", kDim);
    if (!t) return false;
    if (t->ndim != 2 || t->dims[0] != static_cast<uint64_t>(kDim) || t->dims[1] != static_cast<uint64_t>(kVocab)) {
      if (err) *err = "mtp: shape mismatch for token_embd.weight";
      return false;
    }
    PlanItem pi;
    pi.t1 = t; pi.is_q4 = true; pi.M = v_eff_; pi.K = kDim;
    pi.qs_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(v_eff_) * (kDim / 2));
    pi.sc_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(v_eff_) * (kDim / 32) * sizeof(uint16_t));
    i_head = static_cast<int>(plan.size());
    plan.push_back(pi);
  }
  size_t short_map_off = 0;
  if (use_shortlist) {
    short_map_off = slab_bytes;
    slab_bytes += align64(static_cast<size_t>(v_eff_) * sizeof(int32_t));
  }
  if (!add_f32("output_norm.weight", kDim, &i_onorm)) return false;

  struct LIdx { int an, qn, pan, fn, pfn, wq, wo, fgu, fdn; } lidx[kNumLayers];
  for (int l = 0; l < kNumLayers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    const bool is_glob = (l == 3);
    const int hd = is_glob ? 512 : 256;
    const int qd = 16 * hd;
    Layer& lw = layers_[l];
    lw.is_global = is_glob;
    lw.target_kv_layer = is_glob ? 29 : 28;
    lw.n_q = 16;
    lw.n_kv = is_glob ? 2 : 8;
    lw.hd = hd;
    lw.rot_pairs = is_glob ? 64 : 128;
    lw.window = is_glob ? 0 : 1024;

    const auto* st = req_t(b + "layer_output_scale.weight", GgmlType::F32);
    if (!st) return false;
    std::memcpy(&lw.layer_scalar, gf.tensor_ptr(*st), sizeof(float));

    if (!add_f32(b + "attn_norm.weight", kDim, &lidx[l].an)) return false;
    if (!add_f32(b + "attn_q_norm.weight", hd, &lidx[l].qn)) return false;
    if (!add_f32(b + "post_attention_norm.weight", kDim, &lidx[l].pan)) return false;
    if (!add_f32(b + "ffn_norm.weight", kDim, &lidx[l].fn)) return false;
    if (!add_f32(b + "post_ffw_norm.weight", kDim, &lidx[l].pfn)) return false;
    if (!add_q4(b + "attn_q.weight", qd, kDim, &lidx[l].wq)) return false;
    if (!add_q4(b + "attn_output.weight", kDim, qd, &lidx[l].wo)) return false;
    if (!add_q4_cat(b + "ffn_gate.weight", b + "ffn_up.weight", kFfn, kDim, &lidx[l].fgu)) return false;
    if (!add_q4(b + "ffn_down.weight", kDim, kFfn, &lidx[l].fdn)) return false;
  }

  // Allocate ONE single contiguous VRAM slab for all drafter weights (0 fragmentation!)
  cuda_chk(cudaMalloc(&d_slab_, slab_bytes), "mtp slab alloc");
  auto* base = static_cast<uint8_t*>(d_slab_);

  std::vector<uint8_t> qs_tmp, qs_tmp2;
  std::vector<uint16_t> sc_tmp, sc_tmp2;
  for (size_t pidx = 0; pidx < plan.size(); ++pidx) {
    const auto& pi = plan[pidx];
    if (static_cast<int>(pidx) == i_head && use_shortlist) {
      const uint8_t* src_all = gf.tensor_ptr(*pi.t1);
      const GgmlType wt = pi.t1->type;
      const size_t nblk_row = static_cast<size_t>(pi.K / 32);
      const size_t src_row_bytes = ggml_row_bytes(wt, pi.K);
      qs_tmp.resize(static_cast<size_t>(pi.M) * (pi.K / 2));
      sc_tmp.resize(static_cast<size_t>(pi.M) * nblk_row);
      std::vector<float> f32_tmp;
      if (wt != GgmlType::Q4_0) f32_tmp.resize(static_cast<size_t>(pi.K));
      for (int r = 0; r < pi.M; ++r) {
        const int32_t tid = h_short_to_vocab_[static_cast<size_t>(r)];
        const uint8_t* src_row = src_all + static_cast<size_t>(tid) * src_row_bytes;
        uint8_t* qdst = qs_tmp.data() + static_cast<size_t>(r) * (pi.K / 2);
        uint16_t* sdst = sc_tmp.data() + static_cast<size_t>(r) * nblk_row;
        convert_row_to_q4_0(src_row, wt, pi.K, qdst, sdst, f32_tmp.data());
      }
      cuda_chk(cudaMemcpy(base + pi.qs_off, qs_tmp.data(), qs_tmp.size(), cudaMemcpyHostToDevice), "mtp H2D qs short");
      cuda_chk(cudaMemcpy(base + pi.sc_off, sc_tmp.data(), sc_tmp.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc short");
      d_short_to_vocab_ = reinterpret_cast<int32_t*>(base + short_map_off);
      cuda_chk(cudaMemcpy(d_short_to_vocab_, h_short_to_vocab_.data(),
                          static_cast<size_t>(v_eff_) * sizeof(int32_t), cudaMemcpyHostToDevice), "mtp H2D short map");
    } else if (pi.is_q4) {
      if (pi.t2 == nullptr) {
        convert_matrix_to_q4_0(gf.tensor_ptr(*pi.t1), pi.t1->type, pi.M, pi.K, qs_tmp, sc_tmp);
        cuda_chk(cudaMemcpy(base + pi.qs_off, qs_tmp.data(), qs_tmp.size(), cudaMemcpyHostToDevice), "mtp H2D qs");
        cuda_chk(cudaMemcpy(base + pi.sc_off, sc_tmp.data(), sc_tmp.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc");
      } else {
        const int half_m = pi.M / 2;
        convert_matrix_to_q4_0(gf.tensor_ptr(*pi.t1), pi.t1->type, half_m, pi.K, qs_tmp, sc_tmp);
        convert_matrix_to_q4_0(gf.tensor_ptr(*pi.t2), pi.t2->type, half_m, pi.K, qs_tmp2, sc_tmp2);
        cuda_chk(cudaMemcpy(base + pi.qs_off, qs_tmp.data(), qs_tmp.size(), cudaMemcpyHostToDevice), "mtp H2D qs1");
        cuda_chk(cudaMemcpy(base + pi.qs_off + qs_tmp.size(), qs_tmp2.data(), qs_tmp2.size(), cudaMemcpyHostToDevice), "mtp H2D qs2");
        cuda_chk(cudaMemcpy(base + pi.sc_off, sc_tmp.data(), sc_tmp.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc1");
        cuda_chk(cudaMemcpy(base + pi.sc_off + sc_tmp.size() * 2, sc_tmp2.data(), sc_tmp2.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc2");
      }
    } else {
      cuda_chk(cudaMemcpy(base + pi.f32_off, gf.tensor_ptr(*pi.t1),
                          static_cast<size_t>(pi.M) * sizeof(float), cudaMemcpyHostToDevice), "mtp H2D f32");
    }
  }

  auto bind_q4 = [&](int idx) -> DevQ4 {
    const auto& pi = plan[static_cast<size_t>(idx)];
    return {base + pi.qs_off, reinterpret_cast<__half*>(base + pi.sc_off), pi.M, pi.K};
  };
  auto bind_f32 = [&](int idx) -> float* {
    return reinterpret_cast<float*>(base + plan[static_cast<size_t>(idx)].f32_off);
  };

  pre_proj_ = bind_q4(i_pre);
  post_proj_ = bind_q4(i_post);
  lm_head_ = bind_q4(i_head);
  d_out_norm_ = bind_f32(i_onorm);
  for (int l = 0; l < kNumLayers; ++l) {
    Layer& lw = layers_[l];
    lw.d_attn_norm = bind_f32(lidx[l].an);
    lw.d_q_norm = bind_f32(lidx[l].qn);
    lw.d_post_attn_norm = bind_f32(lidx[l].pan);
    lw.d_ffn_norm = bind_f32(lidx[l].fn);
    lw.d_post_ffw_norm = bind_f32(lidx[l].pfn);
    lw.wq = bind_q4(lidx[l].wq);
    lw.wo = bind_q4(lidx[l].wo);
    lw.ffn_gu = bind_q4(lidx[l].fgu);
    lw.ffn_down = bind_q4(lidx[l].fdn);
  }

  // Scratch slab (~1.1 MiB total, sized for B <= 4 batched Tree-MTP!)
  size_t scr_off = 0;
  auto take_scr = [&](size_t bytes) -> size_t {
    const size_t o = scr_off;
    scr_off += align64(bytes);
    return o;
  };
  const size_t o_in = take_scr(kMaxTreeB * 2 * kBackbone * sizeof(float));
  const size_t o_hs = take_scr(kMaxTreeB * kDim * sizeof(float));
  const size_t o_qr = take_scr(kMaxTreeB * 8192 * sizeof(float));
  const size_t o_qrot = take_scr(kMaxTreeB * 8192 * sizeof(float));
  const size_t o_att = take_scr(kMaxTreeB * 8192 * sizeof(float));
  const size_t o_tmp = take_scr(kMaxTreeB * kDim * sizeof(float));
  const size_t o_fgu = take_scr(kMaxTreeB * 2 * kFfn * sizeof(float));
  const size_t o_xn = take_scr(kMaxTreeB * kDim * sizeof(float));
  const size_t o_xq = take_scr(kMaxTreeB * 8192 * sizeof(int8_t));
  const size_t o_xd = take_scr(kMaxTreeB * 256 * sizeof(float));
  const size_t o_xs = take_scr(kMaxTreeB * 256 * sizeof(int32_t));
  const size_t o_bv = take_scr(kMaxTreeB * mtp::kMtpLmMaxBlocks * 3 * sizeof(float));
  const size_t o_bi = take_scr(kMaxTreeB * mtp::kMtpLmMaxBlocks * 3 * sizeof(int32_t));
  const size_t o_bl = take_scr(kMaxTreeB * mtp::kMtpLmMaxBlocks * sizeof(float));
  const size_t o_ot = take_scr(kMaxTreeB * 3 * sizeof(int32_t));
  const size_t o_op = take_scr(kMaxTreeB * 3 * sizeof(float));
  const size_t o_ps = take_scr(2 * sizeof(int32_t));
  const size_t o_ls = take_scr(sizeof(mtp::MtpLoopState));
  const size_t o_ct = take_scr(kMaxTreeB * sizeof(int32_t));
  const size_t o_rp = take_scr(kMaxTreeB * 256 * sizeof(int32_t));
  const size_t o_mx = take_scr(sizeof(float));
  const size_t o_fh0 = take_scr(kMaxTreeB * kBackbone * sizeof(float));
  const size_t o_fh1 = take_scr(kMaxTreeB * kBackbone * sizeof(float));

  cuda_chk(cudaMalloc(&d_scratch_, scr_off), "mtp scratch alloc");
  auto* sb = static_cast<uint8_t*>(d_scratch_);
  d_in_ = reinterpret_cast<float*>(sb + o_in);
  d_hs_ = reinterpret_cast<float*>(sb + o_hs);
  d_q_raw_ = reinterpret_cast<float*>(sb + o_qr);
  d_q_rot_ = reinterpret_cast<float*>(sb + o_qrot);
  d_att_ = reinterpret_cast<float*>(sb + o_att);
  d_tmp_ = reinterpret_cast<float*>(sb + o_tmp);
  d_ff_gu_ = reinterpret_cast<float*>(sb + o_fgu);
  d_xn_ = reinterpret_cast<float*>(sb + o_xn);
  d_xq_ = reinterpret_cast<int8_t*>(sb + o_xq);
  d_xd_ = reinterpret_cast<float*>(sb + o_xd);
  d_xs_ = reinterpret_cast<int32_t*>(sb + o_xs);
  d_blk_val_ = reinterpret_cast<float*>(sb + o_bv);
  d_blk_idx_ = reinterpret_cast<int32_t*>(sb + o_bi);
  d_blk_lse_ = reinterpret_cast<float*>(sb + o_bl);
  d_out_tok_ = reinterpret_cast<int32_t*>(sb + o_ot);
  d_out_prob_ = reinterpret_cast<float*>(sb + o_op);
  d_pos_seen_ = reinterpret_cast<int32_t*>(sb + o_ps);
  d_loop_state_ = sb + o_ls;
  d_cur_tok_ = reinterpret_cast<int32_t*>(sb + o_ct);
  d_rep_ids_ = reinterpret_cast<int32_t*>(sb + o_rp);
  d_max_out_ = reinterpret_cast<float*>(sb + o_mx);
  d_front_h_[0] = reinterpret_cast<float*>(sb + o_fh0);
  d_front_h_[1] = reinterpret_cast<float*>(sb + o_fh1);

  cuda_chk(cudaMallocHost(&h_emb_, kMaxTreeB * kBackbone * sizeof(float)), "mtp pin h_emb");
  cuda_chk(cudaMallocHost(&h_tok_, kMaxTreeB * 3 * sizeof(int32_t)), "mtp pin h_tok");
  cuda_chk(cudaMallocHost(&h_prob_, kMaxTreeB * 3 * sizeof(float)), "mtp pin h_prob");
  cuda_chk(cudaMallocHost(&h_pos_seen_, 2 * sizeof(int32_t)), "mtp pin h_pos_seen");
  cuda_chk(cudaMallocHost(&h_loop_state_, sizeof(mtp::MtpLoopState)), "mtp pin h_loop_state");
  cuda_chk(cudaMallocHost(&h_cur_tok_, kMaxTreeB * sizeof(int32_t)), "mtp pin h_cur_tok");
  cuda_chk(cudaMallocHost(&h_rep_ids_, kMaxTreeB * 256 * sizeof(int32_t)), "mtp pin h_rep_ids");
  cuda_chk(cudaMallocHost(&h_stoch_pkt_, kMaxTreeB * sizeof(mtp::StochCandPacket)), "mtp pin h_stoch_pkt");

  vram_bytes_ = slab_bytes + scr_off;
  load_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  loaded_ = true;
  if (use_shortlist) {
    const double saved_mib = static_cast<double>(kVocab - v_eff_) * (512.0 + 64.0) / (1024.0 * 1024.0);
    std::printf("[g4x] MTP Drafter loaded in %.2fs | vram=%.1f MiB (FR-Spec vocab=%d/%d, saved=%.1f MiB + Tree-MTP B<=4)\n",
                load_sec_, vram_bytes_ / (1024.0 * 1024.0), v_eff_, kVocab, saved_mib);
  } else {
    std::printf("[g4x] MTP Drafter loaded in %.2fs | vram=%.1f MiB (Q4_0 split-aligned + online softmax + Tree-MTP B<=4)\n",
                load_sec_, vram_bytes_ / (1024.0 * 1024.0));
  }
  return true;
}

int MtpDrafter::draft_tokens(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                             int pos0, int max_k, float p_min,
                             std::vector<int32_t>& out_tokens,
                             double* draft_ms_out) {
  out_tokens.clear();
  if (!loaded_ || max_k <= 0 || pos0 < 1) return 0;

  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  const int seen = pos0 - 1;
  const float emb_scale = std::sqrt(static_cast<float>(kBackbone));

  // Initial h state comes from target's post-final-norm hidden state at pos0 - 1!
  cuda_chk(cudaMemcpyAsync(d_in_ + kBackbone, d_tap_row, kBackbone * sizeof(float),
                           cudaMemcpyDeviceToDevice, s), "mtp D2D tap");

  const auto kv_swa = target.shared_kv_view(28);
  const auto kv_glob = target.shared_kv_view(29);
  const int8_t* key_swa = kv_swa.is_tq ? reinterpret_cast<const int8_t*>(kv_swa.v_tq4) : kv_swa.v_i8;
  const int8_t* key_glob = kv_glob.is_tq ? reinterpret_cast<const int8_t*>(kv_glob.v_tq4) : kv_glob.v_i8;

  // Fast path: CUDA 13.1 Conditional WHILE + IF Graph (1 launch + 1 sync for ALL 1..max_k steps,
  // zero-copy GPU embedding lookup, skips post_proj on final step!)
  const uint8_t* d_emb_u8_zc = target.emb_u8_dev();
  const uint16_t* d_emb_sc_zc = target.emb_scale_dev();
  if (!cond_graph_failed_ && d_emb_u8_zc && d_emb_sc_zc && max_k <= 16) {
    auto* d_st = static_cast<mtp::MtpLoopState*>(d_loop_state_);
    auto* h_st = static_cast<mtp::MtpLoopState*>(h_loop_state_);

    if (!graph_loop_exec_ || cap_loop_kv_swa_ != key_swa || cap_loop_kv_glob_ != key_glob ||
        cap_loop_emb_u8_ != d_emb_u8_zc) {
      if (graph_loop_exec_) { cudaGraphExecDestroy(graph_loop_exec_); graph_loop_exec_ = nullptr; }
      if (graph_loop_) { cudaGraphDestroy(graph_loop_); graph_loop_ = nullptr; }
      ops::init_rope_tables();
      if (kv_swa.is_tq || kv_glob.is_tq) tq::init_tq_rope_tables();
      cuda_chk(cudaStreamSynchronize(s), "mtp loop sync before capture");

      const char* fail_step = "ok";
      cudaError_t ge = cudaGraphCreate(&graph_loop_, 0);
      if (ge != cudaSuccess) fail_step = "cudaGraphCreate";
      cudaGraphConditionalHandle while_h = 0, post_h = 0;
      if (ge == cudaSuccess) { ge = cudaGraphConditionalHandleCreate(&while_h, graph_loop_, 1, cudaGraphCondAssignDefault); if (ge != cudaSuccess) fail_step = "handle_while"; }
      if (ge == cudaSuccess) { ge = cudaGraphConditionalHandleCreate(&post_h, graph_loop_, 0, cudaGraphCondAssignDefault); if (ge != cudaSuccess) fail_step = "handle_post"; }

      cudaGraph_t while_body = nullptr;
      cudaGraphNode_t while_node = nullptr;
      if (ge == cudaSuccess) {
        cudaGraphNodeParams wp{};
        wp.type = cudaGraphNodeTypeConditional;
        wp.conditional.handle = while_h;
        wp.conditional.type = cudaGraphCondTypeWhile;
        wp.conditional.size = 1;
        wp.conditional.phGraph_out = nullptr;
        ge = cudaGraphAddNode(&while_node, graph_loop_, nullptr, nullptr, 0, &wp);
        if (ge != cudaSuccess) fail_step = "add_while_node";
        else if (!wp.conditional.phGraph_out || !wp.conditional.phGraph_out[0]) { ge = cudaErrorInvalidValue; fail_step = "while_body_null"; }
        else while_body = wp.conditional.phGraph_out[0];
      }

      cudaGraph_t step_graph = nullptr;
      if (ge == cudaSuccess) {
        ge = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (ge != cudaSuccess) fail_step = "begin_cap_step";
      }
      if (ge == cudaSuccess) {
        mtp::launch_embed_lookup_i8_scaled(d_emb_u8_zc, d_emb_sc_zc, &d_st->cur_tok, kBackbone, emb_scale, d_in_, s);
        mtp::launch_quantize_q8_1(d_in_, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_gemv(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, d_xq_, d_xd_, d_xs_, d_hs_, s);
        mtp::launch_rms_norm_q8_1(d_hs_, layers_[0].d_attn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
        for (int l = 0; l < kNumLayers; ++l) {
          const Layer& lw = layers_[l];
          const auto& kv = lw.is_global ? kv_glob : kv_swa;
          mtp::launch_q4_0_gemv(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
          ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                       d_q_rot_, s, &d_st->pos_seen[0]);
          float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
          if (kv.is_tq) {
            tq::launch_gqa_attn_tq4(
                d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
                1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
                d_att_, split_buf, s, &d_st->pos_seen[1]);
          } else {
            ops::launch_gqa_attn_i8(
                d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
                1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
                d_att_, split_buf, s, &d_st->pos_seen[1]);
          }
          mtp::launch_quantize_q8_1(d_att_, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
          mtp::launch_q4_0_gemv(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
          mtp::launch_res_add_norm_scale_next_q8_1(
              d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
          mtp::launch_q4_0_gemv(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
          mtp::launch_gelu_mul_q8_1(d_ff_gu_, d_ff_gu_ + kFfn, kFfn, d_xq_, d_xd_, d_xs_, s);
          mtp::launch_q4_0_gemv(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
          const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
          mtp::launch_res_add_norm_scale_next_q8_1(
              d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
        }
        mtp::launch_q4_0_lm_head_argmax_prob(
            lm_head_.qs, lm_head_.sc, v_eff_, kDim, d_xq_, d_xd_, d_xs_,
            d_blk_val_, d_blk_idx_, d_blk_lse_, d_out_tok_, d_out_prob_, s, d_short_to_vocab_);
        ge = cudaStreamEndCapture(s, &step_graph);
        if (ge != cudaSuccess) fail_step = "end_cap_step";
      }

      cudaGraph_t post_graph = nullptr;
      if (ge == cudaSuccess) {
        ge = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (ge == cudaSuccess) {
          mtp::launch_q4_0_gemv(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K,
                                d_xq_, d_xd_, d_xs_, d_in_ + kBackbone, s);
          ge = cudaStreamEndCapture(s, &post_graph);
          if (ge != cudaSuccess) fail_step = "end_cap_post";
        } else {
          fail_step = "begin_cap_post";
        }
      }

      if (ge == cudaSuccess) {
        cudaGraphNode_t step_node = nullptr;
        ge = cudaGraphAddChildGraphNode(&step_node, while_body, nullptr, 0, step_graph);
        if (ge != cudaSuccess) fail_step = "add_step_child";

        cudaGraphNode_t gate_node = nullptr;
        if (ge == cudaSuccess) {
          mtp::add_mtp_step_gate_node(while_body, &step_node, 1,
                                      d_st, d_out_tok_, d_out_prob_, while_h, post_h, &gate_node);
          ge = cudaGetLastError();
          if (ge != cudaSuccess) fail_step = "add_gate_node";
        }

        cudaGraph_t if_body = nullptr;
        cudaGraphNode_t if_node = nullptr;
        if (ge == cudaSuccess) {
          cudaGraphNodeParams ip{};
          ip.type = cudaGraphNodeTypeConditional;
          ip.conditional.handle = post_h;
          ip.conditional.type = cudaGraphCondTypeIf;
          ip.conditional.size = 1;
          ip.conditional.phGraph_out = nullptr;
          ge = cudaGraphAddNode(&if_node, while_body, &gate_node, nullptr, 1, &ip);
          if (ge != cudaSuccess) fail_step = "add_if_node";
          else if (!ip.conditional.phGraph_out || !ip.conditional.phGraph_out[0]) { ge = cudaErrorInvalidValue; fail_step = "if_body_null"; }
          else if_body = ip.conditional.phGraph_out[0];
        }
        if (ge == cudaSuccess) {
          cudaGraphNode_t post_node = nullptr;
          ge = cudaGraphAddChildGraphNode(&post_node, if_body, nullptr, 0, post_graph);
          if (ge != cudaSuccess) fail_step = "add_post_child";
        }
      }
      if (step_graph) cudaGraphDestroy(step_graph);
      if (post_graph) cudaGraphDestroy(post_graph);

      if (ge == cudaSuccess) {
        ge = cudaGraphInstantiate(&graph_loop_exec_, graph_loop_, nullptr, nullptr, 0);
        if (ge != cudaSuccess) fail_step = "instantiate";
      }
      if (ge != cudaSuccess) {
        std::fprintf(stderr, "[g4x MTP] Conditional WHILE graph unavailable at %s (%s); using host-loop graph fallback\n",
                     fail_step, cudaGetErrorString(ge));
        if (graph_loop_exec_) { cudaGraphExecDestroy(graph_loop_exec_); graph_loop_exec_ = nullptr; }
        if (graph_loop_) { cudaGraphDestroy(graph_loop_); graph_loop_ = nullptr; }
        cond_graph_failed_ = true;
      } else {
        cap_loop_kv_swa_ = key_swa;
        cap_loop_kv_glob_ = key_glob;
        cap_loop_emb_u8_ = d_emb_u8_zc;
        std::printf("[g4x MTP] Conditional WHILE+IF graph active (1 launch / all draft steps)\n");
      }
    }

    if (graph_loop_exec_) {
      h_st->pos_seen[0] = pos0;
      h_st->pos_seen[1] = seen;
      h_st->cur_tok = anchor;
      h_st->step = 0;
      h_st->n_out = 0;
      h_st->max_k = max_k;
      h_st->p_min = p_min;
      h_st->cum_prob = 1.0f;
      cuda_chk(cudaMemcpyAsync(d_st, h_st, offsetof(mtp::MtpLoopState, out_tokens),
                               cudaMemcpyHostToDevice, s), "mtp loop H2D state");
      cuda_chk(cudaGraphLaunch(graph_loop_exec_, s), "mtp loop graph launch");
      cuda_chk(cudaMemcpyAsync(&h_st->n_out, &d_st->n_out,
                               sizeof(mtp::MtpLoopState) - offsetof(mtp::MtpLoopState, n_out),
                               cudaMemcpyDeviceToHost, s), "mtp loop D2H out");
      cuda_chk(cudaStreamSynchronize(s), "mtp loop sync");
      const int n_out = std::max(0, std::min(max_k, h_st->n_out));
      out_tokens.assign(h_st->out_tokens, h_st->out_tokens + n_out);
      if (draft_ms_out) {
        *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
      return n_out;
    }
  }

  // Upload {pos0, seen} once for all draft steps (used indirectly inside CUDA Graph!)
  h_pos_seen_[0] = pos0;
  h_pos_seen_[1] = seen;
  cuda_chk(cudaMemcpyAsync(d_pos_seen_, h_pos_seen_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s), "mtp H2D pos");

  // Lazily capture the entire 34-kernel MTP draft step into ONE single CUDA Graph!
  if (!graph_exec_ || cap_kv_swa_ != key_swa || cap_kv_glob_ != key_glob) {
    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    // Ensure RoPE constant tables are initialized BEFORE stream capture!
    ops::init_rope_tables();
    if (kv_swa.is_tq || kv_glob.is_tq) tq::init_tq_rope_tables();
    cuda_chk(cudaStreamSynchronize(s), "mtp sync before graph capture");
    cuda_chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mtp begin capture");
    cuda_chk(cudaMemcpyAsync(d_in_, h_emb_, kBackbone * sizeof(float), cudaMemcpyHostToDevice, s), "cap H2D emb");
    mtp::launch_quantize_q8_1(d_in_, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
    mtp::launch_q4_0_gemv(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, d_xq_, d_xd_, d_xs_, d_hs_, s);
    mtp::launch_rms_norm_q8_1(d_hs_, layers_[0].d_attn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
    for (int l = 0; l < kNumLayers; ++l) {
      const Layer& lw = layers_[l];
      const auto& kv = lw.is_global ? kv_glob : kv_swa;
      mtp::launch_q4_0_gemv(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
      ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                   d_q_rot_, s, d_pos_seen_);
      float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
      if (kv.is_tq) {
        tq::launch_gqa_attn_tq4(
            d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
            1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1);
      } else {
        ops::launch_gqa_attn_i8(
            d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
            1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1);
      }
      mtp::launch_quantize_q8_1(d_att_, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
      mtp::launch_gelu_mul_q8_1(d_ff_gu_, d_ff_gu_ + kFfn, kFfn, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
    }
    mtp::launch_q4_0_lm_head_argmax_prob(
        lm_head_.qs, lm_head_.sc, v_eff_, kDim, d_xq_, d_xd_, d_xs_,
        d_blk_val_, d_blk_idx_, d_blk_lse_, d_out_tok_, d_out_prob_, s, d_short_to_vocab_);
    mtp::launch_q4_0_gemv(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K,
                          d_xq_, d_xd_, d_xs_, d_in_ + kBackbone, s);
    cuda_chk(cudaMemcpyAsync(h_tok_, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "cap D2H tok");
    cuda_chk(cudaMemcpyAsync(h_prob_, d_out_prob_, sizeof(float), cudaMemcpyDeviceToHost, s), "cap D2H prob");
    cuda_chk(cudaStreamEndCapture(s, &graph_), "mtp end capture");
    cuda_chk(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0), "mtp graph instantiate");
    cap_kv_swa_ = key_swa;
    cap_kv_glob_ = key_glob;
  }

  int32_t cur_tok = anchor;
  float cum_prob = 1.0f;
  for (int step = 0; step < max_k; ++step) {
    // 1. Embed cur_tok using target's embed_tokens * sqrt(2816) -> pinned h_emb_
    int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), cur_tok, kBackbone, h_emb_);
    for (int i = 0; i < kBackbone; ++i) h_emb_[i] *= emb_scale;

    // 2. Replay entire 34-kernel MTP draft step + H2D/D2H in ONE single CUDA Graph launch!
    cuda_chk(cudaGraphLaunch(graph_exec_, s), "mtp graph launch");
    cuda_chk(cudaStreamSynchronize(s), "mtp sync step");

    const float prob = *h_prob_;
    cum_prob *= prob;
    // Keep-and-stop cumulative confidence gating:
    // We already paid ~0.6ms to compute *h_tok_. Keep it if it still has decent survival probability
    // (>= 0.35, or >= 0.25 on step 0), and only spend another draft step if cum_prob >= p_min!
    if (p_min > 0.0f) {
      const float keep_floor = (step == 0) ? std::min(0.25f, std::max(0.15f, p_min * 0.55f))
                                           : std::min(0.35f, std::max(0.18f, p_min * 0.65f));
      const float cum_floor = std::min(0.15f, std::max(0.06f, p_min * 0.35f));
      if (prob >= keep_floor && cum_prob >= cum_floor) {
        cur_tok = *h_tok_;
        out_tokens.push_back(cur_tok);
      }
      if (cum_prob < p_min) break;
    } else {
      cur_tok = *h_tok_;
      out_tokens.push_back(cur_tok);
    }
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

int MtpDrafter::draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                                        int pos0, int max_k, const SamplingParams& sp, uint64_t& rng_state,
                                        const std::vector<int32_t>& history,
                                        int32_t eos_id, int32_t turn_end_id,
                                        std::vector<int32_t>& out_tokens,
                                        std::vector<SparseDist>& out_q_dists,
                                        double* draft_ms_out) {
  out_tokens.clear();
  out_q_dists.clear();
  if (!loaded_ || max_k <= 0 || pos0 < 1) return 0;

  float* d_logits_scratch = target.d_scratch_logits();
  float* h_logits_buf = target.h_batch_logits_buf();
  if (!d_logits_scratch || !h_logits_buf) return 0;

  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  const int seen = pos0 - 1;
  const float emb_scale = std::sqrt(static_cast<float>(kBackbone));

  cuda_chk(cudaMemcpyAsync(d_in_ + kBackbone, d_tap_row, kBackbone * sizeof(float),
                           cudaMemcpyDeviceToDevice, s), "mtp stoch D2D tap");

  const auto kv_swa = target.shared_kv_view(28);
  const auto kv_glob = target.shared_kv_view(29);
  const int8_t* key_swa = kv_swa.is_tq ? reinterpret_cast<const int8_t*>(kv_swa.v_tq4) : kv_swa.v_i8;
  const int8_t* key_glob = kv_glob.is_tq ? reinterpret_cast<const int8_t*>(kv_glob.v_tq4) : kv_glob.v_i8;
  const uint8_t* d_emb_u8_zc = target.emb_u8_dev();
  const uint16_t* d_emb_sc_zc = target.emb_scale_dev();
  const bool use_zc_emb = (d_emb_u8_zc != nullptr && d_emb_sc_zc != nullptr);

  h_pos_seen_[0] = pos0;
  h_pos_seen_[1] = seen;
  cuda_chk(cudaMemcpyAsync(d_pos_seen_, h_pos_seen_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s), "mtp stoch H2D pos");

  if (!graph_stoch_exec_ || cap_stoch_kv_swa_ != key_swa || cap_stoch_kv_glob_ != key_glob ||
      cap_stoch_d_logits_ != d_logits_scratch || cap_stoch_h_logits_ != h_logits_buf ||
      cap_stoch_emb_u8_ != d_emb_u8_zc) {
    if (graph_stoch_exec_) { cudaGraphExecDestroy(graph_stoch_exec_); graph_stoch_exec_ = nullptr; }
    if (graph_stoch_) { cudaGraphDestroy(graph_stoch_); graph_stoch_ = nullptr; }
    ops::init_rope_tables();
    if (kv_swa.is_tq || kv_glob.is_tq) tq::init_tq_rope_tables();
    cuda_chk(cudaStreamSynchronize(s), "mtp stoch sync before capture");
    cuda_chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mtp stoch begin capture");
    if (use_zc_emb) {
      cuda_chk(cudaMemcpyAsync(d_cur_tok_, h_cur_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, s), "cap stoch H2D tok");
      mtp::launch_embed_lookup_i8_scaled(d_emb_u8_zc, d_emb_sc_zc, d_cur_tok_, kBackbone, emb_scale, d_in_, s);
    } else {
      cuda_chk(cudaMemcpyAsync(d_in_, h_emb_, kBackbone * sizeof(float), cudaMemcpyHostToDevice, s), "cap stoch H2D emb");
    }
    mtp::launch_quantize_q8_1(d_in_, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
    mtp::launch_q4_0_gemv(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, d_xq_, d_xd_, d_xs_, d_hs_, s);
    mtp::launch_rms_norm_q8_1(d_hs_, layers_[0].d_attn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
    for (int l = 0; l < kNumLayers; ++l) {
      const Layer& lw = layers_[l];
      const auto& kv = lw.is_global ? kv_glob : kv_swa;
      mtp::launch_q4_0_gemv(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
      ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                   d_q_rot_, s, d_pos_seen_);
      float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
      if (kv.is_tq) {
        tq::launch_gqa_attn_tq4(
            d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
            1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1);
      } else {
        ops::launch_gqa_attn_i8(
            d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
            1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1);
      }
      mtp::launch_quantize_q8_1(d_att_, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
      mtp::launch_gelu_mul_q8_1(d_ff_gu_, d_ff_gu_ + kFfn, kFfn, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
    }
    mtp::launch_q4_0_lm_head_logits(
        lm_head_.qs, lm_head_.sc, v_eff_, kDim, d_xq_, d_xd_, d_xs_, d_logits_scratch, s);
    mtp::launch_q4_0_gemv(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K,
                          d_xq_, d_xd_, d_xs_, d_in_ + kBackbone, s);
    cuda_chk(cudaStreamEndCapture(s, &graph_stoch_), "mtp stoch end capture");
    cuda_chk(cudaGraphInstantiate(&graph_stoch_exec_, graph_stoch_, nullptr, nullptr, 0), "mtp stoch instantiate");
    cap_stoch_kv_swa_ = key_swa;
    cap_stoch_kv_glob_ = key_glob;
    cap_stoch_d_logits_ = d_logits_scratch;
    cap_stoch_h_logits_ = h_logits_buf;
    cap_stoch_emb_u8_ = d_emb_u8_zc;
  }

  std::vector<int32_t> hist_tail;
  if (sp.repeat_last_n > 0 && !history.empty()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t start = (history.size() > keep_n) ? (history.size() - keep_n) : 0;
    hist_tail.assign(history.begin() + static_cast<ptrdiff_t>(start), history.end());
  }
  hist_tail.reserve(hist_tail.size() + static_cast<size_t>(max_k));
  out_tokens.reserve(static_cast<size_t>(max_k));
  out_q_dists.reserve(static_cast<size_t>(max_k));

  // Alias StochCandPacket right after d_logits_scratch inside 36 MiB Union Arena A (0 extra VRAM!).
  auto* d_pkt = reinterpret_cast<mtp::StochCandPacket*>(d_logits_scratch + v_eff_);
  auto* h_pkt = static_cast<mtp::StochCandPacket*>(h_stoch_pkt_);

  const float step1_thr = std::clamp(0.46f - 0.25f * stoch_acc_ema_, 0.36f, 0.44f);
  const int eff_max_k = (stoch_acc_ema_ < 0.25f) ? std::min(max_k, 3)
                      : (stoch_acc_ema_ < 0.35f) ? std::min(max_k, 4)
                                                 : max_k;

  const bool use_short = (d_short_to_vocab_ != nullptr);
  int32_t cur_tok = anchor;
  float cum_conf = 1.0f;
  std::vector<int32_t> uniq_rep;
  for (int step = 0; step < eff_max_k; ++step) {
    if (use_zc_emb) {
      *h_cur_tok_ = cur_tok;
    } else {
      int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), cur_tok, kBackbone, h_emb_);
      for (int i = 0; i < kBackbone; ++i) h_emb_[i] *= emb_scale;
    }

    cuda_chk(cudaGraphLaunch(graph_stoch_exec_, s), "mtp stoch graph launch");

    // Apply deduplicated repeat/presence penalty on GPU so compaction sees exact penalized logits!
    bool rep_gpu_ok = (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f);
    if (rep_gpu_ok && sp.has_penalties() && !hist_tail.empty()) {
      const size_t start = (hist_tail.size() > static_cast<size_t>(sp.repeat_last_n))
                               ? (hist_tail.size() - static_cast<size_t>(sp.repeat_last_n))
                               : 0;
      uniq_rep.clear();
      uniq_rep.reserve(hist_tail.size() - start);
      for (size_t i = start; i < hist_tail.size(); ++i) {
        const int32_t tid = hist_tail[i];
        if (tid >= 0 && tid < kVocab) {
          const int32_t mapped = use_short ? vocab_to_short_[static_cast<size_t>(tid)] : tid;
          if (mapped >= 0) uniq_rep.push_back(mapped);
        }
      }
      std::sort(uniq_rep.begin(), uniq_rep.end());
      uniq_rep.erase(std::unique(uniq_rep.begin(), uniq_rep.end()), uniq_rep.end());
      if (uniq_rep.size() <= 256) {
        if (!uniq_rep.empty()) {
          std::memcpy(h_rep_ids_, uniq_rep.data(), uniq_rep.size() * sizeof(int32_t));
          cuda_chk(cudaMemcpyAsync(d_rep_ids_, h_rep_ids_, uniq_rep.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s), "mtp stoch H2D rep");
          mtp::launch_apply_repeat_penalty(d_logits_scratch, v_eff_, d_rep_ids_,
                                           static_cast<int>(uniq_rep.size()), sp.repeat_penalty, s,
                                           sp.presence_penalty);
        }
      } else {
        rep_gpu_ok = false;
      }
    }

    SparseDist q_dist;
    if (rep_gpu_ok) {
      mtp::launch_logits_compact_cutoff(d_logits_scratch, v_eff_, sp.temperature,
                                        d_blk_val_, d_max_out_, d_pkt, s, sp.min_p);
      cuda_chk(cudaMemcpyAsync(h_pkt, d_pkt, sizeof(mtp::StochCandPacket), cudaMemcpyDeviceToHost, s),
               "mtp stoch D2H pkt");
      cuda_chk(cudaStreamSynchronize(s), "mtp stoch sync pkt");
      if (h_pkt->count <= mtp::kStochMaxCand) {
        if (use_short) {
          for (int i = 0; i < h_pkt->count; ++i) {
            h_pkt->ids[i] = h_short_to_vocab_[static_cast<size_t>(h_pkt->ids[i])];
          }
        }
        build_sparse_dist_from_cands(h_pkt->vals, h_pkt->ids, h_pkt->count, sp, q_dist);
      } else {
        cuda_chk(cudaMemcpyAsync(h_logits_buf, d_logits_scratch, static_cast<size_t>(v_eff_) * sizeof(float),
                                 cudaMemcpyDeviceToHost, s), "mtp stoch fallback D2H");
        cuda_chk(cudaStreamSynchronize(s), "mtp stoch fallback sync");
        build_sparse_dist(h_logits_buf, v_eff_, sp, nullptr, 0, q_dist);
        if (use_short) {
          for (auto& it : q_dist.items) it.id = h_short_to_vocab_[static_cast<size_t>(it.id)];
        }
      }
    } else {
      cuda_chk(cudaMemcpyAsync(h_logits_buf, d_logits_scratch, static_cast<size_t>(v_eff_) * sizeof(float),
                               cudaMemcpyDeviceToHost, s), "mtp stoch full D2H");
      cuda_chk(cudaStreamSynchronize(s), "mtp stoch full sync");
      if (use_short) {
        const size_t keep_n = static_cast<size_t>(std::max(0, sp.repeat_last_n));
        const size_t start = (hist_tail.size() > keep_n) ? (hist_tail.size() - keep_n) : 0;
        std::vector<int32_t> short_hist;
        short_hist.reserve(hist_tail.size() - start);
        for (size_t i = start; i < hist_tail.size(); ++i) {
          const int32_t tid = hist_tail[i];
          if (tid >= 0 && tid < kVocab && vocab_to_short_[static_cast<size_t>(tid)] >= 0) {
            short_hist.push_back(vocab_to_short_[static_cast<size_t>(tid)]);
          }
        }
        build_sparse_dist(h_logits_buf, v_eff_, sp, short_hist.data(), short_hist.size(), q_dist);
        for (auto& it : q_dist.items) it.id = h_short_to_vocab_[static_cast<size_t>(it.id)];
      } else {
        build_sparse_dist(h_logits_buf, v_eff_, sp, hist_tail.data(), hist_tail.size(), q_dist);
      }
    }

    if (q_dist.items.empty()) break;
    const float p1 = q_dist.items[0].prob;
    const int32_t sampled = sample_from_dist(q_dist, rng_state);
    const float q_s = q_dist.prob_of(sampled);
    cum_conf *= std::min(1.0f, 0.22f + 0.78f * std::sqrt(std::max(0.0f, p1 * q_s)));
    out_tokens.push_back(sampled);
    out_q_dists.push_back(std::move(q_dist));
    hist_tail.push_back(sampled);
    cur_tok = sampled;
    if (sampled == eos_id || sampled == turn_end_id) break;
    if (step == 0 && cum_conf < 0.28f) break;
    if (step >= 1 && cum_conf < step1_thr) break;
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

bool MtpDrafter::draft_tree(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                            int pos0, int max_nodes, int max_depth, SpecTree& out_tree,
                            double* draft_ms_out) {
  out_tree = SpecTree{};
  if (!loaded_ || pos0 < 1) return false;
  max_nodes = std::clamp(max_nodes, 2, spec::kMaxVerifyRows);
  max_depth = std::clamp(max_depth, 1, 8);

  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  ops::init_rope_tables();
  const auto kv_swa = target.shared_kv_view(28);
  const auto kv_glob = target.shared_kv_view(29);
  if (kv_swa.is_tq || kv_glob.is_tq) tq::init_tq_rope_tables();

  const int seen = pos0 - 1;
  const float emb_scale = std::sqrt(static_cast<float>(kBackbone));
  const uint8_t* d_emb_u8_zc = target.emb_u8_dev();
  const uint16_t* d_emb_sc_zc = target.emb_scale_dev();
  const bool use_zc_emb = (d_emb_u8_zc != nullptr && d_emb_sc_zc != nullptr);

  const int8_t* key_swa = kv_swa.is_tq ? reinterpret_cast<const int8_t*>(kv_swa.v_tq4) : kv_swa.v_i8;
  const int8_t* key_glob = kv_glob.is_tq ? reinterpret_cast<const int8_t*>(kv_glob.v_tq4) : kv_glob.v_i8;

  // Lazily capture CUDA Graphs for Skinny Tree-MTP frontier sizes B = 1 and B = 2!
  if (use_zc_emb && (!graph_tree_exec_[0] || !graph_tree_exec_[1] ||
                     cap_tree_kv_swa_ != key_swa || cap_tree_kv_glob_ != key_glob ||
                     cap_tree_emb_u8_ != d_emb_u8_zc)) {
    for (int i = 0; i < 2; ++i) {
      if (graph_tree_exec_[i]) { cudaGraphExecDestroy(graph_tree_exec_[i]); graph_tree_exec_[i] = nullptr; }
      if (graph_tree_[i]) { cudaGraphDestroy(graph_tree_[i]); graph_tree_[i] = nullptr; }
    }
    cuda_chk(cudaStreamSynchronize(s), "mtp tree sync before capture");
    for (int B = 1; B <= 2; ++B) {
      cuda_chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mtp tree begin cap");
      cuda_chk(cudaMemcpyAsync(d_cur_tok_, h_cur_tok_, static_cast<size_t>(B) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s), "cap tree H2D toks");
      mtp::launch_embed_lookup_i8_scaled_batch(d_emb_u8_zc, d_emb_sc_zc, d_cur_tok_,
                                               B, kBackbone, emb_scale, d_in_, 2 * kBackbone, s);
      mtp::launch_quantize_q8_1_batch(d_in_, B, 2 * kBackbone, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_mm_batch(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, B, d_xq_, d_xd_, d_xs_, d_hs_, s);
      mtp::launch_rms_norm_q8_1_batch(d_hs_, layers_[0].d_attn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
      for (int l = 0; l < kNumLayers; ++l) {
        const Layer& lw = layers_[l];
        const auto& kv = lw.is_global ? kv_glob : kv_swa;
        mtp::launch_q4_0_mm_batch(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, B, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
        ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                     d_q_rot_, s, d_pos_seen_, B);
        float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
        if (kv.is_tq) {
          tq::launch_gqa_attn_tq4(
              d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
              B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
              d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
        } else {
          ops::launch_gqa_attn_i8(
              d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
              B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
              d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
        }
        mtp::launch_quantize_q8_1_batch(d_att_, B, lw.wo.K, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
        mtp::launch_res_add_norm_scale_next_q8_1_batch(
            d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, B, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
        mtp::launch_gelu_mul_q8_1_batch(d_ff_gu_, d_ff_gu_ + kFfn, B, kFfn, 2 * kFfn, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
        const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
        mtp::launch_res_add_norm_scale_next_q8_1_batch(
            d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      }
      mtp::launch_q4_0_lm_head_top3_prob_batch(
          lm_head_.qs, lm_head_.sc, v_eff_, kDim, B, d_short_to_vocab_,
          d_xq_, d_xd_, d_xs_, d_blk_val_, d_blk_idx_, d_blk_lse_, d_out_tok_, d_out_prob_, s);
      mtp::launch_q4_0_mm_batch(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K, B,
                                d_xq_, d_xd_, d_xs_, d_front_h_[0], s);
      cuda_chk(cudaMemcpyAsync(h_tok_, d_out_tok_, static_cast<size_t>(B) * 3 * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s), "cap tree D2H toks");
      cuda_chk(cudaMemcpyAsync(h_prob_, d_out_prob_, static_cast<size_t>(B) * 3 * sizeof(float),
                               cudaMemcpyDeviceToHost, s), "cap tree D2H probs");
      cuda_chk(cudaStreamEndCapture(s, &graph_tree_[B - 1]), "mtp tree end cap");
      cuda_chk(cudaGraphInstantiate(&graph_tree_exec_[B - 1], graph_tree_[B - 1], nullptr, nullptr, 0),
               "mtp tree instantiate");
    }
    cap_tree_kv_swa_ = key_swa;
    cap_tree_kv_glob_ = key_glob;
    cap_tree_emb_u8_ = d_emb_u8_zc;
  }

  out_tree.n_nodes = 1;
  out_tree.tokens[0] = anchor;
  out_tree.parent[0] = -1;
  out_tree.depth[0] = 0;
  out_tree.mask[0] = 1u;
  out_tree.joint_prob[0] = 1.0f;

  h_pos_seen_[0] = pos0;
  h_pos_seen_[1] = seen;
  cuda_chk(cudaMemcpyAsync(d_pos_seen_, h_pos_seen_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s),
           "mtp tree H2D pos");

  struct FrontNode { int node_idx; int32_t tok; float joint_prob; int h_slot; };
  std::vector<FrontNode> frontier = {{0, anchor, 1.0f, 0}};

  for (int d = 0; d < max_depth && out_tree.n_nodes < max_nodes && !frontier.empty(); ++d) {
    const int B = static_cast<int>(frontier.size());
    if (d == 0) {
      cuda_chk(cudaMemcpyAsync(d_in_ + kBackbone, d_tap_row, kBackbone * sizeof(float),
                               cudaMemcpyDeviceToDevice, s), "mtp tree D2D root h");
    } else {
      // Save previous launch output d_front_h_[0] -> d_front_h_[1] so graph can safely overwrite d_front_h_[0]
      cuda_chk(cudaMemcpyAsync(d_front_h_[1], d_front_h_[0], 2 * kBackbone * sizeof(float),
                               cudaMemcpyDeviceToDevice, s), "mtp tree swap h");
      for (int b = 0; b < B; ++b) {
        cuda_chk(cudaMemcpyAsync(d_in_ + static_cast<size_t>(b) * 2 * kBackbone + kBackbone,
                                 d_front_h_[1] + static_cast<size_t>(frontier[static_cast<size_t>(b)].h_slot) * kBackbone,
                                 kBackbone * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp tree D2D h");
      }
    }

    if (use_zc_emb && B <= 2 && graph_tree_exec_[B - 1]) {
      for (int b = 0; b < B; ++b) h_cur_tok_[b] = frontier[static_cast<size_t>(b)].tok;
      cuda_chk(cudaGraphLaunch(graph_tree_exec_[B - 1], s), "mtp tree graph launch");
      cuda_chk(cudaStreamSynchronize(s), "mtp tree graph sync");
    } else {
      for (int b = 0; b < B; ++b) {
        float* dst = h_emb_ + static_cast<size_t>(b) * kBackbone;
        int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), frontier[static_cast<size_t>(b)].tok, kBackbone, dst);
        for (int i = 0; i < kBackbone; ++i) dst[i] *= emb_scale;
        cuda_chk(cudaMemcpyAsync(d_in_ + static_cast<size_t>(b) * 2 * kBackbone, dst,
                                 kBackbone * sizeof(float), cudaMemcpyHostToDevice, s), "mtp tree H2D emb");
      }
      mtp::launch_quantize_q8_1_batch(d_in_, B, 2 * kBackbone, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_mm_batch(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, B, d_xq_, d_xd_, d_xs_, d_hs_, s);
      mtp::launch_rms_norm_q8_1_batch(d_hs_, layers_[0].d_attn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
      for (int l = 0; l < kNumLayers; ++l) {
        const Layer& lw = layers_[l];
        const auto& kv = lw.is_global ? kv_glob : kv_swa;
        mtp::launch_q4_0_mm_batch(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, B, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
        ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                     d_q_rot_, s, d_pos_seen_, B);
        float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
        if (kv.is_tq) {
          tq::launch_gqa_attn_tq4(
              d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
              B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
              d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
        } else {
          ops::launch_gqa_attn_i8(
              d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
              B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
              d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
        }
        mtp::launch_quantize_q8_1_batch(d_att_, B, lw.wo.K, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
        mtp::launch_res_add_norm_scale_next_q8_1_batch(
            d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, B, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
        mtp::launch_gelu_mul_q8_1_batch(d_ff_gu_, d_ff_gu_ + kFfn, B, kFfn, 2 * kFfn, d_xq_, d_xd_, d_xs_, s);
        mtp::launch_q4_0_mm_batch(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
        const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
        mtp::launch_res_add_norm_scale_next_q8_1_batch(
            d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      }
      mtp::launch_q4_0_lm_head_top3_prob_batch(
          lm_head_.qs, lm_head_.sc, v_eff_, kDim, B, d_short_to_vocab_,
          d_xq_, d_xd_, d_xs_, d_blk_val_, d_blk_idx_, d_blk_lse_, d_out_tok_, d_out_prob_, s);
      mtp::launch_q4_0_mm_batch(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K, B,
                                d_xq_, d_xd_, d_xs_, d_front_h_[0], s);
      cuda_chk(cudaMemcpyAsync(h_tok_, d_out_tok_, static_cast<size_t>(B) * 3 * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s), "mtp tree D2H toks");
      cuda_chk(cudaMemcpyAsync(h_prob_, d_out_prob_, static_cast<size_t>(B) * 3 * sizeof(float),
                               cudaMemcpyDeviceToHost, s), "mtp tree D2H probs");
      cuda_chk(cudaStreamSynchronize(s), "mtp tree sync");
    }

    // Skinny confidence-gated expansion: frontier width strictly B <= 2, preserve depth up to max_depth!
    struct Cand { float joint; float prob; int32_t tok; int parent_node; int parent_slot; int rank; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(B) * 3);
    const float best_b0_prob = (B > 0 && h_tok_[0] >= 0) ? h_prob_[0] : 0.0f;
    for (int b = 0; b < B; ++b) {
      const auto& fn = frontier[static_cast<size_t>(b)];
      for (int j = 0; j < 3; ++j) {
        const int32_t tok_j = h_tok_[b * 3 + j];
        const float prob_j = h_prob_[b * 3 + j];
        if (tok_j < 0) continue;
        const float joint_j = fn.joint_prob * prob_j;
        const bool is_d0_top = (d == 0 && b == 0 && j == 0);
        if (!is_d0_top && (prob_j < 0.25f || joint_j < 0.14f)) continue;
        cands.push_back({joint_j, prob_j, tok_j, fn.node_idx, b, j});
      }
    }
    if (cands.empty()) break;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
      return a.joint > b.joint;
    });

    const int rem = max_nodes - out_tree.n_nodes;
    std::vector<Cand> kept;
    kept.push_back(cands[0]);
    if (rem >= 2 && cands.size() >= 2) {
      const Cand& c2 = cands[1];
      const bool same_parent = (c2.parent_node == cands[0].parent_node);
      const bool allow_fork = (c2.prob >= 0.18f && c2.joint >= 0.14f) &&
                              (!same_parent || best_b0_prob < 0.72f);
      // Leave room for deeper continuation when d <= 2!
      if (allow_fork && (d >= 3 || rem >= 4 || max_nodes <= 6)) {
        kept.push_back(c2);
      }
    }
    if (max_nodes >= 10 && d == 0 && rem >= 3 && cands.size() >= 3 && cands[2].prob >= 0.18f) {
      kept.push_back(cands[2]);
    }

    std::vector<FrontNode> next_frontier;
    next_frontier.reserve(2);
    for (const auto& c : kept) {
      const int idx = out_tree.n_nodes++;
      out_tree.tokens[idx] = c.tok;
      out_tree.parent[idx] = static_cast<int8_t>(c.parent_node);
      out_tree.depth[idx] = static_cast<int8_t>(d + 1);
      out_tree.mask[idx] = static_cast<uint16_t>(out_tree.mask[c.parent_node] | (1u << idx));
      out_tree.joint_prob[idx] = c.joint;
      if (static_cast<int>(next_frontier.size()) < 2) {
        next_frontier.push_back({idx, c.tok, c.joint, c.parent_slot});
      }
    }
    frontier = std::move(next_frontier);
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return out_tree.n_nodes >= 1;
}

bool MtpDrafter::draft_tree_stochastic(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                                       int pos0, int max_nodes, int max_depth,
                                       const SamplingParams& sp, uint64_t& rng_state,
                                       const std::vector<int32_t>& history,
                                       int32_t eos_id, int32_t turn_end_id,
                                       SpecTree& out_tree, std::vector<SparseDist>& out_q_dists,
                                       double* draft_ms_out) {
  out_tree = SpecTree{};
  out_q_dists.clear();
  if (!loaded_ || pos0 < 1) return false;
  float* d_logits_scratch = target.d_scratch_logits();
  float* h_logits_buf = target.h_batch_logits_buf();
  if (!d_logits_scratch || !h_logits_buf) return false;

  max_nodes = std::clamp(max_nodes, 2, spec::kMaxVerifyRows);
  max_depth = std::clamp(max_depth, 1, 8);
  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  ops::init_rope_tables();
  const auto kv_swa = target.shared_kv_view(28);
  const auto kv_glob = target.shared_kv_view(29);
  if (kv_swa.is_tq || kv_glob.is_tq) tq::init_tq_rope_tables();

  const int seen = pos0 - 1;
  const float emb_scale = std::sqrt(static_cast<float>(kBackbone));
  const uint8_t* d_emb_u8_zc = target.emb_u8_dev();
  const uint16_t* d_emb_sc_zc = target.emb_scale_dev();
  const bool use_zc_emb = (d_emb_u8_zc != nullptr && d_emb_sc_zc != nullptr);
  const bool use_short = (d_short_to_vocab_ != nullptr);

  out_tree.n_nodes = 1;
  out_tree.tokens[0] = anchor;
  out_tree.parent[0] = -1;
  out_tree.depth[0] = 0;
  out_tree.mask[0] = 1u;
  out_tree.joint_prob[0] = 1.0f;
  out_q_dists.resize(1);

  h_pos_seen_[0] = pos0;
  h_pos_seen_[1] = seen;
  cuda_chk(cudaMemcpyAsync(d_pos_seen_, h_pos_seen_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s),
           "mtp stree H2D pos");
  cuda_chk(cudaMemcpyAsync(d_front_h_[0], d_tap_row, kBackbone * sizeof(float),
                           cudaMemcpyDeviceToDevice, s), "mtp stree D2D root h");

  struct FrontNode { int node_idx; int32_t tok; float joint_prob; int h_slot; };
  std::vector<FrontNode> frontier = {{0, anchor, 1.0f, 0}};
  std::vector<int32_t> path_toks, uniq_rep, hist_mapped, base_uniq_rep;
  const bool need_gpu_rep_prep = (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f && sp.has_penalties());
  if (need_gpu_rep_prep) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t h_start = (history.size() > keep_n) ? (history.size() - keep_n) : 0;
    hist_mapped.reserve(history.size() - h_start);
    for (size_t i = h_start; i < history.size(); ++i) {
      const int32_t tid = history[i];
      if (tid >= 0 && tid < kVocab) {
        const int32_t m = use_short ? vocab_to_short_[static_cast<size_t>(tid)] : tid;
        if (m >= 0) hist_mapped.push_back(m);
      }
    }
    base_uniq_rep = hist_mapped;
    std::sort(base_uniq_rep.begin(), base_uniq_rep.end());
    base_uniq_rep.erase(std::unique(base_uniq_rep.begin(), base_uniq_rep.end()), base_uniq_rep.end());
  }

  for (int d = 0; d < max_depth && out_tree.n_nodes < max_nodes && !frontier.empty(); ++d) {
    const int B = static_cast<int>(frontier.size());
    const float* cur_h = d_front_h_[d & 1];
    float* nxt_h = d_front_h_[(d + 1) & 1];

    if (use_zc_emb) {
      for (int b = 0; b < B; ++b) h_cur_tok_[b] = frontier[static_cast<size_t>(b)].tok;
      cuda_chk(cudaMemcpyAsync(d_cur_tok_, h_cur_tok_, static_cast<size_t>(B) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s), "mtp stree H2D toks");
      mtp::launch_embed_lookup_i8_scaled_batch(d_emb_u8_zc, d_emb_sc_zc, d_cur_tok_,
                                               B, kBackbone, emb_scale, d_in_, 2 * kBackbone, s);
    } else {
      for (int b = 0; b < B; ++b) {
        float* dst = h_emb_ + static_cast<size_t>(b) * kBackbone;
        int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), frontier[static_cast<size_t>(b)].tok, kBackbone, dst);
        for (int i = 0; i < kBackbone; ++i) dst[i] *= emb_scale;
        cuda_chk(cudaMemcpyAsync(d_in_ + static_cast<size_t>(b) * 2 * kBackbone, dst,
                                 kBackbone * sizeof(float), cudaMemcpyHostToDevice, s), "mtp stree H2D emb");
      }
    }
    for (int b = 0; b < B; ++b) {
      cuda_chk(cudaMemcpyAsync(d_in_ + static_cast<size_t>(b) * 2 * kBackbone + kBackbone,
                               cur_h + static_cast<size_t>(frontier[static_cast<size_t>(b)].h_slot) * kBackbone,
                               kBackbone * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp stree D2D h");
    }

    mtp::launch_quantize_q8_1_batch(d_in_, B, 2 * kBackbone, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
    mtp::launch_q4_0_mm_batch(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, B, d_xq_, d_xd_, d_xs_, d_hs_, s);
    mtp::launch_rms_norm_q8_1_batch(d_hs_, layers_[0].d_attn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
    for (int l = 0; l < kNumLayers; ++l) {
      const Layer& lw = layers_[l];
      const auto& kv = lw.is_global ? kv_glob : kv_swa;
      mtp::launch_q4_0_mm_batch(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, B, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
      ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                   d_q_rot_, s, d_pos_seen_, B);
      float* split_buf = lw.is_global ? target.d_attn_split_buf() : nullptr;
      if (kv.is_tq) {
        tq::launch_gqa_attn_tq4(
            d_q_rot_, kv.k_tq4, kv.k_sc, kv.k_qjl_sc, kv.v_tq4, kv.v_sc, kv.k_norm,
            B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
      } else {
        ops::launch_gqa_attn_i8(
            d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
            B, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
            d_att_, split_buf, s, d_pos_seen_ + 1, 0, 0, /*kv_end_fixed=*/true);
      }
      mtp::launch_quantize_q8_1_batch(d_att_, B, lw.wo.K, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_mm_batch(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      mtp::launch_res_add_norm_scale_next_q8_1_batch(
          d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_mm_batch(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, B, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
      mtp::launch_gelu_mul_q8_1_batch(d_ff_gu_, d_ff_gu_ + kFfn, B, kFfn, 2 * kFfn, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_mm_batch(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, B, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
      mtp::launch_res_add_norm_scale_next_q8_1_batch(
          d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, B, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
    }
    mtp::launch_q4_0_lm_head_logits_batch(
        lm_head_.qs, lm_head_.sc, v_eff_, kDim, B, d_xq_, d_xd_, d_xs_, d_logits_scratch, s);
    if (d + 1 < max_depth) {
      mtp::launch_q4_0_mm_batch(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K, B,
                                d_xq_, d_xd_, d_xs_, nxt_h, s);
    }

    auto* d_pkts = reinterpret_cast<mtp::StochCandPacket*>(d_logits_scratch + static_cast<size_t>(B) * v_eff_);
    auto* h_pkts = static_cast<mtp::StochCandPacket*>(h_stoch_pkt_);
    bool rep_gpu_ok[kMaxTreeB] = {};
    for (int b = 0; b < B; ++b) {
      float* d_row = d_logits_scratch + static_cast<size_t>(b) * v_eff_;
      rep_gpu_ok[b] = (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f);
      if (rep_gpu_ok[b] && sp.has_penalties()) {
        const std::vector<int32_t>* rep_src = &uniq_rep;
        if (d == 0) {
          rep_src = &base_uniq_rep;
        } else {
          path_toks.clear();
          int anc = frontier[static_cast<size_t>(b)].node_idx;
          while (anc > 0) { path_toks.push_back(out_tree.tokens[anc]); anc = out_tree.parent[anc]; }
          std::reverse(path_toks.begin(), path_toks.end());
          const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
          const size_t p_start = (path_toks.size() > keep_n) ? (path_toks.size() - keep_n) : 0;
          const size_t p_used = path_toks.size() - p_start;
          const size_t hm_skip = (p_used < hist_mapped.size()) ? p_used : hist_mapped.size();
          // Preserve exact original slice: last (keep_n - p_used) tokens of history + last p_used path tokens.
          const size_t need_hist = (p_used < keep_n) ? (keep_n - p_used) : 0;
          const size_t hm_start = (hist_mapped.size() > need_hist) ? (hist_mapped.size() - need_hist) : 0;
          (void)hm_skip;
          uniq_rep.clear();
          uniq_rep.reserve((hist_mapped.size() - hm_start) + p_used);
          for (size_t i = hm_start; i < hist_mapped.size(); ++i) uniq_rep.push_back(hist_mapped[i]);
          for (size_t i = p_start; i < path_toks.size(); ++i) {
            const int32_t tid = path_toks[i];
            if (tid >= 0 && tid < kVocab) {
              const int32_t m = use_short ? vocab_to_short_[static_cast<size_t>(tid)] : tid;
              if (m >= 0) uniq_rep.push_back(m);
            }
          }
          std::sort(uniq_rep.begin(), uniq_rep.end());
          uniq_rep.erase(std::unique(uniq_rep.begin(), uniq_rep.end()), uniq_rep.end());
        }
        if (rep_src->size() <= 256) {
          if (!rep_src->empty()) {
            int32_t* h_slot = h_rep_ids_ + static_cast<size_t>(b) * 256;
            int32_t* d_slot = d_rep_ids_ + static_cast<size_t>(b) * 256;
            std::memcpy(h_slot, rep_src->data(), rep_src->size() * sizeof(int32_t));
            cuda_chk(cudaMemcpyAsync(d_slot, h_slot, rep_src->size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s), "mtp stree H2D rep");
            mtp::launch_apply_repeat_penalty(d_row, v_eff_, d_slot,
                                             static_cast<int>(rep_src->size()), sp.repeat_penalty, s,
                                             sp.presence_penalty);
          }
        } else {
          rep_gpu_ok[b] = false;
        }
      }
      if (rep_gpu_ok[b]) {
        mtp::launch_logits_compact_cutoff(d_row, v_eff_, sp.temperature, d_blk_val_, d_max_out_, d_pkts + b, s, sp.min_p);
      }
    }
    cuda_chk(cudaMemcpyAsync(h_pkts, d_pkts, static_cast<size_t>(B) * sizeof(mtp::StochCandPacket),
                             cudaMemcpyDeviceToHost, s), "mtp stree D2H pkts");
    cuda_chk(cudaStreamSynchronize(s), "mtp stree sync pkts");

    // Lossless SpecInfer tree expansion: commit siblings immediately in exact sequential
    // without-replacement draw order (NEVER reorder or drop earlier siblings after sampling!).
    const int depth_budget = std::min(max_nodes - out_tree.n_nodes, 3);
    int depth_added = 0;
    std::vector<FrontNode> next_frontier;
    for (int b = 0; b < B && depth_added < depth_budget; ++b) {
      const auto& fn = frontier[static_cast<size_t>(b)];
      SparseDist q_rem;
      if (rep_gpu_ok[b] && h_pkts[b].count <= mtp::kStochMaxCand) {
        if (use_short) {
          for (int i = 0; i < h_pkts[b].count; ++i) {
            h_pkts[b].ids[i] = h_short_to_vocab_[static_cast<size_t>(h_pkts[b].ids[i])];
          }
        }
        build_sparse_dist_from_cands(h_pkts[b].vals, h_pkts[b].ids, h_pkts[b].count, sp, q_rem);
      } else {
        cuda_chk(cudaMemcpyAsync(h_logits_buf, d_logits_scratch + static_cast<size_t>(b) * v_eff_,
                                 static_cast<size_t>(v_eff_) * sizeof(float), cudaMemcpyDeviceToHost, s),
                 "mtp stree fallback D2H");
        cuda_chk(cudaStreamSynchronize(s), "mtp stree fallback sync");
        if (rep_gpu_ok[b]) {
          build_sparse_dist(h_logits_buf, v_eff_, sp, nullptr, 0, q_rem);
        } else {
          std::vector<int32_t> fb_hist;
          path_toks.clear();
          int anc = fn.node_idx;
          while (anc > 0) { path_toks.push_back(out_tree.tokens[anc]); anc = out_tree.parent[anc]; }
          std::reverse(path_toks.begin(), path_toks.end());
          const size_t keep_n = static_cast<size_t>(std::max(0, sp.repeat_last_n));
          const size_t p_start = (path_toks.size() > keep_n) ? (path_toks.size() - keep_n) : 0;
          const size_t need_hist = (path_toks.size() < keep_n) ? (keep_n - path_toks.size()) : 0;
          const size_t h_start = (history.size() > need_hist) ? (history.size() - need_hist) : 0;
          auto push_m = [&](int32_t tid) {
            if (tid >= 0 && tid < kVocab) {
              const int32_t m = use_short ? vocab_to_short_[static_cast<size_t>(tid)] : tid;
              if (m >= 0) fb_hist.push_back(m);
            }
          };
          for (size_t i = h_start; i < history.size(); ++i) push_m(history[i]);
          for (size_t i = p_start; i < path_toks.size(); ++i) push_m(path_toks[i]);
          build_sparse_dist(h_logits_buf, v_eff_, sp, fb_hist.data(), fb_hist.size(), q_rem);
        }
        if (use_short) {
          for (auto& it : q_rem.items) it.id = h_short_to_vocab_[static_cast<size_t>(it.id)];
        }
      }
      if (q_rem.items.empty()) continue;
      // Deterministic sibling quota based solely on prior-depth frontier order & remaining budget.
      const int parent_cap = (d == 0) ? 3 : ((B == 1 || b == 0) ? 2 : 1);
      const int max_sib = std::min(parent_cap, depth_budget - depth_added);
      float cum_mass = 0.0f;
      for (int j = 0; j < max_sib && !q_rem.items.empty(); ++j) {
        const int32_t tok_s = sample_from_dist(q_rem, rng_state);
        const float q_prob = q_rem.prob_of(tok_s);
        const float joint = fn.joint_prob * q_prob;

        const int idx = out_tree.n_nodes++;
        out_tree.tokens[idx] = tok_s;
        out_tree.parent[idx] = static_cast<int8_t>(fn.node_idx);
        out_tree.depth[idx] = static_cast<int8_t>(d + 1);
        out_tree.mask[idx] = static_cast<uint16_t>(out_tree.mask[fn.node_idx] | (1u << idx));
        out_tree.joint_prob[idx] = joint;
        out_q_dists.push_back(q_rem);
        ++depth_added;
        if (tok_s != eos_id && tok_s != turn_end_id) {
          next_frontier.push_back({idx, tok_s, joint, b});
        }

        cum_mass += q_prob * (1.0f - cum_mass);
        if (cum_mass >= 0.85f) break;
        double sum = 0.0;
        SparseDist q_next;
        q_next.items.reserve(q_rem.items.size());
        for (const auto& it : q_rem.items) {
          if (it.id == tok_s) continue;
          q_next.items.push_back(it);
          sum += static_cast<double>(it.prob);
        }
        if (sum <= 1e-9) break;
        const float inv = static_cast<float>(1.0 / sum);
        for (auto& it : q_next.items) it.prob *= inv;
        q_rem = std::move(q_next);
      }
    }

    // Order next-depth parent expansion by descending joint probability (does NOT mutate committed tree!).
    std::sort(next_frontier.begin(), next_frontier.end(), [](const FrontNode& a, const FrontNode& b) {
      return a.joint_prob > b.joint_prob;
    });
    frontier = std::move(next_frontier);
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return out_tree.n_nodes >= 1;
}

}  // namespace g4x
