#include "runtime/gemma4_engine.h"

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string_view>

#include "g4x/gemma4_ops.h"
#include "gpu_ptx/turboquant_kv.h"
#include "g4x/kernels.h"
#include "gpu_ptx/dflash_kernels.h"
#include "gpu_ptx/mtp_kernels.h"
#include "loader/g4x_q4_pack.h"
#include "vision/gemma4_vision.h"
#include "loader/json_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
  }
}

inline float decay_pow(uint64_t age) {
  static float lut[201];
  static bool init = false;
  if (!init) {
    lut[0] = 1.0f;
    for (int i = 1; i <= 200; ++i) lut[i] = lut[i - 1] * 0.96f;
    init = true;
  }
  return lut[age > 200 ? 200 : age];
}

// Fast AVX2 GELU(tanh) * up (accurate to < 2e-7 vs std::tanh, ~35x faster than scalar std::tanh)
inline void gelu_mul_avx2(const float* gate, const float* up, float* out, int n) {
  const __m256 c_sqrt2pi = _mm256_set1_ps(0.7978845608028654f);
  const __m256 c_cubic = _mm256_set1_ps(0.044715f);
  const __m256 c_half = _mm256_set1_ps(0.5f);
  const __m256 c_one = _mm256_set1_ps(1.0f);
  const __m256 c_clamp = _mm256_set1_ps(4.97f);
  const __m256 c_nclamp = _mm256_set1_ps(-4.97f);
  const __m256 p0 = _mm256_set1_ps(135135.0f);
  const __m256 p1 = _mm256_set1_ps(17325.0f);
  const __m256 p2 = _mm256_set1_ps(378.0f);
  const __m256 q1 = _mm256_set1_ps(62370.0f);
  const __m256 q2 = _mm256_set1_ps(3150.0f);
  const __m256 q3 = _mm256_set1_ps(28.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 x = _mm256_loadu_ps(gate + i);
    const __m256 u = _mm256_loadu_ps(up + i);
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 z = _mm256_mul_ps(c_sqrt2pi, _mm256_fmadd_ps(_mm256_mul_ps(c_cubic, x2), x, x));
    z = _mm256_max_ps(c_nclamp, _mm256_min_ps(c_clamp, z));
    const __m256 z2 = _mm256_mul_ps(z, z);
    const __m256 num = _mm256_mul_ps(z, _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_add_ps(z2, p2), z2, p1), z2, p0));
    const __m256 den = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(q3, z2, q2), z2, q1), z2, p0);
    const __m256 th = _mm256_div_ps(num, den);
    const __m256 g = _mm256_mul_ps(_mm256_mul_ps(c_half, x), _mm256_add_ps(c_one, th));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(g, u));
  }
  for (; i < n; ++i) {
    const float x = gate[i];
    out[i] = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))) * up[i];
  }
}

inline void weighted_accum_avx2(float* dst, const float* src, float w, int n) {
  const __m256 vw = _mm256_set1_ps(w);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 d = _mm256_loadu_ps(dst + i);
    const __m256 s = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, s, d));
  }
  for (; i < n; ++i) dst[i] += w * src[i];
}

std::vector<float> decode_bf16_tensor(const FitqFile& ff, const TensorRecord& rec) {
  size_t elems = 1;
  for (int i = 0; i < rec.ndim; ++i) elems *= static_cast<size_t>(rec.shape[i]);
  std::vector<float> out(elems);
  const auto* p = reinterpret_cast<const uint16_t*>(ff.part_ptr(rec.data));
  for (size_t i = 0; i < elems; ++i) out[i] = bf16_bits_to_f32(p[i]);
  return out;
}

void parse_calib_freqs(const std::string& stats_path,
                       std::vector<std::array<int64_t, spec::kNumExperts>>& freqs) {
  freqs.assign(spec::kNumLayers, {});
  std::ifstream in(stats_path, std::ios::binary | std::ios::ate);
  if (!in) return;
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (!in.read(buf.data(), sz)) return;
  json_min::Value root;
  if (!json_min::parse(buf, root, nullptr)) return;
  const auto* stats = root.find("stats");
  if (!stats || !stats->is_object()) return;

  for (const auto& [name, val] : stats->obj_val) {
    if (!val.is_object()) continue;
    const auto* role = val.find("role");
    const auto* kind = val.find("kind");
    if (!role || !role->is_string() || role->str_val != "experts") continue;
    if (!kind || !kind->is_string() || kind->str_val != "down") continue;
    const auto* n_val = val.find("n");
    if (!n_val || !n_val->is_int()) continue;

    // Parse "model.language_model.layers.<L>.experts.<E>.down"
    const size_t lp = name.find(".layers.");
    const size_t ep = name.find(".experts.");
    if (lp == std::string::npos || ep == std::string::npos) continue;
    const int l = std::atoi(name.c_str() + lp + 8);
    const int e = std::atoi(name.c_str() + ep + 9);
    if (l >= 0 && l < spec::kNumLayers && e >= 0 && e < spec::kNumExperts) {
      freqs[static_cast<size_t>(l)][static_cast<size_t>(e)] = n_val->int_val;
    }
  }
}

}  // namespace

Gemma4Engine::~Gemma4Engine() { unload(); }

void* Gemma4Engine::d_alloc(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  cuda_chk(cudaMalloc(&ptr, bytes), "cudaMalloc");
  dev_allocs_.push_back(ptr);
  return ptr;
}

void Gemma4Engine::start_promote_thread() {
  stop_promote_thread();
  promote_stop_ = false;
  prom_q_head_ = prom_q_tail_ = 0;
  for (int r = 0; r < kPromRing; ++r) {
    prom_ring_[r].state.store(0, std::memory_order_relaxed);
    prom_ring_[r].layer = prom_ring_[r].exp = prom_ring_[r].cache_slot = -1;
    prom_ring_[r].bytes = 0;
  }
  promote_thread_ = std::thread(&Gemma4Engine::promote_worker_loop, this);
}

void Gemma4Engine::stop_promote_thread() {
  if (!promote_thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(promote_mtx_);
    promote_stop_ = true;
    prom_q_head_ = prom_q_tail_ = 0;
  }
  promote_cv_.notify_all();
  promote_thread_.join();
  for (int r = 0; r < kPromRing; ++r) {
    prom_ring_[r].state.store(0, std::memory_order_relaxed);
  }
}

void Gemma4Engine::drain_all_promotions() {
  for (int r = 0; r < kPromRing; ++r) {
    if (prom_ring_[r].state.load(std::memory_order_acquire) == 3) {
      cuda_chk(cudaEventSynchronize(prom_ring_[r].ev_done), "sync prom ring");
    }
  }
  // The inference thread is the sole producer. Wait for both queued and
  // already dequeued copies before recycling their host buffers.
  std::unique_lock<std::mutex> lk(promote_mtx_);
  promote_cv_.wait(lk, [&] {
    for (const auto& ps : prom_ring_) {
      if (ps.state.load(std::memory_order_acquire) == 1) return false;
    }
    return true;
  });
  for (auto& ps : prom_ring_) {
    if (ps.state.load(std::memory_order_acquire) != 2) continue;
    ps.layer = ps.exp = ps.cache_slot = -1;
    ps.bytes = 0;
    ps.state.store(0, std::memory_order_release);
  }
  lk.unlock();
  poll_async_promote(/*launch_dmas=*/false);
}

void Gemma4Engine::promote_worker_loop() {
  auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
  while (true) {
    int r = -1;
    {
      std::unique_lock<std::mutex> lk(promote_mtx_);
      promote_cv_.wait(lk, [&] { return promote_stop_ || (prom_q_head_ != prom_q_tail_); });
      if (promote_stop_) return;
      r = prom_q_[prom_q_head_];
      prom_q_head_ = (prom_q_head_ + 1) % (kPromRing * 2);
    }
    PromSlot& ps = prom_ring_[r];
    const LayerWeights& lw = layers_[static_cast<size_t>(ps.layer)];
    const HostExpert& he = lw.host_exp[ps.exp];
    uint64_t loff = 0;
    bool fits = true;
    auto copy_part = [&](const void* src, uint64_t nb) {
      if (nb == 0 || !src) return;
      if (nb > stage_cap_bytes_ - loff) {
        fits = false;
        return;
      }
      std::memcpy(ps.h_buf + loff, src, static_cast<size_t>(nb));
      loff += align64(nb);
    };
    copy_part(he.gu_streams, he.gu_stream_bytes);
    copy_part(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t));
    copy_part(he.gu_out_signs, he.gu_out_sign_bytes);
    copy_part(he.dn_streams, he.dn_stream_bytes);
    copy_part(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t));
    copy_part(he.dn_out_signs, he.dn_out_sign_bytes);
    copy_part(he.dn_sign_in, he.dn_in_sign_bytes);
    {
      std::lock_guard<std::mutex> lk(promote_mtx_);
      ps.bytes = fits ? loff : 0;
      ps.state.store(fits ? 2 : 0, std::memory_order_release);
    }
    promote_cv_.notify_all();
  }
}

static uint64_t read_mem_available_bytes() {
  std::ifstream in("/proc/meminfo");
  std::string key, unit;
  uint64_t val = 0;
  while (in >> key >> val >> unit) {
    if (key == "MemAvailable:") return val * 1024ULL;
  }
  return 0;
}

bool Gemma4Engine::load_expert_profile(const std::string& path) {
  if (path.empty()) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[4] = {};
  uint32_t hdr[3] = {};
  if (!in.read(magic, 4) || std::memcmp(magic, "G4XP", 4) != 0) return false;
  if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return false;
  if ((hdr[0] != 1 && hdr[0] != 2) || hdr[1] != spec::kNumLayers || hdr[2] != spec::kNumExperts) return false;
  uint64_t tmp[spec::kNumLayers][spec::kNumExperts] = {};
  if (!in.read(reinterpret_cast<char*>(tmp), sizeof(tmp))) return false;
  std::memcpy(exp_hit_counts_, tmp, sizeof(tmp));
  for (int l = 0; l < spec::kNumLayers; ++l) {
    for (int e = 0; e < spec::kNumExperts; ++e) {
      layers_[static_cast<size_t>(l)].host_exp[e].learned_freq = tmp[l][e];
    }
  }
  if (hdr[0] == 2) {
    uint8_t top_tmp[spec::kNumLayers - 1][spec::kNumExperts][4];
    uint8_t w_tmp[spec::kNumLayers - 1][spec::kNumExperts][4];
    if (in.read(reinterpret_cast<char*>(top_tmp), sizeof(top_tmp)) &&
        in.read(reinterpret_cast<char*>(w_tmp), sizeof(w_tmp))) {
      std::memcpy(affinity_top_, top_tmp, sizeof(top_tmp));
      std::memcpy(affinity_w_, w_tmp, sizeof(w_tmp));
    }
  }
  return true;
}

bool Gemma4Engine::save_expert_profile(const std::string& path) const {
  if (path.empty()) return false;
  // Rebuild top-4 inter-layer affinity table from online co-occurrence counts when available.
  uint8_t out_top[spec::kNumLayers - 1][spec::kNumExperts][4];
  uint8_t out_w[spec::kNumLayers - 1][spec::kNumExperts][4];
  std::memcpy(out_top, affinity_top_, sizeof(out_top));
  std::memcpy(out_w, affinity_w_, sizeof(out_w));
  if (affinity_mat_.size() == static_cast<size_t>((spec::kNumLayers - 1) * spec::kNumExperts * spec::kNumExperts)) {
    for (int l = 0; l < spec::kNumLayers - 1; ++l) {
      for (int e = 0; e < spec::kNumExperts; ++e) {
        const size_t base = (static_cast<size_t>(l) * spec::kNumExperts + static_cast<size_t>(e)) * spec::kNumExperts;
        uint32_t total = 0;
        for (int j = 0; j < spec::kNumExperts; ++j) total += affinity_mat_[base + static_cast<size_t>(j)];
        if (total < 4) continue;
        int best_j[4] = {-1, -1, -1, -1};
        uint16_t best_v[4] = {0, 0, 0, 0};
        for (int j = 0; j < spec::kNumExperts; ++j) {
          const uint16_t v = affinity_mat_[base + static_cast<size_t>(j)];
          if (v == 0) continue;
          for (int k = 0; k < 4; ++k) {
            if (v > best_v[k]) {
              for (int s = 3; s > k; --s) { best_v[s] = best_v[s - 1]; best_j[s] = best_j[s - 1]; }
              best_v[k] = v;
              best_j[k] = j;
              break;
            }
          }
        }
        for (int k = 0; k < 4; ++k) {
          if (best_j[k] >= 0) {
            out_top[l][e][k] = static_cast<uint8_t>(best_j[k]);
            out_w[l][e][k] = static_cast<uint8_t>(std::min<uint32_t>(255u, (static_cast<uint32_t>(best_v[k]) * 255u) / total));
          } else {
            out_top[l][e][k] = 255u;
            out_w[l][e][k] = 0u;
          }
        }
      }
    }
  }
  const std::string tmp_path = path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  const char magic[4] = {'G', '4', 'X', 'P'};
  const uint32_t hdr[3] = {2u, static_cast<uint32_t>(spec::kNumLayers), static_cast<uint32_t>(spec::kNumExperts)};
  out.write(magic, 4);
  out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char*>(exp_hit_counts_), sizeof(exp_hit_counts_));
  out.write(reinterpret_cast<const char*>(out_top), sizeof(out_top));
  out.write(reinterpret_cast<const char*>(out_w), sizeof(out_w));
  out.close();
  if (!out) return false;
  return std::rename(tmp_path.c_str(), path.c_str()) == 0;
}

void Gemma4Engine::clear_verify_graphs() {
  for (const auto& kv : verify_pre_moe_graphs_) cudaGraphExecDestroy(kv.second);
  verify_pre_moe_graphs_.clear();
  for (const auto& kv : verify_post_router_graphs_) cudaGraphExecDestroy(kv.second);
  verify_post_router_graphs_.clear();
}

void Gemma4Engine::unload() {
  lm_head_ = DevPlain8{};
  lm_short_to_vocab_.clear();
  lm_vocab_to_short_.clear();
  if (!cfg_.expert_profile_path.empty() && !cfg_.expert_profile_readonly && !layers_.empty()) {
    save_expert_profile(cfg_.expert_profile_path);
  }
  stop_promote_thread();
  if (stream_main_) {
    cudaStreamSynchronize(stream_main_);
    cudaStreamDestroy(stream_main_);
    stream_main_ = nullptr;
  }
  if (stream_d2h_) {
    cudaStreamDestroy(stream_d2h_);
    stream_d2h_ = nullptr;
  }
  if (stream_pcie_) {
    cudaStreamSynchronize(stream_pcie_);
    cudaStreamDestroy(stream_pcie_);
    stream_pcie_ = nullptr;
  }
  if (ev_router_done_) {
    cudaEventDestroy(ev_router_done_);
    ev_router_done_ = nullptr;
  }
  if (ev_moe_in_ready_) {
    cudaEventDestroy(ev_moe_in_ready_);
    ev_moe_in_ready_ = nullptr;
  }
  if (ev_cpu_sum_sent_) {
    cudaEventDestroy(ev_cpu_sum_sent_);
    ev_cpu_sum_sent_ = nullptr;
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_pcie_ready_[i]) { cudaEventDestroy(ev_pcie_ready_[i]); ev_pcie_ready_[i] = nullptr; }
    if (ev_gpu_stage_done_[i]) { cudaEventDestroy(ev_gpu_stage_done_[i]); ev_gpu_stage_done_[i] = nullptr; }
    if (ev_layer_stage_ready_[i]) { cudaEventDestroy(ev_layer_stage_ready_[i]); ev_layer_stage_ready_[i] = nullptr; }
    if (ev_layer_stage_done_[i]) { cudaEventDestroy(ev_layer_stage_done_[i]); ev_layer_stage_done_[i] = nullptr; }
    d_stage_[i] = nullptr;
  }
  exp_slab_ = nullptr;
  exp_slab_bytes_ = 0;
  for (int r = 0; r < kPromRing; ++r) {
    if (prom_ring_[r].ev_done) { cudaEventDestroy(prom_ring_[r].ev_done); prom_ring_[r].ev_done = nullptr; }
    if (prom_ring_[r].h_buf) { cudaFreeHost(prom_ring_[r].h_buf); prom_ring_[r].h_buf = nullptr; }
    prom_ring_[r].state.store(0, std::memory_order_relaxed);
  }
  if (ev_main_before_promote_) { cudaEventDestroy(ev_main_before_promote_); ev_main_before_promote_ = nullptr; }
  cache_slots_.clear();
  cpu_sum_inflight_ = false;
  for (void* p : dev_allocs_) cudaFree(p);
  dev_allocs_.clear();

  if (h_top_ids_) { cudaFreeHost(h_top_ids_); h_top_ids_ = nullptr; }
  if (h_top_w_) { cudaFreeHost(h_top_w_); h_top_w_ = nullptr; }
  if (h_moe_in_) { cudaFreeHost(h_moe_in_); h_moe_in_ = nullptr; }
  if (h_cpu_moe_sum_) { cudaFreeHost(h_cpu_moe_sum_); h_cpu_moe_sum_ = nullptr; }
  if (h_embed_row_) { cudaFreeHost(h_embed_row_); h_embed_row_ = nullptr; }
  if (h_next_tok_) { cudaFreeHost(h_next_tok_); h_next_tok_ = nullptr; }
  if (h_max_logit_) { cudaFreeHost(h_max_logit_); h_max_logit_ = nullptr; }
  if (h_batch_logits_) { cudaFreeHost(h_batch_logits_); h_batch_logits_ = nullptr; }
  h_logits_ = nullptr;
  if (h_verify_pkts_) { cudaFreeHost(h_verify_pkts_); h_verify_pkts_ = nullptr; }
  clear_verify_graphs();
  verify_graph_warned_ = false;
  if (h_verify_pos0_) { cudaFreeHost(h_verify_pos0_); h_verify_pos0_ = nullptr; }
  d_verify_pos0_ = nullptr;
  if (h_verify_rep_) { cudaFreeHost(h_verify_rep_); h_verify_rep_ = nullptr; }
  if (h_verify_blob_) { cudaFreeHost(h_verify_blob_); h_verify_blob_ = nullptr; }
  d_verify_blob_ = nullptr;
  if (h_tree_pos_) { cudaFreeHost(h_tree_pos_); h_tree_pos_ = nullptr; }
  if (h_tree_mask_) { cudaFreeHost(h_tree_mask_); h_tree_mask_ = nullptr; }
  if (h_tree_path_) { cudaFreeHost(h_tree_path_); h_tree_path_ = nullptr; }
  d_tree_pos_ = nullptr;
  d_tree_mask_ = nullptr;
  d_tree_path_ = nullptr;
  if (h_promote_bounce_) { cudaFreeHost(h_promote_bounce_); h_promote_bounce_ = nullptr; }
  for (int i = 0; i < 2; ++i) {
    if (h_stage_[i]) { cudaFreeHost(h_stage_[i]); h_stage_[i] = nullptr; }
  }
  if (h_batched_work_) { cudaFreeHost(h_batched_work_); h_batched_work_ = nullptr; }
  if (h_work_sub_idx_) { cudaFreeHost(h_work_sub_idx_); h_work_sub_idx_ = nullptr; }
  if (h_pair_to_work_) { cudaFreeHost(h_pair_to_work_); h_pair_to_work_ = nullptr; }
  if (h_row_map_) { cudaFreeHost(h_row_map_); h_row_map_ = nullptr; }
  if (h_staged_toks_) { cudaFreeHost(h_staged_toks_); h_staged_toks_ = nullptr; }
  if (h_staged_ws_) { cudaFreeHost(h_staged_ws_); h_staged_ws_ = nullptr; }
  if (h_pf_descs_) { cudaFreeHost(h_pf_descs_); h_pf_descs_ = nullptr; }
  if (h_pf_tiles_) { cudaFreeHost(h_pf_tiles_); h_pf_tiles_ = nullptr; }
  if (h_pf_toks_) { cudaFreeHost(h_pf_toks_); h_pf_toks_ = nullptr; }
  if (h_pf_ws_) { cudaFreeHost(h_pf_ws_); h_pf_ws_ = nullptr; }
  if (h_pf_p2e_) { cudaFreeHost(h_pf_p2e_); h_pf_p2e_ = nullptr; }
  if (h_dflash_tap_) { cudaFreeHost(h_dflash_tap_); h_dflash_tap_ = nullptr; }
  if (d_dflash_tap_) { cudaFree(d_dflash_tap_); d_dflash_tap_ = nullptr; }
  dflash_tap_layers_.clear();
  dflash_prefill_cb_ = nullptr;
  if (h_pf_embed_big_) { cudaFreeHost(h_pf_embed_big_); h_pf_embed_big_ = nullptr; }
  if (h_pf_top_ids_big_) { cudaFreeHost(h_pf_top_ids_big_); h_pf_top_ids_big_ = nullptr; }
  if (h_pf_top_w_big_) { cudaFreeHost(h_pf_top_w_big_); h_pf_top_w_big_ = nullptr; }
  if (emb_u8_reg_) { cudaFreeHost(emb_u8_reg_); emb_u8_reg_ = nullptr; }
  if (emb_scale_reg_) { cudaFreeHost(emb_scale_reg_); emb_scale_reg_ = nullptr; }
  d_emb_u8_zc_ = nullptr;
  d_emb_scale_zc_ = nullptr;
  cold_q2_.close();
  if (h_q2_arena_) {
    if (q2_pinned_) {
      cudaHostUnregister(h_q2_arena_);
      q2_pinned_ = false;
    }
    std::free(h_q2_arena_);
    h_q2_arena_ = nullptr;
    h_q2_arena_bytes_ = 0;
  }
  if (h_exp_arena_) {
    if (experts_pinned_) {
      cudaHostUnregister(h_exp_arena_);
      experts_pinned_ = false;
    }
    std::free(h_exp_arena_);
    h_exp_arena_ = nullptr;
    h_exp_arena_bytes_ = 0;
  }
  stage_slot_used_[0] = stage_slot_used_[1] = false;
  stage_tok_slot_ = 0;
  d_batched_work_ = nullptr;
  d_work_sub_idx_ = nullptr;
  d_pair_to_work_ = nullptr;
  d_row_map_ = nullptr;
  d_staged_toks_ = nullptr;
  d_staged_ws_ = nullptr;
  d_pf_descs_ = nullptr;
  d_pf_tiles_ = nullptr;
  d_pf_toks_ = nullptr;
  d_pf_ws_ = nullptr;
  d_pf_p2e_ = nullptr;

  delete pool_;
  pool_ = nullptr;
  layers_.clear();
  ff_.close();
  cur_pos_ = 0;
}

bool Gemma4Engine::load(const EngineConfig& cfg, std::string* err) {
  unload();
  lm_head_ = DevPlain8{};
  lm_short_to_vocab_.clear();
  lm_vocab_to_short_.clear();
  cfg_ = cfg;
  if (cfg_.vram_q2) {
    cfg_.cold_q2 = true;
    cfg_.cold_q2_hobbit_thr = 0.0f;
  } else if (cfg_.vram_mixed_exact > 0) {
    cfg_.cold_q2 = true;
  }
  stats_ = EngineStats{};
  const auto t0 = std::chrono::steady_clock::now();

  size_t free_b = 0, total_b = 0;
  cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo before");
  stats_.idle_vram_before_mib = (total_b - free_b) >> 20;

  const std::string fitq_path = cfg.model_dir + "/model.fitq";
  if (!ff_.open(fitq_path.c_str(), err)) return false;

  // Check model geometry before sidecar conversion or fixed-size copies.
  auto matrix = [&](const std::string& name, int rows, int cols) {
    const auto* r = ff_.find(name);
    if (r && r->ndim == 2 && r->shape[0] == rows && r->shape[1] == cols) return true;
    if (err) *err = "missing or invalid matrix shape: " + name;
    return false;
  };
  constexpr int H = spec::kHiddenSize;
  if (!matrix("model.language_model.embed_tokens.weight", spec::kVocabSize, H) ||
      !matrix("lm_head.weight", spec::kVocabSize, H)) return false;
  for (int l = 0; l < spec::kNumLayers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    const int q = spec::kNumHeads * spec::head_dim_for_layer(l);
    const int kv = spec::kv_heads_for_layer(l) * spec::head_dim_for_layer(l);
    if (!matrix(p + "self_attn.q_proj.weight", q, H) ||
        !matrix(p + "self_attn.k_proj.weight", kv, H) ||
        (!spec::is_global_layer(l) && !matrix(p + "self_attn.v_proj.weight", kv, H)) ||
        !matrix(p + "self_attn.o_proj.weight", H, q) ||
        !matrix(p + "mlp.gate_proj.weight", spec::kSharedFfnSize, H) ||
        !matrix(p + "mlp.up_proj.weight", spec::kSharedFfnSize, H) ||
        !matrix(p + "mlp.down_proj.weight", H, spec::kSharedFfnSize) ||
        !matrix(p + "router.proj.weight", spec::kNumExperts, H)) return false;
  }

  pool_ = new cpu::SpinPool(cfg.cpu_threads);
  ops::init_rope_tables();
  cuda_chk(cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking), "stream_main");
  cuda_chk(cudaStreamCreateWithFlags(&stream_d2h_, cudaStreamNonBlocking), "stream_d2h");
  cuda_chk(cudaStreamCreateWithFlags(&stream_pcie_, cudaStreamNonBlocking), "stream_pcie");
  cuda_chk(cudaEventCreateWithFlags(&ev_router_done_, cudaEventDisableTiming), "ev_router");
  cuda_chk(cudaEventCreateWithFlags(&ev_moe_in_ready_, cudaEventDisableTiming), "ev_moe_in");
  cuda_chk(cudaEventCreateWithFlags(&ev_cpu_sum_sent_, cudaEventDisableTiming), "ev_cpu_sum_sent");
  for (int i = 0; i < 2; ++i) {
    cuda_chk(cudaEventCreateWithFlags(&ev_pcie_ready_[i], cudaEventDisableTiming), "ev_pcie_ready");
    cuda_chk(cudaEventCreateWithFlags(&ev_gpu_stage_done_[i], cudaEventDisableTiming), "ev_gpu_stage_done");
    cuda_chk(cudaEventCreateWithFlags(&ev_layer_stage_ready_[i], cudaEventDisableTiming), "ev_layer_stage_ready");
    cuda_chk(cudaEventCreateWithFlags(&ev_layer_stage_done_[i], cudaEventDisableTiming), "ev_layer_stage_done");
  }
  for (int r = 0; r < kPromRing; ++r) {
    cuda_chk(cudaEventCreateWithFlags(&prom_ring_[r].ev_done, cudaEventDisableTiming), "ev_prom_ring");
    cuda_chk(cudaMallocHost(&prom_ring_[r].h_buf, 5ULL << 20), "pin prom_ring");
    prom_ring_[r].state.store(0, std::memory_order_relaxed);
  }
  cuda_chk(cudaEventCreateWithFlags(&ev_main_before_promote_, cudaEventDisableTiming), "ev_main_bp");
  global_step_ = 0;
  total_promotions_ = 0;

  // Upload helper lambdas
  auto upload_bytes = [&](const void* src, size_t nb, size_t* counter) -> void* {
    void* dst = d_alloc(nb);
    if (nb > 0) cuda_chk(cudaMemcpy(dst, src, nb, cudaMemcpyHostToDevice), "H2D bytes");
    if (counter) *counter += nb;
    return dst;
  };
  auto upload_f32_vec = [&](const std::vector<float>& v, size_t* counter) -> float* {
    return static_cast<float*>(upload_bytes(v.data(), v.size() * sizeof(float), counter));
  };
  auto upload_signs = [&](const std::string& name, size_t* counter) -> uint32_t* {
    if (name.empty()) return nullptr;
    const auto* r = ff_.find(name);
    if (!r || !r->has_bits) return nullptr;
    return static_cast<uint32_t*>(upload_bytes(ff_.part_ptr(r->bits), r->bits.nbytes, counter));
  };
  const int q4_mask = (cfg.dense_q4 && !cfg.exact_f32) ? (cfg.dense_q4_mask & 15) : 0;
  const int q6_mask = (cfg.dense_q4 && !cfg.exact_f32) ? (cfg.dense_q6_mask & 6) : 0;
  Q4Sidecar q4_sidecar;
  if ((q4_mask | q6_mask) != 0) {
    const std::string sidecar_path = cfg.model_dir + "/model.fitq.g4x_q4";
    if (!q4_sidecar.open_or_build(ff_, sidecar_path, *pool_, cfg.rebuild_q4_cache, cfg.verbose, err)) {
      return false;
    }
  }
  auto group_prec = [&](int bit) -> int {
    if (q6_mask & bit) return 6;
    if (q4_mask & bit) return 4;
    return 0;
  };

  auto decode_packed_to_plain8_host = [&](const TensorRecord& r, std::vector<uint8_t>& out_u8,
                                          std::vector<uint16_t>& out_sr) {
    const int M = static_cast<int>(r.shape[0]);
    const int K = static_cast<int>(r.shape[1]);
    const CodeSpec* cs = code_spec(r.code);
    const auto* streams = reinterpret_cast<const uint32_t*>(ff_.part_ptr(r.streams));
    const auto* s_row = reinterpret_cast<const uint16_t*>(ff_.part_ptr(r.s_row));
    out_u8.resize(static_cast<size_t>(M) * K);
    out_sr.resize(static_cast<size_t>(M));
    const int tr_n = M / 16, tc_n = K / 16;
    std::vector<float> band_w(static_cast<size_t>(16) * K);
    uint8_t q[256];
    for (int tr = 0; tr < tr_n; ++tr) {
      for (int tc = 0; tc < tc_n; ++tc) {
        decode_ring_256_ref(streams + static_cast<size_t>(tr * tc_n + tc) * cs->W, r.code, q);
        for (int lr = 0; lr < 16; ++lr) {
          const float sr_u = fp16_bits_to_f32(s_row[tr * 16 + lr]) * r.unit;
          float* dst = band_w.data() + static_cast<size_t>(lr) * K + tc * 16;
          for (int lc = 0; lc < 16; ++lc) {
            dst[lc] = (static_cast<float>(q[lr * 16 + lc]) - cs->centre) * sr_u;
          }
        }
      }
      for (int lr = 0; lr < 16; ++lr) {
        const int row = tr * 16 + lr;
        const float* wrow = band_w.data() + static_cast<size_t>(lr) * K;
        float amax = 0.0f;
        for (int c = 0; c < K; ++c) amax = std::max(amax, std::fabs(wrow[c]));
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const __m128 sv = _mm_set_ss(std::min(65504.0f, sc));
        const uint16_t sh = static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
        out_sr[static_cast<size_t>(row)] = sh;
        const float sc16 = fp16_bits_to_f32(sh);
        const float inv = (sc16 > 0.0f) ? (1.0f / sc16) : 0.0f;
        uint8_t* dst_u = out_u8.data() + static_cast<size_t>(row) * K;
        for (int c = 0; c < K; ++c) {
          int v = static_cast<int>(std::lrintf(wrow[c] * inv)) + 128;
          dst_u[c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
        }
      }
    }
  };

  auto upload_plain8 = [&](const std::string& name, const std::string& q4_key, int prec,
                           uint32_t* shared_sign_in, size_t* counter, DevPlain8& out) -> bool {
    const auto* r = ff_.find(name);
    if (!r || (r->kind != StorageKind::Plain8 && r->kind != StorageKind::Packed)) {
      if (err) *err = "missing plain8/packed dense tensor: " + name;
      return false;
    }
    out.M = static_cast<int>(r->shape[0]);
    out.K = static_cast<int>(r->shape[1]);
    out.rot_in = r->rot_in;
    out.rot_out = r->rot_out;
    if (prec == 6) {
      Q6PackView pv{};
      if (!q4_sidecar.find_q6(q4_key, pv) || pv.M != out.M || pv.K != out.K) {
        if (err) *err = "missing/mismatched q6 sidecar tensor: " + q4_key;
        return false;
      }
      const size_t ql_nb = static_cast<size_t>(out.M) * static_cast<size_t>(out.K >> 1);
      const size_t qh_nb = static_cast<size_t>(out.M) * static_cast<size_t>(out.K >> 2);
      const size_t sc_nb = static_cast<size_t>(out.M) * static_cast<size_t>(out.K >> 5) * sizeof(uint16_t);
      out.q6_ql = static_cast<uint8_t*>(upload_bytes(pv.ql, ql_nb, counter));
      out.q6_qh = static_cast<uint8_t*>(upload_bytes(pv.qh, qh_nb, counter));
      out.q6_sc = static_cast<uint16_t*>(upload_bytes(pv.sc, sc_nb, counter));
    } else if (prec == 4) {
      Q4PackView pv{};
      if (!q4_sidecar.find(q4_key, pv) || pv.M != out.M || pv.K != out.K) {
        if (err) *err = "missing/mismatched q4 sidecar tensor: " + q4_key;
        return false;
      }
      const size_t qs_nb = static_cast<size_t>(out.M) * static_cast<size_t>(out.K >> 1);
      const size_t sc_nb = static_cast<size_t>(out.M) * static_cast<size_t>(out.K >> 5) * sizeof(uint16_t);
      out.q4_qs = static_cast<uint8_t*>(upload_bytes(pv.qs, qs_nb, counter));
      out.q4_sc = static_cast<uint16_t*>(upload_bytes(pv.sc, sc_nb, counter));
    } else if (r->kind == StorageKind::Packed) {
      std::vector<uint8_t> tmp_u8;
      std::vector<uint16_t> tmp_sr;
      decode_packed_to_plain8_host(*r, tmp_u8, tmp_sr);
      out.u8 = static_cast<uint8_t*>(upload_bytes(tmp_u8.data(), tmp_u8.size(), counter));
      out.s_row = static_cast<uint16_t*>(upload_bytes(tmp_sr.data(), tmp_sr.size() * sizeof(uint16_t), counter));
    } else {
      out.u8 = static_cast<uint8_t*>(upload_bytes(ff_.part_ptr(r->u8), r->u8.nbytes, counter));
      out.s_row = static_cast<uint16_t*>(upload_bytes(ff_.part_ptr(r->s_row), r->s_row.nbytes, counter));
    }
    if (r->has_out_signs) {
      out.out_signs = static_cast<uint32_t*>(
          upload_bytes(ff_.part_ptr(r->out_signs), r->out_signs.nbytes, counter));
    }
    out.sign_in = shared_sign_in ? shared_sign_in : upload_signs(r->sign_in_name, counter);
    return true;
  };
  auto upload_plain8_concat = [&](const std::vector<std::string>& names, const std::string& q4_key,
                                  int prec, uint32_t* shared_sign_in,
                                  size_t* counter, DevPlain8& cat,
                                  const std::vector<DevPlain8*>& subs) -> bool {
    int total_M = 0;
    int K = 0;
    int rot_in = 1;
    std::vector<const TensorRecord*> recs;
    recs.reserve(names.size());
    for (const auto& name : names) {
      const auto* r = ff_.find(name);
      if (!r || (r->kind != StorageKind::Plain8 && r->kind != StorageKind::Packed)) {
        if (err) *err = "missing plain8/packed dense tensor: " + name;
        return false;
      }
      if (K == 0) {
        K = static_cast<int>(r->shape[1]);
        rot_in = r->rot_in;
      }
      total_M += static_cast<int>(r->shape[0]);
      recs.push_back(r);
    }
    cat.M = total_M;
    cat.K = K;
    cat.rot_in = rot_in;
    cat.rot_out = 1;
    cat.sign_in = shared_sign_in;
    if (prec == 6) {
      Q6PackView pv{};
      if (!q4_sidecar.find_q6(q4_key, pv) || pv.M != total_M || pv.K != K) {
        if (err) *err = "missing/mismatched q6 sidecar concat tensor: " + q4_key;
        return false;
      }
      const size_t ql_nb = static_cast<size_t>(total_M) * static_cast<size_t>(K >> 1);
      const size_t qh_nb = static_cast<size_t>(total_M) * static_cast<size_t>(K >> 2);
      const size_t sc_nb = static_cast<size_t>(total_M) * static_cast<size_t>(K >> 5) * sizeof(uint16_t);
      cat.q6_ql = static_cast<uint8_t*>(upload_bytes(pv.ql, ql_nb, counter));
      cat.q6_qh = static_cast<uint8_t*>(upload_bytes(pv.qh, qh_nb, counter));
      cat.q6_sc = static_cast<uint16_t*>(upload_bytes(pv.sc, sc_nb, counter));
    } else if (prec == 4) {
      Q4PackView pv{};
      if (!q4_sidecar.find(q4_key, pv) || pv.M != total_M || pv.K != K) {
        if (err) *err = "missing/mismatched q4 sidecar concat tensor: " + q4_key;
        return false;
      }
      const size_t qs_nb = static_cast<size_t>(total_M) * static_cast<size_t>(K >> 1);
      const size_t sc_nb = static_cast<size_t>(total_M) * static_cast<size_t>(K >> 5) * sizeof(uint16_t);
      cat.q4_qs = static_cast<uint8_t*>(upload_bytes(pv.qs, qs_nb, counter));
      cat.q4_sc = static_cast<uint16_t*>(upload_bytes(pv.sc, sc_nb, counter));
    } else {
      const size_t u8_bytes = static_cast<size_t>(total_M) * K;
      const size_t sr_bytes = static_cast<size_t>(total_M) * sizeof(uint16_t);
      cat.u8 = static_cast<uint8_t*>(d_alloc(u8_bytes));
      cat.s_row = static_cast<uint16_t*>(d_alloc(sr_bytes));
      if (counter) *counter += u8_bytes + sr_bytes;
    }

    int row_off = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto* r = recs[i];
      const int m = static_cast<int>(r->shape[0]);
      DevPlain8& sub = *subs[i];
      sub.M = m;
      sub.K = K;
      sub.rot_in = r->rot_in;
      sub.rot_out = r->rot_out;
      sub.sign_in = shared_sign_in;
      if (prec == 6) {
        sub.q6_ql = cat.q6_ql + static_cast<size_t>(row_off) * static_cast<size_t>(K >> 1);
        sub.q6_qh = cat.q6_qh + static_cast<size_t>(row_off) * static_cast<size_t>(K >> 2);
        sub.q6_sc = cat.q6_sc + static_cast<size_t>(row_off) * static_cast<size_t>(K >> 5);
      } else if (prec == 4) {
        sub.q4_qs = cat.q4_qs + static_cast<size_t>(row_off) * static_cast<size_t>(K >> 1);
        sub.q4_sc = cat.q4_sc + static_cast<size_t>(row_off) * static_cast<size_t>(K >> 5);
      } else if (r->kind == StorageKind::Packed) {
        std::vector<uint8_t> tmp_u8;
        std::vector<uint16_t> tmp_sr;
        decode_packed_to_plain8_host(*r, tmp_u8, tmp_sr);
        sub.u8 = cat.u8 + static_cast<size_t>(row_off) * K;
        sub.s_row = cat.s_row + row_off;
        cuda_chk(cudaMemcpy(sub.u8, tmp_u8.data(), tmp_u8.size(), cudaMemcpyHostToDevice), "H2D cat packed u8");
        cuda_chk(cudaMemcpy(sub.s_row, tmp_sr.data(), tmp_sr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D cat packed sr");
      } else {
        sub.u8 = cat.u8 + static_cast<size_t>(row_off) * K;
        sub.s_row = cat.s_row + row_off;
        cuda_chk(cudaMemcpy(sub.u8, ff_.part_ptr(r->u8), r->u8.nbytes, cudaMemcpyHostToDevice), "H2D cat u8");
        cuda_chk(cudaMemcpy(sub.s_row, ff_.part_ptr(r->s_row), r->s_row.nbytes, cudaMemcpyHostToDevice), "H2D cat sr");
      }
      if (r->has_out_signs) {
        sub.out_signs = static_cast<uint32_t*>(
            upload_bytes(ff_.part_ptr(r->out_signs), r->out_signs.nbytes, counter));
      }
      row_off += m;
    }
    return true;
  };
  auto upload_bf16_as_f32 = [&](const std::string& name, size_t* counter, float* mean_out = nullptr) -> float* {
    const auto* r = ff_.find(name);
    if (!r || r->kind != StorageKind::Exact) return nullptr;
    const std::vector<float> v = decode_bf16_tensor(ff_, *r);
    if (mean_out && !v.empty()) {
      double s = 0.0;
      for (float x : v) s += x;
      *mean_out = static_cast<float>(s / static_cast<double>(v.size()));
    }
    return upload_f32_vec(v, counter);
  };

  // Non-layer embeddings (kept in RAM) & lm_head / final norm (pinned in VRAM)
  const auto* emb_rec = ff_.find("model.language_model.embed_tokens.weight");
  if (!emb_rec || emb_rec->kind != StorageKind::Int8Row) {
    if (err) *err = "missing embed_tokens";
    return false;
  }
  emb_u8_ = ff_.part_ptr(emb_rec->u8);
  emb_scale_ = reinterpret_cast<const uint16_t*>(ff_.part_ptr(emb_rec->scale));
  emb_dim_ = static_cast<int>(emb_rec->shape[1]);
  // Zero-copy GPU-mapped pinned copy of embed_tokens (0 MiB VRAM!) for CUDA 13.1 Conditional WHILE MTP graph + DFlash.
  {
    auto alloc_zc = [](const void* src, size_t nbytes, void** host_out) -> const void* {
      void* h = nullptr;
      if (cudaHostAlloc(&h, nbytes, cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
      }
      std::memcpy(h, src, nbytes);
      void* d = nullptr;
      if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
        return nullptr;
      }
      *host_out = h;
      return d;
    };
    const auto te0 = std::chrono::steady_clock::now();
    d_emb_u8_zc_ = static_cast<const uint8_t*>(alloc_zc(emb_u8_, emb_rec->u8.nbytes, &emb_u8_reg_));
    d_emb_scale_zc_ = static_cast<const uint16_t*>(alloc_zc(emb_scale_, emb_rec->scale.nbytes, &emb_scale_reg_));
    if (!d_emb_u8_zc_ || !d_emb_scale_zc_) {
      if (emb_u8_reg_) { cudaFreeHost(emb_u8_reg_); emb_u8_reg_ = nullptr; }
      if (emb_scale_reg_) { cudaFreeHost(emb_scale_reg_); emb_scale_reg_ = nullptr; }
      d_emb_u8_zc_ = nullptr;
      d_emb_scale_zc_ = nullptr;
    } else if (cfg.verbose) {
      const double reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
      std::printf("[g4x] embed_tokens zero-copy mapped in %.1f ms (0 MiB VRAM, %.1f MiB RAM)\n",
                  reg_ms, (emb_rec->u8.nbytes + emb_rec->scale.nbytes) / (1024.0 * 1024.0));
    }
  }

  d_final_norm_ = upload_bf16_as_f32("model.language_model.norm.weight", &stats_.non_expert_vram_bytes);
  d_lm_sign_in_ = upload_signs("HEAD.in.lm_head", &stats_.non_expert_vram_bytes);
  const int prec_lm = group_prec(1);
  const int prec_attn = group_prec(2);
  const int prec_mlp = group_prec(4);
  // Phase 17: Opt-in target LM head vocab shortlist (--lm-shortlist, e.g., 81920 KO+EN+RP+Emoji+Kana+CJK tokens).
  // Uploads ONLY the selected rows BEFORE expert slab allocation (+272 MiB VRAM -> ~+170 Q2 or +88 FITQ experts!).
  lm_short_to_vocab_.clear();
  lm_vocab_to_short_.clear();
  if (!cfg.lm_shortlist_path.empty() && !cfg.exact_f32) {
    std::ifstream sl_ifs(cfg.lm_shortlist_path);
    if (!sl_ifs) {
      if (err) *err = "failed to open --lm-shortlist: " + cfg.lm_shortlist_path;
      return false;
    }
    std::vector<uint8_t> seen_sl(spec::kVocabSize, 0);
    std::string line;
    while (std::getline(sl_ifs, line)) {
      const size_t b = line.find_first_not_of("\r\n\t ");
      if (b == std::string::npos) continue;
      const size_t e = line.find_last_not_of("\r\n\t ");
      std::string_view sv(line.data() + b, e - b + 1);
      if (sv.empty() || sv[0] == '#' || sv == "G4X_SHORTLIST_V1") continue;
      int32_t tid = -1;
      auto res = std::from_chars(sv.data(), sv.data() + sv.size(), tid);
      if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size() &&
          tid >= 0 && tid < spec::kVocabSize && !seen_sl[static_cast<size_t>(tid)]) {
        seen_sl[static_cast<size_t>(tid)] = 1;
        lm_short_to_vocab_.push_back(tid);
      }
    }
    if (lm_short_to_vocab_.empty()) {
      if (err) *err = "empty/invalid --lm-shortlist: " + cfg.lm_shortlist_path;
      return false;
    }
    if (static_cast<int>(lm_short_to_vocab_.size()) < spec::kVocabSize) {
      std::sort(lm_short_to_vocab_.begin(), lm_short_to_vocab_.end());
      lm_vocab_to_short_.assign(spec::kVocabSize, -1);
      for (size_t i = 0; i < lm_short_to_vocab_.size(); ++i) {
        lm_vocab_to_short_[static_cast<size_t>(lm_short_to_vocab_[i])] = static_cast<int32_t>(i);
      }
    } else {
      lm_short_to_vocab_.clear();
    }
  }
  if (!lm_short_to_vocab_.empty()) {
    const auto* r = ff_.find("lm_head.weight");
    if (!r || (r->kind != StorageKind::Plain8 && r->kind != StorageKind::Packed)) {
      if (err) *err = "missing plain8/packed lm_head.weight";
      return false;
    }
    const int V_full = static_cast<int>(r->shape[0]);
    const int K = static_cast<int>(r->shape[1]);
    const int V_eff = static_cast<int>(lm_short_to_vocab_.size());
    lm_head_.M = V_eff;
    lm_head_.K = K;
    lm_head_.rot_in = r->rot_in;
    lm_head_.rot_out = r->rot_out;
    lm_head_.sign_in = d_lm_sign_in_;
    size_t saved_bytes = 0;
    if (prec_lm == 4) {
      Q4PackView pv{};
      if (!q4_sidecar.find("lm_head", pv) || pv.M != V_full || pv.K != K) {
        if (err) *err = "missing/mismatched q4 sidecar tensor: lm_head";
        return false;
      }
      const size_t qs_row = static_cast<size_t>(K >> 1);
      const size_t sc_row = static_cast<size_t>(K >> 5) * sizeof(uint16_t);
      std::vector<uint8_t> sub_qs(static_cast<size_t>(V_eff) * qs_row);
      std::vector<uint8_t> sub_sc(static_cast<size_t>(V_eff) * sc_row);
      const uint8_t* src_qs = pv.qs;
      const uint8_t* src_sc = reinterpret_cast<const uint8_t*>(pv.sc);
      for (int i = 0; i < V_eff; ++i) {
        const size_t gid = static_cast<size_t>(lm_short_to_vocab_[static_cast<size_t>(i)]);
        std::memcpy(sub_qs.data() + static_cast<size_t>(i) * qs_row, src_qs + gid * qs_row, qs_row);
        std::memcpy(sub_sc.data() + static_cast<size_t>(i) * sc_row, src_sc + gid * sc_row, sc_row);
      }
      lm_head_.q4_qs = static_cast<uint8_t*>(upload_bytes(sub_qs.data(), sub_qs.size(), &stats_.non_expert_vram_bytes));
      lm_head_.q4_sc = static_cast<uint16_t*>(upload_bytes(sub_sc.data(), sub_sc.size(), &stats_.non_expert_vram_bytes));
      saved_bytes = static_cast<size_t>(V_full - V_eff) * (qs_row + sc_row);
    } else {
      std::vector<uint8_t> full_u8;
      std::vector<uint16_t> full_sr;
      const uint8_t* src_u8 = nullptr;
      const uint16_t* src_sr = nullptr;
      if (r->kind == StorageKind::Packed) {
        decode_packed_to_plain8_host(*r, full_u8, full_sr);
        src_u8 = full_u8.data();
        src_sr = full_sr.data();
      } else {
        src_u8 = ff_.part_ptr(r->u8);
        src_sr = reinterpret_cast<const uint16_t*>(ff_.part_ptr(r->s_row));
      }
      std::vector<uint8_t> sub_u8(static_cast<size_t>(V_eff) * static_cast<size_t>(K));
      std::vector<uint16_t> sub_sr(static_cast<size_t>(V_eff));
      for (int i = 0; i < V_eff; ++i) {
        const size_t gid = static_cast<size_t>(lm_short_to_vocab_[static_cast<size_t>(i)]);
        std::memcpy(sub_u8.data() + static_cast<size_t>(i) * static_cast<size_t>(K),
                    src_u8 + gid * static_cast<size_t>(K), static_cast<size_t>(K));
        sub_sr[static_cast<size_t>(i)] = src_sr[gid];
      }
      lm_head_.u8 = static_cast<uint8_t*>(upload_bytes(sub_u8.data(), sub_u8.size(), &stats_.non_expert_vram_bytes));
      lm_head_.s_row = static_cast<uint16_t*>(upload_bytes(sub_sr.data(), sub_sr.size() * sizeof(uint16_t), &stats_.non_expert_vram_bytes));
      saved_bytes = static_cast<size_t>(V_full - V_eff) * (static_cast<size_t>(K) + sizeof(uint16_t));
    }
    if (cfg.verbose) {
      std::printf("[g4x] Target LM head shortlist: V=%d/%d (saved %.1f MiB VRAM -> extra experts)\n",
                  V_eff, V_full, saved_bytes / (1024.0 * 1024.0));
    }
  } else {
    if (!upload_plain8("lm_head.weight", "lm_head", prec_lm == 4 ? 4 : 0, d_lm_sign_in_, &stats_.non_expert_vram_bytes, lm_head_)) return false;
  }

  // Load 30 layers non-expert weights + KV caches
  layers_.resize(spec::kNumLayers);
  for (int l = 0; l < spec::kNumLayers; ++l) {
    LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    lw.is_global = spec::is_global_layer(l);
    lw.n_kv = spec::kv_heads_for_layer(l);
    lw.hd = spec::head_dim_for_layer(l);
    lw.rot_pairs = lw.is_global ? spec::kGlobalRotPairs : (lw.hd / 2);
    lw.rope_theta = lw.is_global ? spec::kGlobalRopeTheta : spec::kSwaRopeTheta;
    lw.window = lw.is_global ? 0 : spec::kSwaWindow;
    lw.kv_cap = lw.is_global ? cfg.max_ctx : spec::kSwaKvCap;

    float* mean_ptr = (l == 0) ? &stats_.layer0_norm_mean : nullptr;
    lw.d_attn_norm = upload_bf16_as_f32(p + "input_layernorm.weight", &stats_.non_expert_vram_bytes, mean_ptr);
    lw.d_attn_post_norm = upload_bf16_as_f32(p + "post_attention_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_q_norm = upload_bf16_as_f32(p + "self_attn.q_norm.weight", &stats_.non_expert_vram_bytes);
    lw.d_k_norm = upload_bf16_as_f32(p + "self_attn.k_norm.weight", &stats_.non_expert_vram_bytes);

    if (const auto* sr = ff_.find(p + "layer_scalar"); sr && sr->has_data) {
      lw.layer_scalar = bf16_bits_to_f32(*reinterpret_cast<const uint16_t*>(ff_.part_ptr(sr->data)));
    }

    lw.d_q_sign_in = upload_signs("L" + std::to_string(l) + ".in.self_attn.q_proj", &stats_.non_expert_vram_bytes);
    lw.d_o_sign_in = upload_signs("L" + std::to_string(l) + ".in.self_attn.o_proj", &stats_.non_expert_vram_bytes);
    const std::string lp = "L" + std::to_string(l) + ".";
    int prec_attn_l = prec_attn;
    if (prec_attn_l == 0 && (q4_mask & 8) && !lw.is_global && l != 0) prec_attn_l = 4;
    if (!lw.is_global) {
      if (!upload_plain8_concat(
              {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"},
              lp + "qkv", prec_attn_l, lw.d_q_sign_in, &stats_.non_expert_vram_bytes, lw.qkv_concat,
              {&lw.q_proj, &lw.k_proj, &lw.v_proj})) return false;
    } else {
      if (!upload_plain8_concat(
              {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight"},
              lp + "qkv", prec_attn_l, lw.d_q_sign_in, &stats_.non_expert_vram_bytes, lw.qkv_concat,
              {&lw.q_proj, &lw.k_proj})) return false;
    }
    if (!upload_plain8(p + "self_attn.o_proj.weight", lp + "o", prec_attn_l, lw.d_o_sign_in, &stats_.non_expert_vram_bytes, lw.o_proj)) return false;

    // Shared MLP
    lw.d_ffn_norm = upload_bf16_as_f32(p + "pre_feedforward_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm = upload_bf16_as_f32(p + "post_feedforward_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm_1 = upload_bf16_as_f32(p + "post_feedforward_layernorm_1.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm_2 = upload_bf16_as_f32(p + "post_feedforward_layernorm_2.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_pre_norm_2 = upload_bf16_as_f32(p + "pre_feedforward_layernorm_2.weight", &stats_.non_expert_vram_bytes);

    lw.d_mlp_gu_sign_in = upload_signs("L" + std::to_string(l) + ".in.mlp.gate_proj", &stats_.non_expert_vram_bytes);
    lw.d_mlp_dn_sign_in = upload_signs("L" + std::to_string(l) + ".in.mlp.down_proj", &stats_.non_expert_vram_bytes);
    if (!upload_plain8_concat(
            {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"},
            lp + "mlp_gu", prec_mlp, lw.d_mlp_gu_sign_in, &stats_.non_expert_vram_bytes, lw.mlp_gu_concat,
            {&lw.mlp_gate, &lw.mlp_up})) return false;
    if (!upload_plain8(p + "mlp.down_proj.weight", lp + "mlp_dn", prec_mlp, lw.d_mlp_dn_sign_in, &stats_.non_expert_vram_bytes, lw.mlp_down)) return false;

    // Router
    const auto* rp = ff_.find(p + "router.proj.weight");
    if (!rp || !rp->has_data || rp->dtype != ExactDtype::BF16 ||
        rp->data.nbytes != spec::kNumExperts * H * sizeof(uint16_t)) {
      if (err) *err = "missing router.proj.weight at layer " + std::to_string(l);
      return false;
    }
    lw.d_router_proj_bf16 = static_cast<uint16_t*>(
        upload_bytes(ff_.part_ptr(rp->data), rp->data.nbytes, &stats_.non_expert_vram_bytes));
    lw.d_router_scale = upload_bf16_as_f32(p + "router.scale", &stats_.non_expert_vram_bytes);
    lw.d_per_expert_scale = upload_bf16_as_f32(p + "router.per_expert_scale", &stats_.non_expert_vram_bytes);

    // Shared expert gate_up input signs
    lw.d_exp_gu_sign_in = upload_signs("L" + std::to_string(l) + ".in.experts.gate_up", &stats_.non_expert_vram_bytes);

    // KV cache (default INT8, optional TurboQuant --kv-tq ~2x smaller than INT8, or legacy FP16 --kv-fp16)
    if (cfg.kv_fp16) {
      const size_t kv_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * lw.hd * sizeof(__half);
      lw.d_k_cache = static_cast<__half*>(d_alloc(kv_bytes));
      lw.d_v_cache = static_cast<__half*>(d_alloc(kv_bytes));
      stats_.kv_vram_bytes += 2 * kv_bytes;
    } else if (cfg.kv_tq) {
      const size_t data_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * (lw.hd / 2);
      const size_t sc_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * sizeof(__half);
      if (lw.is_global) {
        lw.d_v_tq4 = static_cast<uint8_t*>(d_alloc(data_bytes));
        lw.d_v_sc = static_cast<__half*>(d_alloc(sc_bytes));
        stats_.kv_vram_bytes += data_bytes + sc_bytes;
      } else {
        lw.d_k_tq4 = static_cast<uint8_t*>(d_alloc(data_bytes));
        lw.d_k_sc = static_cast<__half*>(d_alloc(sc_bytes));
        lw.d_k_qjl_sc = static_cast<__half*>(d_alloc(sc_bytes));
        lw.d_v_tq4 = static_cast<uint8_t*>(d_alloc(data_bytes));
        lw.d_v_sc = static_cast<__half*>(d_alloc(sc_bytes));
        stats_.kv_vram_bytes += 2 * data_bytes + 3 * sc_bytes;
      }
    } else {
      const size_t data_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * lw.hd * sizeof(int8_t);
      const size_t sc_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * sizeof(__half);
      if (lw.is_global) {
        // Single-buffer k_eq_v: store ONLY V_normed INT8 (4x smaller than FP16 K+V!)
        lw.d_v_i8 = static_cast<int8_t*>(d_alloc(data_bytes));
        lw.d_v_sc = static_cast<__half*>(d_alloc(sc_bytes));
        stats_.kv_vram_bytes += data_bytes + sc_bytes;
      } else {
        lw.d_k_i8 = static_cast<int8_t*>(d_alloc(data_bytes));
        lw.d_k_sc = static_cast<__half*>(d_alloc(sc_bytes));
        lw.d_v_i8 = static_cast<int8_t*>(d_alloc(data_bytes));
        lw.d_v_sc = static_cast<__half*>(d_alloc(sc_bytes));
        stats_.kv_vram_bytes += 2 * (data_bytes + sc_bytes);
      }
    }
  }
  q4_sidecar.close();

  // Startup sanity check on RMSNorm weight convention!
  if (cfg.verbose) {
    std::printf("[g4x] Sanity: mean(layers.0.input_layernorm.weight) = %.6f\n", stats_.layer0_norm_mean);
  }
  if (std::abs(stats_.layer0_norm_mean) < 0.25f) {
    if (err) *err = "Unexpected RMSNorm weight mean (~0.0 instead of ~1.0); check (1+w) convention!";
    return false;
  }

  // Allocate scratch activations (Phase 4E: union-aliased across non-overlapping phases for R=512 in ~70 MiB!)
  auto salloc = [&](size_t bytes) -> void* {
    stats_.scratch_vram_bytes += bytes;
    return d_alloc(bytes);
  };
  auto align64_sz = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
  constexpr size_t kR = spec::kMaxPrefillChunk;
  constexpr size_t kVR = spec::kMaxVerifyRows;
  // Always-live across layer phases:
  d_x_ = static_cast<float*>(salloc(kR * spec::kHiddenSize * sizeof(float)));
  d_moe_in_ = static_cast<float*>(salloc(kR * spec::kHiddenSize * sizeof(float)));
  d_mlp_out_ = static_cast<float*>(salloc(kR * spec::kHiddenSize * sizeof(float)));
  d_moe_sum_ = static_cast<float*>(salloc(kR * spec::kHiddenSize * sizeof(float)));
  d_x_i8_ = static_cast<int8_t*>(salloc(kR * 8192 * sizeof(int8_t)));
  d_x_sc_ = static_cast<float*>(salloc(kR * sizeof(float)));
  d_x_sum_ = static_cast<int32_t*>(salloc(kR * sizeof(int32_t)));
  d_norm_ = static_cast<float*>(salloc(kVR * spec::kHiddenSize * sizeof(float)));

  // Small exact_f32 / R=1 helper buffers (~100 KiB total)
  d_k_raw_ = static_cast<float*>(salloc(2048 * sizeof(float)));
  d_v_raw_ = static_cast<float*>(salloc(2048 * sizeof(float)));
  d_mlp_act_ = static_cast<float*>(salloc(spec::kSharedFfnSize * sizeof(float)));
  d_exp_act_ = static_cast<float*>(salloc(spec::kExpertFfnSize * sizeof(float)));
  d_rot_f32_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_y_rot_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_dn_rot_f32_ = static_cast<float*>(salloc(spec::kExpertFfnSize * sizeof(float)));

  // Phase-exclusive Union Arena A (~34 MiB for R=512: Attn <-> Post-O/MLP <-> MoE are 100% disjoint in time!)
  const size_t qkv_bytes = align64_sz(kR * 9216 * sizeof(float));
  const size_t qrot_bytes = align64_sz(kR * 8192 * sizeof(float));
  const size_t moe_tmp_bytes = align64_sz(kR * spec::kHiddenSize * sizeof(float));
  const size_t exp_gu_bytes = align64_sz(static_cast<size_t>(kMaxBatchedPairs) * 2 * spec::kExpertFfnSize * sizeof(float));
  const size_t moe_each_bytes = align64_sz(static_cast<size_t>(spec::kMaxPrefillChunk) * spec::kHiddenSize * sizeof(float));
  const size_t dn_i8_bytes = align64_sz(static_cast<size_t>(kMaxBatchedPairs) * spec::kExpertFfnSize * sizeof(int8_t));
  const size_t arena_bytes = std::max(qkv_bytes + qrot_bytes,
                                      moe_tmp_bytes + exp_gu_bytes + moe_each_bytes + dn_i8_bytes);
  auto* arena = static_cast<uint8_t*>(salloc(arena_bytes));

  // Phase 1 (Attn): d_qkv_raw_ [0..qkv), d_q_rot_ [qkv..qkv+qrot), d_attn_out_ aliases d_qkv_raw_, d_o_out_ aliases d_q_rot_
  d_qkv_raw_ = reinterpret_cast<float*>(arena);
  d_q_raw_ = d_qkv_raw_;
  d_q_rot_ = reinterpret_cast<float*>(arena + qkv_bytes);
  d_attn_out_ = reinterpret_cast<float*>(arena);
  d_o_out_ = reinterpret_cast<float*>(arena + qkv_bytes);

  // Phase 2 (Post-O / Router / Shared MLP): d_router_tmp_ [0..moe_tmp), d_mlp_gu_raw_ [moe_tmp..)
  d_router_tmp_ = reinterpret_cast<float*>(arena);
  d_mlp_gu_raw_ = reinterpret_cast<float*>(arena + moe_tmp_bytes);
  d_mlp_gate_ = d_mlp_gu_raw_;
  d_mlp_up_ = d_mlp_gu_raw_ + spec::kSharedFfnSize;

  // Phase 3 (MoE): d_moe_tmp_ [0..moe_tmp), d_exp_gu_, d_moe_each_, d_dn_x_i8_ (100% disjoint from Phase 1/2!)
  d_moe_tmp_ = reinterpret_cast<float*>(arena);
  d_exp_gu_ = reinterpret_cast<float*>(arena + moe_tmp_bytes);
  d_moe_each_ = reinterpret_cast<float*>(arena + moe_tmp_bytes + exp_gu_bytes);
  d_dn_x_i8_ = reinterpret_cast<int8_t*>(arena + moe_tmp_bytes + exp_gu_bytes + moe_each_bytes);
  d_dn_x_sc_ = static_cast<float*>(salloc(kMaxBatchedPairs * sizeof(float)));
  d_dn_x_sum_ = static_cast<int32_t*>(salloc(kMaxBatchedPairs * sizeof(int32_t)));
  d_top_ids_ = static_cast<int32_t*>(salloc(kR * spec::kTopK * sizeof(int32_t)));
  d_top_w_ = static_cast<float*>(salloc(kR * spec::kTopK * sizeof(float)));
  d_router_logits_ = static_cast<float*>(salloc(kR * spec::kNumExperts * sizeof(float)));
  d_lm_blk_val_ = static_cast<float*>(salloc(kVR * ops::kLmArgmaxMaxBlocks * sizeof(float)));
  d_lm_blk_idx_ = static_cast<int32_t*>(salloc(kVR * ops::kLmArgmaxMaxBlocks * sizeof(int32_t)));
  d_lm_out_val_ = static_cast<float*>(salloc(kVR * sizeof(float)));
  d_lm_out_idx_ = static_cast<int32_t*>(salloc(kVR * sizeof(int32_t)));
  // Zero-extra-VRAM Split-K buffer: aliases d_mlp_out_ (11.0 MiB, 100% idle during attention & MTP drafting;
  // R<=8 allows up to kAttnMaxSplits(32): 8 * 16 * 32 * 514 * 4 B = 8.42 MiB <= 11.0 MiB;
  // R in 9..16 caps at 16 splits: 16 * 16 * 16 * 514 * 4 B = 8.42 MiB <= 11.0 MiB!).
  static_assert(static_cast<size_t>(spec::kMaxPrefillChunk) * spec::kHiddenSize >=
                    static_cast<size_t>(8) * spec::kNumHeads *
                        ops::kAttnMaxSplits * (spec::kGlobalHeadDim + 2),
                "d_mlp_out_ must be large enough to alias d_attn_split_buf_ for R<=8 x kAttnMaxSplits");
  static_assert(static_cast<size_t>(spec::kMaxPrefillChunk) * spec::kHiddenSize >=
                    static_cast<size_t>(spec::kMaxVerifyRows) * spec::kNumHeads *
                        16 * (spec::kGlobalHeadDim + 2),
                "d_mlp_out_ must be large enough to alias d_attn_split_buf_ for R<=16 x 16 splits");
  d_attn_split_buf_ = d_mlp_out_;

  // Double-buffered PCIe staging slots (2 x 5 MiB, fits max (t6,t6)=4.25 MiB expert) + batched MoE descriptors
  stage_cap_bytes_ = 5ULL << 20;
  d_stage_[0] = static_cast<uint8_t*>(salloc(stage_cap_bytes_));
  d_stage_[1] = static_cast<uint8_t*>(salloc(stage_cap_bytes_));
  d_batched_work_ = salloc(kMaxBatchedWork * sizeof(gpu::BatchedExpWork));
  d_work_sub_idx_ = static_cast<int32_t*>(salloc(4 * kMaxBatchedWork * sizeof(int32_t)));
  d_pair_to_work_ = static_cast<int32_t*>(salloc(kMaxBatchedPairs * sizeof(int32_t)));
  d_row_map_ = salloc(kVR * sizeof(gpu::RowPairMap));
  d_staged_toks_ = static_cast<int32_t*>(salloc(kStageTokRing * kR * sizeof(int32_t)));
  d_staged_ws_ = static_cast<float*>(salloc(kStageTokRing * kR * sizeof(float)));
  d_pf_descs_ = salloc(spec::kNumExperts * sizeof(gpu::PrefillExpDesc));
  d_pf_tiles_ = salloc(kNumPfTileLists * kMaxPrefillTiles * sizeof(gpu::PrefillTileRef));
  d_pf_toks_ = static_cast<int32_t*>(salloc(kMaxBatchedPairs * sizeof(int32_t)));
  d_pf_ws_ = static_cast<float*>(salloc(kMaxBatchedPairs * sizeof(float)));
  d_pf_p2e_ = static_cast<int32_t*>(salloc(kMaxBatchedPairs * sizeof(int32_t)));

  // Phase 13A/13B: Single coalesced verify H2D blob + tiny tree buffers (~30 KiB total)
  vb_off_work_ = 0;
  vb_off_sub_ = align64_sz(kMaxVerifyWork * sizeof(gpu::BatchedExpWork));
  vb_off_p2w_ = vb_off_sub_ + align64_sz(14 * kMaxVerifyWork * sizeof(int32_t));
  vb_off_rmap_ = vb_off_p2w_ + align64_sz(kMaxVerifyPairs * sizeof(int32_t));
  verify_blob_bytes_ = vb_off_rmap_ + align64_sz(kVR * sizeof(gpu::RowPairMap));
  d_verify_blob_ = salloc(verify_blob_bytes_);
  cuda_chk(cudaMallocHost(&h_verify_blob_, verify_blob_bytes_), "pin h_verify_blob");
  d_tree_pos_ = static_cast<int32_t*>(salloc(kVR * sizeof(int32_t)));
  d_tree_mask_ = static_cast<uint16_t*>(salloc(kVR * sizeof(uint16_t)));
  d_tree_path_ = static_cast<int32_t*>(salloc(kVR * sizeof(int32_t)));
  cuda_chk(cudaMallocHost(&h_tree_pos_, kVR * sizeof(int32_t)), "pin h_tree_pos");
  cuda_chk(cudaMallocHost(&h_tree_mask_, kVR * sizeof(uint16_t)), "pin h_tree_mask");
  cuda_chk(cudaMallocHost(&h_tree_path_, kVR * sizeof(int32_t)), "pin h_tree_path");

  // Pinned host buffers (multi-wave host descriptors eliminate mid-layer cudaStreamSynchronize!)
  cuda_chk(cudaMallocHost(&h_top_ids_, kR * spec::kTopK * sizeof(int32_t)), "pin h_top_ids");
  cuda_chk(cudaMallocHost(&h_top_w_, kR * spec::kTopK * sizeof(float)), "pin h_top_w");
  cuda_chk(cudaMallocHost(&h_moe_in_, kR * spec::kHiddenSize * sizeof(float)), "pin h_moe_in");
  cuda_chk(cudaMallocHost(&h_cpu_moe_sum_, kR * spec::kHiddenSize * sizeof(float)), "pin h_cpu_moe_sum");
  cuda_chk(cudaMallocHost(&h_embed_row_, kR * spec::kHiddenSize * sizeof(float)), "pin h_embed_row");
  cuda_chk(cudaMallocHost(&h_next_tok_, kVR * sizeof(int32_t)), "pin h_next_tok");
  cuda_chk(cudaMallocHost(&h_max_logit_, kVR * sizeof(float)), "pin h_max_logit");
  cuda_chk(cudaMallocHost(&h_batch_logits_,
                          static_cast<size_t>(kVR) * spec::kVocabSize * sizeof(float)), "pin h_batch_logits");
  h_logits_ = h_batch_logits_;
  cuda_chk(cudaMallocHost(&h_verify_pkts_,
                          static_cast<size_t>(kVR) * sizeof(mtp::StochCandPacket)), "pin h_verify_pkts");
  cuda_chk(cudaMallocHost(&h_verify_rep_,
                          (static_cast<size_t>(kVR) * 256 + static_cast<size_t>(kVR)) * sizeof(int32_t)), "pin h_verify_rep");
  cuda_chk(cudaMallocHost(&h_verify_pos0_, sizeof(int32_t)), "pin h_verify_pos0");
  d_verify_pos0_ = static_cast<int32_t*>(salloc(sizeof(int32_t)));
  cuda_chk(cudaMallocHost(&h_promote_bounce_, stage_cap_bytes_), "pin h_promote_bounce");
  cuda_chk(cudaMallocHost(&h_stage_[0], stage_cap_bytes_), "pin h_stage0");
  cuda_chk(cudaMallocHost(&h_stage_[1], stage_cap_bytes_), "pin h_stage1");
  cuda_chk(cudaMallocHost(&h_batched_work_, kMaxPrefillWaves * kMaxBatchedWork * sizeof(gpu::BatchedExpWork)), "pin h_bwork");
  cuda_chk(cudaMallocHost(&h_work_sub_idx_, kMaxPrefillWaves * 4 * kMaxBatchedWork * sizeof(int32_t)), "pin h_wsub");
  cuda_chk(cudaMallocHost(&h_pair_to_work_, kMaxPrefillWaves * kMaxBatchedPairs * sizeof(int32_t)), "pin h_p2w");
  cuda_chk(cudaMallocHost(&h_row_map_, kVR * sizeof(gpu::RowPairMap)), "pin h_rmap");
  cuda_chk(cudaMallocHost(&h_staged_toks_, kStageTokRing * kR * sizeof(int32_t)), "pin h_stoks");
  cuda_chk(cudaMallocHost(&h_staged_ws_, kStageTokRing * kR * sizeof(float)), "pin h_sws");
  cuda_chk(cudaMallocHost(&h_pf_descs_, kMaxPrefillWaves * spec::kNumExperts * sizeof(gpu::PrefillExpDesc)), "pin h_pf_descs");
  cuda_chk(cudaMallocHost(&h_pf_tiles_, kMaxPrefillWaves * kNumPfTileLists * kMaxPrefillTiles * sizeof(gpu::PrefillTileRef)), "pin h_pf_tiles");
  cuda_chk(cudaMallocHost(&h_pf_toks_, kMaxPrefillWaves * kMaxBatchedPairs * sizeof(int32_t)), "pin h_pf_toks");
  cuda_chk(cudaMallocHost(&h_pf_ws_, kMaxPrefillWaves * kMaxBatchedPairs * sizeof(float)), "pin h_pf_ws");
  cuda_chk(cudaMallocHost(&h_pf_p2e_, kMaxPrefillWaves * kMaxBatchedPairs * sizeof(int32_t)), "pin h_pf_p2e");
  stage_slot_used_[0] = stage_slot_used_[1] = false;
  stage_tok_slot_ = 0;

  cpu_x_rot_.resize(spec::kHiddenSize);
  cpu_x_i8_.resize(spec::kHiddenSize);
  cpu_gu_out_.resize(2 * spec::kExpertFfnSize);
  cpu_act_.resize(spec::kExpertFfnSize);
  cpu_dn_out_.resize(spec::kHiddenSize);

  // Bind all 3,840 host experts + read calibration routing frequency from fitq_stats.json
  std::vector<std::array<int64_t, spec::kNumExperts>> freqs;
  parse_calib_freqs(cfg.model_dir + "/fitq_stats.json", freqs);

  struct ExpRef { int l; int e; int64_t freq; uint64_t bytes; };
  std::vector<ExpRef> order;
  order.reserve(spec::kNumLayers * spec::kNumExperts);

  for (int l = 0; l < spec::kNumLayers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".experts.";
    const auto* gu_sig_rec = ff_.find("L" + std::to_string(l) + ".in.experts.gate_up");
    const uint32_t* gu_sig_ptr = gu_sig_rec ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu_sig_rec->bits)) : nullptr;

    for (int e = 0; e < spec::kNumExperts; ++e) {
      const std::string ep = p + std::to_string(e);
      const auto* gu = ff_.find(ep + ".gate_up");
      const auto* dn = ff_.find(ep + ".down");
      if (!gu || !dn || gu->kind != StorageKind::Packed || dn->kind != StorageKind::Packed ||
          !matrix(gu->name, 2 * spec::kExpertFfnSize, H) ||
          !matrix(dn->name, H, spec::kExpertFfnSize)) {
        if (err) *err = "missing expert tensor at " + ep;
        return false;
      }
      const auto* dn_sig_rec = ff_.find(dn->sign_in_name);
      if ((gu_sig_rec && gu_sig_rec->bits.nbytes != H / 8) ||
          (dn_sig_rec && dn_sig_rec->bits.nbytes != spec::kExpertFfnSize / 8)) {
        if (err) *err = "invalid expert signs at " + ep;
        return false;
      }
      HostExpert& he = layers_[static_cast<size_t>(l)].host_exp[e];
      he.gu_streams = reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu->streams));
      he.gu_s_row = reinterpret_cast<const uint16_t*>(ff_.part_ptr(gu->s_row));
      he.gu_out_signs = gu->has_out_signs ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu->out_signs)) : nullptr;
      he.gu_sign_in = gu_sig_ptr;
      he.gu_unit = gu->unit;
      he.gu_code = gu->code;
      he.gu_stream_bytes = gu->streams.nbytes;
      he.gu_out_sign_bytes = gu->has_out_signs ? gu->out_signs.nbytes : 0;

      he.dn_streams = reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn->streams));
      he.dn_s_row = reinterpret_cast<const uint16_t*>(ff_.part_ptr(dn->s_row));
      he.dn_out_signs = dn->has_out_signs ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn->out_signs)) : nullptr;
      he.dn_sign_in = dn_sig_rec ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn_sig_rec->bits)) : nullptr;
      he.dn_unit = dn->unit;
      he.dn_code = dn->code;
      he.dn_stream_bytes = dn->streams.nbytes;
      he.dn_out_sign_bytes = dn->has_out_signs ? dn->out_signs.nbytes : 0;
      he.dn_in_sign_bytes = dn_sig_rec ? dn_sig_rec->bits.nbytes : 0;
      he.calib_freq = freqs[static_cast<size_t>(l)][static_cast<size_t>(e)];

      const uint64_t total_eb = he.gu_stream_bytes + he.dn_stream_bytes +
                                gu->s_row.nbytes + dn->s_row.nbytes +
                                he.gu_out_sign_bytes + he.dn_out_sign_bytes + he.dn_in_sign_bytes;
      if (gpu_supported(he)) order.push_back({l, e, he.calib_freq, total_eb});
    }
  }

  // Sort hottest experts first (learned expert profile if present, else fitq_stats.json calib freq)
  if ((cfg_.cold_q2 || cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && !cfg_.exact_f32) {
    if (!cold_q2_.open_or_build(cfg_.model_dir, ff_, *pool_, cfg_.rebuild_cold_q2, cfg_.verbose, err)) {
      return false;
    }
    for (int l = 0; l < spec::kNumLayers; ++l) {
      for (int e = 0; e < spec::kNumExperts; ++e) {
        const auto qv = cold_q2_.expert_view(l, e);
        HostExpert& he = layers_[static_cast<size_t>(l)].host_exp[e];
        if (!gpu_supported(he)) continue;
        he.gu_q2_qs = qv.gu_qs;
        he.gu_q2_sc = qv.gu_sc;
        he.dn_q2_qs = qv.dn_qs;
        he.dn_q2_sc = qv.dn_sc;
      }
    }
  }
  std::memset(exp_hit_counts_, 0, sizeof(exp_hit_counts_));
  std::memset(affinity_top_, 255, sizeof(affinity_top_));
  std::memset(affinity_w_, 0, sizeof(affinity_w_));
  std::memset(exp_future_pin_, 0, sizeof(exp_future_pin_));
  std::memset(prev_layer_top2_, 0, sizeof(prev_layer_top2_));
  std::memset(case_act_ema_, 0, sizeof(case_act_ema_));
  affinity_mat_.assign(static_cast<size_t>(spec::kNumLayers - 1) * spec::kNumExperts * spec::kNumExperts, 0);
  apex_extra_budget_ = 0;
  const bool has_profile = !cfg.expert_profile_path.empty() && !cfg.reset_expert_profile &&
                           load_expert_profile(cfg.expert_profile_path);
  if (has_profile && cfg.verbose) {
    std::printf("[g4x] Loaded expert profile from %s\n", cfg.expert_profile_path.c_str());
  }

  // Phase 5: Pack all 3,840 experts into one contiguous 2MB-hugepage pinned RAM arena for 25.1 GB/s zero-copy DMA!
  // (Skipped in pure --vram-q2 mode to save 11.3 GiB RAM & halve load time!)
  if (cfg_.pin_ram_experts && !cfg_.vram_q2) {
    auto align64_u = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
    uint64_t total_arena = 0;
    std::vector<uint64_t> offsets(spec::kNumLayers * spec::kNumExperts, 0);
    for (int l = 0; l < spec::kNumLayers; ++l) {
      for (int e = 0; e < spec::kNumExperts; ++e) {
        const HostExpert& he = layers_[static_cast<size_t>(l)].host_exp[e];
        if (!gpu_supported(he)) continue;
        const uint64_t eb = align64_u(he.gu_stream_bytes) +
                            align64_u(2 * spec::kExpertFfnSize * sizeof(uint16_t)) +
                            align64_u(he.gu_out_sign_bytes) +
                            align64_u(he.dn_stream_bytes) +
                            align64_u(spec::kHiddenSize * sizeof(uint16_t)) +
                            align64_u(he.dn_out_sign_bytes) +
                            align64_u(he.dn_in_sign_bytes);
        offsets[static_cast<size_t>(l * spec::kNumExperts + e)] = total_arena;
        if (eb > stage_cap_bytes_) {
          if (err) *err = "expert exceeds staging capacity";
          return false;
        }
        total_arena += eb;
      }
    }
    const uint64_t mem_avail = read_mem_available_bytes();
    if (mem_avail >= total_arena + (4ULL << 30)) {
      void* raw = nullptr;
      if (::posix_memalign(&raw, 2ULL << 20, static_cast<size_t>(total_arena)) == 0 && raw != nullptr) {
        ::madvise(raw, static_cast<size_t>(total_arena), MADV_HUGEPAGE);
        h_exp_arena_ = static_cast<uint8_t*>(raw);
        h_exp_arena_bytes_ = static_cast<size_t>(total_arena);
        struct ArenaPackCtx {
          std::vector<LayerWeights>* layers;
          const std::vector<uint64_t>* offsets;
          uint8_t* arena;
        };
        ArenaPackCtx apctx{&layers_, &offsets, h_exp_arena_};
        pool_->parallel_for([](void* c, int tid, int nth) {
          auto align64_l = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
          auto& ctx = *static_cast<ArenaPackCtx*>(c);
          constexpr int kTotal = spec::kNumLayers * spec::kNumExperts;
          for (int idx = tid; idx < kTotal; idx += nth) {
            const int l = idx / spec::kNumExperts;
            const int e = idx % spec::kNumExperts;
            HostExpert& he = (*ctx.layers)[static_cast<size_t>(l)].host_exp[e];
            if (!gpu_supported(he)) continue;
            uint8_t* base = ctx.arena + (*ctx.offsets)[static_cast<size_t>(idx)];
            uint64_t loff = 0;
            auto copy_part = [&](const void* src, uint64_t nb) -> uint8_t* {
              if (nb == 0 || !src) return nullptr;
              uint8_t* dst = base + loff;
              std::memcpy(dst, src, static_cast<size_t>(nb));
              loff += align64_l(nb);
              return dst;
            };
            he.gu_streams = reinterpret_cast<const uint32_t*>(copy_part(he.gu_streams, he.gu_stream_bytes));
            he.gu_s_row = reinterpret_cast<const uint16_t*>(copy_part(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t)));
            he.gu_out_signs = reinterpret_cast<const uint32_t*>(copy_part(he.gu_out_signs, he.gu_out_sign_bytes));
            he.dn_streams = reinterpret_cast<const uint32_t*>(copy_part(he.dn_streams, he.dn_stream_bytes));
            he.dn_s_row = reinterpret_cast<const uint16_t*>(copy_part(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t)));
            he.dn_out_signs = reinterpret_cast<const uint32_t*>(copy_part(he.dn_out_signs, he.dn_out_sign_bytes));
            he.dn_sign_in = reinterpret_cast<const uint32_t*>(copy_part(he.dn_sign_in, he.dn_in_sign_bytes));
            he.pinned_blob = base;
            he.blob_bytes = loff;
          }
        }, &apctx);
        cudaError_t reg_err = cudaHostRegister(h_exp_arena_, h_exp_arena_bytes_, cudaHostRegisterDefault);
        if (reg_err == cudaSuccess) {
          experts_pinned_ = true;
          stats_.pinned_ram_bytes = h_exp_arena_bytes_;
          stats_.experts_pinned = true;
        } else {
          cudaGetLastError();  // clear sticky error
          if (cfg.verbose) {
            std::printf("[g4x] Warning: cudaHostRegister(%.2f GiB) failed (%s); falling back to pageable arena\n",
                        h_exp_arena_bytes_ / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(reg_err));
          }
        }
      }
    } else if (cfg.verbose) {
      std::printf("[g4x] Warning: MemAvailable %.2f GiB < %.2f GiB required for pinned RAM arena; skipping\n",
                  mem_avail / (1024.0 * 1024.0 * 1024.0),
                  (total_arena + (4ULL << 30)) / (1024.0 * 1024.0 * 1024.0));
    }
  }

  // Phase 13A: Pack all 3,840 Q2_LM experts (6.0 GiB) into contiguous 2MB-hugepage pinned RAM arena!
  if (cfg_.pin_ram_experts && (cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && cold_q2_.is_open() && !cfg_.exact_f32) {
    auto align64_u = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
    uint64_t total_q2 = 0;
    std::vector<uint64_t> q2_off(spec::kNumLayers * spec::kNumExperts, 0);
    for (int l = 0; l < spec::kNumLayers; ++l) {
      for (int e = 0; e < spec::kNumExperts; ++e) {
        const HostExpert& he = layers_[static_cast<size_t>(l)].host_exp[e];
        if (!gpu_supported(he)) continue;
        const uint64_t qb = align64_u(ColdQ2Sidecar::kGuQsBytes) +
                            align64_u(ColdQ2Sidecar::kGuScBytes) +
                            align64_u(he.gu_out_sign_bytes) +
                            align64_u(ColdQ2Sidecar::kDnQsBytes) +
                            align64_u(ColdQ2Sidecar::kDnScBytes) +
                            align64_u(he.dn_out_sign_bytes) +
                            align64_u(he.dn_in_sign_bytes);
        q2_off[static_cast<size_t>(l * spec::kNumExperts + e)] = total_q2;
        if (qb > stage_cap_bytes_) {
          if (err) *err = "expert exceeds staging capacity";
          return false;
        }
        total_q2 += qb;
      }
    }
    const uint64_t mem_avail = read_mem_available_bytes();
    if (mem_avail >= total_q2 + (3ULL << 30)) {
      void* raw = nullptr;
      if (::posix_memalign(&raw, 2ULL << 20, static_cast<size_t>(total_q2)) == 0 && raw != nullptr) {
        ::madvise(raw, static_cast<size_t>(total_q2), MADV_HUGEPAGE);
        h_q2_arena_ = static_cast<uint8_t*>(raw);
        h_q2_arena_bytes_ = static_cast<size_t>(total_q2);
        struct Q2ArenaCtx {
          std::vector<LayerWeights>* layers;
          const std::vector<uint64_t>* offs;
          uint8_t* arena;
        } qctx{&layers_, &q2_off, h_q2_arena_};
        pool_->parallel_for([](void* c, int tid, int nth) {
          auto align64_l = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
          auto& ctx = *static_cast<Q2ArenaCtx*>(c);
          constexpr int kTotal = spec::kNumLayers * spec::kNumExperts;
          for (int idx = tid; idx < kTotal; idx += nth) {
            const int l = idx / spec::kNumExperts;
            const int e = idx % spec::kNumExperts;
            HostExpert& he = (*ctx.layers)[static_cast<size_t>(l)].host_exp[e];
            if (!gpu_supported(he)) continue;
            uint8_t* base = ctx.arena + (*ctx.offs)[static_cast<size_t>(idx)];
            uint64_t loff = 0;
            auto copy_part = [&](const void* src, uint64_t nb) -> uint8_t* {
              if (nb == 0 || !src) return nullptr;
              uint8_t* dst = base + loff;
              std::memcpy(dst, src, static_cast<size_t>(nb));
              loff += align64_l(nb);
              return dst;
            };
            he.gu_q2_qs = copy_part(he.gu_q2_qs, ColdQ2Sidecar::kGuQsBytes);
            he.gu_q2_sc = reinterpret_cast<const uint16_t*>(copy_part(he.gu_q2_sc, ColdQ2Sidecar::kGuScBytes));
            const uint8_t* gos = copy_part(he.gu_out_signs, he.gu_out_sign_bytes);
            he.dn_q2_qs = copy_part(he.dn_q2_qs, ColdQ2Sidecar::kDnQsBytes);
            he.dn_q2_sc = reinterpret_cast<const uint16_t*>(copy_part(he.dn_q2_sc, ColdQ2Sidecar::kDnScBytes));
            const uint8_t* dos = copy_part(he.dn_out_signs, he.dn_out_sign_bytes);
            const uint8_t* dis = copy_part(he.dn_sign_in, he.dn_in_sign_bytes);
            if (!he.pinned_blob) {
              he.gu_out_signs = reinterpret_cast<const uint32_t*>(gos);
              he.dn_out_signs = reinterpret_cast<const uint32_t*>(dos);
              he.dn_sign_in = reinterpret_cast<const uint32_t*>(dis);
            }
            he.pinned_q2_blob = base;
            he.q2_blob_bytes = loff;
          }
        }, &qctx);
        if (cudaHostRegister(h_q2_arena_, h_q2_arena_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
          q2_pinned_ = true;
          stats_.pinned_ram_bytes += h_q2_arena_bytes_;
          stats_.experts_pinned = true;
        } else {
          cudaGetLastError();
        }
      }
    }
  }

  std::sort(order.begin(), order.end(), [&](const ExpRef& a, const ExpRef& b) {
    const HostExpert& ha = layers_[static_cast<size_t>(a.l)].host_exp[a.e];
    const HostExpert& hb = layers_[static_cast<size_t>(b.l)].host_exp[b.e];
    double eff_a = static_cast<double>(a.freq);
    double eff_b = static_cast<double>(b.freq);
    if (has_profile) {
      const uint64_t la = ha.learned_freq;
      const uint64_t lb = hb.learned_freq;
      eff_a = (la > 0) ? (static_cast<double>(la) + 1e-4 * static_cast<double>(a.freq))
                       : (1e-6 * static_cast<double>(a.freq));
      eff_b = (lb > 0) ? (static_cast<double>(lb) + 1e-4 * static_cast<double>(b.freq))
                       : (1e-6 * static_cast<double>(b.freq));
    }
    const double da = (eff_a * expert_cpu_cost_weight(ha.gu_code, ha.dn_code)) /
                      static_cast<double>(std::max<uint64_t>(1, a.bytes));
    const double db = (eff_b * expert_cpu_cost_weight(hb.gu_code, hb.dn_code)) /
                      static_cast<double>(std::max<uint64_t>(1, b.bytes));
    if (da != db) return da > db;
    if (a.bytes != b.bytes) return a.bytes < b.bytes;
    return (a.l * 128 + a.e) < (b.l * 128 + b.e);
  });

  if (!cfg_.all_cpu_experts) {
    cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo before experts");
    const uint64_t used_now = total_b - free_b;
    const uint64_t mtp_res = static_cast<uint64_t>(std::max(0, cfg_.mtp_vram_reserve_mib)) << 20;
    const uint64_t budget_bytes = static_cast<uint64_t>(cfg_.vram_budget_mib) << 20;
    uint64_t avail = (budget_bytes > used_now + mtp_res + (192ULL << 20))
                         ? (budget_bytes - used_now - mtp_res - (192ULL << 20))
                         : 0;
    const uint64_t hard_cap = (free_b > mtp_res + (256ULL << 20)) ? (free_b - mtp_res - (256ULL << 20)) : 0;
    avail = std::min(avail, hard_cap);

    auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
    struct ChosenExp { ExpRef er; bool is_q2; uint64_t bytes; };
    std::vector<ChosenExp> chosen;
    uint64_t slab_bytes = 0;
    const int exact_quota = cfg_.vram_q2 ? 0
                          : (cfg_.vram_mixed_exact > 0 ? cfg_.vram_mixed_exact : (spec::kNumLayers * spec::kNumExperts));
    int exact_chosen = 0;
    for (const auto& er : order) {
      const LayerWeights& lw = layers_[static_cast<size_t>(er.l)];
      const HostExpert& he = lw.host_exp[er.e];
      const bool use_q2 = (exact_chosen >= exact_quota) && cold_q2_.is_open() && he.gu_q2_qs && he.dn_q2_qs;
      const uint64_t eb = use_q2
          ? (align64(ColdQ2Sidecar::kGuQsBytes) + align64(ColdQ2Sidecar::kGuScBytes) +
             align64(he.gu_out_sign_bytes) + align64(ColdQ2Sidecar::kDnQsBytes) +
             align64(ColdQ2Sidecar::kDnScBytes) + align64(he.dn_out_sign_bytes) +
             align64(he.dn_in_sign_bytes))
          : (align64(he.gu_stream_bytes) + align64(2 * spec::kExpertFfnSize * sizeof(uint16_t)) +
             align64(he.gu_out_sign_bytes) + align64(he.dn_stream_bytes) +
             align64(spec::kHiddenSize * sizeof(uint16_t)) + align64(he.dn_out_sign_bytes) +
             align64(he.dn_in_sign_bytes));
      if (slab_bytes + eb > avail) continue;
      slab_bytes += eb;
      chosen.push_back({er, use_q2, eb});
      if (!use_q2) ++exact_chosen;
    }

    int q2_chosen = 0;
    if (slab_bytes > 0) {
      uint8_t* slab = static_cast<uint8_t*>(d_alloc(static_cast<size_t>(slab_bytes)));
      exp_slab_ = slab;
      exp_slab_bytes_ = static_cast<size_t>(slab_bytes);
      uint64_t off = 0;
      cache_slots_.clear();
      cache_slots_.reserve(chosen.size());
      for (const auto& ce : chosen) {
        const ExpRef& er = ce.er;
        LayerWeights& lw = layers_[static_cast<size_t>(er.l)];
        HostExpert& he = lw.host_exp[er.e];
        const uint64_t eb = ce.bytes;
        CacheSlot slot;
        slot.ptr = slab + off;
        slot.cap_bytes = eb;
        slot.bucket = ce.is_q2 ? 3 : expert_bucket(he.gu_code, he.dn_code);
        slot.layer = er.l;
        slot.exp = er.e;
        slot.score = 1.0f + std::min(3.0f, static_cast<float>(he.calib_freq) / 20000.0f);
        slot.last_step = 0;
        const int sidx = static_cast<int>(cache_slots_.size());
        cache_slots_.push_back(slot);
        lw.exp_score[er.e] = slot.score;
        lw.exp_last_step[er.e] = 0;

        uint64_t loff = 0;
        auto take = [&](const void* src, uint64_t nb) -> void* {
          if (nb == 0 || !src) return nullptr;
          uint8_t* dst = slot.ptr + loff;
          cuda_chk(cudaMemcpyAsync(dst, src, static_cast<size_t>(nb), cudaMemcpyHostToDevice, stream_main_), "H2D exp");
          loff += align64(nb);
          stats_.expert_vram_bytes += nb;
          return dst;
        };
        DevExpert& de = lw.dev_exp[er.e];
        if (ce.is_q2) {
          de.gu_q2_qs = static_cast<uint8_t*>(take(he.gu_q2_qs, ColdQ2Sidecar::kGuQsBytes));
          de.gu_q2_sc = static_cast<uint16_t*>(take(he.gu_q2_sc, ColdQ2Sidecar::kGuScBytes));
          de.gu_out_signs = static_cast<uint32_t*>(take(he.gu_out_signs, he.gu_out_sign_bytes));
          de.gu_sign_in = lw.d_exp_gu_sign_in;
          de.dn_q2_qs = static_cast<uint8_t*>(take(he.dn_q2_qs, ColdQ2Sidecar::kDnQsBytes));
          de.dn_q2_sc = static_cast<uint16_t*>(take(he.dn_q2_sc, ColdQ2Sidecar::kDnScBytes));
          de.dn_out_signs = static_cast<uint32_t*>(take(he.dn_out_signs, he.dn_out_sign_bytes));
          de.dn_sign_in = static_cast<uint32_t*>(take(he.dn_sign_in, he.dn_in_sign_bytes));
          de.is_q2 = true;
          ++q2_chosen;
        } else {
          de.gu_streams = static_cast<uint32_t*>(take(he.gu_streams, he.gu_stream_bytes));
          de.gu_s_row = static_cast<uint16_t*>(take(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t)));
          de.gu_out_signs = static_cast<uint32_t*>(take(he.gu_out_signs, he.gu_out_sign_bytes));
          de.gu_sign_in = lw.d_exp_gu_sign_in;
          de.gu_unit = he.gu_unit;
          de.gu_code = he.gu_code;
          de.dn_streams = static_cast<uint32_t*>(take(he.dn_streams, he.dn_stream_bytes));
          de.dn_s_row = static_cast<uint16_t*>(take(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t)));
          de.dn_out_signs = static_cast<uint32_t*>(take(he.dn_out_signs, he.dn_out_sign_bytes));
          de.dn_sign_in = static_cast<uint32_t*>(take(he.dn_sign_in, he.dn_in_sign_bytes));
          de.dn_unit = he.dn_unit;
          de.dn_code = he.dn_code;
          de.is_q2 = false;
        }
        de.slot_idx = sidx;
        de.resident = true;
        he.in_vram = true;
        off += eb;
        ++stats_.vram_experts;
      }
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync expert slab upload");
      start_promote_thread();
    }
    if (cfg_.verbose && q2_chosen > 0) {
      std::printf("[g4x HOBBIT-VRAM] exact_4.5bpw=%d + q2_2.25bpw=%d = %d/3840 VRAM experts (%.1f%%)\n",
                  exact_chosen, q2_chosen, exact_chosen + q2_chosen,
                  100.0 * (exact_chosen + q2_chosen) / (spec::kNumLayers * spec::kNumExperts));
    }
  }

  calibrate_roofline();
  cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo after load");
  stats_.free_vram_after_load_mib = free_b >> 20;
  stats_.load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (cfg.verbose) {
    char dense_desc[80];
    const char* attn_desc = (prec_attn == 6) ? "Q6"
                          : (prec_attn == 4) ? "Q4"
                          : ((q4_mask & 8) ? "SWA4/G8" : "Q8");
    std::snprintf(dense_desc, sizeof(dense_desc), "lm=Q%d,attn=%s,mlp=Q%d",
                  prec_lm == 4 ? 4 : 8,
                  attn_desc,
                  prec_mlp == 6 ? 6 : (prec_mlp == 4 ? 4 : 8));
    std::printf(
        "[g4x] Loaded in %.2fs | dense=%s | non_exp=%.1f MiB kv=%.1f MiB%s scratch=%.1f MiB exp=%.1f MiB | "
        "VRAM experts=%d/%d (%.1f%%) | pinned_ram=%.2f GiB (%s) | idle_before=%zu MiB free_after=%zu MiB\n",
        stats_.load_sec,
        dense_desc,
        stats_.non_expert_vram_bytes / (1024.0 * 1024.0),
        stats_.kv_vram_bytes / (1024.0 * 1024.0),
        cfg.kv_fp16 ? " (FP16)" : (cfg.kv_tq ? " (TQ4)" : ""),
        stats_.scratch_vram_bytes / (1024.0 * 1024.0),
        stats_.expert_vram_bytes / (1024.0 * 1024.0),
        stats_.vram_experts, stats_.total_experts,
        100.0 * stats_.vram_experts / stats_.total_experts,
        stats_.pinned_ram_bytes / (1024.0 * 1024.0 * 1024.0),
        stats_.experts_pinned ? "PINNED" : "MMAP",
        stats_.idle_vram_before_mib, stats_.free_vram_after_load_mib);
  }
  return true;
}

void Gemma4Engine::poll_async_promote(bool launch_dmas, int cur_layer) {
  if (cache_slots_.empty()) return;
  // Pass 1: Complete any finished PCIe DMAs in the ring!
  for (int r = 0; r < kPromRing; ++r) {
    PromSlot& ps = prom_ring_[r];
    if (ps.state.load(std::memory_order_acquire) != 3) continue;
    if (cudaEventQuery(ps.ev_done) != cudaSuccess) continue;
    LayerWeights& lw = layers_[static_cast<size_t>(ps.layer)];
    lw.dev_exp[ps.exp].resident = true;
    lw.host_exp[ps.exp].in_vram = true;
    lw.exp_miss_streak[ps.exp] = 0;
    CacheSlot& slot = cache_slots_[static_cast<size_t>(ps.cache_slot)];
    slot.layer = ps.layer;
    slot.exp = ps.exp;
    slot.score = 2.5f;
    slot.last_step = global_step_;
    lw.exp_score[ps.exp] = 2.5f;
    lw.exp_last_step[ps.exp] = global_step_;
    ps.layer = ps.exp = ps.cache_slot = -1;
    ps.state.store(0, std::memory_order_release);
    ++total_promotions_;
  }
  // FineMoE preemption: pause promotion DMAs whenever an urgent staged PCIe DMA is active.
  if (!launch_dmas || prefill_borrow_active_) return;

  // FineMoE priority order: launch READY_DMA slots closest ahead of `cur_layer` first.
  int ready_ord[kPromRing];
  float ready_prio[kPromRing];
  int n_ready = 0;
  for (int r = 0; r < kPromRing; ++r) {
    PromSlot& ps = prom_ring_[r];
    if (ps.state.load(std::memory_order_acquire) != 2) continue;
    const int dist = ps.layer - cur_layer;
    const float prio = (cur_layer >= 0 && dist > 0) ? (1.0f / static_cast<float>(dist)) : 0.05f;
    int pos = n_ready++;
    while (pos > 0 && prio > ready_prio[pos - 1]) {
      ready_ord[pos] = ready_ord[pos - 1];
      ready_prio[pos] = ready_prio[pos - 1];
      --pos;
    }
    ready_ord[pos] = r;
    ready_prio[pos] = prio;
  }

  // Pass 2: Launch async PCIe DMA for READY_DMA slots in priority order!
  bool recorded_main = false;
  for (int oi = 0; oi < n_ready; ++oi) {
    PromSlot& ps = prom_ring_[ready_ord[oi]];
    if (ps.state.load(std::memory_order_acquire) != 2) continue;
    const int layer = ps.layer;
    const int exp = ps.exp;
    if (layer < 0 || exp < 0) {
      ps.state.store(0, std::memory_order_release);
      continue;
    }
    LayerWeights& lw = layers_[static_cast<size_t>(layer)];
    if (lw.dev_exp[exp].resident) {
      ps.layer = ps.exp = -1;
      ps.state.store(0, std::memory_order_release);
      continue;
    }
    const HostExpert& he = lw.host_exp[exp];
    const bool prom_q2 = (cfg_.vram_q2 || (cfg_.vram_mixed_exact > 0 && q2_pinned_)) &&
                         cold_q2_.is_open() && he.gu_q2_qs && he.dn_q2_qs;
    const int bkt = prom_q2 ? 3 : expert_bucket(he.gu_code, he.dn_code);
    const uint64_t need = ps.bytes;
    if (!gpu_supported(he) || !need || need > stage_cap_bytes_) {
      ps.state.store(0, std::memory_order_release);
      continue;
    }

    int best_slot = -1;
    float best_score = 1e30f;
    for (size_t si = 0; si < cache_slots_.size(); ++si) {
      const CacheSlot& cs = cache_slots_[si];
      // Phase 16: Allow cross-bucket promotion among exact FITQ slots (keep bucket 3 strictly Q2_LM)
      // while mildly preferring same-bucket cold slots so mixed-code Official models don't starve.
      if ((cs.bucket == 3) != prom_q2 || cs.cap_bytes < need) continue;
      // Never evict a cache slot that currently has an inflight DMA!
      bool locked = false;
      for (int o = 0; o < kPromRing; ++o) {
        if (prom_ring_[o].state.load(std::memory_order_relaxed) == 3 &&
            prom_ring_[o].cache_slot == static_cast<int>(si)) {
          locked = true;
          break;
        }
      }
      if (locked) continue;
      const uint64_t age = (global_step_ > cs.last_step) ? (global_step_ - cs.last_step) : 0;
      float eff = cs.score * decay_pow(age);
      if (cs.bucket != bkt) eff += 0.35f;
      // Farthest-Future eviction (arXiv:2611.15842): protect upcoming/affinity-pinned experts.
      if (cs.layer >= 0 && cs.exp >= 0) {
        if (exp_future_pin_[cs.layer][cs.exp] >= global_step_) {
          eff += 1000.0f;
        } else if (cur_layer >= 0 && cs.layer > cur_layer && cs.layer <= cur_layer + 2 &&
                   cs.last_step + 4 >= global_step_) {
          eff += 4.0f;
        }
      }
      if (eff < best_score) {
        best_score = eff;
        best_slot = static_cast<int>(si);
      }
    }
    if (best_slot < 0) {
      ps.layer = ps.exp = -1;
      ps.state.store(0, std::memory_order_release);
      continue;
    }

    CacheSlot& victim = cache_slots_[static_cast<size_t>(best_slot)];
    if (victim.layer >= 0 && victim.exp >= 0) {
      LayerWeights& vlw = layers_[static_cast<size_t>(victim.layer)];
      vlw.dev_exp[victim.exp].resident = false;
      vlw.dev_exp[victim.exp].slot_idx = -1;
      vlw.host_exp[victim.exp].in_vram = false;
    }
    victim.layer = -1;
    victim.exp = -1;

    auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
    uint64_t loff = 0;
    auto assign = [&](uint64_t nb) -> void* {
      if (nb == 0) return nullptr;
      uint8_t* dst = victim.ptr + loff;
      loff += align64(nb);
      return dst;
    };
    DevExpert& de = lw.dev_exp[exp];
    if (prom_q2) {
      de.gu_q2_qs = static_cast<uint8_t*>(assign(ColdQ2Sidecar::kGuQsBytes));
      de.gu_q2_sc = static_cast<uint16_t*>(assign(ColdQ2Sidecar::kGuScBytes));
      de.gu_out_signs = static_cast<uint32_t*>(assign(he.gu_out_sign_bytes));
      de.gu_sign_in = lw.d_exp_gu_sign_in;
      de.dn_q2_qs = static_cast<uint8_t*>(assign(ColdQ2Sidecar::kDnQsBytes));
      de.dn_q2_sc = static_cast<uint16_t*>(assign(ColdQ2Sidecar::kDnScBytes));
      de.dn_out_signs = static_cast<uint32_t*>(assign(he.dn_out_sign_bytes));
      de.dn_sign_in = static_cast<uint32_t*>(assign(he.dn_in_sign_bytes));
      de.is_q2 = true;
    } else {
      de.gu_streams = static_cast<uint32_t*>(assign(he.gu_stream_bytes));
      de.gu_s_row = static_cast<uint16_t*>(assign(2 * spec::kExpertFfnSize * sizeof(uint16_t)));
      de.gu_out_signs = static_cast<uint32_t*>(assign(he.gu_out_sign_bytes));
      de.gu_sign_in = lw.d_exp_gu_sign_in;
      de.gu_unit = he.gu_unit;
      de.gu_code = he.gu_code;

      de.dn_streams = static_cast<uint32_t*>(assign(he.dn_stream_bytes));
      de.dn_s_row = static_cast<uint16_t*>(assign(spec::kHiddenSize * sizeof(uint16_t)));
      de.dn_out_signs = static_cast<uint32_t*>(assign(he.dn_out_sign_bytes));
      de.dn_sign_in = static_cast<uint32_t*>(assign(he.dn_in_sign_bytes));
      de.dn_unit = he.dn_unit;
      de.dn_code = he.dn_code;
      de.is_q2 = false;
    }
    de.slot_idx = best_slot;
    de.resident = false;

    if (!recorded_main) {
      cuda_chk(cudaEventRecord(ev_main_before_promote_, stream_main_), "rec main before promote");
      cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_main_before_promote_, 0), "wait main before promote");
      recorded_main = true;
    }
    const void* dma_src = prom_q2
        ? static_cast<const void*>(he.pinned_q2_blob)
        : ((experts_pinned_ && he.pinned_blob != nullptr) ? static_cast<const void*>(he.pinned_blob)
                                                          : static_cast<const void*>(ps.h_buf));
    cuda_chk(cudaMemcpyAsync(victim.ptr, dma_src, static_cast<size_t>(ps.bytes),
                             cudaMemcpyHostToDevice, stream_pcie_), "H2D pinned promote");
    cuda_chk(cudaEventRecord(ps.ev_done, stream_pcie_), "rec promote done");
    ps.cache_slot = best_slot;
    ps.state.store(3, std::memory_order_release);  // DMA_INFLIGHT
  }
}

void Gemma4Engine::maybe_promote_expert(int layer, int exp, const int32_t* protected_ids, int n_prot, int min_streak) {
  if (prefill_borrow_active_ || layer < 0 || layer >= spec::kNumLayers ||
      exp < 0 || exp >= spec::kNumExperts) return;
  if (protected_ids && n_prot > 0 && layer >= 0 && layer < spec::kNumLayers) {
    for (int i = 0; i < n_prot; ++i) {
      const int pid = protected_ids[i];
      if (pid >= 0 && pid < spec::kNumExperts) exp_future_pin_[layer][pid] = global_step_ + 2;
    }
  }
  if (cfg_.all_cpu_experts || cache_slots_.empty()) return;
  LayerWeights& lw = layers_[static_cast<size_t>(layer)];
  if (!gpu_supported(lw.host_exp[exp]) || lw.dev_exp[exp].resident) return;
  if (lw.exp_miss_streak[exp] < min_streak) return;

  // Deduplicate against already queued/inflight ring slots & find a FREE slot
  int free_r = -1;
  for (int r = 0; r < kPromRing; ++r) {
    const int st = prom_ring_[r].state.load(std::memory_order_acquire);
    if (st == 0) {
      if (free_r < 0) free_r = r;
    } else if (prom_ring_[r].layer == layer && prom_ring_[r].exp == exp) {
      return;  // Already in progress!
    }
  }
  if (free_r < 0) return;

  PromSlot& ps = prom_ring_[free_r];
  ps.layer = layer;
  ps.exp = exp;
  ps.cache_slot = -1;
  const HostExpert& he = lw.host_exp[exp];
  if ((cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && q2_pinned_ && he.pinned_q2_blob != nullptr) {
    ps.bytes = he.q2_blob_bytes;
    ps.state.store(2, std::memory_order_release);
    return;
  }
  if (cfg_.vram_q2) return;  // No FITQ pinned arena in pure --vram-q2 mode
  if (experts_pinned_ && he.pinned_blob != nullptr) {
    // Zero-copy! Skip background CPU memcpy completely and mark READY_DMA immediately!
    ps.bytes = he.blob_bytes;
    ps.state.store(2, std::memory_order_release);
    return;
  }
  ps.state.store(1, std::memory_order_release);  // COPYING_BG
  {
    std::lock_guard<std::mutex> lk(promote_mtx_);
    prom_q_[prom_q_tail_] = free_r;
    prom_q_tail_ = (prom_q_tail_ + 1) % (kPromRing * 2);
  }
  promote_cv_.notify_one();
}

void Gemma4Engine::run_plain8(const DevPlain8& w, const float* d_x, float* d_y) {
  if (cfg_.exact_f32) {
    gpu::launch_rot_in_f32(d_x, w.sign_in, 1, w.K, w.rot_in, d_rot_f32_, stream_main_);
    gpu::launch_plain8_gemv_f32(w.u8, w.s_row, w.M, w.K, d_rot_f32_,
                                w.rot_out > 1 ? d_y_rot_ : d_y, stream_main_);
  } else {
    gpu::launch_rot_in_a8(d_x, w.sign_in, 1, w.K, w.rot_in,
                          d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
    gpu::launch_plain8_gemv_a8(w.u8, w.s_row, w.M, w.K,
                               d_x_i8_, d_x_sc_, d_x_sum_,
                               w.rot_out > 1 ? d_y_rot_ : d_y, stream_main_);
  }
  if (w.rot_out > 1) {
    gpu::launch_inv_rot_out(d_y_rot_, w.out_signs, 1, w.M, w.rot_out, d_y, stream_main_);
  }
}

void Gemma4Engine::record_and_prefetch_affinity(int layer, const int32_t* top_ids, int R, bool is_verify) {
  if (!is_verify || layer < 0 || layer >= spec::kNumLayers || !top_ids || R <= 0) return;
  const int rlim = std::min(R, spec::kMaxVerifyRows);
  const bool have_mat = affinity_mat_.size() == static_cast<size_t>((spec::kNumLayers - 1) * spec::kNumExperts * spec::kNumExperts);

  // Record online co-occurrence (prev layer top-2 -> current layer top-2)
  if (layer > 0 && have_mat) {
    const size_t lbase = static_cast<size_t>(layer - 1) * spec::kNumExperts * spec::kNumExperts;
    for (int r = 0; r < rlim; ++r) {
      const int32_t c0 = top_ids[r * spec::kTopK + 0];
      const int32_t c1 = top_ids[r * spec::kTopK + 1];
      for (int p = 0; p < 2; ++p) {
        const int32_t pid = prev_layer_top2_[r][p];
        if (pid < 0 || pid >= spec::kNumExperts) continue;
        const size_t rbase = lbase + static_cast<size_t>(pid) * spec::kNumExperts;
        if (c0 >= 0 && c0 < spec::kNumExperts && affinity_mat_[rbase + static_cast<size_t>(c0)] < 65535u)
          affinity_mat_[rbase + static_cast<size_t>(c0)] += 1;
        if (c1 >= 0 && c1 < spec::kNumExperts && affinity_mat_[rbase + static_cast<size_t>(c1)] < 65535u)
          affinity_mat_[rbase + static_cast<size_t>(c1)] += 1;
      }
    }
  }
  for (int r = 0; r < rlim; ++r) {
    prev_layer_top2_[r][0] = top_ids[r * spec::kTopK + 0];
    prev_layer_top2_[r][1] = top_ids[r * spec::kTopK + 1];
  }

  // DuoServe-MoE + APEX: pin and optionally prefetch top next-layer affinity candidates.
  if (layer + 1 >= spec::kNumLayers || cfg_.all_cpu_experts || cache_slots_.empty()) return;
  uint16_t agg[spec::kNumExperts] = {};
  for (int r = 0; r < rlim; ++r) {
    for (int k = 0; k < 2; ++k) {
      const int id = top_ids[r * spec::kTopK + k];
      if (id < 0 || id >= spec::kNumExperts) continue;
      for (int t = 0; t < 4; ++t) {
        const uint8_t cand = affinity_top_[layer][id][t];
        const uint8_t w = affinity_w_[layer][id][t];
        if (cand < spec::kNumExperts && w > 0) agg[cand] += w;
      }
    }
  }
  const int n_pick = std::min(4, 2 + apex_extra_budget_);
  int best_c[4] = {-1, -1, -1, -1};
  uint16_t best_s[4] = {0, 0, 0, 0};
  for (int c = 0; c < spec::kNumExperts; ++c) {
    const uint16_t sc = agg[c];
    if (sc < 64) continue;
    for (int k = 0; k < n_pick; ++k) {
      if (sc > best_s[k]) {
        for (int s = n_pick - 1; s > k; --s) { best_s[s] = best_s[s - 1]; best_c[s] = best_c[s - 1]; }
        best_s[k] = sc;
        best_c[k] = c;
        break;
      }
    }
  }
  const LayerWeights& nlw = layers_[static_cast<size_t>(layer + 1)];
  for (int k = 0; k < n_pick; ++k) {
    const int cand = best_c[k];
    if (cand < 0) break;
    exp_future_pin_[layer + 1][cand] = global_step_ + 4;
    if (best_s[k] >= 96 && !nlw.dev_exp[cand].resident) {
      maybe_promote_expert(layer + 1, cand, nullptr, 0, 0);
    }
  }
}

void Gemma4Engine::calibrate_roofline() {
  if ((!experts_pinned_ && !q2_pinned_) || cfg_.all_cpu_experts || layers_.empty() || !d_stage_[0]) return;
  const HostExpert& he = layers_[0].host_exp[0];
  if (!gpu_supported(he)) return;
  const uint8_t* pcie_src = (experts_pinned_ && he.pinned_blob) ? he.pinned_blob : he.pinned_q2_blob;
  const uint64_t pcie_bytes = (experts_pinned_ && he.pinned_blob) ? he.blob_bytes : he.q2_blob_bytes;
  if (!pcie_src || pcie_bytes == 0 || pcie_bytes > stage_cap_bytes_) return;

  // 1. Measure real pinned PCIe H2D bandwidth (median of 3 transfers)
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  // Warmup once
  cudaMemcpyAsync(d_stage_[0], pcie_src, static_cast<size_t>(pcie_bytes), cudaMemcpyHostToDevice, stream_pcie_);
  cudaStreamSynchronize(stream_pcie_);
  float pcie_ms[3] = {};
  for (int i = 0; i < 3; ++i) {
    cudaEventRecord(e0, stream_pcie_);
    cudaMemcpyAsync(d_stage_[0], pcie_src, static_cast<size_t>(pcie_bytes), cudaMemcpyHostToDevice, stream_pcie_);
    cudaEventRecord(e1, stream_pcie_);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&pcie_ms[i], e0, e1);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(pcie_ms, pcie_ms + 3);
  if (pcie_ms[1] > 1e-4f) {
    hw_pcie_gbps_ = (static_cast<double>(pcie_bytes) / 1e9) / (static_cast<double>(pcie_ms[1]) * 1e-3);
  }

  // 2. Measure real Zen 3 CPU cold-expert linear cost model: t(cnt) = a + b * cnt (us)
  if (!cfg_.exact_f32 && pool_) {
    std::vector<int8_t> xi8(static_cast<size_t>(spec::kHiddenSize), 1);
    std::vector<int8_t> dxi8(static_cast<size_t>(spec::kExpertFfnSize), 1);
    std::vector<float> gu(static_cast<size_t>(4) * 2 * spec::kExpertFfnSize, 0.0f);
    std::vector<float> dn(static_cast<size_t>(4) * spec::kHiddenSize, 0.0f);
    const int8_t* xps[4] = {xi8.data(), xi8.data(), xi8.data(), xi8.data()};
    const int8_t* dxps[4] = {dxi8.data(), dxi8.data(), dxi8.data(), dxi8.data()};
    const float xscs[4] = {0.01f, 0.01f, 0.01f, 0.01f};
    const int32_t xsums[4] = {spec::kHiddenSize, spec::kHiddenSize, spec::kHiddenSize, spec::kHiddenSize};
    const int32_t dxsums[4] = {spec::kExpertFfnSize, spec::kExpertFfnSize, spec::kExpertFfnSize, spec::kExpertFfnSize};
    float* gups[4] = {gu.data(), gu.data() + 2 * spec::kExpertFfnSize,
                      gu.data() + 4 * spec::kExpertFfnSize, gu.data() + 6 * spec::kExpertFfnSize};
    float* dnps[4] = {dn.data(), dn.data() + spec::kHiddenSize,
                      dn.data() + 2 * spec::kHiddenSize, dn.data() + 3 * spec::kHiddenSize};

    auto time_fitq = [&](int cnt) -> double {
      double vals[3];
      for (int it = 0; it < 3; ++it) {
        const HostExpert& eh = layers_[static_cast<size_t>(it + (cnt > 1 ? 3 : 0))].host_exp[it + 1];
        const auto t0 = std::chrono::steady_clock::now();
        cpu::packed_gemm_a8_pre_rot_mt(*pool_, eh.gu_code, eh.gu_streams, eh.gu_s_row,
                                       eh.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                       cnt, xps, xscs, xsums, gups);
        cpu::packed_gemm_a8_pre_rot_mt(*pool_, eh.dn_code, eh.dn_streams, eh.dn_s_row,
                                       eh.dn_unit, spec::kHiddenSize, spec::kExpertFfnSize,
                                       cnt, dxps, xscs, dxsums, dnps);
        vals[it] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      }
      std::sort(vals, vals + 3);
      return vals[1];
    };
    const double tf1 = time_fitq(1);
    const double tf4 = time_fitq(4);
    hw_cpu_fitq_b_ = std::max(5.0, (tf4 - tf1) / 3.0);
    hw_cpu_fitq_a_ = std::max(10.0, tf1 - hw_cpu_fitq_b_);

    if (cfg_.cold_q2 && he.gu_q2_qs && he.dn_q2_qs) {
      auto time_q2 = [&](int cnt) -> double {
        double vals[3];
        for (int it = 0; it < 3; ++it) {
          const HostExpert& eh = layers_[static_cast<size_t>(it + (cnt > 1 ? 3 : 0))].host_exp[it + 1];
          const auto t0 = std::chrono::steady_clock::now();
          cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, eh.gu_q2_qs, eh.gu_q2_sc,
                                        2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                        cnt, xps, xscs, gups);
          cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, eh.dn_q2_qs, eh.dn_q2_sc,
                                        spec::kHiddenSize, spec::kExpertFfnSize,
                                        cnt, dxps, xscs, dnps);
          vals[it] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(vals, vals + 3);
        return vals[1];
      };
      const double tq1 = time_q2(1);
      const double tq4 = time_q2(4);
      hw_cpu_q2_b_ = std::max(4.0, (tq4 - tq1) / 3.0);
      hw_cpu_q2_a_ = std::max(8.0, tq1 - hw_cpu_q2_b_);
    }
  }
  if (cfg_.verbose) {
    if (cfg_.cold_q2 && he.gu_q2_qs) {
      std::printf("[g4x Roofline] PCIe=%.1f GB/s | CPU FITQ=%.0f+%.1f*cnt us | CPU Q2_LM=%.0f+%.1f*cnt us\n",
                  hw_pcie_gbps_, hw_cpu_fitq_a_, hw_cpu_fitq_b_, hw_cpu_q2_a_, hw_cpu_q2_b_);
    } else {
      std::printf("[g4x Roofline] PCIe=%.1f GB/s | CPU FITQ=%.0f+%.1f*cnt us\n",
                  hw_pcie_gbps_, hw_cpu_fitq_a_, hw_cpu_fitq_b_);
    }
  }
}

bool Gemma4Engine::should_skip_cold_case(int layer, int e, float w, float w_max, float w_rank2,
                                         const int8_t* x_i8, float x_sc, const int outlier_blks[4]) {
  if (cfg_.case_skip_thr <= 0.0f || cfg_.exact_f32) return false;
  ++stats_.prof.case_checked;
  if (w >= w_rank2) return false;  // Never skip top-2 highest-weight experts of any token.
  const float w_rel = (w_max > 1e-6f) ? (w / w_max) : 1.0f;
  float act_rel = 1.0f;
  const HostExpert& he = layers_[static_cast<size_t>(layer)].host_exp[e];
  if (he.gu_q2_qs && he.gu_q2_sc && x_i8 && outlier_blks) {
    const float g_act = cpu::case_estimate_q2_gate_act(
        he.gu_q2_qs, he.gu_q2_sc, spec::kExpertFfnSize, spec::kHiddenSize, x_i8, x_sc, outlier_blks);
    float& ema = case_act_ema_[layer];
    ema = (ema <= 0.0f) ? g_act : (0.95f * ema + 0.05f * g_act);
    act_rel = std::clamp(g_act / std::max(1e-4f, ema), 0.15f, 2.5f);
  }
  if (w_rel * act_rel < cfg_.case_skip_thr) {
    ++stats_.prof.case_skipped;
    return true;
  }
  return false;
}

void Gemma4Engine::run_cpu_expert_batch(int layer, const int32_t* ids, const float* weights, int count,
                                        float w_max, float w_rank2,
                                        const float* h_moe_in_f32, const int8_t* h_moe_in_i8,
                                        float h_moe_sc, int32_t h_moe_sum, float* h_moe_sum_out) {
  std::memset(h_moe_sum_out, 0, spec::kHiddenSize * sizeof(float));
  if (count <= 0) return;

  int outlier_blks[4] = {0, 1, 2, 3};
  if (cfg_.case_skip_thr > 0.0f && !cfg_.exact_f32 && h_moe_in_i8) {
    cpu::case_find_outlier_blocks(h_moe_in_i8, spec::kHiddenSize, outlier_blks);
  }

  const float inv_wmax = (w_max > 1e-6f) ? (1.0f / w_max) : 0.0f;
  const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
  for (int i = 0; i < count; ++i) {
    const int eid = ids[i];
    const float w = weights[i];
    if (should_skip_cold_case(layer, eid, w, w_max, w_rank2, h_moe_in_i8, h_moe_sc, outlier_blks)) {
      continue;
    }
    const HostExpert& he = lw.host_exp[eid];
    const float rel_w = w * inv_wmax;
    const bool use_q2 = !cfg_.exact_f32 && cfg_.cold_q2 && he.gu_q2_qs && he.dn_q2_qs &&
                        (cfg_.cold_q2_hobbit_thr <= 0.0f || rel_w < cfg_.cold_q2_hobbit_thr);
    if (cfg_.exact_f32) {
      cpu::packed_gemv_f32_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                      he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                      h_moe_in_f32, cpu_gu_out_.data());
    } else if (use_q2) {
      cpu::q2_lm_gemv_a8_pre_rot_mt(*pool_, he.gu_q2_qs, he.gu_q2_sc,
                                    2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                    h_moe_in_i8, h_moe_sc, cpu_gu_out_.data());
    } else {
      cpu::packed_gemv_a8_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                     he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                     h_moe_in_i8, h_moe_sc, h_moe_sum, nullptr, cpu_gu_out_.data());
    }
    cpu::inv_rot_out(cpu_gu_out_.data(), he.gu_out_signs, 2 * spec::kExpertFfnSize, 64);
    gelu_mul_avx2(cpu_gu_out_.data(), cpu_gu_out_.data() + spec::kExpertFfnSize,
                  cpu_act_.data(), spec::kExpertFfnSize);
    if (use_q2) {
      float dn_sc = 0.0f;
      int32_t dn_sum = 0;
      alignas(64) int8_t dn_x_i8[spec::kExpertFfnSize];
      cpu::rot_in_a8(cpu_act_.data(), he.dn_sign_in, spec::kExpertFfnSize, 64,
                     nullptr, dn_x_i8, &dn_sc, &dn_sum);
      cpu::q2_lm_gemv_a8_pre_rot_mt(*pool_, he.dn_q2_qs, he.dn_q2_sc,
                                    spec::kHiddenSize, spec::kExpertFfnSize,
                                    dn_x_i8, dn_sc, cpu_dn_out_.data());
      cpu::inv_rot_out(cpu_dn_out_.data(), he.dn_out_signs, spec::kHiddenSize, 128);
    } else {
      cpu::packed_gemv_mt(*pool_, he.dn_code, he.dn_streams, he.dn_s_row,
                          he.dn_sign_in, he.dn_out_signs,
                          he.dn_unit, 64, 128,
                          spec::kHiddenSize, spec::kExpertFfnSize,
                          cpu_act_.data(), cpu_dn_out_.data(), cfg_.exact_f32);
    }
    weighted_accum_avx2(h_moe_sum_out, cpu_dn_out_.data(), w, spec::kHiddenSize);
  }
}

void Gemma4Engine::run_dense_gemv_a8(const DevPlain8& w, const int8_t* d_x_i8, const float* d_x_sc,
                                     const int32_t* d_x_sum, float* d_y, cudaStream_t s) {
  if (w.is_q6()) {
    gpu::launch_q6_gemv_a8(w.q6_ql, w.q6_qh, w.q6_sc, w.M, w.K, d_x_i8, d_x_sc, d_y, s);
  } else if (w.is_q4()) {
    gpu::launch_q4_gemv_a8(w.q4_qs, w.q4_sc, w.M, w.K, d_x_i8, d_x_sc, d_y, s);
  } else {
    gpu::launch_plain8_gemv_a8(w.u8, w.s_row, w.M, w.K, d_x_i8, d_x_sc, d_x_sum, d_y, s);
  }
}

void Gemma4Engine::run_dense_mm_a8(const DevPlain8& w, int R, const int8_t* d_x_i8, const float* d_x_sc,
                                   const int32_t* d_x_sum, float* d_y, cudaStream_t s) {
  if (w.is_q6()) {
    gpu::launch_q6_mm_a8(w.q6_ql, w.q6_qh, w.q6_sc, w.M, w.K, R, d_x_i8, d_x_sc, d_y, s);
  } else if (w.is_q4()) {
    gpu::launch_q4_mm_a8(w.q4_qs, w.q4_sc, w.M, w.K, R, d_x_i8, d_x_sc, d_y, s);
  } else {
    gpu::launch_plain8_mm_a8(w.u8, w.s_row, w.M, w.K, R, d_x_i8, d_x_sc, d_x_sum, d_y, s);
  }
}

int32_t Gemma4Engine::sample_last_logits(const SamplingParams& sp, uint64_t& rng_state,
                                         const std::vector<int32_t>& recent_tokens) {
  // Reuse d_qkv_raw_ (27.5 MiB in Union Arena A, 100% free after layer 29!) -> ZERO extra VRAM!
  float* d_logits = d_qkv_raw_;
  const int V = lm_head_.M;
  if (cfg_.exact_f32) {
    ops::launch_rms_norm(d_x_, d_final_norm_, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
    gpu::launch_rot_in_f32(d_norm_, d_lm_sign_in_, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
    ops::launch_plain8_lm_head_f32_logits(
        lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
        d_rot_f32_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
  } else if (lm_head_.is_q4()) {
    ops::launch_q4_lm_head_logits(
        lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K,
        d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
  } else {
    ops::launch_plain8_lm_head_logits(
        lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
        d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
  }

  // Phase 12A: lossless GPU repeat/presence-penalty + candidate compaction (1 MiB -> 8.2 KiB D2H).
  if (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f && h_verify_pkts_ && h_verify_rep_) {
    std::vector<int32_t> uniq;
    if (sp.has_penalties() && !recent_tokens.empty()) {
      const size_t start = (recent_tokens.size() > static_cast<size_t>(sp.repeat_last_n))
                               ? (recent_tokens.size() - static_cast<size_t>(sp.repeat_last_n))
                               : 0;
      uniq.reserve(recent_tokens.size() - start);
      for (size_t i = start; i < recent_tokens.size(); ++i) {
        const int32_t lid = vocab_to_lm(recent_tokens[i]);
        if (lid >= 0 && lid < V) uniq.push_back(lid);
      }
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    }
    if (uniq.size() <= 256) {
      auto* d_pkt = reinterpret_cast<mtp::StochCandPacket*>(d_logits + V);
      auto* d_rep = reinterpret_cast<int32_t*>(d_pkt + 1);
      auto* h_pkt = static_cast<mtp::StochCandPacket*>(h_verify_pkts_);
      if (!uniq.empty()) {
        std::memcpy(h_verify_rep_, uniq.data(), uniq.size() * sizeof(int32_t));
        cuda_chk(cudaMemcpyAsync(d_rep, h_verify_rep_, uniq.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D sample rep");
        mtp::launch_apply_repeat_penalty(d_logits, V, d_rep, static_cast<int>(uniq.size()),
                                         sp.repeat_penalty, stream_main_, sp.presence_penalty);
      }
      mtp::launch_logits_compact_cutoff(d_logits, V, sp.temperature, d_lm_blk_val_, d_lm_out_val_,
                                        d_pkt, stream_main_, sp.min_p);
      cuda_chk(cudaMemcpyAsync(h_pkt, d_pkt, sizeof(mtp::StochCandPacket), cudaMemcpyDeviceToHost, stream_main_),
               "D2H sample pkt");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync sample pkt");
      cpu_sum_inflight_ = false;
      SparseDist dist;
      if (h_pkt->count <= mtp::kStochMaxCand) {
        build_sparse_dist_from_cands(h_pkt->vals, h_pkt->ids, h_pkt->count, sp, dist);
        const int32_t sampled_local = sample_from_dist(dist, rng_state);
        for (int i = 0; i < h_pkt->count; ++i) {
          if (h_pkt->ids[i] == sampled_local) { h_logits_[sampled_local] = h_pkt->vals[i]; break; }
        }
        return lm_to_vocab(sampled_local);
      }
      cuda_chk(cudaMemcpyAsync(h_logits_, d_logits, static_cast<size_t>(V) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H sample fallback");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync sample fallback");
      build_sparse_dist(h_logits_, V, sp, nullptr, 0, dist);
      return lm_to_vocab(sample_from_dist(dist, rng_state));
    }
  }

  cuda_chk(cudaMemcpyAsync(h_logits_, d_logits, static_cast<size_t>(V) * sizeof(float),
                           cudaMemcpyDeviceToHost, stream_main_), "D2H sample logits");
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync sample logits");
  cpu_sum_inflight_ = false;

  SparseDist dist;
  if (lm_vocab_to_short_.empty()) {
    build_sparse_dist(h_logits_, V, sp, recent_tokens.data(), recent_tokens.size(), dist);
  } else {
    std::vector<int32_t> mapped_recent;
    mapped_recent.reserve(recent_tokens.size());
    for (int32_t tid : recent_tokens) {
      const int32_t lid = vocab_to_lm(tid);
      if (lid >= 0 && lid < V) mapped_recent.push_back(lid);
    }
    build_sparse_dist(h_logits_, V, sp, mapped_recent.data(), mapped_recent.size(), dist);
  }
  return lm_to_vocab(sample_from_dist(dist, rng_state));
}

bool Gemma4Engine::step_token(int32_t token_id, int pos, bool compute_logits,
                              int32_t* next_token_out, float* max_logit_out,
                              std::string* err,
                              const SamplingParams* sp, uint64_t* rng_state,
                              const std::vector<int32_t>* recent_tokens,
                              float* h_logits_out,
                              bool skip_logits_d2h) {
  if (pos < 0 || pos >= cfg_.max_ctx) {
    if (err) *err = "position exceeds max_ctx";
    return false;
  }
  const bool prof = cfg_.profile;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // 1. Embedding lookup on CPU (int8row) + scale by sqrt(2816) + H2D (11 KiB)
  int8row_lookup_f32_ref(emb_u8_, emb_scale_, token_id, emb_dim_, h_embed_row_);
  const float emb_scale = std::sqrt(static_cast<float>(spec::kHiddenSize));
  for (int i = 0; i < emb_dim_; ++i) h_embed_row_[i] *= emb_scale;
  cuda_chk(cudaMemcpyAsync(d_x_, h_embed_row_, emb_dim_ * sizeof(float),
                           cudaMemcpyHostToDevice, stream_main_), "H2D embed");

  // Prime layer 0 QKV input (fused RMSNorm + rot_in_a8(256)) on FAST-A8 path
  if (!cfg_.exact_f32) {
    gpu::launch_rms_norm_rot_in_a8(d_x_, layers_[0].d_attn_norm, layers_[0].d_q_sign_in,
                                   1, spec::kHiddenSize, 256, spec::kRmsNormEps,
                                   d_x_i8_, d_x_sc_, d_x_sum_, nullptr, stream_main_);
  }

  // 2. 30 Transformer layers
  for (int l = 0; l < spec::kNumLayers; ++l) {
    poll_async_promote(true, l);
    LayerWeights& lw = layers_[static_cast<size_t>(l)];

    auto tp = now();
    if (cfg_.exact_f32) {
      ops::launch_rms_norm(d_x_, lw.d_attn_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
      gpu::launch_rot_in_f32(d_norm_, lw.d_q_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.q_proj.u8, lw.q_proj.s_row, lw.q_proj.M, lw.q_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.q_proj.out_signs, 1, lw.q_proj.M, lw.q_proj.rot_out, d_q_raw_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.k_proj.u8, lw.k_proj.s_row, lw.k_proj.M, lw.k_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.k_proj.out_signs, 1, lw.k_proj.M, lw.k_proj.rot_out, d_k_raw_, stream_main_);
      if (!lw.is_global) {
        gpu::launch_plain8_gemv_f32(lw.v_proj.u8, lw.v_proj.s_row, lw.v_proj.M, lw.v_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
        gpu::launch_inv_rot_out(d_y_rot_, lw.v_proj.out_signs, 1, lw.v_proj.M, lw.v_proj.rot_out, d_v_raw_, stream_main_);
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      if (cfg_.kv_fp16) {
        ops::launch_qk_norm_rope_kv_store(
            d_q_raw_, d_k_raw_, lw.is_global ? nullptr : d_v_raw_,
            lw.d_q_norm, lw.d_k_norm,
            spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs, lw.rope_theta,
            spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_cache, lw.d_v_cache, stream_main_);
        ops::launch_gqa_decode_attn(
            d_q_rot_, lw.d_k_cache, lw.d_v_cache,
            spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window,
            d_attn_out_, stream_main_);
      } else if (cfg_.kv_tq) {
        tq::launch_qk_norm_rope_kv_store_tq4(
            d_q_raw_, d_k_raw_, lw.is_global ? nullptr : d_v_raw_,
            lw.d_q_norm, lw.d_k_norm,
            1, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, stream_main_);
        tq::launch_gqa_attn_tq4(
            d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, lw.d_k_norm,
            1, spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window, lw.is_global,
            d_attn_out_, d_attn_split_buf_, stream_main_);
      } else {
        ops::launch_qk_norm_rope_kv_store_i8(
            d_q_raw_, d_k_raw_, lw.is_global ? nullptr : d_v_raw_,
            lw.d_q_norm, lw.d_k_norm,
            1, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, stream_main_);
        ops::launch_gqa_attn_i8(
            d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
            1, spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window, lw.is_global,
            d_attn_out_, d_attn_split_buf_, stream_main_);
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_kv_ms += ms_since(tp); tp = now(); }

      run_plain8(lw.o_proj, d_attn_out_, d_o_out_);
      ops::launch_residual_add_norm(d_x_, d_o_out_, lw.d_attn_post_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      ops::launch_rms_norm(d_x_, lw.d_ffn_pre_norm_2, 1, spec::kHiddenSize, spec::kRmsNormEps, d_moe_in_, stream_main_);
      ops::launch_router_topk_gemma4(
          d_x_, lw.d_router_proj_bf16, lw.d_router_scale, lw.d_per_expert_scale,
          spec::kHiddenSize, spec::kNumExperts, spec::kTopK, spec::kRmsNormEps,
          d_top_ids_, d_top_w_, d_router_tmp_, d_router_logits_, stream_main_);
      cuda_chk(cudaEventRecord(ev_router_done_, stream_main_), "rec router");
      cuda_chk(cudaStreamWaitEvent(stream_d2h_, ev_router_done_, 0), "wait router");
      cuda_chk(cudaMemcpyAsync(h_top_ids_, d_top_ids_, spec::kTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_d2h_), "D2H ids");
      cuda_chk(cudaMemcpyAsync(h_top_w_, d_top_w_, spec::kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h_), "D2H w");
      cuda_chk(cudaMemcpyAsync(h_moe_in_, d_moe_in_, spec::kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost, stream_d2h_), "D2H moe_in");
      cuda_chk(cudaEventRecord(ev_moe_in_ready_, stream_d2h_), "rec moe_in");

      ops::launch_rms_norm(d_x_, lw.d_ffn_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
      gpu::launch_rot_in_f32(d_norm_, lw.d_mlp_gu_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.mlp_gate.u8, lw.mlp_gate.s_row, lw.mlp_gate.M, lw.mlp_gate.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_gate.out_signs, 1, lw.mlp_gate.M, 64, d_mlp_gate_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.mlp_up.u8, lw.mlp_up.s_row, lw.mlp_up.M, lw.mlp_up.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_up.out_signs, 1, lw.mlp_up.M, 64, d_mlp_up_, stream_main_);
      ops::launch_gelu_mul(d_mlp_gate_, d_mlp_up_, spec::kSharedFfnSize, d_mlp_act_, stream_main_);
      run_plain8(lw.mlp_down, d_mlp_act_, d_mlp_out_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.shared_mlp_ms += ms_since(tp); tp = now(); }

      cuda_chk(cudaEventSynchronize(ev_moe_in_ready_), "sync moe_in");
      if (prof) { stats_.prof.router_ms += ms_since(tp); tp = now(); }

      int32_t gpu_ids[spec::kTopK], cpu_ids[spec::kTopK];
      float gpu_w[spec::kTopK], cpu_w[spec::kTopK];
      int n_gpu = 0, n_cpu = 0;
      for (int k = 0; k < spec::kTopK; ++k) {
        const int id = h_top_ids_[k];
        if (id < 0 || id >= spec::kNumExperts) {
          if (err) *err = "router returned invalid expert ID";
          return false;
        }
        if (!cfg_.all_cpu_experts && lw.dev_exp[id].resident) {
          gpu_ids[n_gpu] = id; gpu_w[n_gpu++] = h_top_w_[k];
        } else {
          cpu_ids[n_cpu] = id; cpu_w[n_cpu++] = h_top_w_[k];
        }
      }
      stats_.prof.exp_hits += n_gpu;
      stats_.prof.exp_misses += n_cpu;

      ops::launch_zero_f32(d_moe_sum_, spec::kHiddenSize, stream_main_);
      if (n_gpu > 0) {
        gpu::launch_rot_in_f32(d_moe_in_, lw.d_exp_gu_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
        for (int i = 0; i < n_gpu; ++i) {
          const DevExpert& de = lw.dev_exp[gpu_ids[i]];
          gpu::launch_packed_gemv_f32(de.gu_code, de.gu_streams, de.gu_s_row, de.gu_unit,
                                      2 * spec::kExpertFfnSize, spec::kHiddenSize, d_rot_f32_, d_y_rot_, stream_main_);
          gpu::launch_inv_rot_out(d_y_rot_, de.gu_out_signs, 1, 2 * spec::kExpertFfnSize, 64, d_exp_gu_, stream_main_);
          ops::launch_gelu_mul(d_exp_gu_, d_exp_gu_ + spec::kExpertFfnSize, spec::kExpertFfnSize, d_exp_act_, stream_main_);
          gpu::launch_rot_in_f32(d_exp_act_, de.dn_sign_in, 1, spec::kExpertFfnSize, 64, d_dn_rot_f32_, stream_main_);
          gpu::launch_packed_gemv_f32(de.dn_code, de.dn_streams, de.dn_s_row, de.dn_unit,
                                      spec::kHiddenSize, spec::kExpertFfnSize, d_dn_rot_f32_, d_y_rot_, stream_main_);
          gpu::launch_inv_rot_out(d_y_rot_, de.dn_out_signs, 1, spec::kHiddenSize, 128, d_moe_tmp_, stream_main_);
          ops::launch_weighted_add(d_moe_sum_, d_moe_tmp_, gpu_w[i], spec::kHiddenSize, stream_main_);
        }
      }
      if (n_cpu > 0) {
        if (cpu_sum_inflight_) { cuda_chk(cudaEventSynchronize(ev_cpu_sum_sent_), "sync cpu_sum"); cpu_sum_inflight_ = false; }
        float w_max = 0.0f, w_rank2 = 0.0f;
        for (int k = 0; k < spec::kTopK; ++k) {
          const float wk = h_top_w_[k];
          if (wk >= w_max) { w_rank2 = w_max; w_max = wk; }
          else if (wk > w_rank2) w_rank2 = wk;
        }
        cpu::rot_in_a8(h_moe_in_, lw.host_exp[0].gu_sign_in, spec::kHiddenSize, 256, cpu_x_rot_.data(), nullptr, nullptr, nullptr);
        run_cpu_expert_batch(l, cpu_ids, cpu_w, n_cpu, w_max, w_rank2, cpu_x_rot_.data(), nullptr, 0.0f, 0, h_cpu_moe_sum_);
        cuda_chk(cudaMemcpyAsync(d_moe_tmp_, h_cpu_moe_sum_, spec::kHiddenSize * sizeof(float), cudaMemcpyHostToDevice, stream_main_), "H2D cpu_moe");
        cuda_chk(cudaEventRecord(ev_cpu_sum_sent_, stream_main_), "rec cpu_sum_sent");
        cpu_sum_inflight_ = true;
        ops::launch_vec_add(d_moe_sum_, d_moe_tmp_, spec::kHiddenSize, stream_main_);
      }
      ops::launch_ffn_combine_scalar(
          d_x_, d_mlp_out_, d_moe_sum_,
          lw.d_ffn_post_norm_1, lw.d_ffn_post_norm_2, lw.d_ffn_post_norm,
          lw.layer_scalar, spec::kHiddenSize, spec::kRmsNormEps, stream_main_);
      continue;
    }

    // =========================================================================
    // FAST-A8 ULTRA-FUSED PATH (Single-launch contiguous QKV & Gate+Up + 1-band Grouped MoE!)
    // =========================================================================
    // 1. Contiguous Q + K (+ V) in 1 single dense launch!
    run_dense_gemv_a8(lw.qkv_concat, d_x_i8_, d_x_sc_, d_x_sum_, d_qkv_raw_, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

    // 2. Fused inv_rot_out(128) + QK norm + precomputed RoPE + INT8/k_eq_v KV store + GQA decode attention
    const float* d_q_ptr = d_qkv_raw_;
    const float* d_k_ptr = d_qkv_raw_ + lw.q_proj.M;
    const float* d_v_ptr = lw.is_global ? nullptr : (d_k_ptr + lw.k_proj.M);
    if (cfg_.kv_fp16) {
      ops::launch_qk_norm_rope_kv_store(
          d_q_ptr, d_k_ptr, d_v_ptr,
          lw.d_q_norm, lw.d_k_norm,
          spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs, lw.rope_theta,
          spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
          d_q_rot_, lw.d_k_cache, lw.d_v_cache, stream_main_,
          lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs);
      ops::launch_gqa_decode_attn(
          d_q_rot_, lw.d_k_cache, lw.d_v_cache,
          spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window,
          d_attn_out_, stream_main_);
    } else if (cfg_.kv_tq) {
      tq::launch_qk_norm_rope_kv_store_tq4(
          d_q_ptr, d_k_ptr, d_v_ptr,
          lw.d_q_norm, lw.d_k_norm,
          1, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
          spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
          d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, stream_main_,
          lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs);
      tq::launch_gqa_attn_tq4(
          d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, lw.d_k_norm,
          1, spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window, lw.is_global,
          d_attn_out_, d_attn_split_buf_, stream_main_);
    } else {
      ops::launch_qk_norm_rope_kv_store_i8(
          d_q_ptr, d_k_ptr, d_v_ptr,
          lw.d_q_norm, lw.d_k_norm,
          1, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
          spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
          d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, stream_main_,
          lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs);
      ops::launch_gqa_attn_i8(
          d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
          1, spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window, lw.is_global,
          d_attn_out_, d_attn_split_buf_, stream_main_);
    }
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_kv_ms += ms_since(tp); tp = now(); }

    // 3. O projection (rot_in=4096/8192 -> plain8 -> d_o_out_ rotated) + 5-in-1 post_o_fused!
    gpu::launch_rot_in_a8(d_attn_out_, lw.d_o_sign_in, 1, lw.o_proj.K, lw.o_proj.rot_in,
                          d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
    run_dense_gemv_a8(lw.o_proj, d_x_i8_, d_x_sc_, d_x_sum_, d_o_out_, stream_main_);
    ops::launch_post_o_fused(
        d_x_, d_o_out_, lw.o_proj.out_signs,
        lw.d_attn_post_norm, lw.d_ffn_pre_norm_2, lw.d_router_scale, lw.d_ffn_norm, lw.d_mlp_gu_sign_in,
        1, spec::kHiddenSize, spec::kRmsNormEps,
        d_moe_in_, d_router_tmp_, d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

    // 4. Router logits + top-8 + tiny async D2H (64 B ids+w; d_moe_in_ D2H deferred only if n_cpu > 0!)
    ops::launch_router_logits_topk_gemma4(
        d_router_tmp_, lw.d_router_proj_bf16, lw.d_per_expert_scale,
        1, spec::kHiddenSize, spec::kNumExperts, spec::kTopK,
        d_top_ids_, d_top_w_, d_router_logits_, stream_main_);
    cuda_chk(cudaEventRecord(ev_router_done_, stream_main_), "rec router");
    cuda_chk(cudaStreamWaitEvent(stream_d2h_, ev_router_done_, 0), "wait router");
    cuda_chk(cudaMemcpyAsync(h_top_ids_, d_top_ids_, spec::kTopK * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H ids");
    cuda_chk(cudaMemcpyAsync(h_top_w_, d_top_w_, spec::kTopK * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H w");
    cuda_chk(cudaEventRecord(ev_moe_in_ready_, stream_d2h_), "rec moe_in");

    // 5. Shared MLP in 3 launches: contiguous(gate+up) -> fused(inv_rot+gelu+rot_in_a8) -> down (rotated)!
    run_dense_gemv_a8(lw.mlp_gu_concat, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_gu_raw_, stream_main_);
    ops::launch_mlp_invrot_gelu_rot_a8(
        d_mlp_gate_, lw.mlp_gate.out_signs, d_mlp_up_, lw.mlp_up.out_signs,
        lw.d_mlp_dn_sign_in, 1, spec::kSharedFfnSize, 2 * spec::kSharedFfnSize, d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
    run_dense_gemv_a8(lw.mlp_down, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_out_, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.shared_mlp_ms += ms_since(tp); tp = now(); }

    // 6. Wait for router top-8 + moe_in on host (already done during Shared MLP!)
    cuda_chk(cudaEventSynchronize(ev_moe_in_ready_), "sync moe_in");
    if (prof) { stats_.prof.router_ms += ms_since(tp); tp = now(); }

    // Phase 14: Optional middle-layer (L1..28) adaptive MoE routing pruning + exact renormalization
    int n_route_k = spec::kTopK;
    if (l >= 1 && l <= spec::kNumLayers - 2 && !cfg_.exact_f32 &&
        (cfg_.moe_topk < spec::kTopK || cfg_.moe_wthr > 0.0f)) {
      int ord[spec::kTopK];
      float sum_orig = 0.0f;
      for (int k = 0; k < spec::kTopK; ++k) { ord[k] = k; sum_orig += h_top_w_[k]; }
      std::sort(ord, ord + spec::kTopK, [&](int a, int b) { return h_top_w_[a] > h_top_w_[b]; });
      const int k_lim = std::clamp(cfg_.moe_topk, 4, spec::kTopK);
      const float w_floor = (cfg_.moe_wthr > 0.0f) ? (cfg_.moe_wthr * h_top_w_[ord[0]]) : 0.0f;
      int32_t tids[spec::kTopK]; float tws[spec::kTopK];
      int keep = 0; float sum_kept = 0.0f;
      for (int i = 0; i < k_lim; ++i) {
        const int idx = ord[i];
        if (i >= 4 && h_top_w_[idx] < w_floor) break;
        tids[keep] = h_top_ids_[idx]; tws[keep] = h_top_w_[idx];
        sum_kept += tws[keep]; ++keep;
      }
      const float renorm = (sum_kept > 1e-8f) ? (sum_orig / sum_kept) : 1.0f;
      for (int i = 0; i < keep; ++i) { h_top_ids_[i] = tids[i]; h_top_w_[i] = tws[i] * renorm; }
      n_route_k = keep;
    }

    gpu::GroupedMoEParams gp{};
    int32_t cpu_ids[spec::kTopK];
    float cpu_w[spec::kTopK];
    int n_gpu = 0, n_cpu = 0;
    for (int k = 0; k < n_route_k; ++k) {
      const int id = h_top_ids_[k];
      if (id < 0 || id >= spec::kNumExperts) {
        if (err) *err = "router returned invalid expert ID";
        return false;
      }
      exp_hit_counts_[l][id] += 1;
      if (!cfg_.all_cpu_experts && lw.dev_exp[id].resident) {
        const DevExpert& de = lw.dev_exp[id];
        gp.gu_out_signs[n_gpu] = de.gu_out_signs;
        gp.dn_out_signs[n_gpu] = de.dn_out_signs;
        gp.dn_sign_in[n_gpu] = de.dn_sign_in;
        gp.weight[n_gpu] = h_top_w_[k];
        if (de.is_q2) {
          gp.gu_q2_qs[n_gpu] = de.gu_q2_qs;
          gp.gu_q2_sc[n_gpu] = de.gu_q2_sc;
          gp.dn_q2_qs[n_gpu] = de.dn_q2_qs;
          gp.dn_q2_sc[n_gpu] = de.dn_q2_sc;
          gp.gu_code[n_gpu] = 2;
          gp.dn_code[n_gpu] = 2;
        } else {
          gp.gu_streams[n_gpu] = de.gu_streams;
          gp.gu_s_row[n_gpu] = de.gu_s_row;
          gp.dn_streams[n_gpu] = de.dn_streams;
          gp.dn_s_row[n_gpu] = de.dn_s_row;
          gp.gu_unit[n_gpu] = de.gu_unit;
          gp.dn_unit[n_gpu] = de.dn_unit;
          gp.gu_code[n_gpu] = fitq_gpu_code(de.gu_code);
          gp.dn_code[n_gpu] = fitq_gpu_code(de.dn_code);
        }
        const int si = de.slot_idx;
        if (si >= 0) {
          CacheSlot& cs = cache_slots_[static_cast<size_t>(si)];
          const uint64_t age = (global_step_ > cs.last_step) ? (global_step_ - cs.last_step) : 0;
          cs.score = cs.score * decay_pow(age) + 1.0f;
          cs.last_step = global_step_;
          lw.exp_score[id] = cs.score;
          lw.exp_last_step[id] = global_step_;
        }
        ++n_gpu;
      } else {
        cpu_ids[n_cpu] = id;
        cpu_w[n_cpu] = h_top_w_[k];
        lw.exp_miss_streak[id] += 1;
        ++n_cpu;
      }
    }
    gp.n_gpu = n_gpu;
    stats_.prof.exp_hits += n_gpu;
    stats_.prof.exp_misses += n_cpu;

    // 7. Queue high-occupancy 1-band-per-block GPU resident experts overlapping CPU Zen 3 ASM!
    if (n_gpu > 0) {
      gpu::launch_rot_in_a8(d_moe_in_, lw.d_exp_gu_sign_in, 1, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      gpu::launch_grouped_moe_a8(gp, d_x_i8_, d_x_sc_, d_x_sum_,
                                 d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
                                 d_moe_each_, d_moe_sum_, stream_main_);
    }

    auto tcpu = now();
    record_and_prefetch_affinity(l, h_top_ids_, 1, true);
    if (n_cpu > 0) {
      // Phase 9A: D2H d_moe_in_ ONLY on layers that actually have CPU misses (GPU MoE already running!)
      cuda_chk(cudaMemcpyAsync(h_moe_in_, d_moe_in_, spec::kHiddenSize * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_d2h_), "D2H cond moe_in");
      cuda_chk(cudaStreamSynchronize(stream_d2h_), "sync cond moe_in");
      if (cpu_sum_inflight_) {
        cuda_chk(cudaEventSynchronize(ev_cpu_sum_sent_), "sync prev cpu_sum");
        cpu_sum_inflight_ = false;
      }
      float w_max = 0.0f, w_rank2 = 0.0f;
      for (int k = 0; k < spec::kTopK; ++k) {
        const float wk = h_top_w_[k];
        if (wk >= w_max) { w_rank2 = w_max; w_max = wk; }
        else if (wk > w_rank2) w_rank2 = wk;
      }
      const uint32_t* gu_sig_ptr = lw.host_exp[0].gu_sign_in;
      float cpu_sc = 0.0f;
      int32_t cpu_sum = 0;
      cpu::rot_in_a8(h_moe_in_, gu_sig_ptr, spec::kHiddenSize, 256,
                     nullptr, cpu_x_i8_.data(), &cpu_sc, &cpu_sum);
      run_cpu_expert_batch(l, cpu_ids, cpu_w, n_cpu, w_max, w_rank2,
                           nullptr, cpu_x_i8_.data(), cpu_sc, cpu_sum, h_cpu_moe_sum_);
      cuda_chk(cudaMemcpyAsync(d_moe_tmp_, h_cpu_moe_sum_, spec::kHiddenSize * sizeof(float),
                               cudaMemcpyHostToDevice, stream_main_), "H2D cpu_moe");
      cuda_chk(cudaEventRecord(ev_cpu_sum_sent_, stream_main_), "rec cpu_sum_sent");
      cpu_sum_inflight_ = true;
    }
    const float* final_moe_ptr = d_moe_tmp_;
    bool has_moe_ptr = (n_cpu > 0);
    if (n_gpu > 0) {
      gpu::launch_grouped_dn_invrot_sum(gp, d_moe_each_, d_moe_tmp_, n_cpu > 0, d_moe_sum_, stream_main_);
      final_moe_ptr = d_moe_sum_;
      has_moe_ptr = true;
    }
    if (prof) {
      stats_.prof.cpu_exp_wall_ms += ms_since(tcpu);
      cudaStreamSynchronize(stream_main_);
      stats_.prof.gpu_exp_ms += ms_since(tp);
      tp = now();
    }

    // 8. Fused combine + mlp inv_rot(128) + scalar + NEXT layer (or final) norm+rot_in_a8!
    const float* next_norm = nullptr;
    const uint32_t* next_sign_in = nullptr;
    float* next_norm_out = nullptr;
    if (l + 1 < spec::kNumLayers) {
      next_norm = layers_[static_cast<size_t>(l + 1)].d_attn_norm;
      next_sign_in = layers_[static_cast<size_t>(l + 1)].d_q_sign_in;
    } else if (compute_logits) {
      next_norm = d_final_norm_;
      next_sign_in = d_lm_sign_in_;
      next_norm_out = d_norm_;  // saves post-final-norm hidden state for MTP drafter!
    }
    ops::launch_ffn_combine_next_fused(
        d_x_, d_mlp_out_, lw.mlp_down.out_signs,
        nullptr, 0, final_moe_ptr, has_moe_ptr,
        lw.d_ffn_post_norm_1, lw.d_ffn_post_norm_2, lw.d_ffn_post_norm,
        lw.layer_scalar, 1, spec::kHiddenSize, spec::kRmsNormEps,
        next_norm, next_sign_in, d_x_i8_, d_x_sc_, d_x_sum_, next_norm_out, stream_main_);

    // Optional DFlash / EAGLE-3 target feature tap (covers R==1 prefill tail chunks too!)
    if (!dflash_tap_layers_.empty()) {
      const int slot = dflash_layer_to_slot_[l];
      if (slot >= 0) {
        const int n_taps = static_cast<int>(dflash_tap_layers_.size());
        if (!in_prefill_ && d_dflash_tap_) {
          dflash::launch_tap_pack(d_x_, 1, spec::kHiddenSize, slot, n_taps, d_dflash_tap_, stream_main_);
        } else if (dflash_prefill_cb_ && h_dflash_tap_) {
          cuda_chk(cudaMemcpyAsync(
              h_dflash_tap_ + static_cast<size_t>(slot) * spec::kHiddenSize,
              d_x_, static_cast<size_t>(spec::kHiddenSize) * sizeof(float),
              cudaMemcpyDeviceToHost, stream_main_), "D2H dflash tap R1");
        }
      }
    }

    // Zero-stall background LRFU trigger (~1 us on host!)
    if (!cfg_.all_cpu_experts && n_cpu > 0) {
      for (int ci = 0; ci < n_cpu; ++ci) {
        if (lw.exp_miss_streak[cpu_ids[ci]] >= 2) {
          maybe_promote_expert(l, cpu_ids[ci], h_top_ids_, spec::kTopK);
          break;
        }
      }
    }
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.combine_ms += ms_since(tp); }
  }
  if (in_prefill_ && !dflash_tap_layers_.empty() && dflash_prefill_cb_ && h_dflash_tap_) {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync dflash prefill tap R1");
    dflash_prefill_cb_(h_dflash_tap_, 1, pos);
  }
  ++global_step_;

  // 3. Final norm + LM head + softcap(30.0) + argmax/sampling
  if (compute_logits) {
    auto tl = now();
    if (h_logits_out != nullptr) {
      float* d_logits = d_qkv_raw_;
      if (cfg_.exact_f32) {
        ops::launch_rms_norm(d_x_, d_final_norm_, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
        gpu::launch_rot_in_f32(d_norm_, d_lm_sign_in_, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
        ops::launch_plain8_lm_head_f32_logits(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
            d_rot_f32_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
      } else if (lm_head_.is_q4()) {
        ops::launch_q4_lm_head_logits(
            lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K,
            d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
      } else {
        ops::launch_plain8_lm_head_logits(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
            d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
      }
      if (!skip_logits_d2h) {
        cuda_chk(cudaMemcpyAsync(h_logits_out, d_logits, static_cast<size_t>(lm_head_.M) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_main_), "D2H step logits");
        cuda_chk(cudaStreamSynchronize(stream_main_), "sync step logits");
        cpu_sum_inflight_ = false;
        if (prof) stats_.prof.lm_head_ms += ms_since(tl);
      }
      ++stats_.prof.tokens;
      cur_pos_ = pos + 1;
      return true;
    } else if (sp != nullptr && sp->is_stochastic() && rng_state != nullptr) {
      // Single-pass LM head logits + exact top-k/top-p/min_p/temperature/penalties sampling!
      static const std::vector<int32_t> empty_recent;
      const int32_t sampled = sample_last_logits(*sp, *rng_state, recent_tokens ? *recent_tokens : empty_recent);
      if (prof) stats_.prof.lm_head_ms += ms_since(tl);
      if (next_token_out) *next_token_out = sampled;
      if (max_logit_out) {
        const int32_t lid = vocab_to_lm(sampled);
        *max_logit_out = (lid >= 0 && lid < lm_head_.M) ? h_logits_[lid] : 0.0f;
      }
      ++stats_.prof.tokens;
      cur_pos_ = pos + 1;
      return true;
    } else if (next_token_out == nullptr && max_logit_out == nullptr) {
      // Phase 17: Caller will run sample_last_logits() directly; d_x_i8_/sc/sum/d_norm_ are already prepared!
      if (cfg_.exact_f32) {
        ops::launch_rms_norm(d_x_, d_final_norm_, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
      }
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync token norm");
      cpu_sum_inflight_ = false;
      ++stats_.prof.tokens;
      cur_pos_ = pos + 1;
      return true;
    } else if (cfg_.exact_f32) {
      ops::launch_rms_norm(d_x_, d_final_norm_, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
      gpu::launch_rot_in_f32(d_norm_, d_lm_sign_in_, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      ops::launch_plain8_lm_head_f32_argmax(
          lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, d_rot_f32_,
          spec::kFinalLogitSoftcap, d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
    } else {
      // d_x_i8_/sc/sum already computed inside layer 29's ffn_combine_next_fused!
      if (lm_head_.is_q4()) {
        ops::launch_q4_lm_head_argmax(
            lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K,
            d_x_i8_, d_x_sc_,
            spec::kFinalLogitSoftcap, d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      } else {
        ops::launch_plain8_lm_head_argmax(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
            d_x_i8_, d_x_sc_, d_x_sum_,
            spec::kFinalLogitSoftcap, d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      }
    }
    cuda_chk(cudaMemcpyAsync(h_next_tok_, d_lm_out_idx_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_main_), "D2H tok");
    cuda_chk(cudaMemcpyAsync(h_max_logit_, d_lm_out_val_, sizeof(float), cudaMemcpyDeviceToHost, stream_main_), "D2H logit");
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync token");
    cpu_sum_inflight_ = false;
    if (prof) stats_.prof.lm_head_ms += ms_since(tl);

    if (next_token_out) *next_token_out = lm_to_vocab(*h_next_tok_);
    if (max_logit_out) *max_logit_out = *h_max_logit_;
  } else {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync prefill token");
    cpu_sum_inflight_ = false;
  }

  ++stats_.prof.tokens;
  cur_pos_ = pos + 1;
  return true;
}

Gemma4Engine::SharedKvView Gemma4Engine::shared_kv_view(int layer) const {
  SharedKvView v;
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return v;
  const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
  v.k_i8 = lw.d_k_i8;
  v.k_sc = lw.d_k_sc;
  v.v_i8 = lw.d_v_i8;
  v.v_sc = lw.d_v_sc;
  v.k_tq4 = lw.d_k_tq4;
  v.k_qjl_sc = lw.d_k_qjl_sc;
  v.v_tq4 = lw.d_v_tq4;
  v.is_tq = cfg_.kv_tq && !cfg_.kv_fp16;
  v.k_norm = lw.d_k_norm;
  v.n_kv = lw.n_kv;
  v.hd = lw.hd;
  v.kv_cap = lw.kv_cap;
  v.window = lw.window;
  v.k_eq_v = lw.is_global;
  return v;
}

bool Gemma4Engine::step_batch(const int32_t* tokens, int R, int pos0, int n_logits_tail,
                              int32_t* next_tokens_out, float* max_logits_out,
                              std::string* err,
                              float* h_batch_logits_out,
                              const float* h_override_emb,
                              int bidir_start, int bidir_end,
                              bool skip_logits_d2h) {
  if (R <= 0 || R > spec::kMaxPrefillChunk) {
    if (err) *err = "step_batch R out of range";
    return false;
  }
  if (pos0 < 0 || pos0 + R > cfg_.max_ctx) {
    if (err) *err = "step_batch position exceeds max_ctx";
    return false;
  }
  if (n_logits_tail < 0 || n_logits_tail > std::min(R, spec::kMaxVerifyRows)) {
    if (err) *err = "step_batch n_logits_tail out of range";
    return false;
  }
  // Single-token fallback or exact/fp16 fallback
  if (h_override_emb && (cfg_.exact_f32 || cfg_.kv_fp16)) {
    if (err) *err = "embedding overrides require INT8 or TurboQuant batch attention";
    return false;
  }
  if (R == 1 && !h_override_emb) {
    return step_token(tokens[0], pos0, n_logits_tail > 0, next_tokens_out, max_logits_out, err,
                      nullptr, nullptr, nullptr, h_batch_logits_out, skip_logits_d2h);
  }
  if (cfg_.exact_f32 || cfg_.kv_fp16) {
    if (active_tree_mask_ != nullptr) {
      if (err) *err = "tree verification is not supported with --exact or --kv-fp16";
      return false;
    }
    const int tail_start = R - n_logits_tail;
    for (int r = 0; r < R; ++r) {
      const bool need = (r >= tail_start);
      int32_t* nt = need && next_tokens_out ? (next_tokens_out + (r - tail_start)) : nullptr;
      float* ml = need && max_logits_out ? (max_logits_out + (r - tail_start)) : nullptr;
      float* lo = need && h_batch_logits_out
                      ? (h_batch_logits_out + static_cast<size_t>(r - tail_start) * lm_head_.M)
                      : nullptr;
      if (!step_token(tokens[r], pos0 + r, need, nt, ml, err, nullptr, nullptr, nullptr, lo)) return false;
    }
    return true;
  }

  const bool prof = cfg_.profile;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  const bool is_verify = !in_prefill_ && R <= spec::kMaxVerifyRows;
  // If large prefill will use stream_pcie_ for cold expert staging, drain any inflight LRFU promotes first!
  if (!is_verify) {
    drain_all_promotions();
  }

  // 1. Embedding lookup on CPU for R tokens + H2D (or direct multimodal override embeddings)
  if (h_override_emb != nullptr) {
    std::memcpy(h_embed_row_, h_override_emb, static_cast<size_t>(R) * emb_dim_ * sizeof(float));
  } else {
    const float emb_scale = std::sqrt(static_cast<float>(spec::kHiddenSize));
    for (int r = 0; r < R; ++r) {
      float* dst = h_embed_row_ + static_cast<size_t>(r) * emb_dim_;
      int8row_lookup_f32_ref(emb_u8_, emb_scale_, tokens[r], emb_dim_, dst);
      for (int i = 0; i < emb_dim_; ++i) dst[i] *= emb_scale;
    }
  }
  cuda_chk(cudaMemcpyAsync(d_x_, h_embed_row_, static_cast<size_t>(R) * emb_dim_ * sizeof(float),
                           cudaMemcpyHostToDevice, stream_main_), "H2D batch embed");

  // Prime layer 0 QKV input for all R rows
  gpu::launch_rms_norm_rot_in_a8(d_x_, layers_[0].d_attn_norm, layers_[0].d_q_sign_in,
                                 R, spec::kHiddenSize, 256, spec::kRmsNormEps,
                                 d_x_i8_, d_x_sc_, d_x_sum_, nullptr, stream_main_);

  // Pre-sized host scratch for CPU batched cold experts
  static thread_local std::vector<int8_t> b_cpu_xi8;
  static thread_local std::vector<float> b_cpu_xsc;
  static thread_local std::vector<int32_t> b_cpu_xsum;
  static thread_local std::vector<float> b_cpu_gu;
  static thread_local std::vector<float> b_cpu_act;
  static thread_local std::vector<int8_t> b_cpu_dni8;
  static thread_local std::vector<float> b_cpu_dnsc;
  static thread_local std::vector<int32_t> b_cpu_dnsum;
  static thread_local std::vector<float> b_cpu_dn;

  if (b_cpu_xi8.size() < static_cast<size_t>(R) * spec::kHiddenSize) {
    b_cpu_xi8.resize(static_cast<size_t>(R) * spec::kHiddenSize);
    b_cpu_xsc.resize(static_cast<size_t>(R));
    b_cpu_xsum.resize(static_cast<size_t>(R));
    b_cpu_gu.resize(static_cast<size_t>(R) * 2 * spec::kExpertFfnSize);
    b_cpu_act.resize(static_cast<size_t>(R) * spec::kExpertFfnSize);
    b_cpu_dni8.resize(static_cast<size_t>(R) * spec::kExpertFfnSize);
    b_cpu_dnsc.resize(static_cast<size_t>(R));
    b_cpu_dnsum.resize(static_cast<size_t>(R));
    b_cpu_dn.resize(static_cast<size_t>(R) * spec::kHiddenSize);
  }

  auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };

  // Phase 16: Verify pre-MoE CUDA Graph (captures sections 2.1..2.4 router kernel into 1 launch/layer).
  const bool use_vgraph = (cfg_.verify_cuda_graph && is_verify && R >= 2 && R <= 8 &&
                           !cfg_.kv_tq && !cfg_.exact_f32 && !cfg_.kv_fp16 &&
                           !prof && bidir_end <= bidir_start &&
                           d_verify_pos0_ != nullptr && h_verify_pos0_ != nullptr);
  if (use_vgraph) {
    *h_verify_pos0_ = pos0;
    cuda_chk(cudaMemcpyAsync(d_verify_pos0_, h_verify_pos0_, sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream_main_), "H2D verify pos0");
  }

  // 2. 30 Transformer layers
  for (int l = 0; l < spec::kNumLayers; ++l) {
    if (is_verify) poll_async_promote(true, l);
    LayerWeights& lw = layers_[static_cast<size_t>(l)];

    auto emit_pre_moe_router = [&](const int32_t* d_pos0_ptr, int forced_splits) {
      // 2.1 Batched QKV (dp4a weight-reuse for R<=8, Ampere INT8 Tensor Core mma.sync for R>=9!)
      run_dense_mm_a8(lw.qkv_concat, R, d_x_i8_, d_x_sc_, d_x_sum_, d_qkv_raw_, stream_main_);

      // 2.2 Fused inv_rot(128) + QK norm + RoPE + INT8/k_eq_v KV store + causal GQA attention
      const float* d_q_ptr = d_qkv_raw_;
      const float* d_k_ptr = d_qkv_raw_ + lw.q_proj.M;
      const float* d_v_ptr = lw.is_global ? nullptr : (d_k_ptr + lw.k_proj.M);
      ops::launch_qk_norm_rope_kv_store_i8(
          d_q_ptr, d_k_ptr, d_v_ptr, lw.d_q_norm, lw.d_k_norm,
          R, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
          spec::kRmsNormEps, pos0, lw.kv_cap, lw.is_global,
          d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, stream_main_,
          lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs,
          lw.qkv_concat.M, lw.qkv_concat.M, active_tree_pos_, d_pos0_ptr);
      ops::launch_gqa_attn_i8(
          d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
          R, spec::kNumHeads, lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.window, lw.is_global,
          d_attn_out_, is_verify ? d_attn_split_buf_ : nullptr, stream_main_, d_pos0_ptr, bidir_start, bidir_end,
          false, active_tree_pos_, active_tree_mask_, active_tree_R_, forced_splits);

      // 2.3 Batched O projection + 5-in-1 post_o_fused for all R rows
      gpu::launch_rot_in_a8(d_attn_out_, lw.d_o_sign_in, R, lw.o_proj.K, lw.o_proj.rot_in,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      run_dense_mm_a8(lw.o_proj, R, d_x_i8_, d_x_sc_, d_x_sum_, d_o_out_, stream_main_);
      ops::launch_post_o_fused(
          d_x_, d_o_out_, lw.o_proj.out_signs,
          lw.d_attn_post_norm, lw.d_ffn_pre_norm_2, lw.d_router_scale, lw.d_ffn_norm, lw.d_mlp_gu_sign_in,
          R, spec::kHiddenSize, spec::kRmsNormEps,
          d_moe_in_, d_router_tmp_, d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);

      // 2.4 Batched router logits + top-8 select
      ops::launch_router_logits_topk_gemma4(
          d_router_tmp_, lw.d_router_proj_bf16, lw.d_per_expert_scale,
          R, spec::kHiddenSize, spec::kNumExperts, spec::kTopK,
          d_top_ids_, d_top_w_, d_router_logits_, stream_main_);
    };

    auto tp = now();
    bool launched_graph = false;
    if (use_vgraph && cfg_.verify_cuda_graph) {
      const bool is_tree = (active_tree_mask_ != nullptr);
      const int n_splits = ops::gqa_attn_i8_num_splits(
          R, pos0, lw.window, lw.is_global, d_attn_split_buf_ != nullptr, is_tree);
      const uint64_t gkey = (static_cast<uint64_t>(l) << 32) |
                            (static_cast<uint64_t>(R) << 16) |
                            (static_cast<uint64_t>(is_tree ? 1 : 0) << 8) |
                            static_cast<uint64_t>(n_splits);
      auto it = verify_pre_moe_graphs_.find(gkey);
      if (it == verify_pre_moe_graphs_.end() && verify_pre_moe_graphs_.size() < 1024) {
        cudaGraph_t gr = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          emit_pre_moe_router(d_verify_pos0_, n_splits);
          ce = cudaStreamEndCapture(stream_main_, &gr);
        }
        cudaGraphExec_t exec = nullptr;
        if (ce == cudaSuccess && gr != nullptr) {
          ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
        }
        if (gr) cudaGraphDestroy(gr);
        if (ce == cudaSuccess && exec != nullptr) {
          it = verify_pre_moe_graphs_.emplace(gkey, exec).first;
        } else {
          if (exec) cudaGraphExecDestroy(exec);
          if (!verify_graph_warned_) {
            std::fprintf(stderr, "[g4x] Verify pre-MoE CUDA Graph capture failed (%s); falling back to eager.\n",
                         cudaGetErrorString(ce));
            verify_graph_warned_ = true;
          }
          cudaGetLastError();
          cfg_.verify_cuda_graph = false;
          clear_verify_graphs();
          it = verify_pre_moe_graphs_.end();
        }
      }
      if (it != verify_pre_moe_graphs_.end()) {
        cuda_chk(cudaGraphLaunch(it->second, stream_main_), "launch verify pre-MoE graph");
        launched_graph = true;
      }
    }

    if (!launched_graph) {
      // Eager fallback / prefill / profile path
      // 2.1 Batched QKV (dp4a weight-reuse for R<=8, Ampere INT8 Tensor Core mma.sync for R>=9!)
      run_dense_mm_a8(lw.qkv_concat, R, d_x_i8_, d_x_sc_, d_x_sum_, d_qkv_raw_, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      // 2.2 Fused inv_rot(128) + QK norm + RoPE + INT8/k_eq_v KV store + causal GQA attention
      const float* d_q_ptr = d_qkv_raw_;
      const float* d_k_ptr = d_qkv_raw_ + lw.q_proj.M;
      const float* d_v_ptr = lw.is_global ? nullptr : (d_k_ptr + lw.k_proj.M);
      if (cfg_.kv_tq && !cfg_.kv_fp16) {
        tq::launch_qk_norm_rope_kv_store_tq4(
            d_q_ptr, d_k_ptr, d_v_ptr, lw.d_q_norm, lw.d_k_norm,
            R, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos0, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, stream_main_,
            lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs,
            lw.qkv_concat.M, lw.qkv_concat.M, active_tree_pos_);
        if (lw.is_global && R >= 16 && bidir_end <= bidir_start && !active_tree_mask_) {
          constexpr int kGlobTileCap = 5632;
          auto* ws_v = reinterpret_cast<__half*>(d_mlp_out_);
          auto* ws_kr = reinterpret_cast<__half*>(d_moe_in_);
          auto* ws_m = d_moe_sum_;
          auto* ws_l = d_moe_sum_ + static_cast<size_t>(R) * spec::kNumHeads;
          ops::launch_gqa_prefill_glob_keqv_tiled(
              d_q_rot_, nullptr, lw.d_v_sc, lw.d_k_norm,
              R, spec::kNumHeads, lw.n_kv, pos0, lw.kv_cap,
              ws_v, ws_kr, ws_m, ws_l, kGlobTileCap, d_attn_out_, stream_main_, lw.d_v_tq4);
        } else {
          tq::launch_gqa_attn_tq4(
              d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, lw.d_k_norm,
              R, spec::kNumHeads, lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.window, lw.is_global,
              d_attn_out_, is_verify ? d_attn_split_buf_ : nullptr, stream_main_, nullptr, bidir_start, bidir_end,
              false, active_tree_pos_, active_tree_mask_, active_tree_R_);
        }
      } else {
        ops::launch_qk_norm_rope_kv_store_i8(
            d_q_ptr, d_k_ptr, d_v_ptr, lw.d_q_norm, lw.d_k_norm,
            R, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos0, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, stream_main_,
            lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs,
            lw.qkv_concat.M, lw.qkv_concat.M, active_tree_pos_);
        if (lw.is_global && R >= 16 && !cfg_.kv_fp16 && bidir_end <= bidir_start && !active_tree_mask_) {
          constexpr int kGlobTileCap = 5632;
          auto* ws_v = reinterpret_cast<__half*>(d_mlp_out_);
          auto* ws_kr = reinterpret_cast<__half*>(d_moe_in_);
          auto* ws_m = d_moe_sum_;
          auto* ws_l = d_moe_sum_ + static_cast<size_t>(R) * spec::kNumHeads;
          ops::launch_gqa_prefill_glob_keqv_tiled(
              d_q_rot_, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
              R, spec::kNumHeads, lw.n_kv, pos0, lw.kv_cap,
              ws_v, ws_kr, ws_m, ws_l, kGlobTileCap, d_attn_out_, stream_main_);
        } else {
          ops::launch_gqa_attn_i8(
              d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
              R, spec::kNumHeads, lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.window, lw.is_global,
              d_attn_out_, is_verify ? d_attn_split_buf_ : nullptr, stream_main_, nullptr, bidir_start, bidir_end,
              false, active_tree_pos_, active_tree_mask_, active_tree_R_);
        }
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_kv_ms += ms_since(tp); tp = now(); }

      // 2.3 Batched O projection + 5-in-1 post_o_fused for all R rows
      gpu::launch_rot_in_a8(d_attn_out_, lw.d_o_sign_in, R, lw.o_proj.K, lw.o_proj.rot_in,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      run_dense_mm_a8(lw.o_proj, R, d_x_i8_, d_x_sc_, d_x_sum_, d_o_out_, stream_main_);
      ops::launch_post_o_fused(
          d_x_, d_o_out_, lw.o_proj.out_signs,
          lw.d_attn_post_norm, lw.d_ffn_pre_norm_2, lw.d_router_scale, lw.d_ffn_norm, lw.d_mlp_gu_sign_in,
          R, spec::kHiddenSize, spec::kRmsNormEps,
          d_moe_in_, d_router_tmp_, d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      // 2.4 Batched router logits + top-8 select
      ops::launch_router_logits_topk_gemma4(
          d_router_tmp_, lw.d_router_proj_bf16, lw.d_per_expert_scale,
          R, spec::kHiddenSize, spec::kNumExperts, spec::kTopK,
          d_top_ids_, d_top_w_, d_router_logits_, stream_main_);
    }

    // Async router D2H (overlaps with Shared MLP!)
    cuda_chk(cudaEventRecord(ev_router_done_, stream_main_), "rec batch router");
    cuda_chk(cudaStreamWaitEvent(stream_d2h_, ev_router_done_, 0), "wait batch router");
    cuda_chk(cudaMemcpyAsync(h_top_ids_, d_top_ids_, static_cast<size_t>(R) * spec::kTopK * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H batch ids");
    cuda_chk(cudaMemcpyAsync(h_top_w_, d_top_w_, static_cast<size_t>(R) * spec::kTopK * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H batch w");
    if (!is_verify) {
      cuda_chk(cudaMemcpyAsync(h_moe_in_, d_moe_in_, static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_d2h_), "D2H batch moe_in");
    }
    cuda_chk(cudaEventRecord(ev_moe_in_ready_, stream_d2h_), "rec batch moe_in");
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.router_ms += ms_since(tp); tp = now(); }

    // 2.5 Batched Shared MLP + early MoE input rotation (overlapped with router D2H + CPU routing!)
    // Phase 17: Capture the 4 fixed post-router kernels into a single CUDA Graph on verify (120 -> 30 launches/step!).
    auto emit_post_router_mlp_rot = [&]() {
      run_dense_mm_a8(lw.mlp_gu_concat, R, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_gu_raw_, stream_main_);
      ops::launch_mlp_invrot_gelu_rot_a8(
          d_mlp_gu_raw_, lw.mlp_gate.out_signs, d_mlp_gu_raw_ + spec::kSharedFfnSize, lw.mlp_up.out_signs,
          lw.d_mlp_dn_sign_in, R, spec::kSharedFfnSize, 2 * spec::kSharedFfnSize,
          d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
      run_dense_mm_a8(lw.mlp_down, R, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_out_, stream_main_);
      gpu::launch_rot_in_a8(d_moe_in_, lw.d_exp_gu_sign_in, R, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
    };
    bool launched_post_graph = false;
    if (use_vgraph && cfg_.verify_cuda_graph) {
      const uint64_t pkey = (static_cast<uint64_t>(l) << 16) | static_cast<uint64_t>(R);
      auto pit = verify_post_router_graphs_.find(pkey);
      if (pit == verify_post_router_graphs_.end() && verify_post_router_graphs_.size() < 1024) {
        cudaGraph_t gr = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          emit_post_router_mlp_rot();
          ce = cudaStreamEndCapture(stream_main_, &gr);
        }
        cudaGraphExec_t exec = nullptr;
        if (ce == cudaSuccess && gr != nullptr) {
          ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
        }
        if (gr) cudaGraphDestroy(gr);
        if (ce == cudaSuccess && exec != nullptr) {
          pit = verify_post_router_graphs_.emplace(pkey, exec).first;
        } else {
          if (exec) cudaGraphExecDestroy(exec);
          cudaGetLastError();
          pit = verify_post_router_graphs_.end();
        }
      }
      if (pit != verify_post_router_graphs_.end()) {
        cuda_chk(cudaGraphLaunch(pit->second, stream_main_), "launch verify post-router graph");
        launched_post_graph = true;
      }
    }
    if (!launched_post_graph) {
      run_dense_mm_a8(lw.mlp_gu_concat, R, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_gu_raw_, stream_main_);
      ops::launch_mlp_invrot_gelu_rot_a8(
          d_mlp_gu_raw_, lw.mlp_gate.out_signs, d_mlp_gu_raw_ + spec::kSharedFfnSize, lw.mlp_up.out_signs,
          lw.d_mlp_dn_sign_in, R, spec::kSharedFfnSize, 2 * spec::kSharedFfnSize,
          d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
      run_dense_mm_a8(lw.mlp_down, R, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_out_, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.shared_mlp_ms += ms_since(tp); tp = now(); }
      gpu::launch_rot_in_a8(d_moe_in_, lw.d_exp_gu_sign_in, R, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
    }

    // 2.6 Sync router D2H and group all R*8 routed pairs by expert ID (0..127)
    cuda_chk(cudaEventSynchronize(ev_moe_in_ready_), "sync batch moe_in");

    struct TokWeight { int32_t tok; float w; };
    static thread_local std::array<std::vector<TokWeight>, spec::kNumExperts> exp_routes;
    int touched_exps[spec::kNumExperts];
    int n_touched = 0;
    uint8_t exp_seen[spec::kNumExperts] = {};
    static thread_local std::vector<float> row_w_max;
    static thread_local std::vector<float> row_w_rank2;
    row_w_max.assign(static_cast<size_t>(R), 0.0f);
    row_w_rank2.assign(static_cast<size_t>(R), 0.0f);
    int total_gpu_hits = 0, total_cpu_misses = 0;
    const bool do_prune = (l >= 1 && l <= spec::kNumLayers - 2 && !cfg_.exact_f32 &&
                           (cfg_.moe_topk < spec::kTopK || cfg_.moe_wthr > 0.0f));
    const int k_lim = std::clamp(cfg_.moe_topk, 4, spec::kTopK);
    for (int r = 0; r < R; ++r) {
      int n_rk = spec::kTopK;
      if (do_prune) {
        int32_t* rid = h_top_ids_ + r * spec::kTopK;
        float* rw = h_top_w_ + r * spec::kTopK;
        int ord[spec::kTopK]; float sum_orig = 0.0f;
        for (int k = 0; k < spec::kTopK; ++k) { ord[k] = k; sum_orig += rw[k]; }
        std::sort(ord, ord + spec::kTopK, [&](int a, int b) { return rw[a] > rw[b]; });
        const float w_floor = (cfg_.moe_wthr > 0.0f) ? (cfg_.moe_wthr * rw[ord[0]]) : 0.0f;
        int32_t tids[spec::kTopK]; float tws[spec::kTopK];
        int keep = 0; float sum_kept = 0.0f;
        for (int i = 0; i < k_lim; ++i) {
          const int idx = ord[i];
          if (i >= 4 && rw[idx] < w_floor) break;
          tids[keep] = rid[idx]; tws[keep] = rw[idx];
          sum_kept += tws[keep]; ++keep;
        }
        const float renorm = (sum_kept > 1e-8f) ? (sum_orig / sum_kept) : 1.0f;
        for (int i = 0; i < keep; ++i) { rid[i] = tids[i]; rw[i] = tws[i] * renorm; }
        for (int i = keep; i < spec::kTopK; ++i) { rid[i] = -1; rw[i] = 0.0f; }
        n_rk = keep;
      }
      float wmx = 0.0f, wr2 = 0.0f;
      for (int k = 0; k < n_rk; ++k) {
        const int id = h_top_ids_[r * spec::kTopK + k];
        if (id < 0 || id >= spec::kNumExperts) {
          if (err) *err = "router returned invalid expert ID";
          return false;
        }
        const float wt = h_top_w_[r * spec::kTopK + k];
        if (wt >= wmx) { wr2 = wmx; wmx = wt; }
        else if (wt > wr2) wr2 = wt;
        exp_hit_counts_[l][id] += 1;
        if (!exp_seen[id]) {
          exp_seen[id] = 1;
          exp_routes[static_cast<size_t>(id)].clear();
          touched_exps[n_touched++] = id;
        }
        exp_routes[static_cast<size_t>(id)].push_back({r, wt});
        if (!cfg_.all_cpu_experts && lw.dev_exp[id].resident) {
          ++total_gpu_hits;
          if (is_verify) {
            const int si = lw.dev_exp[id].slot_idx;
            if (si >= 0) {
              CacheSlot& cs = cache_slots_[static_cast<size_t>(si)];
              const uint64_t age = (global_step_ > cs.last_step) ? (global_step_ - cs.last_step) : 0;
              cs.score = cs.score * decay_pow(age) + 1.0f;
              cs.last_step = global_step_;
            }
          }
        } else {
          ++total_cpu_misses;
          if (is_verify) {
            lw.exp_miss_streak[id] += 1;
          }
        }
      }
      row_w_max[static_cast<size_t>(r)] = wmx;
      row_w_rank2[static_cast<size_t>(r)] = wr2;
    }
    stats_.prof.exp_hits += total_gpu_hits;
    stats_.prof.exp_misses += total_cpu_misses;
    if (!in_prefill_ && is_verify) record_and_prefetch_affinity(l, h_top_ids_, R, true);
    auto use_cold_q2_row = [&](int r, float w, const HostExpert& he) -> bool {
      if (cfg_.exact_f32 || !cfg_.cold_q2 || !he.gu_q2_qs || !he.dn_q2_qs) return false;
      if (cfg_.cold_q2_hobbit_thr <= 0.0f) return true;
      const float wm = row_w_max[static_cast<size_t>(r)];
      const float rel = (wm > 1e-6f) ? (w / wm) : 0.0f;
      return rel < cfg_.cold_q2_hobbit_thr;
    };
    auto use_cold_q2_exp = [&](int e, const HostExpert& he) -> bool {
      if (cfg_.exact_f32 || !cfg_.cold_q2 || !he.gu_q2_qs || !he.dn_q2_qs) return false;
      if (cfg_.cold_q2_hobbit_thr <= 0.0f) return true;
      float max_rel = 0.0f;
      for (const auto& tw : exp_routes[static_cast<size_t>(e)]) {
        const float wm = row_w_max[static_cast<size_t>(tw.tok)];
        const float rel = (wm > 1e-6f) ? (tw.w / wm) : 0.0f;
        if (rel > max_rel) max_rel = rel;
      }
      return max_rel < cfg_.cold_q2_hobbit_thr;
    };

    // Collect resident GPU experts and cold RAM experts (only scan touched experts, keep ascending ID order!)
    if (n_touched > 1) std::sort(touched_exps, touched_exps + n_touched);
    static thread_local std::vector<int> gpu_exps, cold_exps;
    gpu_exps.clear();
    cold_exps.clear();
    for (int ti = 0; ti < n_touched; ++ti) {
      const int e = touched_exps[ti];
      if (!cfg_.all_cpu_experts && lw.dev_exp[e].resident) gpu_exps.push_back(e);
      else cold_exps.push_back(e);
    }

    // Phase 12C: MoE-Spec (arXiv:2602.16052) speculative cold-expert budgeting on verify (NEVER during prefill!).
    // Anchor token (tok == 0) cold misses are ALWAYS preserved; only speculative-only cold misses are trimmed.
    if (!in_prefill_ && is_verify && cfg_.moe_spec_budget > 0 &&
        static_cast<int>(cold_exps.size()) > cfg_.moe_spec_budget) {
      std::vector<int> anchor_cold;
      std::vector<std::pair<float, int>> spec_cold;
      anchor_cold.reserve(cold_exps.size());
      spec_cold.reserve(cold_exps.size());
      for (int e : cold_exps) {
        bool has_anchor = false;
        float score = 0.0f;
        for (const auto& tw : exp_routes[static_cast<size_t>(e)]) {
          if (tw.tok == 0) has_anchor = true;
          score += tw.w / (1.0f + 0.5f * static_cast<float>(tw.tok));
        }
        if (has_anchor) anchor_cold.push_back(e);
        else spec_cold.push_back({score, e});
      }
      std::sort(spec_cold.begin(), spec_cold.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      const int keep_spec = std::max(0, cfg_.moe_spec_budget - static_cast<int>(anchor_cold.size()));
      const int kept_spec_n = std::min<int>(keep_spec, static_cast<int>(spec_cold.size()));
      stats_.prof.moespec_dropped += static_cast<int64_t>(spec_cold.size()) - kept_spec_n;
      cold_exps = std::move(anchor_cold);
      for (int i = 0; i < kept_spec_n; ++i) cold_exps.push_back(spec_cold[static_cast<size_t>(i)].second);
    }

    int n_dec_pcie = 0;
    if (is_verify) {
      // =====================================================================
      // VERIFY PATH (R <= 16): Zero-alloc stack routing + 1 coalesced H2D blob + Q2_LM/FITQ!
      // =====================================================================
      auto* h_vb = static_cast<uint8_t*>(h_verify_blob_);
      auto* d_vb = static_cast<uint8_t*>(d_verify_blob_);
      auto* h_wk = reinterpret_cast<gpu::BatchedExpWork*>(h_vb + vb_off_work_);
      auto* h_sub = reinterpret_cast<int32_t*>(h_vb + vb_off_sub_);
      auto* h_p2w = reinterpret_cast<int32_t*>(h_vb + vb_off_p2w_);
      auto* h_rm = reinterpret_cast<gpu::RowPairMap*>(h_vb + vb_off_rmap_);
      for (int r = 0; r < R; ++r) h_rm[r].count = 0;

      int n_work = 0, total_pairs = 0;
      int n_gu4 = 0, n_gu5 = 0, n_guq = 0, n_dn4 = 0, n_dn5 = 0, n_dnq = 0;
      int n_guq1 = 0, n_dnq1 = 0;
      int n_gu6 = 0, n_gu35 = 0, n_gu3 = 0, n_dn6 = 0, n_dn35 = 0, n_dn3 = 0;
      int32_t* gu4 = h_sub + 0 * kMaxVerifyWork;
      int32_t* gu5 = h_sub + 1 * kMaxVerifyWork;
      int32_t* dn4 = h_sub + 2 * kMaxVerifyWork;
      int32_t* dn5 = h_sub + 3 * kMaxVerifyWork;
      int32_t* guq = h_sub + 4 * kMaxVerifyWork;
      int32_t* dnq = h_sub + 5 * kMaxVerifyWork;
      int32_t* guq1 = h_sub + 6 * kMaxVerifyWork;
      int32_t* dnq1 = h_sub + 7 * kMaxVerifyWork;
      int32_t* gu6 = h_sub + 8 * kMaxVerifyWork;
      int32_t* gu35 = h_sub + 9 * kMaxVerifyWork;
      int32_t* gu3 = h_sub + 10 * kMaxVerifyWork;
      int32_t* dn6 = h_sub + 11 * kMaxVerifyWork;
      int32_t* dn35 = h_sub + 12 * kMaxVerifyWork;
      int32_t* dn3 = h_sub + 13 * kMaxVerifyWork;

      int32_t pair_of[spec::kMaxVerifyRows][spec::kTopK];
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < spec::kTopK; ++k) pair_of[r][k] = -1;
      }

      for (int e : gpu_exps) {
        const DevExpert& de = lw.dev_exp[e];
        const auto& vec = exp_routes[static_cast<size_t>(e)];
        for (size_t voff = 0; voff < vec.size(); voff += 8) {
          const size_t vcnt = std::min<size_t>(8, vec.size() - voff);
          gpu::BatchedExpWork& wk = h_wk[n_work];
          wk.gu_out_signs = de.gu_out_signs;
          wk.dn_out_signs = de.dn_out_signs;
          wk.dn_sign_in = de.dn_sign_in;
          if (de.is_q2) {
            wk.gu_streams = nullptr; wk.gu_s_row = nullptr;
            wk.dn_streams = nullptr; wk.dn_s_row = nullptr;
            wk.gu_q2_qs = de.gu_q2_qs; wk.gu_q2_sc = de.gu_q2_sc;
            wk.dn_q2_qs = de.dn_q2_qs; wk.dn_q2_sc = de.dn_q2_sc;
            wk.gu_unit = 0.0f; wk.dn_unit = 0.0f;
            wk.gu_code = 2; wk.dn_code = 2;
          } else {
            wk.gu_streams = de.gu_streams; wk.gu_s_row = de.gu_s_row;
            wk.dn_streams = de.dn_streams; wk.dn_s_row = de.dn_s_row;
            wk.gu_q2_qs = nullptr; wk.gu_q2_sc = nullptr;
            wk.dn_q2_qs = nullptr; wk.dn_q2_sc = nullptr;
            wk.gu_unit = de.gu_unit; wk.dn_unit = de.dn_unit;
            wk.gu_code = fitq_gpu_code(de.gu_code);
            wk.dn_code = fitq_gpu_code(de.dn_code);
          }
          wk.pair_base = total_pairs;
          wk.cnt = static_cast<int32_t>(vcnt);
          for (size_t i = 0; i < vcnt; ++i) {
            const auto& rv = vec[voff + i];
            wk.tok[i] = rv.tok;
            wk.w[i] = rv.w;
            const int pidx = total_pairs + static_cast<int>(i);
            h_p2w[pidx] = n_work;
            for (int k = 0; k < spec::kTopK; ++k) {
              if (h_top_ids_[rv.tok * spec::kTopK + k] == e) {
                pair_of[rv.tok][k] = pidx;
                break;
              }
            }
          }
          switch (wk.gu_code) {
            case 0: gu4[n_gu4++] = n_work; break;
            case 1: gu5[n_gu5++] = n_work; break;
            case 2:
              if (wk.cnt == 1) guq1[n_guq1++] = n_work;
              else guq[n_guq++] = n_work;
              break;
            case 3: gu6[n_gu6++] = n_work; break;
            case 4: gu35[n_gu35++] = n_work; break;
            default: gu3[n_gu3++] = n_work; break;
          }
          switch (wk.dn_code) {
            case 0: dn4[n_dn4++] = n_work; break;
            case 1: dn5[n_dn5++] = n_work; break;
            case 2:
              if (wk.cnt == 1) dnq1[n_dnq1++] = n_work;
              else dnq[n_dnq++] = n_work;
              break;
            case 3: dn6[n_dn6++] = n_work; break;
            case 4: dn35[n_dn35++] = n_work; break;
            default: dn3[n_dn3++] = n_work; break;
          }
          total_pairs += wk.cnt;
          ++n_work;
        }
      }

      for (int r = 0; r < R; ++r) {
        gpu::RowPairMap& rm = h_rm[r];
        rm.count = 0;
        for (int k = 0; k < spec::kTopK; ++k) {
          const int pidx = pair_of[r][k];
          if (pidx >= 0) {
            const int id = h_top_ids_[r * spec::kTopK + k];
            if (id < 0 || id >= spec::kNumExperts) {
              if (err) *err = "router returned invalid expert ID";
              return false;
            }
            rm.pair_idx[rm.count] = pidx;
            rm.dn_out_signs[rm.count] = lw.dev_exp[id].dn_out_signs;
            rm.weight[rm.count] = h_top_w_[r * spec::kTopK + k];
            ++rm.count;
          }
        }
      }

      if (total_pairs > 0) {
        cuda_chk(cudaMemcpyAsync(d_vb, h_vb, verify_blob_bytes_,
                                 cudaMemcpyHostToDevice, stream_main_), "H2D verify blob");
        auto* d_wk = reinterpret_cast<const gpu::BatchedExpWork*>(d_vb + vb_off_work_);
        auto* d_sub = reinterpret_cast<const int32_t*>(d_vb + vb_off_sub_);
        auto* d_p2w = reinterpret_cast<const int32_t*>(d_vb + vb_off_p2w_);
        auto* d_rm = reinterpret_cast<const gpu::RowPairMap*>(d_vb + vb_off_rmap_);
        gpu::launch_batched_moe_a8(
            d_wk,
            d_sub + 0 * kMaxVerifyWork, n_gu4,
            d_sub + 1 * kMaxVerifyWork, n_gu5,
            d_sub + 2 * kMaxVerifyWork, n_dn4,
            d_sub + 3 * kMaxVerifyWork, n_dn5,
            d_p2w, total_pairs, R,
            d_x_i8_, d_x_sc_, d_x_sum_,
            d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
            d_moe_each_, d_rm,
            nullptr, false, d_moe_sum_, stream_main_,
            d_sub + 4 * kMaxVerifyWork, n_guq,
            d_sub + 5 * kMaxVerifyWork, n_dnq,
            d_sub + 6 * kMaxVerifyWork, n_guq1,
            d_sub + 7 * kMaxVerifyWork, n_dnq1,
            d_sub + 8 * kMaxVerifyWork, n_gu6,
            d_sub + 9 * kMaxVerifyWork, n_gu35,
            d_sub + 10 * kMaxVerifyWork, n_gu3,
            d_sub + 11 * kMaxVerifyWork, n_dn6,
            d_sub + 12 * kMaxVerifyWork, n_dn35,
            d_sub + 13 * kMaxVerifyWork, n_dn3);
      } else {
        ops::launch_zero_f32(d_moe_sum_, R * spec::kHiddenSize, stream_main_);
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.gpu_exp_ms += ms_since(tp); tp = now(); }

      // Decode --pcie-frac or --auto-balance (Phase 17: per-expert Q2/FITQ precision & cost parity!)
      auto stage_uses_q2 = [&](int e, const HostExpert& he) -> bool {
        if (cfg_.vram_q2) return q2_pinned_ && he.pinned_q2_blob != nullptr;
        return q2_pinned_ && he.pinned_q2_blob != nullptr && use_cold_q2_exp(e, he);
      };
      auto can_stage_pcie = [&](int e, const HostExpert& he) -> bool {
        if (stage_uses_q2(e, he)) return true;
        return experts_pinned_ && he.pinned_blob != nullptr && gpu_supported(he);
      };
      n_dec_pcie = 0;
      if ((experts_pinned_ || q2_pinned_) && cfg_.pcie_frac > 0.0f && cold_exps.size() >= 2) {
        std::sort(cold_exps.begin(), cold_exps.end(), [&](int a, int b) {
          return exp_routes[static_cast<size_t>(a)].size() > exp_routes[static_cast<size_t>(b)].size();
        });
        n_dec_pcie = std::clamp(static_cast<int>(std::lround(cold_exps.size() * cfg_.pcie_frac)),
                                1, std::min<int>(4, static_cast<int>(cold_exps.size()) - 1));
      } else if (cfg_.auto_balance && (experts_pinned_ || q2_pinned_) && cfg_.pcie_frac == 0.0f && cold_exps.size() >= 2) {
        std::sort(cold_exps.begin(), cold_exps.end(), [&](int a, int b) {
          return exp_routes[static_cast<size_t>(a)].size() > exp_routes[static_cast<size_t>(b)].size();
        });
        const int lim = std::min<int>(4, static_cast<int>(cold_exps.size()) - 1);
        for (int ci = 0; ci < lim; ++ci) {
          const int e = cold_exps[static_cast<size_t>(ci)];
          const int cnt = static_cast<int>(exp_routes[static_cast<size_t>(e)].size());
          if (cnt < 4) break;
          const HostExpert& he = lw.host_exp[e];
          if (!can_stage_pcie(e, he)) break;
          const bool q2 = stage_uses_q2(e, he);
          const double code_scale = expert_cpu_cost_weight(he.gu_code, he.dn_code) / 3.25;
          const double t_cpu_us = q2 ? (hw_cpu_q2_a_ + hw_cpu_q2_b_ * cnt)
                                     : ((hw_cpu_fitq_a_ + hw_cpu_fitq_b_ * cnt) * code_scale);
          const uint64_t xfer_bytes = q2 ? he.q2_blob_bytes : he.blob_bytes;
          const double t_pcie_us = static_cast<double>(xfer_bytes) / std::max(1.0, hw_pcie_gbps_ * 1e3);
          if (t_pcie_us < 0.75 * t_cpu_us) ++n_dec_pcie;
          else break;
        }
      }
      // CPU-only experts must remain in the suffix processed by the CPU.
      if (n_dec_pcie > 0) {
        auto end = std::partition(cold_exps.begin(), cold_exps.begin() + n_dec_pcie,
                                  [&](int e) { return can_stage_pcie(e, lw.host_exp[e]); });
        n_dec_pcie = static_cast<int>(end - cold_exps.begin());
      }
      // FineMoE preemption: pause promotion DMAs while urgent staged PCIe DMA is active!
      if (n_dec_pcie > 0) poll_async_promote(false, l);

      // Helper to launch a pinned DMA + staged expert kernel (zero CPU sync, per-expert Q2/FITQ!)
      auto kick_pinned_dma = [&](int e, int buf) {
        const HostExpert& he = lw.host_exp[e];
        const bool q2 = stage_uses_q2(e, he);
        if (stage_slot_used_[buf]) {
          cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_gpu_stage_done_[buf], 0), "wait stage done pcie");
        }
        const void* src_b = q2 ? he.pinned_q2_blob : he.pinned_blob;
        const size_t nb = static_cast<size_t>(q2 ? he.q2_blob_bytes : he.blob_bytes);
        cuda_chk(cudaMemcpyAsync(d_stage_[buf], src_b, nb,
                                 cudaMemcpyHostToDevice, stream_pcie_), "H2D pinned stage");
        cuda_chk(cudaEventRecord(ev_pcie_ready_[buf], stream_pcie_), "rec pcie ready");
      };
      auto run_staged_on_main = [&](int e, int buf) {
        const HostExpert& he = lw.host_exp[e];
        const bool q2 = stage_uses_q2(e, he);
        const auto& vec = exp_routes[static_cast<size_t>(e)];
        const int cnt = static_cast<int>(vec.size());
        cuda_chk(cudaStreamWaitEvent(stream_main_, ev_pcie_ready_[buf], 0), "wait pcie ready");
        const uint8_t* base_h = q2 ? he.pinned_q2_blob : he.pinned_blob;
        uint8_t* base_d = d_stage_[buf];
        auto ptr_d = [&](const void* hp) -> const void* {
          return hp ? static_cast<const void*>(base_d + (static_cast<const uint8_t*>(hp) - base_h)) : nullptr;
        };
        if (stage_tok_slot_ >= kStageTokRing) {
          cuda_chk(cudaEventSynchronize(ev_gpu_stage_done_[0]), "sync tok ring 0");
          cuda_chk(cudaEventSynchronize(ev_gpu_stage_done_[1]), "sync tok ring 1");
          stage_tok_slot_ = 0;
        }
        const int ts = stage_tok_slot_++;
        int32_t* h_st = h_staged_toks_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
        float* h_sw = h_staged_ws_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
        int32_t* d_st = d_staged_toks_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
        float* d_sw = d_staged_ws_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
        for (int i = 0; i < cnt; ++i) {
          h_st[i] = vec[static_cast<size_t>(i)].tok;
          h_sw[i] = vec[static_cast<size_t>(i)].w;
        }
        cuda_chk(cudaMemcpyAsync(d_st, h_st, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, stream_main_), "H2D stoks");
        cuda_chk(cudaMemcpyAsync(d_sw, h_sw, cnt * sizeof(float), cudaMemcpyHostToDevice, stream_main_), "H2D sws");
        if (q2) {
          const uint8_t* d_gu_os_p = base_d + align64(ColdQ2Sidecar::kGuQsBytes) + align64(ColdQ2Sidecar::kGuScBytes);
          const uint8_t* d_dn_qs_p = d_gu_os_p + align64(he.gu_out_sign_bytes);
          const uint8_t* d_dn_sc_p = d_dn_qs_p + align64(ColdQ2Sidecar::kDnQsBytes);
          const uint8_t* d_dn_os_p = d_dn_sc_p + align64(ColdQ2Sidecar::kDnScBytes);
          const uint8_t* d_dn_is_p = d_dn_os_p + align64(he.dn_out_sign_bytes);
          gpu::launch_staged_q2_expert_batch_a8(
              base_d,
              reinterpret_cast<const uint16_t*>(base_d + align64(ColdQ2Sidecar::kGuQsBytes)),
              reinterpret_cast<const uint32_t*>(d_gu_os_p),
              d_dn_qs_p,
              reinterpret_cast<const uint16_t*>(d_dn_sc_p),
              reinterpret_cast<const uint32_t*>(d_dn_os_p),
              reinterpret_cast<const uint32_t*>(d_dn_is_p),
              d_st, d_sw, cnt, d_x_i8_, d_x_sc_,
              d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
              d_moe_each_, d_moe_sum_, stream_main_);
        } else {
          gpu::launch_staged_expert_batch_a8(
              he.gu_code, static_cast<const uint32_t*>(ptr_d(he.gu_streams)),
              static_cast<const uint16_t*>(ptr_d(he.gu_s_row)),
              static_cast<const uint32_t*>(ptr_d(he.gu_out_signs)), he.gu_unit,
              he.dn_code, static_cast<const uint32_t*>(ptr_d(he.dn_streams)),
              static_cast<const uint16_t*>(ptr_d(he.dn_s_row)),
              static_cast<const uint32_t*>(ptr_d(he.dn_out_signs)),
              static_cast<const uint32_t*>(ptr_d(he.dn_sign_in)), he.dn_unit,
              d_st, d_sw, cnt,
              d_x_i8_, d_x_sc_, d_x_sum_,
              d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
              d_moe_each_, d_moe_sum_, stream_main_);
        }
        cuda_chk(cudaEventRecord(ev_gpu_stage_done_[buf], stream_main_), "rec gpu stage done");
        stage_slot_used_[buf] = true;
      };

      // Pre-kick first 2 decode PCIe DMAs BEFORE CPU starts its cold experts!
      for (int pi = 0; pi < std::min(2, n_dec_pcie); ++pi) {
        kick_pinned_dma(cold_exps[static_cast<size_t>(pi)], pi & 1);
      }

      // Run remaining cold experts on Zen 3 ASM concurrently (L1/L2 weight reuse across routed tokens!)
      if (static_cast<int>(cold_exps.size()) > n_dec_pcie) {
        auto tc0 = now();
        // Phase 9A: D2H d_moe_in_ ONLY when verify batch actually runs CPU experts!
        cuda_chk(cudaMemcpyAsync(h_moe_in_, d_moe_in_, static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_d2h_), "D2H cond batch moe_in");
        cuda_chk(cudaStreamSynchronize(stream_d2h_), "sync cond batch moe_in");
        if (cpu_sum_inflight_) {
          cuda_chk(cudaEventSynchronize(ev_cpu_sum_sent_), "sync prev batch cpu_sum");
          cpu_sum_inflight_ = false;
        }
        std::memset(h_cpu_moe_sum_, 0, static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float));
        bool row_rotated[spec::kMaxVerifyRows] = {};
        int row_outliers[spec::kMaxVerifyRows][4] = {};
        const uint32_t* gu_sig = lw.host_exp[0].gu_sign_in;
        for (size_t ci = static_cast<size_t>(n_dec_pcie); ci < cold_exps.size(); ++ci) {
          const int e = cold_exps[ci];
          const HostExpert& he = lw.host_exp[e];
          const auto& vec = exp_routes[static_cast<size_t>(e)];
          TokWeight kept_q[2][spec::kMaxVerifyRows];
          int cnt_q[2] = {0, 0};
          const int8_t* x_ptrs_q[2][spec::kMaxVerifyRows];
          float x_scs_q[2][spec::kMaxVerifyRows];
          int32_t x_sums_q[2][spec::kMaxVerifyRows];
          float* gu_ptrs_q[2][spec::kMaxVerifyRows];
          const int8_t* dn_x_ptrs[spec::kMaxVerifyRows];
          float* dn_y_ptrs[spec::kMaxVerifyRows];

          for (size_t i = 0; i < vec.size(); ++i) {
            const int r = vec[i].tok;
            if (!row_rotated[r]) {
              int8_t* rx = b_cpu_xi8.data() + static_cast<size_t>(r) * spec::kHiddenSize;
              cpu::rot_in_a8(h_moe_in_ + static_cast<size_t>(r) * spec::kHiddenSize, gu_sig,
                             spec::kHiddenSize, 256, nullptr, rx,
                             &b_cpu_xsc[static_cast<size_t>(r)], &b_cpu_xsum[static_cast<size_t>(r)]);
              if (cfg_.case_skip_thr > 0.0f && !cfg_.exact_f32) {
                cpu::case_find_outlier_blocks(rx, spec::kHiddenSize, row_outliers[r]);
              }
              row_rotated[r] = true;
            }
            const int8_t* rx = b_cpu_xi8.data() + static_cast<size_t>(r) * spec::kHiddenSize;
            if (should_skip_cold_case(l, e, vec[i].w, row_w_max[static_cast<size_t>(r)],
                                      row_w_rank2[static_cast<size_t>(r)], rx,
                                      b_cpu_xsc[static_cast<size_t>(r)], row_outliers[r])) {
              continue;
            }
            // Per-row Q2 vs FITQ decision: future draft rows NEVER alter anchor token precision!
            const int qi = use_cold_q2_row(r, vec[i].w, he) ? 1 : 0;
            const int ci = cnt_q[qi]++;
            kept_q[qi][ci] = vec[i];
            x_ptrs_q[qi][ci] = rx;
            x_scs_q[qi][ci] = b_cpu_xsc[static_cast<size_t>(r)];
            x_sums_q[qi][ci] = b_cpu_xsum[static_cast<size_t>(r)];
            gu_ptrs_q[qi][ci] = b_cpu_gu.data() + static_cast<size_t>(ci) * 2 * spec::kExpertFfnSize;
          }
          for (int qi = 0; qi < 2; ++qi) {
            const int cnt = cnt_q[qi];
            if (cnt == 0) continue;
            const bool use_q2 = (qi == 1);
            if (use_q2) {
              cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, he.gu_q2_qs, he.gu_q2_sc,
                                            2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                            cnt, x_ptrs_q[qi], x_scs_q[qi], gu_ptrs_q[qi]);
            } else {
              cpu::packed_gemm_a8_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                             he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                             cnt, x_ptrs_q[qi], x_scs_q[qi], x_sums_q[qi], gu_ptrs_q[qi]);
            }
            for (int i = 0; i < cnt; ++i) {
              cpu::inv_rot_out(gu_ptrs_q[qi][i], he.gu_out_signs, 2 * spec::kExpertFfnSize, 64);
              float* act = b_cpu_act.data() + static_cast<size_t>(i) * spec::kExpertFfnSize;
              gelu_mul_avx2(gu_ptrs_q[qi][i], gu_ptrs_q[qi][i] + spec::kExpertFfnSize, act, spec::kExpertFfnSize);
              int8_t* dqx = b_cpu_dni8.data() + static_cast<size_t>(i) * spec::kExpertFfnSize;
              cpu::rot_in_a8(act, he.dn_sign_in, spec::kExpertFfnSize, 64, nullptr,
                             dqx, &b_cpu_dnsc[static_cast<size_t>(i)], &b_cpu_dnsum[static_cast<size_t>(i)]);
              dn_x_ptrs[i] = dqx;
              dn_y_ptrs[i] = b_cpu_dn.data() + static_cast<size_t>(i) * spec::kHiddenSize;
            }
            if (use_q2) {
              cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, he.dn_q2_qs, he.dn_q2_sc,
                                            spec::kHiddenSize, spec::kExpertFfnSize,
                                            cnt, dn_x_ptrs, b_cpu_dnsc.data(), dn_y_ptrs);
            } else {
              cpu::packed_gemm_a8_pre_rot_mt(*pool_, he.dn_code, he.dn_streams, he.dn_s_row,
                                             he.dn_unit, spec::kHiddenSize, spec::kExpertFfnSize,
                                             cnt, dn_x_ptrs, b_cpu_dnsc.data(), b_cpu_dnsum.data(), dn_y_ptrs);
            }
            for (int i = 0; i < cnt; ++i) {
              cpu::inv_rot_out(dn_y_ptrs[i], he.dn_out_signs, spec::kHiddenSize, 128);
              const int r = kept_q[qi][i].tok;
              weighted_accum_avx2(h_cpu_moe_sum_ + static_cast<size_t>(r) * spec::kHiddenSize,
                                  dn_y_ptrs[i], kept_q[qi][i].w, spec::kHiddenSize);
            }
          }
        }
        cuda_chk(cudaMemcpyAsync(d_moe_tmp_, h_cpu_moe_sum_,
                                 static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D batch cpu_moe");
        cuda_chk(cudaEventRecord(ev_cpu_sum_sent_, stream_main_), "rec batch cpu_sum");
        cpu_sum_inflight_ = true;
        ops::launch_vec_add(d_moe_sum_, d_moe_tmp_, R * spec::kHiddenSize, stream_main_);
        if (prof) { stats_.prof.cpu_exp_wall_ms += ms_since(tc0); }
      }
      // Execute double-buffered PCIe-offloaded decode cold experts (pipelined GPU-side!)
      for (int pi = 0; pi < n_dec_pcie; ++pi) {
        const int buf = pi & 1;
        run_staged_on_main(cold_exps[static_cast<size_t>(pi)], buf);
        if (pi + 2 < n_dec_pcie) {
          kick_pinned_dma(cold_exps[static_cast<size_t>(pi + 2)], buf);
        }
      }
    } else {
      // =====================================================================
      // LARGE PREFILL PATH (R >= 9): Fused FITQ TC MoE + Pinned Gen4 DMA + CPU ASM!
      // =====================================================================
      ops::launch_zero_f32(d_moe_sum_, R * spec::kHiddenSize, stream_main_);

      // A. Resident GPU experts via fused FITQ-unpack + INT8 Tensor Core mma.sync.m16n8k32!
      int wave_id = 0;
      auto* h_desc_base = static_cast<gpu::PrefillExpDesc*>(h_pf_descs_);
      auto* h_tile_base = static_cast<gpu::PrefillTileRef*>(h_pf_tiles_);
      auto cur_desc = [&]() { return h_desc_base + static_cast<size_t>(wave_id) * spec::kNumExperts; };
      auto cur_tile = [&](int list_idx) {
        return h_tile_base + (static_cast<size_t>(wave_id) * kNumPfTileLists + static_cast<size_t>(list_idx)) * kMaxPrefillTiles;
      };
      auto cur_toks = [&]() { return h_pf_toks_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };
      auto cur_ws = [&]() { return h_pf_ws_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };
      auto cur_p2e = [&]() { return h_pf_p2e_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };

      int n_desc = 0, total_pairs = 0;
      int nt[kNumPfTileLists] = {};  // {gu4, gu5, dn4, dn5} x {32, 64, 128}
      auto enqueue_tc_wave = [&](bool advance_slot) {
        if (total_pairs <= 0) return;
        cuda_chk(cudaMemcpyAsync(d_pf_descs_, cur_desc(), n_desc * sizeof(gpu::PrefillExpDesc),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D pf descs");
        cuda_chk(cudaMemcpyAsync(d_pf_tiles_, cur_tile(0), kNumPfTileLists * kMaxPrefillTiles * sizeof(gpu::PrefillTileRef),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D pf tiles");
        cuda_chk(cudaMemcpyAsync(d_pf_toks_, cur_toks(), total_pairs * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D pf toks");
        cuda_chk(cudaMemcpyAsync(d_pf_ws_, cur_ws(), total_pairs * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D pf ws");
        cuda_chk(cudaMemcpyAsync(d_pf_p2e_, cur_p2e(), total_pairs * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream_main_), "H2D pf p2e");
        auto* dt = static_cast<const gpu::PrefillTileRef*>(d_pf_tiles_);
        const gpu::PrefillCodeTileGroup extra_codes[3] = {
            {dt + 17 * kMaxPrefillTiles, nt[17], dt + 18 * kMaxPrefillTiles, nt[18], dt + 19 * kMaxPrefillTiles, nt[19], dt + 20 * kMaxPrefillTiles, nt[20], dt + 21 * kMaxPrefillTiles, nt[21]},
            {dt + 22 * kMaxPrefillTiles, nt[22], dt + 23 * kMaxPrefillTiles, nt[23], dt + 24 * kMaxPrefillTiles, nt[24], dt + 25 * kMaxPrefillTiles, nt[25], dt + 26 * kMaxPrefillTiles, nt[26]},
            {dt + 27 * kMaxPrefillTiles, nt[27], dt + 28 * kMaxPrefillTiles, nt[28], dt + 29 * kMaxPrefillTiles, nt[29], dt + 30 * kMaxPrefillTiles, nt[30], dt + 31 * kMaxPrefillTiles, nt[31]},
        };
        gpu::launch_prefill_moe_tc_a8(
            static_cast<const gpu::PrefillExpDesc*>(d_pf_descs_),
            dt + 0 * kMaxPrefillTiles, nt[0],
            dt + 1 * kMaxPrefillTiles, nt[1],
            dt + 2 * kMaxPrefillTiles, nt[2],
            dt + 3 * kMaxPrefillTiles, nt[3],
            dt + 4 * kMaxPrefillTiles, nt[4],
            dt + 5 * kMaxPrefillTiles, nt[5],
            dt + 6 * kMaxPrefillTiles, nt[6],
            dt + 7 * kMaxPrefillTiles, nt[7],
            dt + 8 * kMaxPrefillTiles, nt[8],
            dt + 9 * kMaxPrefillTiles, nt[9],
            dt + 10 * kMaxPrefillTiles, nt[10],
            dt + 11 * kMaxPrefillTiles, nt[11],
            d_pf_toks_, d_pf_ws_, d_pf_p2e_, total_pairs,
            d_x_i8_, d_x_sc_, d_x_sum_,
            d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
            d_moe_each_, d_moe_sum_, stream_main_,
            dt + 12 * kMaxPrefillTiles, nt[12],
            dt + 13 * kMaxPrefillTiles, nt[13],
            dt + 14 * kMaxPrefillTiles, nt[14],
            dt + 15 * kMaxPrefillTiles, nt[15],
            dt + 16 * kMaxPrefillTiles, nt[16],
            extra_codes);
        if (advance_slot) {
          ++wave_id;
          if (wave_id >= kMaxPrefillWaves) {
            cuda_chk(cudaStreamSynchronize(stream_main_), "sync pf tc wave wrap");
            wave_id = 0;
          }
        }
        n_desc = total_pairs = 0;
        for (int i = 0; i < kNumPfTileLists; ++i) nt[i] = 0;
      };

      for (int e : gpu_exps) {
        const DevExpert& de = lw.dev_exp[e];
        const auto& vec = exp_routes[static_cast<size_t>(e)];
        const int full_cnt = static_cast<int>(vec.size());
        for (int base_i = 0; base_i < full_cnt; base_i += kMaxBatchedPairs) {
          const int cnt = std::min(kMaxBatchedPairs, full_cnt - base_i);
          const int need_tiles = (cnt + 31) / 32;  // conservative upper bound
          bool tiles_full = false;
          for (int i = 0; i < kNumPfTileLists; ++i) {
            if (nt[i] + need_tiles > kMaxPrefillTiles) tiles_full = true;
          }
          if (total_pairs + cnt > kMaxBatchedPairs || n_desc >= spec::kNumExperts || tiles_full) {
            enqueue_tc_wave(true);
          }
          gpu::PrefillExpDesc& dd = cur_desc()[n_desc];
          dd.gu_out_signs = de.gu_out_signs;
          dd.dn_out_signs = de.dn_out_signs;
          dd.dn_sign_in = de.dn_sign_in;
          if (de.is_q2) {
            dd.gu_streams = nullptr; dd.gu_s_row = nullptr;
            dd.dn_streams = nullptr; dd.dn_s_row = nullptr;
            dd.gu_q2_qs = de.gu_q2_qs; dd.gu_q2_sc = de.gu_q2_sc;
            dd.dn_q2_qs = de.dn_q2_qs; dd.dn_q2_sc = de.dn_q2_sc;
            dd.gu_unit = 0.0f; dd.dn_unit = 0.0f;
            dd.gu_code = 2; dd.dn_code = 2;
          } else {
            dd.gu_streams = de.gu_streams; dd.gu_s_row = de.gu_s_row;
            dd.dn_streams = de.dn_streams; dd.dn_s_row = de.dn_s_row;
            dd.gu_q2_qs = nullptr; dd.gu_q2_sc = nullptr;
            dd.dn_q2_qs = nullptr; dd.dn_q2_sc = nullptr;
            dd.gu_unit = de.gu_unit; dd.dn_unit = de.dn_unit;
            dd.gu_code = fitq_gpu_code(de.gu_code);
            dd.dn_code = fitq_gpu_code(de.dn_code);
          }
          dd.pair_base = total_pairs;
          dd.cnt = cnt;
          dd.pad = 0;

          int32_t* ptok = cur_toks();
          float* pws = cur_ws();
          int32_t* pp2e = cur_p2e();
          for (int i = 0; i < cnt; ++i) {
            ptok[total_pairs + i] = vec[static_cast<size_t>(base_i + i)].tok;
            pws[total_pairs + i] = vec[static_cast<size_t>(base_i + i)].w;
            pp2e[total_pairs + i] = n_desc;
          }
          int off = 0;
          while (off < cnt) {
            const int rem = cnt - off;
            const int bn_idx = (rem >= 96) ? 2 : (rem >= 33 ? 1 : 0);
            const int bn_step = (bn_idx == 2) ? 128 : (bn_idx == 1 ? 64 : 32);
            const int gu_l = (dd.gu_code == 2) ? (12 + bn_idx)
                           : (dd.gu_code == 3) ? (17 + bn_idx)
                           : (dd.gu_code == 4) ? (22 + bn_idx)
                           : (dd.gu_code == 5) ? (27 + bn_idx)
                                               : ((dd.gu_code ? 3 : 0) + bn_idx);
            cur_tile(gu_l)[nt[gu_l]++] = {n_desc, off};
            off += bn_step;
          }
          off = 0;
          while (off < cnt) {
            const int rem = cnt - off;
            const int bn_idx = (rem >= 33) ? 1 : 0;
            const int dn_l = (dd.dn_code == 2) ? (15 + bn_idx)
                           : (dd.dn_code == 3) ? (20 + bn_idx)
                           : (dd.dn_code == 4) ? (25 + bn_idx)
                           : (dd.dn_code == 5) ? (30 + bn_idx)
                                               : (6 + (dd.dn_code ? 3 : 0) + bn_idx);
            cur_tile(dn_l)[nt[dn_l]++] = {n_desc, off};
            off += bn_idx ? 64 : 32;
          }
          total_pairs += cnt;
          ++n_desc;
        }
      }
      enqueue_tc_wave(false);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.gpu_exp_ms += ms_since(tp); tp = now(); }

      // B. Cold RAM experts: light-cnt experts run on Zen 3 2x/4x ASM concurrently with GPU TC ge + PCIe DMAs,
      //    heavy-cnt experts stream directly from pinned RAM arena over PCIe Gen4 (25.1 GB/s) into TC kernels!
      if (!cold_exps.empty()) {
        std::sort(cold_exps.begin(), cold_exps.end(), [&](int a, int b) {
          return exp_routes[static_cast<size_t>(a)].size() > exp_routes[static_cast<size_t>(b)].size();
        });
        size_t n_pcie = cold_exps.size();
        if (cfg_.all_cpu_experts) {
          n_pcie = 0;
        } else {
          // FreeToken Roofline-measured budget: keep CPU work <= TC ge + first DMAs!
          const double gpu_budget_us = static_cast<double>(total_gpu_hits) * 0.28 +
                                       (experts_pinned_ ? (static_cast<double>(lw.host_exp[cold_exps[0]].blob_bytes) / std::max(1.0, hw_pcie_gbps_ * 1e3)) : 0.0);
          double cpu_est_us = 0.0;
          while (n_pcie > 0) {
            const int e = cold_exps[n_pcie - 1];
            const size_t cnt = exp_routes[static_cast<size_t>(e)].size();
            const HostExpert& he = lw.host_exp[e];
            const bool q2 = use_cold_q2_exp(e, he);
            const double exp_us = q2 ? (hw_cpu_q2_a_ + hw_cpu_q2_b_ * static_cast<double>(cnt))
                                     : (hw_cpu_fitq_a_ + hw_cpu_fitq_b_ * static_cast<double>(cnt));
            if (cnt >= 3 && (cpu_est_us + exp_us) > gpu_budget_us) break;
            cpu_est_us += exp_us;
            --n_pcie;
          }
        }

        auto stage_end = std::partition(cold_exps.begin(), cold_exps.begin() + n_pcie,
                                        [&](int e) { return gpu_supported(lw.host_exp[e]); });
        n_pcie = static_cast<size_t>(stage_end - cold_exps.begin());

        // Pre-kick first 2 heavy cold experts on stream_pcie_ BEFORE CPU starts (zero-copy pinned DMA!)
        const bool pf_stage_q2 = (cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && q2_pinned_;
        if ((pf_stage_q2 || experts_pinned_) && n_pcie > 0) {
          for (size_t pi = 0; pi < std::min<size_t>(2, n_pcie); ++pi) {
            const int e = cold_exps[pi];
            const int buf = static_cast<int>(pi & 1);
            const HostExpert& he = lw.host_exp[e];
            if (stage_slot_used_[buf]) {
              cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_gpu_stage_done_[buf], 0), "wait stage done pcie");
            }
            const void* src_b = pf_stage_q2 ? he.pinned_q2_blob : he.pinned_blob;
            const size_t nb = static_cast<size_t>(pf_stage_q2 ? he.q2_blob_bytes : he.blob_bytes);
            cuda_chk(cudaMemcpyAsync(d_stage_[buf], src_b, nb,
                                     cudaMemcpyHostToDevice, stream_pcie_), "H2D pinned prefill");
            cuda_chk(cudaEventRecord(ev_pcie_ready_[buf], stream_pcie_), "rec pcie ready");
          }
        }

        // Run CPU-assigned light cold experts concurrently with resident GPU TC wave + first PCIe DMAs!
        if (n_pcie < cold_exps.size()) {
          if (cpu_sum_inflight_) {
            cuda_chk(cudaEventSynchronize(ev_cpu_sum_sent_), "sync prefill cpu_sum");
            cpu_sum_inflight_ = false;
          }
          std::memset(h_cpu_moe_sum_, 0, static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float));
          std::vector<uint8_t> row_rot(static_cast<size_t>(R), 0);
          const uint32_t* gu_sig = lw.host_exp[0].gu_sign_in;
          std::vector<const int8_t*> x_ptrs;
          std::vector<float> x_scs;
          std::vector<int32_t> x_sums;
          std::vector<float*> gu_ptrs, dn_y_ptrs;
          std::vector<const int8_t*> dn_x_ptrs;

          for (size_t ci = n_pcie; ci < cold_exps.size(); ++ci) {
            const int e = cold_exps[ci];
            const HostExpert& he = lw.host_exp[e];
            const auto& vec = exp_routes[static_cast<size_t>(e)];
            const int cnt = static_cast<int>(vec.size());
            x_ptrs.resize(cnt); x_scs.resize(cnt); x_sums.resize(cnt);
            gu_ptrs.resize(cnt); dn_x_ptrs.resize(cnt); dn_y_ptrs.resize(cnt);
            for (int i = 0; i < cnt; ++i) {
              const int r = vec[static_cast<size_t>(i)].tok;
              if (!row_rot[static_cast<size_t>(r)]) {
                cpu::rot_in_a8(h_moe_in_ + static_cast<size_t>(r) * spec::kHiddenSize, gu_sig,
                               spec::kHiddenSize, 256, nullptr,
                               b_cpu_xi8.data() + static_cast<size_t>(r) * spec::kHiddenSize,
                               &b_cpu_xsc[static_cast<size_t>(r)], &b_cpu_xsum[static_cast<size_t>(r)]);
                row_rot[static_cast<size_t>(r)] = 1;
              }
              x_ptrs[i] = b_cpu_xi8.data() + static_cast<size_t>(r) * spec::kHiddenSize;
              x_scs[i] = b_cpu_xsc[static_cast<size_t>(r)];
              x_sums[i] = b_cpu_xsum[static_cast<size_t>(r)];
              gu_ptrs[i] = b_cpu_gu.data() + static_cast<size_t>(i) * 2 * spec::kExpertFfnSize;
            }
            const bool use_q2 = use_cold_q2_exp(e, he);
            if (use_q2) {
              cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, he.gu_q2_qs, he.gu_q2_sc,
                                            2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                            cnt, x_ptrs.data(), x_scs.data(), gu_ptrs.data());
            } else {
              cpu::packed_gemm_a8_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                             he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                             cnt, x_ptrs.data(), x_scs.data(), x_sums.data(), gu_ptrs.data());
            }
            for (int i = 0; i < cnt; ++i) {
              cpu::inv_rot_out(gu_ptrs[i], he.gu_out_signs, 2 * spec::kExpertFfnSize, 64);
              float* act = b_cpu_act.data() + static_cast<size_t>(i) * spec::kExpertFfnSize;
              gelu_mul_avx2(gu_ptrs[i], gu_ptrs[i] + spec::kExpertFfnSize, act, spec::kExpertFfnSize);
              int8_t* dqx = b_cpu_dni8.data() + static_cast<size_t>(i) * spec::kExpertFfnSize;
              cpu::rot_in_a8(act, he.dn_sign_in, spec::kExpertFfnSize, 64, nullptr,
                             dqx, &b_cpu_dnsc[static_cast<size_t>(i)], &b_cpu_dnsum[static_cast<size_t>(i)]);
              dn_x_ptrs[i] = dqx;
              dn_y_ptrs[i] = b_cpu_dn.data() + static_cast<size_t>(i) * spec::kHiddenSize;
            }
            if (use_q2) {
              cpu::q2_lm_gemm_a8_pre_rot_mt(*pool_, he.dn_q2_qs, he.dn_q2_sc,
                                            spec::kHiddenSize, spec::kExpertFfnSize,
                                            cnt, dn_x_ptrs.data(), b_cpu_dnsc.data(), dn_y_ptrs.data());
            } else {
              cpu::packed_gemm_a8_pre_rot_mt(*pool_, he.dn_code, he.dn_streams, he.dn_s_row,
                                             he.dn_unit, spec::kHiddenSize, spec::kExpertFfnSize,
                                             cnt, dn_x_ptrs.data(), b_cpu_dnsc.data(), b_cpu_dnsum.data(), dn_y_ptrs.data());
            }
            for (int i = 0; i < cnt; ++i) {
              cpu::inv_rot_out(dn_y_ptrs[i], he.dn_out_signs, spec::kHiddenSize, 128);
              const int r = vec[static_cast<size_t>(i)].tok;
              weighted_accum_avx2(h_cpu_moe_sum_ + static_cast<size_t>(r) * spec::kHiddenSize,
                                  dn_y_ptrs[i], vec[static_cast<size_t>(i)].w, spec::kHiddenSize);
            }
          }
          cuda_chk(cudaMemcpyAsync(d_moe_tmp_, h_cpu_moe_sum_,
                                   static_cast<size_t>(R) * spec::kHiddenSize * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_main_), "H2D prefill cpu_moe");
          cuda_chk(cudaEventRecord(ev_cpu_sum_sent_, stream_main_), "rec prefill cpu_sum");
          cpu_sum_inflight_ = true;
          ops::launch_vec_add(d_moe_sum_, d_moe_tmp_, R * spec::kHiddenSize, stream_main_);
          if (prof) { stats_.prof.cpu_exp_wall_ms += ms_since(tp); tp = now(); }
        }

        // Stream PCIe-assigned heavy cold experts via double-buffered d_stage_[0..1] into TC kernels!
        for (size_t pi = 0; pi < n_pcie; ++pi) {
          const int buf = static_cast<int>(pi & 1);
          const int e = cold_exps[pi];
          const HostExpert& he = lw.host_exp[e];
          const auto& vec = exp_routes[static_cast<size_t>(e)];
          const int cnt = static_cast<int>(vec.size());

          const uint32_t *d_gu_s = nullptr, *d_gu_os = nullptr, *d_dn_s = nullptr, *d_dn_os = nullptr, *d_dn_is = nullptr;
          const uint16_t *d_gu_sr = nullptr, *d_dn_sr = nullptr;

          if (pf_stage_q2 && he.pinned_q2_blob != nullptr) {
            cuda_chk(cudaStreamWaitEvent(stream_main_, ev_pcie_ready_[buf], 0), "wait pcie q2 ready");
          } else if (experts_pinned_ && he.pinned_blob != nullptr) {
            cuda_chk(cudaStreamWaitEvent(stream_main_, ev_pcie_ready_[buf], 0), "wait pcie ready");
            const uint8_t* base_h = he.pinned_blob;
            uint8_t* base_d = d_stage_[buf];
            auto ptr_d = [&](const void* hp) -> const void* {
              return hp ? static_cast<const void*>(base_d + (static_cast<const uint8_t*>(hp) - base_h)) : nullptr;
            };
            d_gu_s  = static_cast<const uint32_t*>(ptr_d(he.gu_streams));
            d_gu_sr = static_cast<const uint16_t*>(ptr_d(he.gu_s_row));
            d_gu_os = static_cast<const uint32_t*>(ptr_d(he.gu_out_signs));
            d_dn_s  = static_cast<const uint32_t*>(ptr_d(he.dn_streams));
            d_dn_sr = static_cast<const uint16_t*>(ptr_d(he.dn_s_row));
            d_dn_os = static_cast<const uint32_t*>(ptr_d(he.dn_out_signs));
            d_dn_is = static_cast<const uint32_t*>(ptr_d(he.dn_sign_in));
          } else {
            if (stage_slot_used_[buf]) {
              cuda_chk(cudaEventSynchronize(ev_gpu_stage_done_[buf]), "sync stage slot");
            }
            struct CopyJob { uint8_t* dst; const void* src; size_t nb; };
            CopyJob jobs[7];
            int nj = 0;
            uint64_t loff = 0;
            bool fits = true;
            auto pack = [&](const void* src, uint64_t nb) -> void* {
              if (nb > stage_cap_bytes_ - loff) {
                fits = false;
                return nullptr;
              }
              if (nb == 0 || !src) return nullptr;
              jobs[nj++] = {h_stage_[buf] + loff, src, static_cast<size_t>(nb)};
              void* dptr = d_stage_[buf] + loff;
              loff += align64(nb);
              return dptr;
            };
            d_gu_s  = static_cast<const uint32_t*>(pack(he.gu_streams, he.gu_stream_bytes));
            d_gu_sr = static_cast<const uint16_t*>(pack(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t)));
            d_gu_os = static_cast<const uint32_t*>(pack(he.gu_out_signs, he.gu_out_sign_bytes));
            d_dn_s  = static_cast<const uint32_t*>(pack(he.dn_streams, he.dn_stream_bytes));
            d_dn_sr = static_cast<const uint16_t*>(pack(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t)));
            d_dn_os = static_cast<const uint32_t*>(pack(he.dn_out_signs, he.dn_out_sign_bytes));
            d_dn_is = static_cast<const uint32_t*>(pack(he.dn_sign_in, he.dn_in_sign_bytes));
            if (!fits) {
              if (err) *err = "expert exceeds staging capacity";
              return false;
            }
            struct PackCtx { CopyJob* jobs; int nj; };
            PackCtx pctx{jobs, nj};
            pool_->parallel_for([](void* c, int tid, int nth) {
              const auto& pc = *static_cast<const PackCtx*>(c);
              for (int j = 0; j < pc.nj; ++j) {
                const auto& jb = pc.jobs[j];
                if (jb.nb >= 65536) {
                  const size_t b0 = (jb.nb * static_cast<size_t>(tid) / static_cast<size_t>(nth)) & ~63ULL;
                  const size_t b1 = (tid + 1 == nth)
                                        ? jb.nb
                                        : ((jb.nb * static_cast<size_t>(tid + 1) / static_cast<size_t>(nth)) & ~63ULL);
                  if (b1 > b0) std::memcpy(jb.dst + b0, static_cast<const uint8_t*>(jb.src) + b0, b1 - b0);
                } else if (tid == 0) {
                  std::memcpy(jb.dst, jb.src, jb.nb);
                }
              }
            }, &pctx);
            cuda_chk(cudaMemcpyAsync(d_stage_[buf], h_stage_[buf], static_cast<size_t>(loff),
                                     cudaMemcpyHostToDevice, stream_pcie_), "H2D stage exp");
            cuda_chk(cudaEventRecord(ev_pcie_ready_[buf], stream_pcie_), "rec pcie ready");
            cuda_chk(cudaStreamWaitEvent(stream_main_, ev_pcie_ready_[buf], 0), "wait pcie ready");
          }

          if (stage_tok_slot_ >= kStageTokRing) {
            cuda_chk(cudaEventSynchronize(ev_gpu_stage_done_[0]), "sync tok ring 0");
            cuda_chk(cudaEventSynchronize(ev_gpu_stage_done_[1]), "sync tok ring 1");
            stage_tok_slot_ = 0;
          }
          const int ts = stage_tok_slot_++;
          int32_t* h_st = h_staged_toks_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
          float* h_sw = h_staged_ws_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
          int32_t* d_st = d_staged_toks_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
          float* d_sw = d_staged_ws_ + static_cast<size_t>(ts) * spec::kMaxPrefillChunk;
          for (int i = 0; i < cnt; ++i) {
            h_st[i] = vec[static_cast<size_t>(i)].tok;
            h_sw[i] = vec[static_cast<size_t>(i)].w;
          }
          cuda_chk(cudaMemcpyAsync(d_st, h_st, cnt * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_main_), "H2D stoks");
          cuda_chk(cudaMemcpyAsync(d_sw, h_sw, cnt * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_main_), "H2D sws");
          if (pf_stage_q2 && he.pinned_q2_blob != nullptr) {
            uint8_t* bd = d_stage_[buf];
            const uint8_t* d_gu_os_p = bd + align64(ColdQ2Sidecar::kGuQsBytes) + align64(ColdQ2Sidecar::kGuScBytes);
            const uint8_t* d_dn_qs_p = d_gu_os_p + align64(he.gu_out_sign_bytes);
            const uint8_t* d_dn_sc_p = d_dn_qs_p + align64(ColdQ2Sidecar::kDnQsBytes);
            const uint8_t* d_dn_os_p = d_dn_sc_p + align64(ColdQ2Sidecar::kDnScBytes);
            const uint8_t* d_dn_is_p = d_dn_os_p + align64(he.dn_out_sign_bytes);
            gpu::launch_staged_q2_expert_batch_a8(
                bd,
                reinterpret_cast<const uint16_t*>(bd + align64(ColdQ2Sidecar::kGuQsBytes)),
                reinterpret_cast<const uint32_t*>(d_gu_os_p),
                d_dn_qs_p,
                reinterpret_cast<const uint16_t*>(d_dn_sc_p),
                reinterpret_cast<const uint32_t*>(d_dn_os_p),
                reinterpret_cast<const uint32_t*>(d_dn_is_p),
                d_st, d_sw, cnt, d_x_i8_, d_x_sc_,
                d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
                d_moe_each_, d_moe_sum_, stream_main_);
          } else {
            gpu::launch_staged_expert_batch_a8(
                he.gu_code, d_gu_s, d_gu_sr, d_gu_os, he.gu_unit,
                he.dn_code, d_dn_s, d_dn_sr, d_dn_os, d_dn_is, he.dn_unit,
                d_st, d_sw, cnt,
                d_x_i8_, d_x_sc_, d_x_sum_,
                d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
                d_moe_each_, d_moe_sum_, stream_main_);
          }
          cuda_chk(cudaEventRecord(ev_gpu_stage_done_[buf], stream_main_), "rec gpu stage done");
          stage_slot_used_[buf] = true;

          // Software-pipeline DMA for expert (pi + 2) directly into this double-buffer slot!
          if ((pf_stage_q2 || experts_pinned_) && (pi + 2) < n_pcie) {
            const HostExpert& nhe = lw.host_exp[cold_exps[pi + 2]];
            cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_gpu_stage_done_[buf], 0), "wait stage done pcie");
            const void* src_b = pf_stage_q2 ? nhe.pinned_q2_blob : nhe.pinned_blob;
            const size_t nb = static_cast<size_t>(pf_stage_q2 ? nhe.q2_blob_bytes : nhe.blob_bytes);
            cuda_chk(cudaMemcpyAsync(d_stage_[buf], src_b, nb,
                                     cudaMemcpyHostToDevice, stream_pcie_), "H2D pinned prefill next");
            cuda_chk(cudaEventRecord(ev_pcie_ready_[buf], stream_pcie_), "rec pcie ready next");
          }
        }
        if (prof && n_pcie > 0) { cudaStreamSynchronize(stream_main_); stats_.prof.cpu_exp_wait_ms += ms_since(tp); }
      }
    }

    // 2.7 Fused combine + mlp inv_rot(128) + scalar + NEXT layer norm+rot_in_a8(256) for all R rows!
    if (prof) { tp = now(); }
    const float* next_norm = (l + 1 < spec::kNumLayers) ? layers_[static_cast<size_t>(l + 1)].d_attn_norm : nullptr;
    const uint32_t* next_sign_in = (l + 1 < spec::kNumLayers) ? layers_[static_cast<size_t>(l + 1)].d_q_sign_in : nullptr;
    ops::launch_ffn_combine_next_fused(
        d_x_, d_mlp_out_, lw.mlp_down.out_signs,
        nullptr, 0, d_moe_sum_, true,
        lw.d_ffn_post_norm_1, lw.d_ffn_post_norm_2, lw.d_ffn_post_norm,
        lw.layer_scalar, R, spec::kHiddenSize, spec::kRmsNormEps,
        next_norm, next_sign_in, d_x_i8_, d_x_sc_, d_x_sum_, nullptr, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.combine_ms += ms_since(tp); }

    // Optional DFlash target feature tap (captures 0-based layer OUTPUT immediately after residual + layer_scalar)
    if (!dflash_tap_layers_.empty()) {
      const int slot = dflash_layer_to_slot_[l];
      if (slot >= 0) {
        const int n_taps = static_cast<int>(dflash_tap_layers_.size());
        if (!in_prefill_ && is_verify && d_dflash_tap_) {
          dflash::launch_tap_pack(d_x_, R, spec::kHiddenSize, slot, n_taps, d_dflash_tap_, stream_main_);
        } else if (dflash_prefill_cb_ && h_dflash_tap_) {
          cuda_chk(cudaMemcpy2DAsync(
              h_dflash_tap_ + static_cast<size_t>(slot) * spec::kHiddenSize,
              static_cast<size_t>(n_taps) * spec::kHiddenSize * sizeof(float),
              d_x_, static_cast<size_t>(spec::kHiddenSize) * sizeof(float),
              static_cast<size_t>(spec::kHiddenSize) * sizeof(float),
              static_cast<size_t>(R), cudaMemcpyDeviceToHost, stream_main_), "D2H dflash tap");
        }
      }
    }

    // Smooth 4-slot trickle LRFU warmup across all 30 layers
    if (!cfg_.all_cpu_experts && !cold_exps.empty()) {
      if (is_verify) {
        int promoted = 0;
        for (int e : cold_exps) {
          if (exp_routes[static_cast<size_t>(e)].size() >= 2) {
            maybe_promote_expert(l, e, nullptr, 0, 1);
            if (++promoted >= 3) break;
          }
        }
        if (promoted < 2) {
          for (int e : cold_exps) {
            if (lw.exp_miss_streak[e] >= 2) {
              maybe_promote_expert(l, e, nullptr, 0, 2);
              if (++promoted >= 2) break;
            }
          }
        }
        poll_async_promote(n_dec_pcie == 0, l);
      } else if (n_logits_tail > 0) {
        poll_async_promote(true, l);
        for (size_t ci = 0; ci < std::min<size_t>(2, cold_exps.size()); ++ci) {
          const int e = cold_exps[ci];
          if (exp_routes[static_cast<size_t>(e)].size() >= 3) {
            lw.exp_miss_streak[e] = std::max(lw.exp_miss_streak[e], 2);
            maybe_promote_expert(l, e, nullptr, 0, 2);
          }
        }
      }
    }
  }
  if ((in_prefill_ || !is_verify) && !dflash_tap_layers_.empty() && dflash_prefill_cb_ && h_dflash_tap_) {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync dflash prefill tap");
    dflash_prefill_cb_(h_dflash_tap_, R, pos0);
  }
  global_step_ += static_cast<uint64_t>(R);

  // 3. Final norm (saving d_norm_ = d_tap_rows() for MTP!) + batched LM head argmax for last `n_logits_tail` rows
  if (n_logits_tail > 0) {
    auto tlm = now();
    const int tail_off = R - n_logits_tail;
    gpu::launch_rms_norm_rot_in_a8(
        d_x_ + static_cast<size_t>(tail_off) * spec::kHiddenSize,
        d_final_norm_, d_lm_sign_in_,
        n_logits_tail, spec::kHiddenSize, 256, spec::kRmsNormEps,
        d_x_i8_, d_x_sc_, d_x_sum_, d_norm_, stream_main_);
    if (h_batch_logits_out != nullptr) {
      // Reuse d_qkv_raw_ (18-36 MiB in Union Arena A, free after layer 29) -> 0 extra VRAM!
      float* d_logits = d_qkv_raw_;
      if (lm_head_.is_q4()) {
        ops::launch_q4_lm_head_batch_logits(
            lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
      } else {
        ops::launch_plain8_lm_head_batch_logits(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap, d_logits, stream_main_);
      }
      if (!skip_logits_d2h) {
        cuda_chk(cudaMemcpyAsync(h_batch_logits_out, d_logits,
                                 static_cast<size_t>(n_logits_tail) * lm_head_.M * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_main_), "D2H batch logits");
        cuda_chk(cudaStreamSynchronize(stream_main_), "sync batch logits");
        if (prof) { stats_.prof.lm_head_ms += ms_since(tlm); }
        cpu_sum_inflight_ = false;
        stage_slot_used_[0] = stage_slot_used_[1] = false;
        stage_tok_slot_ = 0;
      }
    } else if (next_tokens_out == nullptr && max_logits_out == nullptr) {
      // Phase 17: Final norm & rot_in_a8 are ready in d_x_i8_/d_norm_ for sample_last_logits(); skip redundant argmax!
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync batch norm");
      cpu_sum_inflight_ = false;
      stage_slot_used_[0] = stage_slot_used_[1] = false;
      stage_tok_slot_ = 0;
    } else {
      if (lm_head_.is_q4()) {
        ops::launch_q4_lm_head_batch_argmax(
            lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap,
            d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      } else {
        ops::launch_plain8_lm_head_batch_argmax(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap,
            d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      }
      cuda_chk(cudaMemcpyAsync(h_next_tok_, d_lm_out_idx_, n_logits_tail * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H batch tok");
      cuda_chk(cudaMemcpyAsync(h_max_logit_, d_lm_out_val_, n_logits_tail * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H batch logit");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync batch");
      if (prof) { stats_.prof.lm_head_ms += ms_since(tlm); }
      cpu_sum_inflight_ = false;
      stage_slot_used_[0] = stage_slot_used_[1] = false;
      stage_tok_slot_ = 0;
      if (next_tokens_out) {
        for (int i = 0; i < n_logits_tail; ++i) next_tokens_out[i] = lm_to_vocab(h_next_tok_[i]);
      }
      if (max_logits_out) {
        for (int i = 0; i < n_logits_tail; ++i) max_logits_out[i] = h_max_logit_[i];
      }
    }
  } else {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync prefill chunk");
    cpu_sum_inflight_ = false;
    stage_slot_used_[0] = stage_slot_used_[1] = false;
    stage_tok_slot_ = 0;
  }

  stats_.prof.tokens += R;
  cur_pos_ = pos0 + R;
  return true;
}

bool Gemma4Engine::encode_image_file(const std::string& path, std::vector<float>& out_emb,
                                     int& out_n_tokens, int& out_proc_w, int& out_proc_h,
                                     double& out_ms, std::string* err) const {
  if (cfg_.exact_f32 || cfg_.kv_fp16) {
    if (err) *err = "Vision is incompatible with --exact or --kv-fp16";
    return false;
  }
  vision::VisionResult vr;
  if (!vision::encode_image_file(ff_, path, vr, err)) return false;
  out_n_tokens = vr.n_soft_tokens;
  out_proc_w = vr.proc_w;
  out_proc_h = vr.proc_h;
  out_ms = vr.encode_ms;
  out_emb = std::move(vr.emb_2816);
  return true;
}

bool Gemma4Engine::encode_image_bytes(const uint8_t* data, size_t len, std::vector<float>& out_emb,
                                      int& out_n_tokens, int& out_proc_w, int& out_proc_h,
                                      double& out_ms, std::string* err) const {
  if (cfg_.exact_f32 || cfg_.kv_fp16) {
    if (err) *err = "Vision is incompatible with --exact or --kv-fp16";
    return false;
  }
  vision::VisionResult vr;
  if (!vision::encode_image_bytes(ff_, data, len, vr, err)) return false;
  out_n_tokens = vr.n_soft_tokens;
  out_proc_w = vr.proc_w;
  out_proc_h = vr.proc_h;
  out_ms = vr.encode_ms;
  out_emb = std::move(vr.emb_2816);
  return true;
}

namespace {
struct PrefillGuard {
  bool& flag;
  bool previous;
  explicit PrefillGuard(bool& f) : flag(f), previous(f) { flag = true; }
  ~PrefillGuard() { flag = previous; }
};
}  // namespace

bool Gemma4Engine::prefill_multimodal(const int32_t* tokens, int n_tokens, int pos0,
                                      const std::vector<ImageSpan>& images,
                                      int32_t* next_token_out, float* max_logit_out,
                                      std::string* err) {
  if (images.empty()) {
    return prefill_tokens(tokens, n_tokens, pos0, next_token_out, max_logit_out, err);
  }
  PrefillGuard prefill_guard{in_prefill_};
  if (cfg_.exact_f32 || cfg_.kv_fp16) {
    if (err) *err = "Vision is incompatible with --exact or --kv-fp16";
    return false;
  }
  if (n_tokens <= 0 || pos0 < 0 || n_tokens > cfg_.max_ctx - pos0 || images.size() > vision::kMaxImages) {
    if (err) *err = "prefill_multimodal: invalid length or exceeds max_ctx";
    return false;
  }
  const float emb_scale = std::sqrt(static_cast<float>(spec::kHiddenSize));
  int previous_end = 0;
  for (const auto& img : images) {
    if (!img.emb_2816 || img.start_idx < previous_end || img.n_tokens <= 0 ||
        img.n_tokens > spec::kMaxPrefillChunk || img.start_idx > n_tokens - img.n_tokens) {
      if (err) *err = "invalid, overlapping or oversized image span";
      return false;
    }
    previous_end = img.start_idx + img.n_tokens;
  }
  int off = 0;
  std::vector<float> chunk_emb;
  while (off < n_tokens) {
    int chunk = std::min(spec::kMaxPrefillChunk, n_tokens - off);
    int b_start = 0, b_end = 0;
    // Keep any image span completely inside one chunk so bidirectional attention covers all soft tokens!
    for (const auto& img : images) {
      const int is0 = img.start_idx;
      const int is1 = img.start_idx + img.n_tokens;
      if (is0 >= off && is0 < off + chunk) {
        if (b_end > b_start || is1 > off + chunk) {
          chunk = is0 - off;
          break;
        }
        b_start = pos0 + is0;
        b_end = pos0 + is1;
      }
    }
    chunk_emb.resize(static_cast<size_t>(chunk) * emb_dim_);
    for (int r = 0; r < chunk; ++r) {
      const int gi = off + r;
      float* dst = chunk_emb.data() + static_cast<size_t>(r) * emb_dim_;
      bool replaced = false;
      for (const auto& img : images) {
        if (gi >= img.start_idx && gi < img.start_idx + img.n_tokens) {
          std::memcpy(dst, img.emb_2816 + static_cast<size_t>(gi - img.start_idx) * emb_dim_,
                      static_cast<size_t>(emb_dim_) * sizeof(float));
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        int8row_lookup_f32_ref(emb_u8_, emb_scale_, tokens[gi], emb_dim_, dst);
        for (int d = 0; d < emb_dim_; ++d) dst[d] *= emb_scale;
      }
    }
    const bool is_last = (off + chunk == n_tokens);
    if (!step_batch(tokens + off, chunk, pos0 + off, is_last ? 1 : 0,
                    is_last ? next_token_out : nullptr,
                    is_last ? max_logit_out : nullptr, err,
                    nullptr, chunk_emb.data(), b_start, b_end)) {
      return false;
    }
    off += chunk;
  }
  return true;
}

bool Gemma4Engine::step_batch_logits(const int32_t* tokens, int R, int pos0,
                                     float* h_logits_out, std::string* err) {
  if (R <= 0 || R > spec::kMaxVerifyRows) {
    if (err) *err = "step_batch_logits R out of range (1..16)";
    return false;
  }
  if (!h_logits_out) {
    if (err) *err = "step_batch_logits null h_logits_out";
    return false;
  }
  return step_batch(tokens, R, pos0, R, nullptr, nullptr, err, h_logits_out);
}

bool Gemma4Engine::step_batch_verify_stochastic(const int32_t* tokens, int R, int pos0,
                                                const int32_t* drafts, const SparseDist* q_dists,
                                                const SamplingParams& sp, uint64_t& rng_state,
                                                const std::vector<int32_t>& history_before_drafts,
                                                StochasticVerifyResult& out_vr,
                                                std::string* err) {
  if (R <= 0 || R > spec::kMaxVerifyRows) {
    if (err) *err = "step_batch_verify_stochastic R out of range (1..16)";
    return false;
  }
  const int n_dft = R - 1;
  const int V = lm_head_.M;

  auto verify_cpu_fallback = [&]() {
    if (lm_short_to_vocab_.empty()) {
      out_vr = verify_stochastic_drafts(h_batch_logits_, V, n_dft, drafts, q_dists, sp, rng_state,
                                        history_before_drafts);
      return;
    }
    out_vr = StochasticVerifyResult{};
    std::vector<int32_t> hist_local;
    hist_local.reserve(history_before_drafts.size() + static_cast<size_t>(n_dft));
    for (int32_t tid : history_before_drafts) {
      const int32_t lid = vocab_to_lm(tid);
      if (lid >= 0 && lid < V) hist_local.push_back(lid);
    }
    SparseDist p_dist;
    for (int i = 0; i < n_dft; ++i) {
      build_sparse_dist(h_batch_logits_ + static_cast<size_t>(i) * V, V, sp,
                        hist_local.data(), hist_local.size(), p_dist);
      remap_dist_to_vocab(p_dist);
      const int32_t x = drafts[i];
      const double px = static_cast<double>(p_dist.prob_of(x));
      const double qx = static_cast<double>(q_dists[i].prob_of(x));
      const double accept_p = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
      if (splitmix64_uniform01(rng_state) < accept_p) {
        ++out_vr.accepted;
        const int32_t lid = vocab_to_lm(x);
        if (lid >= 0 && lid < V) hist_local.push_back(lid);
      } else {
        out_vr.next_token = sample_residual(p_dist, q_dists[i], rng_state);
        return;
      }
    }
    build_sparse_dist(h_batch_logits_ + static_cast<size_t>(n_dft) * V, V, sp,
                      hist_local.data(), hist_local.size(), p_dist);
    remap_dist_to_vocab(p_dist);
    out_vr.next_token = sample_from_dist(p_dist, rng_state);
  };

  // Fallback when greedy, frequency_penalty active, missing pinned buffers, or exact_f32.
  if (sp.temperature <= 0.0f || sp.frequency_penalty != 0.0f || !h_verify_pkts_ || !h_verify_rep_ || cfg_.exact_f32 || cfg_.kv_fp16) {
    if (!step_batch(tokens, R, pos0, R, nullptr, nullptr, err, h_batch_logits_)) return false;
    verify_cpu_fallback();
    return true;
  }

  // Build deduplicated repeat/presence-penalty ID lists for every row r = 0..R-1 (history tail + drafts[0..r-1]).
  std::vector<int32_t> hist_tail;
  if (sp.has_penalties() && !history_before_drafts.empty()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t start = (history_before_drafts.size() > keep_n) ? (history_before_drafts.size() - keep_n) : 0;
    hist_tail.assign(history_before_drafts.begin() + static_cast<ptrdiff_t>(start), history_before_drafts.end());
  }
  hist_tail.reserve(hist_tail.size() + static_cast<size_t>(n_dft));
  int n_rep[spec::kMaxVerifyRows] = {};
  bool rep_ok = true;
  std::vector<int32_t> uniq;
  if (sp.has_penalties()) {
    for (int r = 0; r < R; ++r) {
      const size_t start = (hist_tail.size() > static_cast<size_t>(sp.repeat_last_n))
                               ? (hist_tail.size() - static_cast<size_t>(sp.repeat_last_n))
                               : 0;
      uniq.clear();
      uniq.reserve(hist_tail.size() - start);
      for (size_t i = start; i < hist_tail.size(); ++i) {
        const int32_t lid = vocab_to_lm(hist_tail[i]);
        if (lid >= 0 && lid < V) uniq.push_back(lid);
      }
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      if (uniq.size() > 256) { rep_ok = false; break; }
      n_rep[r] = static_cast<int>(uniq.size());
      if (!uniq.empty()) {
        std::memcpy(h_verify_rep_ + static_cast<size_t>(r) * 256, uniq.data(), uniq.size() * sizeof(int32_t));
      }
      if (r < n_dft) hist_tail.push_back(drafts[r]);
    }
  }
  if (!rep_ok) {
    if (!step_batch(tokens, R, pos0, R, nullptr, nullptr, err, h_batch_logits_)) return false;
    verify_cpu_fallback();
    return true;
  }

  // Forward R tokens leaving logits[R, V] on GPU inside Union Arena A (27.5 MiB; R<=16 uses <=16.15 MiB).
  if (!step_batch(tokens, R, pos0, R, nullptr, nullptr, err, h_batch_logits_, nullptr, 0, 0, true)) {
    return false;
  }

  float* d_logits = d_qkv_raw_;
  auto* d_pkts = reinterpret_cast<mtp::StochCandPacket*>(d_logits + static_cast<size_t>(R) * V);
  auto* d_reps = reinterpret_cast<int32_t*>(d_pkts + R);
  auto* d_n_rep = d_reps + static_cast<size_t>(R) * 256;
  auto* h_pkts = static_cast<mtp::StochCandPacket*>(h_verify_pkts_);

  if (sp.has_penalties()) {
    std::memcpy(h_verify_rep_ + static_cast<size_t>(R) * 256, n_rep, static_cast<size_t>(R) * sizeof(int32_t));
    cuda_chk(cudaMemcpyAsync(d_reps, h_verify_rep_,
                             (static_cast<size_t>(R) * 256 + static_cast<size_t>(R)) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream_main_), "H2D verify reps");
    mtp::launch_apply_repeat_penalty_batch(d_logits, V, R, d_reps, d_n_rep,
                                           sp.repeat_penalty, stream_main_, sp.presence_penalty);
  }
  mtp::launch_logits_compact_cutoff_batch(d_logits, V, R, sp.temperature,
                                          d_lm_blk_val_, ops::kLmArgmaxMaxBlocks,
                                          d_lm_out_val_, d_pkts, stream_main_, sp.min_p);
  cuda_chk(cudaMemcpyAsync(h_pkts, d_pkts, static_cast<size_t>(R) * sizeof(mtp::StochCandPacket),
                           cudaMemcpyDeviceToHost, stream_main_), "D2H verify pkts");
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync verify pkts");
  cpu_sum_inflight_ = false;
  stage_slot_used_[0] = stage_slot_used_[1] = false;
  stage_tok_slot_ = 0;

  // Lazy row-by-row exact Leviathan rejection sampling (with per-row overflow D2H fallback).
  out_vr = StochasticVerifyResult{};
  SparseDist p_dist;
  auto build_row_dist = [&](int r) {
    if (h_pkts[r].count <= mtp::kStochMaxCand) {
      build_sparse_dist_from_cands(h_pkts[r].vals, h_pkts[r].ids, h_pkts[r].count, sp, p_dist);
    } else {
      float* h_row = h_batch_logits_ + static_cast<size_t>(r) * V;
      cuda_chk(cudaMemcpyAsync(h_row, d_logits + static_cast<size_t>(r) * V,
                               static_cast<size_t>(V) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H verify row fallback");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync verify row fallback");
      build_sparse_dist(h_row, V, sp, nullptr, 0, p_dist);
    }
    remap_dist_to_vocab(p_dist);
  };
  for (int i = 0; i < n_dft; ++i) {
    build_row_dist(i);
    const int32_t x = drafts[i];
    const double px = static_cast<double>(p_dist.prob_of(x));
    const double qx = static_cast<double>(q_dists[i].prob_of(x));
    const double accept_p = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
    if (splitmix64_uniform01(rng_state) < accept_p) {
      ++out_vr.accepted;
    } else {
      out_vr.next_token = sample_residual(p_dist, q_dists[i], rng_state);
      return true;
    }
  }
  build_row_dist(n_dft);
  out_vr.next_token = sample_from_dist(p_dist, rng_state);
  return true;
}

void Gemma4Engine::compact_kv_tree(int pos0, const int32_t* path, int n_acc) {
  if (n_acc <= 0 || !d_tree_path_ || !h_tree_path_) return;
  std::memcpy(h_tree_path_, path, static_cast<size_t>(n_acc + 1) * sizeof(int32_t));
  cuda_chk(cudaMemcpyAsync(d_tree_path_, h_tree_path_, static_cast<size_t>(n_acc + 1) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream_main_), "H2D tree path");
  const bool use_tq = cfg_.kv_tq && !cfg_.kv_fp16;
  for (int l = 0; l < spec::kNumLayers; ++l) {
    LayerWeights& lw = layers_[static_cast<size_t>(l)];
    if (cfg_.kv_fp16) {
      ops::launch_kv_compact_tree_fp16(
          lw.d_k_cache, lw.d_v_cache,
          lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.is_global, d_tree_path_, n_acc, stream_main_);
    } else if (use_tq) {
      tq::launch_kv_compact_tree_tq4(
          lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc,
          lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.is_global, d_tree_path_, n_acc, stream_main_);
    } else {
      ops::launch_kv_compact_tree_i8(
          lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc,
          lw.n_kv, lw.hd, pos0, lw.kv_cap, lw.is_global, d_tree_path_, n_acc, stream_main_);
    }
  }
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync compact kv tree");
  cur_pos_ = pos0 + n_acc + 1;
}

bool Gemma4Engine::step_tree_greedy(const SpecTree& tree, int pos0,
                                    std::vector<int32_t>& accepted_tokens_out,
                                    int32_t& bonus_token_out, int& tap_row_out,
                                    std::string* err) {
  accepted_tokens_out.clear();
  bonus_token_out = 0;
  tap_row_out = 0;
  const int R = tree.n_nodes;
  if (R <= 0 || R > spec::kMaxVerifyRows) {
    if (err) *err = "step_tree_greedy: invalid tree.n_nodes";
    return false;
  }
  if (R == 1) {
    int32_t nt = 0;
    if (!step_token(tree.tokens[0], pos0, true, &nt, nullptr, err)) return false;
    bonus_token_out = nt;
    tap_row_out = 0;
    return true;
  }
  if (!d_tree_pos_ || !d_tree_mask_ || !h_tree_pos_ || !h_tree_mask_) {
    if (err) *err = "step_tree_greedy: tree buffers not allocated";
    return false;
  }

  for (int r = 0; r < R; ++r) {
    h_tree_pos_[r] = pos0 + tree.depth[r];
    h_tree_mask_[r] = tree.mask[r];
  }
  cuda_chk(cudaMemcpyAsync(d_tree_pos_, h_tree_pos_, static_cast<size_t>(R) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream_main_), "H2D tree pos");
  cuda_chk(cudaMemcpyAsync(d_tree_mask_, h_tree_mask_, static_cast<size_t>(R) * sizeof(uint16_t),
                           cudaMemcpyHostToDevice, stream_main_), "H2D tree mask");

  struct TreeGuard {
    const int32_t*& pos;
    const uint16_t*& mask;
    int& r;
    ~TreeGuard() { pos = nullptr; mask = nullptr; r = 0; }
  } guard{active_tree_pos_, active_tree_mask_, active_tree_R_};
  active_tree_pos_ = d_tree_pos_;
  active_tree_mask_ = d_tree_mask_;
  active_tree_R_ = R;

  int32_t verify_pred[spec::kMaxVerifyRows] = {};
  if (!step_batch(tree.tokens, R, pos0, R, verify_pred, nullptr, err)) {
    return false;
  }

  int32_t path[spec::kMaxVerifyRows] = {};
  int u = 0;
  int n_acc = 0;
  path[0] = 0;
  while (true) {
    const int32_t pred = verify_pred[u];
    int match_child = -1;
    for (int c = u + 1; c < R; ++c) {
      if (tree.parent[c] == u && tree.tokens[c] == pred) {
        match_child = c;
        break;
      }
    }
    if (match_child < 0) {
      bonus_token_out = pred;
      break;
    }
    accepted_tokens_out.push_back(pred);
    path[++n_acc] = match_child;
    u = match_child;
  }
  tap_row_out = u;
  if (n_acc > 0) {
    compact_kv_tree(pos0, path, n_acc);
  } else {
    cur_pos_ = pos0 + 1;
  }
  return true;
}

bool Gemma4Engine::step_tree_stochastic(const SpecTree& tree, const std::vector<SparseDist>& node_q_dists,
                                        int pos0, const SamplingParams& sp, uint64_t& rng_state,
                                        const std::vector<int32_t>& history_before_tree,
                                        std::vector<int32_t>& accepted_tokens_out,
                                        int32_t& bonus_token_out, int& tap_row_out,
                                        std::string* err) {
  accepted_tokens_out.clear();
  bonus_token_out = 0;
  tap_row_out = 0;
  const int R = tree.n_nodes;
  if (R <= 0 || R > spec::kMaxVerifyRows) {
    if (err) *err = "step_tree_stochastic: invalid tree.n_nodes";
    return false;
  }
  if (static_cast<int>(node_q_dists.size()) < R) {
    if (err) *err = "step_tree_stochastic: node_q_dists size mismatch";
    return false;
  }
  if (!sp.is_stochastic()) {
    return step_tree_greedy(tree, pos0, accepted_tokens_out, bonus_token_out, tap_row_out, err);
  }
  if (R == 1) {
    int32_t nt = 0;
    if (!step_token(tree.tokens[0], pos0, true, &nt, nullptr, err, &sp, &rng_state, &history_before_tree)) {
      return false;
    }
    bonus_token_out = nt;
    tap_row_out = 0;
    return true;
  }
  if (!d_tree_pos_ || !d_tree_mask_ || !h_tree_pos_ || !h_tree_mask_ || !h_verify_pkts_ || !h_verify_rep_) {
    if (err) *err = "step_tree_stochastic: tree/verify buffers not allocated";
    return false;
  }

  const int V = lm_head_.M;
  // Build deduplicated repeat/presence-penalty IDs per tree node using its exact ancestor path!
  int n_rep[spec::kMaxVerifyRows] = {};
  bool rep_ok = (sp.temperature > 0.0f && sp.frequency_penalty == 0.0f);
  std::vector<int32_t> path_toks;
  std::vector<int32_t> uniq;
  if (rep_ok && sp.has_penalties()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    for (int r = 0; r < R; ++r) {
      path_toks.clear();
      // Collect ancestor draft tokens (excluding root which is already the last token of history_before_tree)
      int anc = r;
      while (anc > 0) {
        path_toks.push_back(tree.tokens[anc]);
        anc = tree.parent[anc];
      }
      std::reverse(path_toks.begin(), path_toks.end());
      uniq.clear();
      const size_t p_start = (path_toks.size() > keep_n) ? (path_toks.size() - keep_n) : 0;
      const size_t need_hist = (path_toks.size() < keep_n) ? (keep_n - path_toks.size()) : 0;
      const size_t h_start = (history_before_tree.size() > need_hist)
                                 ? (history_before_tree.size() - need_hist)
                                 : 0;
      for (size_t i = h_start; i < history_before_tree.size(); ++i) {
        const int32_t lid = vocab_to_lm(history_before_tree[i]);
        if (lid >= 0 && lid < V) uniq.push_back(lid);
      }
      for (size_t i = p_start; i < path_toks.size(); ++i) {
        const int32_t lid = vocab_to_lm(path_toks[i]);
        if (lid >= 0 && lid < V) uniq.push_back(lid);
      }
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
      if (uniq.size() > 256) { rep_ok = false; break; }
      n_rep[r] = static_cast<int>(uniq.size());
      if (!uniq.empty()) {
        std::memcpy(h_verify_rep_ + static_cast<size_t>(r) * 256, uniq.data(), uniq.size() * sizeof(int32_t));
      }
    }
  }

  for (int r = 0; r < R; ++r) {
    h_tree_pos_[r] = pos0 + tree.depth[r];
    h_tree_mask_[r] = tree.mask[r];
  }
  cuda_chk(cudaMemcpyAsync(d_tree_pos_, h_tree_pos_, static_cast<size_t>(R) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream_main_), "H2D tree stoch pos");
  cuda_chk(cudaMemcpyAsync(d_tree_mask_, h_tree_mask_, static_cast<size_t>(R) * sizeof(uint16_t),
                           cudaMemcpyHostToDevice, stream_main_), "H2D tree stoch mask");

  struct TreeGuard {
    const int32_t*& pos;
    const uint16_t*& mask;
    int& r;
    ~TreeGuard() { pos = nullptr; mask = nullptr; r = 0; }
  } guard{active_tree_pos_, active_tree_mask_, active_tree_R_};
  active_tree_pos_ = d_tree_pos_;
  active_tree_mask_ = d_tree_mask_;
  active_tree_R_ = R;

  if (!step_batch(tree.tokens, R, pos0, R, nullptr, nullptr, err, h_batch_logits_, nullptr, 0, 0, rep_ok)) {
    return false;
  }

  float* d_logits = d_qkv_raw_;
  auto* h_pkts = static_cast<mtp::StochCandPacket*>(h_verify_pkts_);
  if (rep_ok) {
    auto* d_pkts = reinterpret_cast<mtp::StochCandPacket*>(d_logits + static_cast<size_t>(R) * V);
    auto* d_reps = reinterpret_cast<int32_t*>(d_pkts + R);
    auto* d_n_rep = d_reps + static_cast<size_t>(R) * 256;
    if (sp.has_penalties()) {
      std::memcpy(h_verify_rep_ + static_cast<size_t>(R) * 256, n_rep, static_cast<size_t>(R) * sizeof(int32_t));
      cuda_chk(cudaMemcpyAsync(d_reps, h_verify_rep_,
                               (static_cast<size_t>(R) * 256 + static_cast<size_t>(R)) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_), "H2D tree verify reps");
      mtp::launch_apply_repeat_penalty_batch(d_logits, V, R, d_reps, d_n_rep,
                                             sp.repeat_penalty, stream_main_, sp.presence_penalty);
    }
    mtp::launch_logits_compact_cutoff_batch(d_logits, V, R, sp.temperature,
                                            d_lm_blk_val_, ops::kLmArgmaxMaxBlocks,
                                            d_lm_out_val_, d_pkts, stream_main_, sp.min_p);
    cuda_chk(cudaMemcpyAsync(h_pkts, d_pkts, static_cast<size_t>(R) * sizeof(mtp::StochCandPacket),
                             cudaMemcpyDeviceToHost, stream_main_), "D2H tree verify pkts");
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync tree verify pkts");
    cpu_sum_inflight_ = false;
    stage_slot_used_[0] = stage_slot_used_[1] = false;
    stage_tok_slot_ = 0;
  }

  auto build_node_dist = [&](int r, SparseDist& out) {
    if (rep_ok && h_pkts[r].count <= mtp::kStochMaxCand) {
      build_sparse_dist_from_cands(h_pkts[r].vals, h_pkts[r].ids, h_pkts[r].count, sp, out);
    } else if (rep_ok) {
      float* h_row = h_batch_logits_ + static_cast<size_t>(r) * V;
      cuda_chk(cudaMemcpyAsync(h_row, d_logits + static_cast<size_t>(r) * V,
                               static_cast<size_t>(V) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H tree row fallback");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync tree row fallback");
      build_sparse_dist(h_row, V, sp, nullptr, 0, out);
    } else {
      path_toks.clear();
      for (int32_t tid : history_before_tree) {
        const int32_t lid = vocab_to_lm(tid);
        if (lid >= 0 && lid < V) path_toks.push_back(lid);
      }
      std::vector<int32_t> anc_t;
      int anc = r;
      while (anc > 0) {
        const int32_t lid = vocab_to_lm(tree.tokens[anc]);
        if (lid >= 0 && lid < V) anc_t.push_back(lid);
        anc = tree.parent[anc];
      }
      std::reverse(anc_t.begin(), anc_t.end());
      path_toks.insert(path_toks.end(), anc_t.begin(), anc_t.end());
      build_sparse_dist(h_batch_logits_ + static_cast<size_t>(r) * V, V, sp,
                        path_toks.data(), path_toks.size(), out);
    }
    remap_dist_to_vocab(out);
  };

  auto subtract_and_renorm = [](SparseDist& p_cur, const SparseDist& q_c) {
    double sum = 0.0;
    for (auto& e : p_cur.items) {
      const float diff = e.prob - q_c.prob_of(e.id);
      e.prob = (diff > 0.0f) ? diff : 0.0f;
      sum += static_cast<double>(e.prob);
    }
    if (sum > 1e-12) {
      const float inv = static_cast<float>(1.0 / sum);
      for (auto& e : p_cur.items) e.prob *= inv;
    }
    return sum > 1e-12;
  };

  // Lossless SpecInfer tree rejection sampling: walk from root verifying siblings with exact residual update.
  int32_t path[spec::kMaxVerifyRows] = {};
  int u = 0;
  int n_acc = 0;
  path[0] = 0;
  SparseDist p_cur, p_orig;
  while (true) {
    build_node_dist(u, p_cur);
    p_orig = p_cur;
    bool accepted_child = false;
    for (int c = u + 1; c < R; ++c) {
      if (tree.parent[c] != u) continue;
      const int32_t x = tree.tokens[c];
      const SparseDist& q_c = node_q_dists[static_cast<size_t>(c)];
      const double px = static_cast<double>(p_cur.prob_of(x));
      const double qx = static_cast<double>(q_c.prob_of(x));
      const double accept_p = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
      if (splitmix64_uniform01(rng_state) < accept_p) {
        accepted_tokens_out.push_back(x);
        path[++n_acc] = c;
        u = c;
        accepted_child = true;
        break;
      } else {
        if (!subtract_and_renorm(p_cur, q_c)) {
          p_cur = p_orig;
          break;
        }
      }
    }
    if (!accepted_child) {
      bonus_token_out = sample_from_dist(p_cur, rng_state);
      break;
    }
  }
  tap_row_out = u;
  if (n_acc > 0) {
    compact_kv_tree(pos0, path, n_acc);
  } else {
    cur_pos_ = pos0 + 1;
  }
  return true;
}

void Gemma4Engine::ensure_borrow_host_buffers() {
  if (!h_pf_embed_big_) {
    cuda_chk(cudaMallocHost(&h_pf_embed_big_,
                            static_cast<size_t>(kMaxBorrowPrefillChunk) * spec::kHiddenSize * sizeof(float)),
             "pin h_pf_embed_big");
  }
  if (!h_pf_top_ids_big_) {
    cuda_chk(cudaMallocHost(&h_pf_top_ids_big_,
                            static_cast<size_t>(kMaxBorrowPrefillChunk) * spec::kTopK * sizeof(int32_t)),
             "pin h_pf_top_ids_big");
  }
  if (!h_pf_top_w_big_) {
    cuda_chk(cudaMallocHost(&h_pf_top_w_big_,
                            static_cast<size_t>(kMaxBorrowPrefillChunk) * spec::kTopK * sizeof(float)),
             "pin h_pf_top_w_big");
  }
}

bool Gemma4Engine::enter_prefill_borrow(int R_big, PrefillBorrowCtx& ctx) {
  ctx = PrefillBorrowCtx{};
  const bool use_q2_b = (cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && q2_pinned_;
  const int min_r = use_q2_b ? 256 : 512;
  if ((!use_q2_b && !experts_pinned_) || exp_slab_ == nullptr || cache_slots_.size() < 300 ||
      R_big < min_r || R_big > kMaxBorrowPrefillChunk) {
    return false;
  }
  drain_all_promotions();
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync before prefill borrow");

  auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
  const size_t x_bytes = align64(static_cast<size_t>(R_big) * spec::kHiddenSize * sizeof(float));
  const size_t mlp_bytes = x_bytes;
  const size_t moe_bytes = x_bytes;
  const size_t xi8_bytes = align64(static_cast<size_t>(R_big) * spec::kHiddenSize * sizeof(int8_t));
  const size_t xsc_bytes = align64(static_cast<size_t>(R_big) * sizeof(float));
  const size_t xsum_bytes = align64(static_cast<size_t>(R_big) * sizeof(int32_t));
  const size_t act_bytes = x_bytes + mlp_bytes + moe_bytes + xi8_bytes + xsc_bytes + xsum_bytes;

  size_t cold_bytes[spec::kNumLayers] = {};
  for (int l = 0; l < spec::kNumLayers; ++l) {
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    for (int e = 0; e < spec::kNumExperts; ++e) {
      if (!lw.dev_exp[e].resident) {
        const HostExpert& he = lw.host_exp[e];
        // Borrowed prefill has no CPU path for cold experts.
        if (!gpu_supported(he) || !(use_q2_b ? he.pinned_q2_blob : he.pinned_blob)) return false;
        cold_bytes[l] += align64(static_cast<size_t>(use_q2_b ? he.q2_blob_bytes : he.blob_bytes));
      }
    }
  }

  bool found = false;
  size_t bf = cache_slots_.size();
  size_t stage_bytes = 0;
  while (bf > 64) {
    --bf;
    const CacheSlot& cs = cache_slots_[bf];
    if (use_q2_b && cs.bucket != 3) break;
    if (cs.layer >= 0 && cs.exp >= 0) {
      const HostExpert& he = layers_[static_cast<size_t>(cs.layer)].host_exp[cs.exp];
      // Never borrow a slot whose pinned host restore blob is unavailable!
      if (cs.bucket == 3 && (!he.pinned_q2_blob || he.q2_blob_bytes == 0)) break;
      if (cs.bucket != 3 && (!he.pinned_blob || he.blob_bytes == 0)) break;
      cold_bytes[cs.layer] += align64(static_cast<size_t>(use_q2_b ? he.q2_blob_bytes : he.blob_bytes));
    }
    size_t max_cold = 0;
    for (int l = 0; l < spec::kNumLayers; ++l) {
      if (cold_bytes[l] > max_cold) max_cold = cold_bytes[l];
    }
    max_cold = align64(max_cold);
    const size_t avail_borrowed = static_cast<size_t>((exp_slab_ + exp_slab_bytes_) - cs.ptr);
    if (avail_borrowed >= act_bytes + 2 * max_cold) {
      found = true;
      stage_bytes = max_cold;
      break;
    }
  }
  if (!found) return false;

  uint8_t* p = cache_slots_[bf].ptr;
  ctx.q2_borrow = use_q2_b;
  ctx.d_x_big = reinterpret_cast<float*>(p);       p += x_bytes;
  ctx.d_mlp_out_big = reinterpret_cast<float*>(p); p += mlp_bytes;
  ctx.d_moe_sum_big = reinterpret_cast<float*>(p); p += moe_bytes;
  ctx.d_x_i8_big = reinterpret_cast<int8_t*>(p);   p += xi8_bytes;
  ctx.d_x_sc_big = reinterpret_cast<float*>(p);    p += xsc_bytes;
  ctx.d_x_sum_big = reinterpret_cast<int32_t*>(p); p += xsum_bytes;
  ctx.d_layer_stage[0] = p;                        p += stage_bytes;
  ctx.d_layer_stage[1] = p;                        p += stage_bytes;
  ctx.stage_bytes = stage_bytes;
  ctx.stage_used[0] = ctx.stage_used[1] = false;
  ctx.borrow_first = bf;
  ctx.active = prefill_borrow_active_ = true;
  ctx.max_R = R_big;

  // Temporarily mark borrowed tail experts non-resident (pointers & slot metadata stay intact for restore!)
  for (size_t si = bf; si < cache_slots_.size(); ++si) {
    const CacheSlot& cs = cache_slots_[si];
    if (cs.layer >= 0 && cs.exp >= 0) {
      LayerWeights& lw = layers_[static_cast<size_t>(cs.layer)];
      lw.dev_exp[cs.exp].resident = false;
      lw.host_exp[cs.exp].in_vram = false;
    }
  }

  // Coalesce contiguous runs of cold experts in h_q2_arena_ / h_exp_arena_ for minimal PCIe DMA launches!
  for (int l = 0; l < spec::kNumLayers; ++l) {
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    ctx.cold_runs[static_cast<size_t>(l)].clear();
    ctx.cold_off[static_cast<size_t>(l)].fill(SIZE_MAX);
    size_t dst_off = 0;
    int e = 0;
    while (e < spec::kNumExperts) {
      if (lw.dev_exp[e].resident) { ++e; continue; }
      const HostExpert& he0 = lw.host_exp[e];
      const uint8_t* src0 = use_q2_b ? he0.pinned_q2_blob : he0.pinned_blob;
      if (!src0) { ++e; continue; }
      const uint8_t* run_src = src0;
      const size_t run_dst = dst_off;
      size_t run_bytes = align64(static_cast<size_t>(use_q2_b ? he0.q2_blob_bytes : he0.blob_bytes));
      ctx.cold_off[static_cast<size_t>(l)][static_cast<size_t>(e)] = run_dst;
      int e_next = e + 1;
      while (e_next < spec::kNumExperts && !lw.dev_exp[e_next].resident) {
        const HostExpert& hen = lw.host_exp[e_next];
        const uint8_t* srcn = use_q2_b ? hen.pinned_q2_blob : hen.pinned_blob;
        if (srcn != run_src + run_bytes) break;
        ctx.cold_off[static_cast<size_t>(l)][static_cast<size_t>(e_next)] = run_dst + run_bytes;
        run_bytes += align64(static_cast<size_t>(use_q2_b ? hen.q2_blob_bytes : hen.blob_bytes));
        ++e_next;
      }
      ctx.cold_runs[static_cast<size_t>(l)].push_back({run_src, run_dst, run_bytes});
      dst_off += run_bytes;
      e = e_next;
    }
    if (dst_off > ctx.stage_bytes) {
      std::fprintf(stderr, "[g4x FATAL] prefill borrow stage overflow L%d: %zu > %zu\n",
                   l, dst_off, ctx.stage_bytes);
      exit_prefill_borrow(ctx);
      return false;
    }
  }

  ensure_borrow_host_buffers();
  return true;
}

void Gemma4Engine::exit_prefill_borrow(PrefillBorrowCtx& ctx) {
  if (!ctx.active && ctx.borrow_first == 0) return;
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync main exit borrow");
  cuda_chk(cudaStreamSynchronize(stream_pcie_), "sync pcie exit borrow");
  for (size_t si = ctx.borrow_first; si < cache_slots_.size(); ++si) {
    const CacheSlot& cs = cache_slots_[si];
    if (cs.layer >= 0 && cs.exp >= 0) {
      const HostExpert& he = layers_[static_cast<size_t>(cs.layer)].host_exp[cs.exp];
      const bool restore_q2 = (cs.bucket == 3);
      const void* src_b = restore_q2 ? he.pinned_q2_blob : he.pinned_blob;
      const size_t nb = static_cast<size_t>(restore_q2 ? he.q2_blob_bytes : he.blob_bytes);
      if (src_b && nb > 0) {
        cuda_chk(cudaMemcpyAsync(cs.ptr, src_b, nb,
                                 cudaMemcpyHostToDevice, stream_pcie_), "H2D restore borrowed exp");
      }
    }
  }
  cuda_chk(cudaStreamSynchronize(stream_pcie_), "sync restore borrowed");
  for (size_t si = ctx.borrow_first; si < cache_slots_.size(); ++si) {
    const CacheSlot& cs = cache_slots_[si];
    if (cs.layer >= 0 && cs.exp >= 0) {
      LayerWeights& lw = layers_[static_cast<size_t>(cs.layer)];
      const HostExpert& he = lw.host_exp[cs.exp];
      const bool restore_q2 = (cs.bucket == 3);
      const bool restored = restore_q2 ? (he.pinned_q2_blob && he.q2_blob_bytes > 0)
                                       : (he.pinned_blob && he.blob_bytes > 0);
      if (restored) {
        lw.dev_exp[cs.exp].resident = true;
        lw.host_exp[cs.exp].in_vram = true;
      }
    }
  }
  ctx.active = prefill_borrow_active_ = false;
  ctx.q2_borrow = false;
  ctx.borrow_first = 0;
}

bool Gemma4Engine::prefill_chunk_borrowed(PrefillBorrowCtx& ctx, const int32_t* tokens, int R, int pos0,
                                          int n_logits_tail, bool layer0_already_staged,
                                          bool prefetch_next_layer0,
                                          int32_t* next_tokens_out, float* max_logits_out,
                                          std::string* err) {
  if (R <= 0 || R > ctx.max_R) {
    if (err) *err = "prefill_chunk_borrowed R out of range";
    return false;
  }
  if (pos0 < 0 || pos0 + R > cfg_.max_ctx) {
    if (err) *err = "prefill_chunk_borrowed position exceeds max_ctx";
    return false;
  }

  const bool prof = cfg_.profile;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  auto kick_layer_dma = [&](int target_l, int buf) {
    if (ctx.stage_used[buf]) {
      cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_layer_stage_done_[buf], 0), "wait layer stage done");
    }
    for (const ColdRun& cr : ctx.cold_runs[static_cast<size_t>(target_l)]) {
      cuda_chk(cudaMemcpyAsync(ctx.d_layer_stage[buf] + cr.dst_off, cr.h_src, cr.bytes,
                               cudaMemcpyHostToDevice, stream_pcie_), "H2D lookahead layer");
    }
    cuda_chk(cudaEventRecord(ev_layer_stage_ready_[buf], stream_pcie_), "rec layer stage ready");
  };

  // Start Layer 0 cold-expert DMA immediately (overlaps with CPU embed lookup + Layer 0 Attention/MLP!)
  if (!layer0_already_staged) {
    kick_layer_dma(0, 0);
  }

  // Parallel CPU embedding lookup + H2D + Layer 0 RMSNorm/rot_in_a8
  struct EmbedCtx {
    const uint8_t* emb_u8;
    const uint16_t* emb_scale;
    const int32_t* tokens;
    float* dst;
    int R;
    int dim;
    float scale;
  };
  const float emb_scale = std::sqrt(static_cast<float>(spec::kHiddenSize));
  EmbedCtx ectx{emb_u8_, emb_scale_, tokens, h_pf_embed_big_, R, emb_dim_, emb_scale};
  pool_->parallel_for([](void* c, int tid, int nth) {
    const auto& ec = *static_cast<const EmbedCtx*>(c);
    for (int r = tid; r < ec.R; r += nth) {
      float* out = ec.dst + static_cast<size_t>(r) * ec.dim;
      int8row_lookup_f32_ref(ec.emb_u8, ec.emb_scale, ec.tokens[r], ec.dim, out);
      for (int i = 0; i < ec.dim; ++i) out[i] *= ec.scale;
    }
  }, &ectx);
  cuda_chk(cudaMemcpyAsync(ctx.d_x_big, h_pf_embed_big_,
                           static_cast<size_t>(R) * emb_dim_ * sizeof(float),
                           cudaMemcpyHostToDevice, stream_main_), "H2D big embed");
  gpu::launch_rms_norm_rot_in_a8(ctx.d_x_big, layers_[0].d_attn_norm, layers_[0].d_q_sign_in,
                                 R, spec::kHiddenSize, 256, spec::kRmsNormEps,
                                 ctx.d_x_i8_big, ctx.d_x_sc_big, ctx.d_x_sum_big, nullptr, stream_main_);

  // Pre-sized tile/wave builder reusing engine's pinned multi-wave descriptor ring
  int wave_id = 0;
  auto* h_desc_base = static_cast<gpu::PrefillExpDesc*>(h_pf_descs_);
  auto* h_tile_base = static_cast<gpu::PrefillTileRef*>(h_pf_tiles_);
  auto cur_desc = [&]() { return h_desc_base + static_cast<size_t>(wave_id) * spec::kNumExperts; };
  auto cur_tile = [&](int list_idx) {
    return h_tile_base + (static_cast<size_t>(wave_id) * kNumPfTileLists + static_cast<size_t>(list_idx)) * kMaxPrefillTiles;
  };
  auto cur_toks = [&]() { return h_pf_toks_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };
  auto cur_ws = [&]() { return h_pf_ws_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };
  auto cur_p2e = [&]() { return h_pf_p2e_ + static_cast<size_t>(wave_id) * kMaxBatchedPairs; };

  struct TokWeight { int32_t tok; float w; };
  std::array<std::vector<TokWeight>, spec::kNumExperts> exp_routes;
  for (auto& v : exp_routes) v.reserve(static_cast<size_t>(R / 8 + 32));

  int n_desc = 0, total_pairs = 0;
  int nt[kNumPfTileLists] = {};
  auto enqueue_tc_wave = [&](bool advance_slot) {
    if (total_pairs <= 0) return;
    cuda_chk(cudaMemcpyAsync(d_pf_descs_, cur_desc(), n_desc * sizeof(gpu::PrefillExpDesc),
                             cudaMemcpyHostToDevice, stream_main_), "H2D pf big descs");
    cuda_chk(cudaMemcpyAsync(d_pf_tiles_, cur_tile(0), kNumPfTileLists * kMaxPrefillTiles * sizeof(gpu::PrefillTileRef),
                             cudaMemcpyHostToDevice, stream_main_), "H2D pf big tiles");
    cuda_chk(cudaMemcpyAsync(d_pf_toks_, cur_toks(), total_pairs * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream_main_), "H2D pf big toks");
    cuda_chk(cudaMemcpyAsync(d_pf_ws_, cur_ws(), total_pairs * sizeof(float),
                             cudaMemcpyHostToDevice, stream_main_), "H2D pf big ws");
    cuda_chk(cudaMemcpyAsync(d_pf_p2e_, cur_p2e(), total_pairs * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream_main_), "H2D pf big p2e");
    auto* dt = static_cast<const gpu::PrefillTileRef*>(d_pf_tiles_);
    const gpu::PrefillCodeTileGroup extra_codes[3] = {
        {dt + 17 * kMaxPrefillTiles, nt[17], dt + 18 * kMaxPrefillTiles, nt[18], dt + 19 * kMaxPrefillTiles, nt[19], dt + 20 * kMaxPrefillTiles, nt[20], dt + 21 * kMaxPrefillTiles, nt[21]},
        {dt + 22 * kMaxPrefillTiles, nt[22], dt + 23 * kMaxPrefillTiles, nt[23], dt + 24 * kMaxPrefillTiles, nt[24], dt + 25 * kMaxPrefillTiles, nt[25], dt + 26 * kMaxPrefillTiles, nt[26]},
        {dt + 27 * kMaxPrefillTiles, nt[27], dt + 28 * kMaxPrefillTiles, nt[28], dt + 29 * kMaxPrefillTiles, nt[29], dt + 30 * kMaxPrefillTiles, nt[30], dt + 31 * kMaxPrefillTiles, nt[31]},
    };
    gpu::launch_prefill_moe_tc_a8(
        static_cast<const gpu::PrefillExpDesc*>(d_pf_descs_),
        dt + 0 * kMaxPrefillTiles, nt[0],
        dt + 1 * kMaxPrefillTiles, nt[1],
        dt + 2 * kMaxPrefillTiles, nt[2],
        dt + 3 * kMaxPrefillTiles, nt[3],
        dt + 4 * kMaxPrefillTiles, nt[4],
        dt + 5 * kMaxPrefillTiles, nt[5],
        dt + 6 * kMaxPrefillTiles, nt[6],
        dt + 7 * kMaxPrefillTiles, nt[7],
        dt + 8 * kMaxPrefillTiles, nt[8],
        dt + 9 * kMaxPrefillTiles, nt[9],
        dt + 10 * kMaxPrefillTiles, nt[10],
        dt + 11 * kMaxPrefillTiles, nt[11],
        d_pf_toks_, d_pf_ws_, d_pf_p2e_, total_pairs,
        ctx.d_x_i8_big, ctx.d_x_sc_big, ctx.d_x_sum_big,
        d_exp_gu_, d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_,
        d_moe_each_, ctx.d_moe_sum_big, stream_main_,
        dt + 12 * kMaxPrefillTiles, nt[12],
        dt + 13 * kMaxPrefillTiles, nt[13],
        dt + 14 * kMaxPrefillTiles, nt[14],
        dt + 15 * kMaxPrefillTiles, nt[15],
        dt + 16 * kMaxPrefillTiles, nt[16],
        extra_codes);
    if (advance_slot) {
      ++wave_id;
      if (wave_id >= kMaxPrefillWaves) {
        cuda_chk(cudaStreamSynchronize(stream_main_), "sync pf big wave wrap");
        wave_id = 0;
      }
    }
    n_desc = total_pairs = 0;
    for (int i = 0; i < kNumPfTileLists; ++i) nt[i] = 0;
  };

  auto push_expert_waves = [&](int e, const gpu::PrefillExpDesc& base_dd) {
    const auto& vec = exp_routes[static_cast<size_t>(e)];
    const int full_cnt = static_cast<int>(vec.size());
    for (int base_i = 0; base_i < full_cnt; base_i += kMaxBatchedPairs) {
      const int cnt = std::min(kMaxBatchedPairs, full_cnt - base_i);
      const int need_tiles = (cnt + 31) / 32;
      bool tiles_full = false;
      for (int i = 0; i < kNumPfTileLists; ++i) {
        if (nt[i] + need_tiles > kMaxPrefillTiles) tiles_full = true;
      }
      if (total_pairs + cnt > kMaxBatchedPairs || n_desc >= spec::kNumExperts || tiles_full) {
        enqueue_tc_wave(true);
      }
      gpu::PrefillExpDesc& dd = cur_desc()[n_desc];
      dd = base_dd;
      dd.pair_base = total_pairs;
      dd.cnt = cnt;
      dd.pad = 0;
      int32_t* ptok = cur_toks();
      float* pws = cur_ws();
      int32_t* pp2e = cur_p2e();
      for (int i = 0; i < cnt; ++i) {
        ptok[total_pairs + i] = vec[static_cast<size_t>(base_i + i)].tok;
        pws[total_pairs + i] = vec[static_cast<size_t>(base_i + i)].w;
        pp2e[total_pairs + i] = n_desc;
      }
      int off = 0;
      while (off < cnt) {
        const int rem = cnt - off;
        const int bn_idx = (rem >= 96) ? 2 : (rem >= 33 ? 1 : 0);
        const int bn_step = (bn_idx == 2) ? 128 : (bn_idx == 1 ? 64 : 32);
        const int gu_l = (dd.gu_code == 2) ? (12 + bn_idx)
                       : (dd.gu_code == 3) ? (17 + bn_idx)
                       : (dd.gu_code == 4) ? (22 + bn_idx)
                       : (dd.gu_code == 5) ? (27 + bn_idx)
                                           : ((dd.gu_code ? 3 : 0) + bn_idx);
        cur_tile(gu_l)[nt[gu_l]++] = {n_desc, off};
        off += bn_step;
      }
      // Partition dn into BN=64/32 for fused BM=128 inv_rot_out(128)+atomicAdd!
      off = 0;
      while (off < cnt) {
        const int rem = cnt - off;
        const int bn_idx = (rem >= 33) ? 1 : 0;
        const int dn_l = (dd.dn_code == 2) ? (15 + bn_idx)
                       : (dd.dn_code == 3) ? (20 + bn_idx)
                       : (dd.dn_code == 4) ? (25 + bn_idx)
                       : (dd.dn_code == 5) ? (30 + bn_idx)
                                           : (6 + (dd.dn_code ? 3 : 0) + bn_idx);
        cur_tile(dn_l)[nt[dn_l]++] = {n_desc, off};
        off += bn_idx ? 64 : 32;
      }
      total_pairs += cnt;
      ++n_desc;
    }
  };

  for (int l = 0; l < spec::kNumLayers; ++l) {
    LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const int cur_buf = l & 1;

    // 2-layer lookahead: kick Layer l+1 cold experts on stream_pcie_ BEFORE Layer l GPU compute!
    if (l + 1 < spec::kNumLayers) {
      kick_layer_dma(l + 1, (l + 1) & 1);
    } else if (prefetch_next_layer0) {
      kick_layer_dma(0, 0);
    }

    // Sub-chunked Attention + Post-O + Router + Shared MLP + MoE input rot (reuses 1024-row permanent arena!)
    for (int s0 = 0; s0 < R; s0 += spec::kMaxPrefillChunk) {
      const int sub_R = std::min(spec::kMaxPrefillChunk, R - s0);
      auto tp = now();
      run_dense_mm_a8(
          lw.qkv_concat, sub_R,
          ctx.d_x_i8_big + static_cast<size_t>(s0) * spec::kHiddenSize,
          ctx.d_x_sc_big + s0, ctx.d_x_sum_big + s0, d_qkv_raw_, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      const float* d_q_ptr = d_qkv_raw_;
      const float* d_k_ptr = d_qkv_raw_ + lw.q_proj.M;
      const float* d_v_ptr = lw.is_global ? nullptr : (d_k_ptr + lw.k_proj.M);
      if (cfg_.kv_tq && !cfg_.kv_fp16) {
        tq::launch_qk_norm_rope_kv_store_tq4(
            d_q_ptr, d_k_ptr, d_v_ptr, lw.d_q_norm, lw.d_k_norm,
            sub_R, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos0 + s0, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, stream_main_,
            lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs,
            lw.qkv_concat.M, lw.qkv_concat.M);
        if (lw.is_global && sub_R >= 16) {
          constexpr int kGlobTileCap = 5632;
          auto* ws_v = reinterpret_cast<__half*>(d_mlp_out_);
          auto* ws_kr = reinterpret_cast<__half*>(d_moe_in_);
          auto* ws_m = d_moe_sum_;
          auto* ws_l = d_moe_sum_ + static_cast<size_t>(sub_R) * spec::kNumHeads;
          ops::launch_gqa_prefill_glob_keqv_tiled(
              d_q_rot_, nullptr, lw.d_v_sc, lw.d_k_norm,
              sub_R, spec::kNumHeads, lw.n_kv, pos0 + s0, lw.kv_cap,
              ws_v, ws_kr, ws_m, ws_l, kGlobTileCap, d_attn_out_, stream_main_, lw.d_v_tq4);
        } else {
          tq::launch_gqa_attn_tq4(
              d_q_rot_, lw.d_k_tq4, lw.d_k_sc, lw.d_k_qjl_sc, lw.d_v_tq4, lw.d_v_sc, lw.d_k_norm,
              sub_R, spec::kNumHeads, lw.n_kv, lw.hd, pos0 + s0, lw.kv_cap, lw.window, lw.is_global,
              d_attn_out_, nullptr, stream_main_);
        }
      } else {
        ops::launch_qk_norm_rope_kv_store_i8(
            d_q_ptr, d_k_ptr, d_v_ptr, lw.d_q_norm, lw.d_k_norm,
            sub_R, spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs,
            spec::kRmsNormEps, pos0 + s0, lw.kv_cap, lw.is_global,
            d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, stream_main_,
            lw.q_proj.out_signs, lw.k_proj.out_signs, lw.is_global ? nullptr : lw.v_proj.out_signs,
            lw.qkv_concat.M, lw.qkv_concat.M);
        if (lw.is_global && sub_R >= 16) {
          constexpr int kGlobTileCap = 5632;
          auto* ws_v = reinterpret_cast<__half*>(d_mlp_out_);
          auto* ws_kr = reinterpret_cast<__half*>(d_moe_in_);
          auto* ws_m = d_moe_sum_;
          auto* ws_l = d_moe_sum_ + static_cast<size_t>(sub_R) * spec::kNumHeads;
          ops::launch_gqa_prefill_glob_keqv_tiled(
              d_q_rot_, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
              sub_R, spec::kNumHeads, lw.n_kv, pos0 + s0, lw.kv_cap,
              ws_v, ws_kr, ws_m, ws_l, kGlobTileCap, d_attn_out_, stream_main_);
        } else {
          ops::launch_gqa_attn_i8(
              d_q_rot_, lw.d_k_i8, lw.d_k_sc, lw.d_v_i8, lw.d_v_sc, lw.d_k_norm,
              sub_R, spec::kNumHeads, lw.n_kv, lw.hd, pos0 + s0, lw.kv_cap, lw.window, lw.is_global,
              d_attn_out_, nullptr, stream_main_);
        }
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_kv_ms += ms_since(tp); tp = now(); }

      gpu::launch_rot_in_a8(d_attn_out_, lw.d_o_sign_in, sub_R, lw.o_proj.K, lw.o_proj.rot_in,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      run_dense_mm_a8(lw.o_proj, sub_R, d_x_i8_, d_x_sc_, d_x_sum_, d_o_out_, stream_main_);
      ops::launch_post_o_fused(
          ctx.d_x_big + static_cast<size_t>(s0) * spec::kHiddenSize,
          d_o_out_, lw.o_proj.out_signs,
          lw.d_attn_post_norm, lw.d_ffn_pre_norm_2, lw.d_router_scale, lw.d_ffn_norm, lw.d_mlp_gu_sign_in,
          sub_R, spec::kHiddenSize, spec::kRmsNormEps,
          d_moe_in_, d_router_tmp_, d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

      ops::launch_router_logits_topk_gemma4(
          d_router_tmp_, lw.d_router_proj_bf16, lw.d_per_expert_scale,
          sub_R, spec::kHiddenSize, spec::kNumExperts, spec::kTopK,
          d_top_ids_, d_top_w_, d_router_logits_, stream_main_);
      cuda_chk(cudaMemcpyAsync(h_pf_top_ids_big_ + static_cast<size_t>(s0) * spec::kTopK, d_top_ids_,
                               static_cast<size_t>(sub_R) * spec::kTopK * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H big ids");
      cuda_chk(cudaMemcpyAsync(h_pf_top_w_big_ + static_cast<size_t>(s0) * spec::kTopK, d_top_w_,
                               static_cast<size_t>(sub_R) * spec::kTopK * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H big w");
      if (s0 + sub_R == R) {
        cuda_chk(cudaEventRecord(ev_moe_in_ready_, stream_main_), "rec big router ready");
      }
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.router_ms += ms_since(tp); tp = now(); }

      run_dense_mm_a8(lw.mlp_gu_concat, sub_R, d_x_i8_, d_x_sc_, d_x_sum_, d_mlp_gu_raw_, stream_main_);
      ops::launch_mlp_invrot_gelu_rot_a8(
          d_mlp_gu_raw_, lw.mlp_gate.out_signs, d_mlp_gu_raw_ + spec::kSharedFfnSize, lw.mlp_up.out_signs,
          lw.d_mlp_dn_sign_in, sub_R, spec::kSharedFfnSize, 2 * spec::kSharedFfnSize,
          d_x_i8_, d_x_sc_, d_x_sum_, stream_main_);
      run_dense_mm_a8(lw.mlp_down, sub_R, d_x_i8_, d_x_sc_, d_x_sum_,
                      ctx.d_mlp_out_big + static_cast<size_t>(s0) * spec::kHiddenSize, stream_main_);
      if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.shared_mlp_ms += ms_since(tp); tp = now(); }

      gpu::launch_rot_in_a8(d_moe_in_, lw.d_exp_gu_sign_in, sub_R, spec::kHiddenSize, 256,
                            ctx.d_x_i8_big + static_cast<size_t>(s0) * spec::kHiddenSize,
                            ctx.d_x_sc_big + s0, ctx.d_x_sum_big + s0, d_rot_f32_, stream_main_);
    }

    // Sync all sub-chunks' router D2H (already finished during final sub-chunk's Shared MLP!)
    cuda_chk(cudaEventSynchronize(ev_moe_in_ready_), "sync big router");
    for (auto& v : exp_routes) v.clear();
    int total_gpu_hits = 0, total_cold = 0;
    const bool do_prune_pf = (l >= 1 && l <= spec::kNumLayers - 2 && !cfg_.exact_f32 &&
                              (cfg_.moe_topk < spec::kTopK || cfg_.moe_wthr > 0.0f));
    const int k_lim_pf = std::clamp(cfg_.moe_topk, 4, spec::kTopK);
    for (int r = 0; r < R; ++r) {
      int n_rk = spec::kTopK;
      if (do_prune_pf) {
        int32_t* rid = h_pf_top_ids_big_ + r * spec::kTopK;
        float* rw = h_pf_top_w_big_ + r * spec::kTopK;
        int ord[spec::kTopK]; float sum_orig = 0.0f;
        for (int k = 0; k < spec::kTopK; ++k) { ord[k] = k; sum_orig += rw[k]; }
        std::sort(ord, ord + spec::kTopK, [&](int a, int b) { return rw[a] > rw[b]; });
        const float w_floor = (cfg_.moe_wthr > 0.0f) ? (cfg_.moe_wthr * rw[ord[0]]) : 0.0f;
        int32_t tids[spec::kTopK]; float tws[spec::kTopK];
        int keep = 0; float sum_kept = 0.0f;
        for (int i = 0; i < k_lim_pf; ++i) {
          const int idx = ord[i];
          if (i >= 4 && rw[idx] < w_floor) break;
          tids[keep] = rid[idx]; tws[keep] = rw[idx];
          sum_kept += tws[keep]; ++keep;
        }
        const float renorm = (sum_kept > 1e-8f) ? (sum_orig / sum_kept) : 1.0f;
        for (int i = 0; i < keep; ++i) { rid[i] = tids[i]; rw[i] = tws[i] * renorm; }
        n_rk = keep;
      }
      for (int k = 0; k < n_rk; ++k) {
        const int id = h_pf_top_ids_big_[r * spec::kTopK + k];
        if (id < 0 || id >= spec::kNumExperts) {
          if (err) *err = "router returned invalid expert ID";
          return false;
        }
        const float wt = h_pf_top_w_big_[r * spec::kTopK + k];
        exp_hit_counts_[l][id] += 1;
        exp_routes[static_cast<size_t>(id)].push_back({r, wt});
        if (lw.dev_exp[id].resident) ++total_gpu_hits;
        else ++total_cold;
      }
    }
    stats_.prof.exp_hits += total_gpu_hits;
    stats_.prof.exp_misses += total_cold;

    auto tp = now();
    ops::launch_zero_f32(ctx.d_moe_sum_big, R * spec::kHiddenSize, stream_main_);

    // A. Resident VRAM experts FIRST (grouped TC wave overlaps remaining Layer l DMA!)
    for (int e = 0; e < spec::kNumExperts; ++e) {
      if (exp_routes[static_cast<size_t>(e)].empty() || !lw.dev_exp[e].resident) continue;
      const DevExpert& de = lw.dev_exp[e];
      gpu::PrefillExpDesc dd{};
      dd.gu_out_signs = de.gu_out_signs;
      dd.dn_out_signs = de.dn_out_signs;
      dd.dn_sign_in = de.dn_sign_in;
      if (de.is_q2) {
        dd.gu_q2_qs = de.gu_q2_qs;
        dd.gu_q2_sc = de.gu_q2_sc;
        dd.dn_q2_qs = de.dn_q2_qs;
        dd.dn_q2_sc = de.dn_q2_sc;
        dd.gu_code = 2;
        dd.dn_code = 2;
      } else {
        dd.gu_streams = de.gu_streams;
        dd.gu_s_row = de.gu_s_row;
        dd.dn_streams = de.dn_streams;
        dd.dn_s_row = de.dn_s_row;
        dd.gu_unit = de.gu_unit;
        dd.dn_unit = de.dn_unit;
        dd.gu_code = fitq_gpu_code(de.gu_code);
        dd.dn_code = fitq_gpu_code(de.dn_code);
      }
      push_expert_waves(e, dd);
    }
    enqueue_tc_wave(true);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.gpu_exp_ms += ms_since(tp); tp = now(); }

    // B. Wait for pre-DMA'd cold experts of Layer l (ideally 0 ms — already finished!)
    cuda_chk(cudaStreamWaitEvent(stream_main_, ev_layer_stage_ready_[cur_buf], 0), "wait layer stage ready");
    if (prof) {
      cudaStreamSynchronize(stream_main_);
      stats_.prof.cpu_exp_wait_ms += ms_since(tp);
      tp = now();
    }

    // C. ALL cold experts of Layer l in grouped Q2_LM / FITQ Tensor Core waves!
    auto align64_pf = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
    for (int e = 0; e < spec::kNumExperts; ++e) {
      if (exp_routes[static_cast<size_t>(e)].empty() || lw.dev_exp[e].resident) continue;
      const size_t off_e = ctx.cold_off[static_cast<size_t>(l)][static_cast<size_t>(e)];
      if (off_e == SIZE_MAX) continue;
      const HostExpert& he = lw.host_exp[e];
      uint8_t* base_d = ctx.d_layer_stage[cur_buf] + off_e;
      gpu::PrefillExpDesc dd{};
      if (ctx.q2_borrow) {
        const uint8_t* d_gu_os_p = base_d + align64_pf(ColdQ2Sidecar::kGuQsBytes) + align64_pf(ColdQ2Sidecar::kGuScBytes);
        const uint8_t* d_dn_qs_p = d_gu_os_p + align64_pf(he.gu_out_sign_bytes);
        const uint8_t* d_dn_sc_p = d_dn_qs_p + align64_pf(ColdQ2Sidecar::kDnQsBytes);
        const uint8_t* d_dn_os_p = d_dn_sc_p + align64_pf(ColdQ2Sidecar::kDnScBytes);
        const uint8_t* d_dn_is_p = d_dn_os_p + align64_pf(he.dn_out_sign_bytes);
        dd.gu_q2_qs = base_d;
        dd.gu_q2_sc = reinterpret_cast<const uint16_t*>(base_d + align64_pf(ColdQ2Sidecar::kGuQsBytes));
        dd.gu_out_signs = reinterpret_cast<const uint32_t*>(d_gu_os_p);
        dd.dn_q2_qs = d_dn_qs_p;
        dd.dn_q2_sc = reinterpret_cast<const uint16_t*>(d_dn_sc_p);
        dd.dn_out_signs = reinterpret_cast<const uint32_t*>(d_dn_os_p);
        dd.dn_sign_in = reinterpret_cast<const uint32_t*>(d_dn_is_p);
        dd.gu_code = 2;
        dd.dn_code = 2;
      } else {
        const uint8_t* base_h = he.pinned_blob;
        auto ptr_d = [&](const void* hp) -> const void* {
          return hp ? static_cast<const void*>(base_d + (static_cast<const uint8_t*>(hp) - base_h)) : nullptr;
        };
        dd.gu_streams = static_cast<const uint32_t*>(ptr_d(he.gu_streams));
        dd.gu_s_row = static_cast<const uint16_t*>(ptr_d(he.gu_s_row));
        dd.gu_out_signs = static_cast<const uint32_t*>(ptr_d(he.gu_out_signs));
        dd.dn_streams = static_cast<const uint32_t*>(ptr_d(he.dn_streams));
        dd.dn_s_row = static_cast<const uint16_t*>(ptr_d(he.dn_s_row));
        dd.dn_out_signs = static_cast<const uint32_t*>(ptr_d(he.dn_out_signs));
        dd.dn_sign_in = static_cast<const uint32_t*>(ptr_d(he.dn_sign_in));
        dd.gu_unit = he.gu_unit;
        dd.dn_unit = he.dn_unit;
        dd.gu_code = fitq_gpu_code(he.gu_code);
        dd.dn_code = fitq_gpu_code(he.dn_code);
      }
      push_expert_waves(e, dd);
    }
    enqueue_tc_wave(true);
    cuda_chk(cudaEventRecord(ev_layer_stage_done_[cur_buf], stream_main_), "rec layer stage done");
    ctx.stage_used[cur_buf] = true;
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.gpu_exp_ms += ms_since(tp); tp = now(); }

    // D. Fused combine + mlp inv_rot(128) + scalar + NEXT layer norm+rot_in_a8(256)
    const float* next_norm = (l + 1 < spec::kNumLayers) ? layers_[static_cast<size_t>(l + 1)].d_attn_norm : nullptr;
    const uint32_t* next_sign_in = (l + 1 < spec::kNumLayers) ? layers_[static_cast<size_t>(l + 1)].d_q_sign_in : nullptr;
    ops::launch_ffn_combine_next_fused(
        ctx.d_x_big, ctx.d_mlp_out_big, lw.mlp_down.out_signs,
        nullptr, 0, ctx.d_moe_sum_big, true,
        lw.d_ffn_post_norm_1, lw.d_ffn_post_norm_2, lw.d_ffn_post_norm,
        lw.layer_scalar, R, spec::kHiddenSize, spec::kRmsNormEps,
        next_norm, next_sign_in, ctx.d_x_i8_big, ctx.d_x_sc_big, ctx.d_x_sum_big, nullptr, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.combine_ms += ms_since(tp); }
  }
  global_step_ += static_cast<uint64_t>(R);

  if (n_logits_tail > 0) {
    auto tlm = now();
    const int tail_off = R - n_logits_tail;
    gpu::launch_rms_norm_rot_in_a8(
        ctx.d_x_big + static_cast<size_t>(tail_off) * spec::kHiddenSize,
        d_final_norm_, d_lm_sign_in_,
        n_logits_tail, spec::kHiddenSize, 256, spec::kRmsNormEps,
        d_x_i8_, d_x_sc_, d_x_sum_, d_norm_, stream_main_);
    if (next_tokens_out == nullptr && max_logits_out == nullptr) {
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync big norm");
    } else {
      if (lm_head_.is_q4()) {
        ops::launch_q4_lm_head_batch_argmax(
            lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap,
            d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      } else {
        ops::launch_plain8_lm_head_batch_argmax(
            lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, n_logits_tail,
            d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap,
            d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
      }
      cuda_chk(cudaMemcpyAsync(h_next_tok_, d_lm_out_idx_, n_logits_tail * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H big tok");
      cuda_chk(cudaMemcpyAsync(h_max_logit_, d_lm_out_val_, n_logits_tail * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_main_), "D2H big logit");
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync big batch");
      if (prof) { stats_.prof.lm_head_ms += ms_since(tlm); }
      if (next_tokens_out) {
        for (int i = 0; i < n_logits_tail; ++i) next_tokens_out[i] = lm_to_vocab(h_next_tok_[i]);
      }
      if (max_logits_out) {
        for (int i = 0; i < n_logits_tail; ++i) max_logits_out[i] = h_max_logit_[i];
      }
    }
  } else {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync big chunk");
  }
  cpu_sum_inflight_ = false;
  stage_slot_used_[0] = stage_slot_used_[1] = false;
  stage_tok_slot_ = 0;
  stats_.prof.tokens += R;
  cur_pos_ = pos0 + R;
  return true;
}

bool Gemma4Engine::prefill_tokens(const int32_t* tokens, int n_tokens, int pos0,
                                  int32_t* next_token_out, float* max_logit_out,
                                  std::string* err,
                                  bool compute_last_logits) {
  if (n_tokens <= 0) return true;
  PrefillGuard prefill_guard{in_prefill_};
  const bool use_q2_b = (cfg_.vram_q2 || cfg_.vram_mixed_exact > 0) && q2_pinned_;
  const int min_r = use_q2_b ? 256 : 512;
  if (!dflash_prefill_cb_ && !cfg_.all_cpu_experts && !cfg_.exact_f32 && !cfg_.kv_fp16 &&
      (use_q2_b || experts_pinned_) && n_tokens >= min_r && cache_slots_.size() >= 300) {
    PrefillBorrowCtx bctx;
    int chosen_n_chunks = 0;
    for (int r_max : {4096, 2048, 1024, 512, 256}) {
      if (r_max < min_r) continue;
      const int n_chunks = (n_tokens + r_max - 1) / r_max;
      const int r_big = (n_tokens + n_chunks - 1) / n_chunks;
      if (r_big >= min_r && enter_prefill_borrow(r_big, bctx)) {
        chosen_n_chunks = n_chunks;
        break;
      }
    }
    if (chosen_n_chunks > 0) {
      struct BorrowGuard {
        Gemma4Engine* self;
        PrefillBorrowCtx& ctx;
        ~BorrowGuard() { self->exit_prefill_borrow(ctx); }
      } guard{this, bctx};
      const int base = n_tokens / chosen_n_chunks;
      const int rem = n_tokens % chosen_n_chunks;
      int done = 0;
      for (int c = 0; c < chosen_n_chunks; ++c) {
        const int chunk = base + (c < rem ? 1 : 0);
        const bool is_last = (c + 1 == chosen_n_chunks);
        const int tail_n = (is_last && compute_last_logits) ? 1 : 0;
        if (!prefill_chunk_borrowed(bctx, tokens + done, chunk, pos0 + done,
                                    tail_n, /*layer0_already_staged=*/c > 0,
                                    /*prefetch_next_layer0=*/!is_last,
                                    tail_n ? next_token_out : nullptr,
                                    tail_n ? max_logit_out : nullptr, err)) {
          return false;
        }
        done += chunk;
      }
      return true;
    }
  }
  int done = 0;
  while (done < n_tokens) {
    const int chunk = std::min(spec::kMaxPrefillChunk, n_tokens - done);
    const bool is_last = (done + chunk == n_tokens);
    const int tail_n = (is_last && compute_last_logits) ? 1 : 0;
    if (!step_batch(tokens + done, chunk, pos0 + done, tail_n,
                    tail_n ? next_token_out : nullptr,
                    tail_n ? max_logit_out : nullptr, err)) {
      return false;
    }
    done += chunk;
  }
  return true;
}

bool Gemma4Engine::save_swa_kv_snapshot(int pos, SwaKvSnapshot& out) const {
  if (pos <= 0 || pos > cfg_.max_ctx || layers_.empty()) return false;
  const int n_live = std::min(pos, spec::kSwaWindow);
  const int start = pos - n_live;
  const bool is_fp16 = cfg_.kv_fp16;
  const bool is_tq = cfg_.kv_tq && !is_fp16;

  size_t total_bytes = 0;
  for (int l = 0; l < spec::kNumLayers; ++l) {
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    if (lw.is_global) continue;
    if (is_fp16) {
      total_bytes += 2ULL * static_cast<size_t>(n_live) * lw.n_kv * lw.hd * sizeof(__half);
    } else if (is_tq) {
      const size_t db = static_cast<size_t>(n_live) * lw.n_kv * (lw.hd / 2);
      const size_t sb = static_cast<size_t>(n_live) * lw.n_kv * sizeof(__half);
      total_bytes += 2 * db + 3 * sb;
    } else {
      const size_t db = static_cast<size_t>(n_live) * lw.n_kv * lw.hd * sizeof(int8_t);
      const size_t sb = static_cast<size_t>(n_live) * lw.n_kv * sizeof(__half);
      total_bytes += 2 * (db + sb);
    }
  }
  out.data.resize(total_bytes);
  out.pos = pos;
  out.is_tq = is_tq;
  out.is_fp16 = is_fp16;

  uint8_t* dst = out.data.data();
  auto copy_ring_d2h = [&](const void* d_base, size_t row_bytes, int cap) {
    const int s0 = start % cap;
    const int len1 = std::min(n_live, cap - s0);
    const int len2 = n_live - len1;
    const auto* src = static_cast<const uint8_t*>(d_base);
    cuda_chk(cudaMemcpyAsync(dst, src + static_cast<size_t>(s0) * row_bytes,
                             static_cast<size_t>(len1) * row_bytes,
                             cudaMemcpyDeviceToHost, stream_main_), "D2H swa ckpt 1");
    dst += static_cast<size_t>(len1) * row_bytes;
    if (len2 > 0) {
      cuda_chk(cudaMemcpyAsync(dst, src, static_cast<size_t>(len2) * row_bytes,
                               cudaMemcpyDeviceToHost, stream_main_), "D2H swa ckpt 2");
      dst += static_cast<size_t>(len2) * row_bytes;
    }
  };

  for (int l = 0; l < spec::kNumLayers; ++l) {
    const LayerWeights& lw = layers_[static_cast<size_t>(l)];
    if (lw.is_global) continue;
    if (is_fp16) {
      const size_t rb = static_cast<size_t>(lw.n_kv) * lw.hd * sizeof(__half);
      copy_ring_d2h(lw.d_k_cache, rb, lw.kv_cap);
      copy_ring_d2h(lw.d_v_cache, rb, lw.kv_cap);
    } else if (is_tq) {
      const size_t db = static_cast<size_t>(lw.n_kv) * (lw.hd / 2);
      const size_t sb = static_cast<size_t>(lw.n_kv) * sizeof(__half);
      copy_ring_d2h(lw.d_k_tq4, db, lw.kv_cap);
      copy_ring_d2h(lw.d_k_sc, sb, lw.kv_cap);
      copy_ring_d2h(lw.d_k_qjl_sc, sb, lw.kv_cap);
      copy_ring_d2h(lw.d_v_tq4, db, lw.kv_cap);
      copy_ring_d2h(lw.d_v_sc, sb, lw.kv_cap);
    } else {
      const size_t db = static_cast<size_t>(lw.n_kv) * lw.hd * sizeof(int8_t);
      const size_t sb = static_cast<size_t>(lw.n_kv) * sizeof(__half);
      copy_ring_d2h(lw.d_k_i8, db, lw.kv_cap);
      copy_ring_d2h(lw.d_k_sc, sb, lw.kv_cap);
      copy_ring_d2h(lw.d_v_i8, db, lw.kv_cap);
      copy_ring_d2h(lw.d_v_sc, sb, lw.kv_cap);
    }
  }
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync swa ckpt save");
  return true;
}

bool Gemma4Engine::restore_swa_kv_snapshot(const SwaKvSnapshot& snap) {
  const bool is_fp16 = cfg_.kv_fp16;
  const bool is_tq = cfg_.kv_tq && !is_fp16;
  if (snap.pos <= 0 || snap.pos > cfg_.max_ctx || snap.data.empty() ||
      snap.is_fp16 != is_fp16 || snap.is_tq != is_tq || layers_.empty()) {
    return false;
  }
  const int n_live = std::min(snap.pos, spec::kSwaWindow);
  const int start = snap.pos - n_live;
  const uint8_t* src = snap.data.data();
  const uint8_t* end = src + snap.data.size();

  auto copy_ring_h2d = [&](void* d_base, size_t row_bytes, int cap) -> bool {
    if (static_cast<size_t>(end - src) < static_cast<size_t>(n_live) * row_bytes) return false;
    const int s0 = start % cap;
    const int len1 = std::min(n_live, cap - s0);
    const int len2 = n_live - len1;
    auto* dst = static_cast<uint8_t*>(d_base);
    cuda_chk(cudaMemcpyAsync(dst + static_cast<size_t>(s0) * row_bytes, src,
                             static_cast<size_t>(len1) * row_bytes,
                             cudaMemcpyHostToDevice, stream_main_), "H2D swa ckpt 1");
    src += static_cast<size_t>(len1) * row_bytes;
    if (len2 > 0) {
      cuda_chk(cudaMemcpyAsync(dst, src, static_cast<size_t>(len2) * row_bytes,
                               cudaMemcpyHostToDevice, stream_main_), "H2D swa ckpt 2");
      src += static_cast<size_t>(len2) * row_bytes;
    }
    return true;
  };

  for (int l = 0; l < spec::kNumLayers; ++l) {
    LayerWeights& lw = layers_[static_cast<size_t>(l)];
    if (lw.is_global) continue;
    bool ok = true;
    if (is_fp16) {
      const size_t rb = static_cast<size_t>(lw.n_kv) * lw.hd * sizeof(__half);
      ok = copy_ring_h2d(lw.d_k_cache, rb, lw.kv_cap) &&
           copy_ring_h2d(lw.d_v_cache, rb, lw.kv_cap);
    } else if (is_tq) {
      const size_t db = static_cast<size_t>(lw.n_kv) * (lw.hd / 2);
      const size_t sb = static_cast<size_t>(lw.n_kv) * sizeof(__half);
      ok = copy_ring_h2d(lw.d_k_tq4, db, lw.kv_cap) &&
           copy_ring_h2d(lw.d_k_sc, sb, lw.kv_cap) &&
           copy_ring_h2d(lw.d_k_qjl_sc, sb, lw.kv_cap) &&
           copy_ring_h2d(lw.d_v_tq4, db, lw.kv_cap) &&
           copy_ring_h2d(lw.d_v_sc, sb, lw.kv_cap);
    } else {
      const size_t db = static_cast<size_t>(lw.n_kv) * lw.hd * sizeof(int8_t);
      const size_t sb = static_cast<size_t>(lw.n_kv) * sizeof(__half);
      ok = copy_ring_h2d(lw.d_k_i8, db, lw.kv_cap) &&
           copy_ring_h2d(lw.d_k_sc, sb, lw.kv_cap) &&
           copy_ring_h2d(lw.d_v_i8, db, lw.kv_cap) &&
           copy_ring_h2d(lw.d_v_sc, sb, lw.kv_cap);
    }
    if (!ok) return false;
  }
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync swa ckpt restore");
  cur_pos_ = snap.pos;
  return true;
}

bool Gemma4Engine::check_finite_residual(bool* is_finite_out, float* l2_out) {
  std::vector<float> host(spec::kHiddenSize);
  cuda_chk(cudaMemcpy(host.data(), d_x_, spec::kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost), "D2H resid");
  double ss = 0.0;
  bool ok = true;
  for (float v : host) {
    if (!std::isfinite(v)) ok = false;
    ss += static_cast<double>(v) * v;
  }
  if (is_finite_out) *is_finite_out = ok;
  if (l2_out) *l2_out = static_cast<float>(std::sqrt(ss));
  return true;
}

void Gemma4Engine::enable_dflash_tap(const std::vector<int>& layer_ids, PrefillTapCallback cb) {
  if (d_dflash_tap_) { cudaFree(d_dflash_tap_); d_dflash_tap_ = nullptr; }
  if (h_dflash_tap_) { cudaFreeHost(h_dflash_tap_); h_dflash_tap_ = nullptr; }
  dflash_tap_layers_ = layer_ids;
  dflash_prefill_cb_ = std::move(cb);
  for (int i = 0; i < spec::kNumLayers; ++i) dflash_layer_to_slot_[i] = -1;
  for (size_t k = 0; k < layer_ids.size(); ++k) {
    const int lid = layer_ids[k];
    if (lid >= 0 && lid < spec::kNumLayers) dflash_layer_to_slot_[lid] = static_cast<int>(k);
  }
  if (!layer_ids.empty()) {
    const size_t n_taps = layer_ids.size();
    const size_t dev_bytes = static_cast<size_t>(spec::kMaxVerifyRows) * n_taps * spec::kHiddenSize * sizeof(float);
    const size_t host_bytes = static_cast<size_t>(spec::kMaxPrefillChunk) * n_taps * spec::kHiddenSize * sizeof(float);
    cuda_chk(cudaMalloc(&d_dflash_tap_, dev_bytes), "alloc d_dflash_tap");
    cuda_chk(cudaMallocHost(&h_dflash_tap_, host_bytes), "pin h_dflash_tap");
  }
}

void Gemma4Engine::run_lm_head_batch_argmax(const float* d_hidden, int n_rows, int32_t* h_out_toks) const {
  if (n_rows <= 0) return;
  gpu::launch_rot_in_a8(d_hidden, d_lm_sign_in_, n_rows, spec::kHiddenSize, 256,
                        d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
  if (lm_head_.is_q4()) {
    ops::launch_q4_lm_head_batch_argmax(
        lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K, n_rows,
        d_x_i8_, d_x_sc_, spec::kFinalLogitSoftcap,
        d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
  } else {
    ops::launch_plain8_lm_head_batch_argmax(
        lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, n_rows,
        d_x_i8_, d_x_sc_, d_x_sum_, spec::kFinalLogitSoftcap,
        d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
  }
  cuda_chk(cudaMemcpyAsync(h_out_toks, d_lm_out_idx_, static_cast<size_t>(n_rows) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, stream_main_), "D2H df argmax");
  cuda_chk(cudaStreamSynchronize(stream_main_), "sync df argmax");
  for (int i = 0; i < n_rows; ++i) h_out_toks[i] = lm_to_vocab(h_out_toks[i]);
}

void Gemma4Engine::run_lm_head_batch_logits(const float* d_hidden, int n_rows,
                                            float* h_out_logits, float softcap) const {
  if (n_rows <= 0) return;
  gpu::launch_rot_in_a8(d_hidden, d_lm_sign_in_, n_rows, spec::kHiddenSize, 256,
                        d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
  float* d_logits = d_qkv_raw_;  // 36 MiB Union Arena A >= 15 MiB for R=15!
  if (lm_head_.is_q4()) {
    ops::launch_q4_lm_head_batch_logits(
        lm_head_.q4_qs, lm_head_.q4_sc, lm_head_.M, lm_head_.K, n_rows,
        d_x_i8_, d_x_sc_, softcap, d_logits, stream_main_);
  } else {
    ops::launch_plain8_lm_head_batch_logits(
        lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, n_rows,
        d_x_i8_, d_x_sc_, d_x_sum_, softcap, d_logits, stream_main_);
  }
  if (lm_short_to_vocab_.empty()) {
    cuda_chk(cudaMemcpyAsync(h_out_logits, d_logits,
                             static_cast<size_t>(n_rows) * lm_head_.M * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_main_), "D2H df logits");
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync df logits");
  } else {
    const int V_eff = lm_head_.M;
    cuda_chk(cudaMemcpyAsync(h_batch_logits_, d_logits,
                             static_cast<size_t>(n_rows) * V_eff * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_main_), "D2H df sl logits");
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync df sl logits");
    for (int r = 0; r < n_rows; ++r) {
      float* dst = h_out_logits + static_cast<size_t>(r) * spec::kVocabSize;
      std::fill(dst, dst + spec::kVocabSize, -1e9f);
      const float* src = h_batch_logits_ + static_cast<size_t>(r) * V_eff;
      for (int i = 0; i < V_eff; ++i) {
        dst[lm_short_to_vocab_[static_cast<size_t>(i)]] = src[i];
      }
    }
  }
}

}  // namespace g4x
