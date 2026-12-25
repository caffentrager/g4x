#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cpu_asm/thread_pool.h"
#include "g4x/fitq_format.h"
#include "g4x/sampling.h"
#include "g4x/spec.h"
#include "loader/g4x_cold_q2.h"

namespace g4x {

struct EngineConfig {
  std::string model_dir;
  int max_ctx = 16384;
  int vram_budget_mib = 7650;  // Safe upper bound on Linux 8 GiB RTX 3070 (~350+ MiB free headroom)
  int mtp_vram_reserve_mib = 0;  // Reserve VRAM before expert slab when MTP drafter is enabled (~240 MiB)
  int cpu_threads = spec::kCpuPhysCores;
  bool exact_f32 = false;      // Exact FP32 reference path (for parity check)
  bool dense_q4 = true;        // Default true = persistent rotated Q4/Q6 dense sidecar
  int dense_q4_mask = 13;      // Default 13 = lm_head(Q4) + SWA_attn(Q4, G/L0=Q8) + shared_mlp(Q4) (Phase 10)
  int dense_q6_mask = 0;       // Bitmask: 2=attn(qkv+o), 4=shared_mlp(gu+dn) (opt-in; overrides Q4 bit)
  bool rebuild_q4_cache = false;  // Force rebuild of <model_dir>/model.fitq.g4x_q4
  bool kv_fp16 = false;        // Default false = INT8 SWA + single-buffer INT8 k_eq_v Global (4x smaller!)
  bool kv_tq = false;          // Opt-in Google TurboQuant KV (3b LM+1b QJL K, 4b LM V, ~2x smaller than INT8!)
  bool cold_q2 = false;        // Opt-in Q2_LM (2.25 bpw) cold-RAM CPU experts (hot VRAM experts stay 4.5bpw!)
  bool vram_q2 = false;        // Phase 13A: Store ALL VRAM experts as GPU-native Q2_LM (2.25 bpw, ~2850+ exps in 8 GiB!)
  int vram_mixed_exact = 0;    // Phase 13A: HOBBIT-VRAM tiered precision (top N exact 4.5bpw + rest Q2_LM in VRAM)
  float cold_q2_hobbit_thr = 0.45f;  // HOBBIT tiered precision: rel routing weight >= thr uses exact 4.5bpw FITQ (<=0 = all Q2)
  float case_skip_thr = 0.0f;  // Phase 12C: opt-in CASE (arXiv:2612.18209) cold-expert skip threshold (<=0 = off)
  int moe_spec_budget = 0;     // Phase 12C: opt-in MoE-Spec (arXiv:2602.16052) cold-expert cap per verify layer (<=0 = off)
  int moe_topk = 8;            // Phase 14: opt-in middle-layer (L1..28) expert top-K pruning (4..8, default 8=off)
  float moe_wthr = 0.0f;       // Phase 14: opt-in middle-layer relative weight floor (min 4 experts, default 0=off)
  bool rebuild_cold_q2 = false;  // Force rebuild of <model_dir>/model.fitq.g4x_cold_q2
  bool auto_balance = false;   // Activation-Aware + FreeToken Roofline dynamic CPU/GPU cold-expert split in verify
  bool verify_cuda_graph = true;  // Phase 16: capture per-layer pre-MoE verify steps (R in 2..8) as CUDA Graphs
  bool all_cpu_experts = false;
  bool pin_ram_experts = true;   // Contiguous 2MB-hugepage pinned RAM arena for zero-copy PCIe Gen4 DMA
  float pcie_frac = 0.0f;        // Fraction of decode cold misses offloaded over PCIe DMA (0.0 = CPU-only)
  std::string expert_profile_path;  // Optional binary hit-count profile loaded on start & saved on unload
  bool expert_profile_readonly = false;  // Do not overwrite expert_profile_path on unload
  bool reset_expert_profile = false;     // Ignore existing file on load (for fresh calibration)
  std::string lm_shortlist_path;    // Phase 17: Opt-in target LM head vocab shortlist (G4X_SHORTLIST_V1, e.g. 80K)
  bool profile = false;
  bool verbose = true;
};

struct LayerProfile {
  double attn_proj_ms = 0.0;
  double attn_kv_ms = 0.0;
  double router_ms = 0.0;
  double shared_mlp_ms = 0.0;
  double gpu_exp_ms = 0.0;
  double cpu_exp_wall_ms = 0.0;
  double cpu_exp_wait_ms = 0.0;
  double combine_ms = 0.0;
  double lm_head_ms = 0.0;
  int64_t tokens = 0;
  int64_t exp_hits = 0;
  int64_t exp_misses = 0;
  int64_t case_checked = 0;
  int64_t case_skipped = 0;
  int64_t moespec_dropped = 0;
};

struct SpecTree {
  int n_nodes = 0;
  int32_t tokens[spec::kMaxVerifyRows] = {};
  int8_t parent[spec::kMaxVerifyRows] = {};     // parent[0] = -1
  int8_t depth[spec::kMaxVerifyRows] = {};      // depth[0] = 0
  uint16_t mask[spec::kMaxVerifyRows] = {};     // ancestor bitmask including self
  float joint_prob[spec::kMaxVerifyRows] = {};  // root = 1.0f
};

struct EngineStats {
  int total_experts = spec::kNumLayers * spec::kNumExperts;
  int vram_experts = 0;
  size_t non_expert_vram_bytes = 0;
  size_t kv_vram_bytes = 0;
  size_t scratch_vram_bytes = 0;
  size_t expert_vram_bytes = 0;
  size_t pinned_ram_bytes = 0;
  bool experts_pinned = false;
  size_t idle_vram_before_mib = 0;
  size_t free_vram_after_load_mib = 0;
  double load_sec = 0.0;
  float layer0_norm_mean = 0.0f;
  LayerProfile prof;
};

class Gemma4Engine {
 public:
  Gemma4Engine() = default;
  ~Gemma4Engine();

  Gemma4Engine(const Gemma4Engine&) = delete;
  Gemma4Engine& operator=(const Gemma4Engine&) = delete;

  bool load(const EngineConfig& cfg, std::string* err = nullptr);
  void unload();

  // Reset KV cache / position for a new conversation
  void reset_kv() {
    cur_pos_ = 0;
    for (float& v : case_act_ema_) v = 0.0f;
  }

  // Expert hit-profile persistence (for warm VRAM expert cache on startup)
  bool load_expert_profile(const std::string& path);
  bool save_expert_profile(const std::string& path) const;

  // Compute full softcapped logits[V] from the last token's post-final-norm quantized hidden state
  // (already prepared in d_x_i8_/d_x_sc_/d_x_sum_ by step_token / prefill_tokens) and sample 1 token!
  int32_t sample_last_logits(const SamplingParams& sp, uint64_t& rng_state,
                             const std::vector<int32_t>& recent_tokens);

  // Forward one token at `pos`, returning next greedy token ID (or sampling via `sp` if temperature > 0).
  // If `h_logits_out != nullptr`, writes full softcapped FP32 logits[V] to host buffer instead of argmax.
  bool step_token(int32_t token_id, int pos, bool compute_logits,
                  int32_t* next_token_out, float* max_logit_out = nullptr,
                  std::string* err = nullptr,
                  const SamplingParams* sp = nullptr, uint64_t* rng_state = nullptr,
                  const std::vector<int32_t>* recent_tokens = nullptr,
                  float* h_logits_out = nullptr,
                  bool skip_logits_d2h = false);

  // Forward a causal batch of R tokens (1 <= R <= kMaxPrefillChunk) at positions [pos0 .. pos0+R-1].
  // - `n_logits_tail` in [0..min(R, 8)]: computes final norm (saved in d_tap_rows()) & LM-head argmax
  //   for the last `n_logits_tail` rows of the batch!
  //   (0 = intermediate prefill chunk, 1 = final prefill chunk, R = speculative verify for R<=8!)
  // - If `h_batch_logits_out != nullptr` (for R <= 8), writes full softcapped logits[R, V] to host
  //   instead of argmax (used by lossless stochastic MTP rejection sampling).
  bool step_batch(const int32_t* tokens, int R, int pos0, int n_logits_tail,
                  int32_t* next_tokens_out, float* max_logits_out = nullptr,
                  std::string* err = nullptr,
                  float* h_batch_logits_out = nullptr,
                  const float* h_override_emb = nullptr,
                  int bidir_start = 0, int bidir_end = 0,
                  bool skip_logits_d2h = false);

  // Speculative verify helper: forwards R (1 <= R <= 8) tokens and writes full softcapped logits[R, V]
  // into `h_logits_out` (pinned host buffer of size >= R * kVocabSize floats), saving `d_tap_rows()`.
  bool step_batch_logits(const int32_t* tokens, int R, int pos0,
                         float* h_logits_out, std::string* err = nullptr);

  // Phase 12A: 100%-lossless GPU target-verify logit compaction for stochastic MTP/DFlash.
  // Replaces R * 1 MiB D2H with R * 8.2 KiB StochCandPacket D2H (exact overflow fallback per row).
  bool step_batch_verify_stochastic(const int32_t* tokens, int R, int pos0,
                                    const int32_t* drafts, const SparseDist* q_dists,
                                    const SamplingParams& sp, uint64_t& rng_state,
                                    const std::vector<int32_t>& history_before_drafts,
                                    StochasticVerifyResult& out_vr,
                                    std::string* err = nullptr);

  // Phase 13B: Tree speculative verification (exact greedy & lossless SpecInfer/Sequoia stochastic) + KV compaction.
  bool step_tree_greedy(const SpecTree& tree, int pos0,
                        std::vector<int32_t>& accepted_tokens_out,
                        int32_t& bonus_token_out, int& tap_row_out,
                        std::string* err = nullptr);
  bool step_tree_stochastic(const SpecTree& tree, const std::vector<SparseDist>& node_q_dists,
                            int pos0, const SamplingParams& sp, uint64_t& rng_state,
                            const std::vector<int32_t>& history_before_tree,
                            std::vector<int32_t>& accepted_tokens_out,
                            int32_t& bonus_token_out, int& tap_row_out,
                            std::string* err = nullptr);

  // Phase 12A: APEX uncertainty feedback (0.0=certain, 1.0=uncertain) to widen next-layer affinity prefetch.
  void set_apex_uncertainty(float unc) {
    apex_extra_budget_ = (unc >= 0.65f) ? 2 : ((unc >= 0.40f) ? 1 : 0);
  }

  // Scratch logits & Split-K attention buffers for MTP (reuses d_qkv_raw_ / d_mlp_out_ -> 0 extra VRAM!)
  float* d_scratch_logits() const { return d_qkv_raw_; }
  float* d_attn_split_buf() const { return d_attn_split_buf_; }
  float* h_batch_logits_buf() const { return h_batch_logits_; }

  // Fast batched prompt prefill for arbitrary prompt length `n_tokens` starting at `pos0`.
  // Automatically chunks into kMaxPrefillChunk (1024) or borrowed-VRAM chunks (<=4096).
  bool prefill_tokens(const int32_t* tokens, int n_tokens, int pos0,
                      int32_t* next_token_out, float* max_logit_out = nullptr,
                      std::string* err = nullptr,
                      bool compute_last_logits = true);

  // Zero-VRAM-cost host RAM snapshot of the 25 SWA layers' live 1024-token ring window
  // `[max(0, pos - kSwaWindow) .. pos - 1]` (~101 MiB INT8 / ~51 MiB TQ4, ~5 ms D2H/H2D).
  // Enables multi-turn KV prefix reuse even when a large trailing system/lorebook turn
  // exceeds `kSwaKvCap - kSwaWindow` (Global KV is linear up to max_ctx and remains intact).
  struct SwaKvSnapshot {
    int pos = 0;
    bool is_tq = false;
    bool is_fp16 = false;
    std::vector<uint8_t> data;
  };
  bool save_swa_kv_snapshot(int pos, SwaKvSnapshot& out) const;
  bool restore_swa_kv_snapshot(const SwaKvSnapshot& snap);

  // Phase 9B: Zero-permanent-VRAM bundled 27-layer Gemma 4 Vision Tower + multimodal prefill
  struct ImageSpan {
    int start_idx = 0;   // index into `tokens` (relative to 0)
    int n_tokens = 0;    // number of soft image tokens
    const float* emb_2816 = nullptr;
  };
  bool encode_image_file(const std::string& path, std::vector<float>& out_emb,
                         int& out_n_tokens, int& out_proc_w, int& out_proc_h,
                         double& out_ms, std::string* err = nullptr) const;
  bool encode_image_bytes(const uint8_t* data, size_t len, std::vector<float>& out_emb,
                          int& out_n_tokens, int& out_proc_w, int& out_proc_h,
                          double& out_ms, std::string* err = nullptr) const;
  bool prefill_multimodal(const int32_t* tokens, int n_tokens, int pos0,
                          const std::vector<ImageSpan>& images,
                          int32_t* next_token_out, float* max_logit_out = nullptr,
                          std::string* err = nullptr);

  // Device pointer to post-final-norm hidden states [n_logits_tail, 2816] from last step_token/step_batch.
  const float* d_tap_rows() const { return d_norm_; }

  // Accessors for MTP Assistant Drafter (shares target's embed_tokens and last SWA/Global KV caches!)
  const uint8_t* emb_u8() const { return emb_u8_; }
  const uint16_t* emb_scale() const { return emb_scale_; }
  const uint8_t* emb_u8_dev() const { return d_emb_u8_zc_; }
  const uint16_t* emb_scale_dev() const { return d_emb_scale_zc_; }

  // DFlash target-feature tap hooks & unnormed shared LM head (reuses target rot_in=256 + lm_head_)
  using PrefillTapCallback = std::function<void(const float* h_tap, int n_rows, int pos0)>;
  void enable_dflash_tap(const std::vector<int>& layer_ids, PrefillTapCallback cb = nullptr);
  void set_dflash_prefill_cb(PrefillTapCallback cb) { dflash_prefill_cb_ = std::move(cb); }
  const float* d_dflash_tap() const { return d_dflash_tap_; }
  int dflash_num_taps() const { return static_cast<int>(dflash_tap_layers_.size()); }
  void run_lm_head_batch_argmax(const float* d_hidden, int n_rows, int32_t* h_out_toks) const;
  void run_lm_head_batch_logits(const float* d_hidden, int n_rows, float* h_out_logits,
                                float softcap = spec::kFinalLogitSoftcap) const;
  cudaStream_t main_stream() const { return stream_main_; }
  struct SharedKvView {
    const int8_t* k_i8 = nullptr;
    const __half* k_sc = nullptr;
    const int8_t* v_i8 = nullptr;
    const __half* v_sc = nullptr;
    const uint8_t* k_tq4 = nullptr;
    const __half* k_qjl_sc = nullptr;
    const uint8_t* v_tq4 = nullptr;
    bool is_tq = false;
    const float* k_norm = nullptr;
    int n_kv = 0;
    int hd = 0;
    int kv_cap = 0;
    int window = 0;
    bool k_eq_v = false;
  };
  SharedKvView shared_kv_view(int layer) const;

  // Utility: check whether any NaN/Inf appeared in last token residual (debug)
  bool check_finite_residual(bool* is_finite_out, float* l2_out = nullptr);

  const EngineStats& stats() const { return stats_; }
  EngineStats& stats_mut() { return stats_; }
  const EngineConfig& config() const { return cfg_; }
  void reset_profile() { stats_.prof = LayerProfile{}; }

 private:
  struct DevPlain8 {
    uint8_t* u8 = nullptr;
    uint16_t* s_row = nullptr;
    uint8_t* q4_qs = nullptr;
    uint16_t* q4_sc = nullptr;
    uint8_t* q6_ql = nullptr;
    uint8_t* q6_qh = nullptr;
    uint16_t* q6_sc = nullptr;
    uint32_t* out_signs = nullptr;
    uint32_t* sign_in = nullptr;  // may alias shared layer sign buffer
    int M = 0;
    int K = 0;
    int rot_in = 1;
    int rot_out = 1;
    bool is_q4() const { return q4_qs != nullptr; }
    bool is_q6() const { return q6_ql != nullptr; }
  };

  struct HostExpert {
    const uint32_t* gu_streams = nullptr;
    const uint16_t* gu_s_row = nullptr;
    const uint32_t* gu_out_signs = nullptr;
    const uint32_t* gu_sign_in = nullptr;
    const uint32_t* dn_streams = nullptr;
    const uint16_t* dn_s_row = nullptr;
    const uint32_t* dn_out_signs = nullptr;
    const uint32_t* dn_sign_in = nullptr;
    const uint8_t* gu_q2_qs = nullptr;
    const uint16_t* gu_q2_sc = nullptr;
    const uint8_t* dn_q2_qs = nullptr;
    const uint16_t* dn_q2_sc = nullptr;
    float gu_unit = 0.0f;
    float dn_unit = 0.0f;
    uint64_t gu_stream_bytes = 0;
    uint64_t dn_stream_bytes = 0;
    uint64_t gu_out_sign_bytes = 0;
    uint64_t dn_out_sign_bytes = 0;
    uint64_t dn_in_sign_bytes = 0;
    uint8_t* pinned_blob = nullptr;  // Contiguous 64B-aligned blob inside h_exp_arena_ (if allocated)
    uint64_t blob_bytes = 0;
    uint8_t* pinned_q2_blob = nullptr;  // Contiguous 64B-aligned Q2_LM blob inside h_q2_arena_
    uint64_t q2_blob_bytes = 0;
    int64_t calib_freq = 0;
    uint64_t learned_freq = 0;
    CodeType gu_code = CodeType::None;
    CodeType dn_code = CodeType::None;
    bool in_vram = false;
  };

  struct DevExpert {
    uint32_t* gu_streams = nullptr;
    uint16_t* gu_s_row = nullptr;
    uint32_t* gu_out_signs = nullptr;
    uint32_t* dn_streams = nullptr;
    uint16_t* dn_s_row = nullptr;
    uint32_t* dn_out_signs = nullptr;
    uint32_t* dn_sign_in = nullptr;
    uint32_t* gu_sign_in = nullptr;  // points to layer's shared d_exp_gu_sign_in
    uint8_t* gu_q2_qs = nullptr;
    uint16_t* gu_q2_sc = nullptr;
    uint8_t* dn_q2_qs = nullptr;
    uint16_t* dn_q2_sc = nullptr;
    float gu_unit = 0.0f;
    float dn_unit = 0.0f;
    CodeType gu_code = CodeType::None;
    CodeType dn_code = CodeType::None;
    int slot_idx = -1;
    bool is_q2 = false;
    bool resident = false;
  };

  struct CacheSlot {
    uint8_t* ptr = nullptr;
    uint64_t cap_bytes = 0;
    int bucket = 0;      // 0: (t4,t4), 1: (t4,t5)/(t5,t4), 2: (t5,t5)
    int layer = -1;
    int exp = -1;
    float score = 0.0f;
    uint64_t last_step = 0;
  };

  struct LayerWeights {
    bool is_global = false;
    int n_kv = 0;
    int hd = 0;
    int rot_pairs = 0;
    float rope_theta = 10000.0f;
    float layer_scalar = 1.0f;

    // Attention
    float* d_attn_norm = nullptr;
    float* d_attn_post_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    uint32_t* d_q_sign_in = nullptr;
    uint32_t* d_o_sign_in = nullptr;
    DevPlain8 q_proj;
    DevPlain8 k_proj;
    DevPlain8 v_proj;  // unused on global k_eq_v layers
    DevPlain8 qkv_concat;  // contiguous [Q; K; (V)] for single 410+ GB/s plain8 GEMV/GEMM!
    DevPlain8 o_proj;

    // Shared MLP
    float* d_ffn_norm = nullptr;
    float* d_ffn_post_norm = nullptr;
    float* d_ffn_post_norm_1 = nullptr;
    float* d_ffn_post_norm_2 = nullptr;
    float* d_ffn_pre_norm_2 = nullptr;
    uint32_t* d_mlp_gu_sign_in = nullptr;
    uint32_t* d_mlp_dn_sign_in = nullptr;
    DevPlain8 mlp_gate;
    DevPlain8 mlp_up;
    DevPlain8 mlp_gu_concat;  // contiguous [gate; up] for single 410+ GB/s plain8 GEMV/GEMM!
    DevPlain8 mlp_down;

    // Router
    uint16_t* d_router_proj_bf16 = nullptr;
    float* d_router_scale = nullptr;
    float* d_per_expert_scale = nullptr;

    // Experts
    uint32_t* d_exp_gu_sign_in = nullptr;
    HostExpert host_exp[spec::kNumExperts];
    DevExpert dev_exp[spec::kNumExperts];
    float exp_score[spec::kNumExperts] = {};
    uint64_t exp_last_step[spec::kNumExperts] = {};
    int32_t exp_miss_streak[spec::kNumExperts] = {};

    // KV Cache (default INT8 + single-buffer k_eq_v on Global; optional legacy FP16 via --kv-fp16)
    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
    int8_t* d_k_i8 = nullptr;
    __half* d_k_sc = nullptr;
    int8_t* d_v_i8 = nullptr;
    __half* d_v_sc = nullptr;
    uint8_t* d_k_tq4 = nullptr;
    __half* d_k_qjl_sc = nullptr;
    uint8_t* d_v_tq4 = nullptr;
    int kv_cap = 0;
    int window = 0;
  };

  void run_plain8(const DevPlain8& w, const float* d_x, float* d_y);
  void run_dense_gemv_a8(const DevPlain8& w, const int8_t* d_x_i8, const float* d_x_sc,
                         const int32_t* d_x_sum, float* d_y, cudaStream_t s);
  void run_dense_mm_a8(const DevPlain8& w, int R, const int8_t* d_x_i8, const float* d_x_sc,
                       const int32_t* d_x_sum, float* d_y, cudaStream_t s);
  void run_cpu_expert_batch(int layer, const int32_t* ids, const float* weights, int count,
                            float w_max, float w_rank2,
                            const float* h_moe_in_f32, const int8_t* h_moe_in_i8,
                            float h_moe_sc, int32_t h_moe_sum, float* h_moe_sum_out);
  bool should_skip_cold_case(int layer, int e, float w, float w_max, float w_rank2,
                             const int8_t* x_i8, float x_sc, const int outlier_blks[4]);

  EngineConfig cfg_;
  EngineStats stats_;
  FitqFile ff_;
  ColdQ2Sidecar cold_q2_;
  cpu::SpinPool* pool_ = nullptr;
  int cur_pos_ = 0;

  // Streams / events
  cudaStream_t stream_main_ = nullptr;
  cudaStream_t stream_d2h_ = nullptr;
  cudaStream_t stream_pcie_ = nullptr;
  cudaEvent_t ev_router_done_ = nullptr;
  cudaEvent_t ev_moe_in_ready_ = nullptr;
  cudaEvent_t ev_cpu_sum_sent_ = nullptr;
  cudaEvent_t ev_pcie_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_gpu_stage_done_[2] = {nullptr, nullptr};
  cudaEvent_t ev_layer_stage_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_layer_stage_done_[2] = {nullptr, nullptr};

  // Non-layer weights
  const uint8_t* emb_u8_ = nullptr;
  const uint16_t* emb_scale_ = nullptr;
  const uint8_t* d_emb_u8_zc_ = nullptr;
  const uint16_t* d_emb_scale_zc_ = nullptr;
  void* emb_u8_reg_ = nullptr;
  void* emb_scale_reg_ = nullptr;
  int emb_dim_ = spec::kHiddenSize;
  float* d_final_norm_ = nullptr;
  uint32_t* d_lm_sign_in_ = nullptr;
  DevPlain8 lm_head_;
  std::vector<int32_t> lm_short_to_vocab_;  // empty = full 262K vocab; else size == lm_head_.M
  std::vector<int32_t> lm_vocab_to_short_;  // empty = full 262K vocab; else size == spec::kVocabSize (-1 if omitted)
  int32_t lm_to_vocab(int32_t lid) const {
    if (lm_short_to_vocab_.empty()) return lid;
    return (lid >= 0 && lid < static_cast<int32_t>(lm_short_to_vocab_.size()))
               ? lm_short_to_vocab_[static_cast<size_t>(lid)]
               : lid;
  }
  int32_t vocab_to_lm(int32_t gid) const {
    if (lm_vocab_to_short_.empty()) return gid;
    return (gid >= 0 && gid < static_cast<int32_t>(lm_vocab_to_short_.size()))
               ? lm_vocab_to_short_[static_cast<size_t>(gid)]
               : -1;
  }
  void remap_dist_to_vocab(SparseDist& dist) const {
    if (lm_short_to_vocab_.empty()) return;
    for (auto& item : dist.items) item.id = lm_to_vocab(item.id);
  }

  std::vector<LayerWeights> layers_;

  // Device arena tracking (single free list of allocations)
  std::vector<void*> dev_allocs_;
  void* d_alloc(size_t bytes);

  // Device scratch activations
  float* d_x_ = nullptr;          // [2816]
  float* d_norm_ = nullptr;       // [2816]
  float* d_qkv_raw_ = nullptr;    // [9216] contiguous Q+K+(V)
  float* d_q_raw_ = nullptr;      // alias into d_qkv_raw_
  float* d_k_raw_ = nullptr;      // [2048] (exact path)
  float* d_v_raw_ = nullptr;      // [2048] (exact path)
  float* d_q_rot_ = nullptr;      // [8192]
  float* d_attn_out_ = nullptr;   // [8192]
  float* d_o_out_ = nullptr;      // [2816]
  float* d_mlp_gu_raw_ = nullptr; // [4224] contiguous gate+up
  float* d_mlp_gate_ = nullptr;   // alias into d_mlp_gu_raw_[0..2111]
  float* d_mlp_up_ = nullptr;     // alias into d_mlp_gu_raw_[2112..4223]
  float* d_mlp_act_ = nullptr;    // [2112]
  float* d_mlp_out_ = nullptr;    // [2816]
  float* d_moe_in_ = nullptr;     // [2816]
  float* d_moe_sum_ = nullptr;    // [2816]
  float* d_moe_tmp_ = nullptr;    // [2816]
  float* d_moe_each_ = nullptr;   // [8 * 2816] deterministic per-expert outputs
  float* d_exp_gu_ = nullptr;     // [8 * 1408]
  float* d_exp_act_ = nullptr;    // [704]
  float* d_rot_f32_ = nullptr;    // [8192]
  float* d_y_rot_ = nullptr;      // [8192]
  int8_t* d_x_i8_ = nullptr;      // [8192]
  float* d_x_sc_ = nullptr;       // [1]
  int32_t* d_x_sum_ = nullptr;    // [1]
  float* d_dn_rot_f32_ = nullptr; // [704] dedicated expert down rotation buffer
  int8_t* d_dn_x_i8_ = nullptr;   // [8 * 704]
  float* d_dn_x_sc_ = nullptr;    // [8]
  int32_t* d_dn_x_sum_ = nullptr; // [8]
  int32_t* d_top_ids_ = nullptr;  // [8]
  float* d_top_w_ = nullptr;      // [8]
  float* d_router_tmp_ = nullptr;    // [2816]
  float* d_router_logits_ = nullptr; // [128]
  float* d_lm_blk_val_ = nullptr;
  int32_t* d_lm_blk_idx_ = nullptr;
  float* d_lm_out_val_ = nullptr;
  int32_t* d_lm_out_idx_ = nullptr;
  float* d_attn_split_buf_ = nullptr;  // [16 * kAttnMaxSplits * (512 + 2)] for long-ctx Split-K attention

  // Double-buffered PCIe staging slots + batched MoE descriptors
  uint8_t* d_stage_[2] = {nullptr, nullptr};
  uint64_t stage_cap_bytes_ = 0;
  bool stage_slot_used_[2] = {false, false};
  uint8_t* h_stage_[2] = {nullptr, nullptr};
  void* d_batched_work_ = nullptr;
  int32_t* d_work_sub_idx_ = nullptr;   // 4 * max_work_items
  int32_t* d_pair_to_work_ = nullptr;   // max_pairs
  void* d_row_map_ = nullptr;           // kMaxVerifyRows * sizeof(RowPairMap)
  int32_t* d_staged_toks_ = nullptr;    // kStageTokRing * kMaxPrefillChunk
  float* d_staged_ws_ = nullptr;        // kStageTokRing * kMaxPrefillChunk
  void* h_batched_work_ = nullptr;
  int32_t* h_work_sub_idx_ = nullptr;
  int32_t* h_pair_to_work_ = nullptr;
  void* h_row_map_ = nullptr;
  int32_t* h_staged_toks_ = nullptr;
  float* h_staged_ws_ = nullptr;
  int stage_tok_slot_ = 0;
  static constexpr int kMaxBatchedPairs = 4096;  // Phase 7D: fits inside existing 68 MiB Union Arena A!
  static constexpr int kMaxBatchedWork = 512;
  static constexpr int kMaxVerifyWork = 128;
  static constexpr int kMaxVerifyPairs = 128;
  static constexpr int kMaxPrefillWaves = 16;
  static constexpr int kMaxPrefillTiles = 512;
  static constexpr int kNumPfTileLists = 32;  // {gu4, gu5, dn4, dn5} x {32,64,128} + q2(5) + t6(5) + t3p5(5) + t3(5)
  static constexpr int kMaxBorrowPrefillChunk = 4096;
  static constexpr int kStageTokRing = 128;

  // Phase 13A/13B: Single coalesced verify H2D blob + tree metadata
  void* d_verify_blob_ = nullptr;
  void* h_verify_blob_ = nullptr;
  size_t verify_blob_bytes_ = 0;
  size_t vb_off_work_ = 0, vb_off_sub_ = 0, vb_off_p2w_ = 0, vb_off_rmap_ = 0;
  int32_t* d_tree_pos_ = nullptr;
  uint16_t* d_tree_mask_ = nullptr;
  int32_t* d_tree_path_ = nullptr;
  int32_t* h_tree_pos_ = nullptr;
  uint16_t* h_tree_mask_ = nullptr;
  int32_t* h_tree_path_ = nullptr;
  const int32_t* active_tree_pos_ = nullptr;
  const uint16_t* active_tree_mask_ = nullptr;
  int active_tree_R_ = 0;
  void compact_kv_tree(int pos0, const int32_t* path, int n_acc);

  // Phase 5/6: Prefill fused FITQ Tensor Core MoE descriptor buffers
  void* d_pf_descs_ = nullptr;          // 128 * sizeof(PrefillExpDesc)
  void* d_pf_tiles_ = nullptr;          // kNumPfTileLists * kMaxPrefillTiles * sizeof(PrefillTileRef)
  int32_t* d_pf_toks_ = nullptr;        // kMaxBatchedPairs
  float* d_pf_ws_ = nullptr;            // kMaxBatchedPairs
  int32_t* d_pf_p2e_ = nullptr;         // kMaxBatchedPairs
  void* h_pf_descs_ = nullptr;          // kMaxPrefillWaves * 128 * sizeof(PrefillExpDesc)
  void* h_pf_tiles_ = nullptr;          // kMaxPrefillWaves * kNumPfTileLists * kMaxPrefillTiles * sizeof(PrefillTileRef)
  int32_t* h_pf_toks_ = nullptr;        // kMaxPrefillWaves * kMaxBatchedPairs
  float* h_pf_ws_ = nullptr;            // kMaxPrefillWaves * kMaxBatchedPairs
  int32_t* h_pf_p2e_ = nullptr;         // kMaxPrefillWaves * kMaxBatchedPairs

  // Phase 5/6: Contiguous pinned RAM arena holding all 3,840 experts (~11.5 GiB) + Q2_LM arena (6.0 GiB)
  uint8_t* h_exp_arena_ = nullptr;
  size_t h_exp_arena_bytes_ = 0;
  bool experts_pinned_ = false;
  uint8_t* h_q2_arena_ = nullptr;
  size_t h_q2_arena_bytes_ = 0;
  bool q2_pinned_ = false;
  uint8_t* exp_slab_ = nullptr;
  size_t exp_slab_bytes_ = 0;
  uint64_t exp_hit_counts_[spec::kNumLayers][spec::kNumExperts] = {};

  // Phase 6: Borrowed-VRAM 2-layer lookahead prefill (R<=4096 with sub-chunked attention)
  struct ColdRun {
    const uint8_t* h_src = nullptr;
    size_t dst_off = 0;
    size_t bytes = 0;
  };
  struct PrefillBorrowCtx {
    bool active = false;
    bool q2_borrow = false;
    size_t borrow_first = 0;
    int max_R = 0;
    float* d_x_big = nullptr;
    float* d_mlp_out_big = nullptr;
    float* d_moe_sum_big = nullptr;
    int8_t* d_x_i8_big = nullptr;
    float* d_x_sc_big = nullptr;
    int32_t* d_x_sum_big = nullptr;
    uint8_t* d_layer_stage[2] = {nullptr, nullptr};
    size_t stage_bytes = 0;
    bool stage_used[2] = {false, false};
    std::array<std::vector<ColdRun>, spec::kNumLayers> cold_runs;
    std::array<std::array<size_t, spec::kNumExperts>, spec::kNumLayers> cold_off{};
  };
  float* h_pf_embed_big_ = nullptr;
  int32_t* h_pf_top_ids_big_ = nullptr;
  float* h_pf_top_w_big_ = nullptr;
  void ensure_borrow_host_buffers();
  bool enter_prefill_borrow(int R_big, PrefillBorrowCtx& ctx);
  void exit_prefill_borrow(PrefillBorrowCtx& ctx);
  bool prefill_chunk_borrowed(PrefillBorrowCtx& ctx, const int32_t* tokens, int R, int pos0,
                              int n_logits_tail, bool layer0_already_staged,
                              bool prefetch_next_layer0,
                              int32_t* next_tokens_out, float* max_logits_out,
                              std::string* err);

  // Dynamic zero-stall 4-slot pipelined async LRFU cache (BG stager ring + stream_pcie_!)
  static constexpr int kPromRing = 4;
  struct PromSlot {
    uint8_t* h_buf = nullptr;
    cudaEvent_t ev_done = nullptr;
    std::atomic<int> state{0};  // 0=FREE, 1=COPYING_BG, 2=READY_DMA, 3=DMA_INFLIGHT
    int layer = -1;
    int exp = -1;
    int cache_slot = -1;
    uint64_t bytes = 0;
  };
  PromSlot prom_ring_[kPromRing];
  cudaEvent_t ev_main_before_promote_ = nullptr;
  std::vector<CacheSlot> cache_slots_;
  uint64_t global_step_ = 0;
  int64_t total_promotions_ = 0;

  // Background host memcpy stager thread (drains prom_q_ into prom_ring_[r].h_buf at full speed!)
  std::thread promote_thread_;
  std::mutex promote_mtx_;
  std::condition_variable promote_cv_;
  bool promote_stop_ = false;
  bool prefill_borrow_active_ = false;  // Owned by the inference thread.
  int prom_q_[kPromRing * 2] = {};
  int prom_q_head_ = 0;
  int prom_q_tail_ = 0;
  void start_promote_thread();
  void stop_promote_thread();
  void promote_worker_loop();
  void drain_all_promotions();

  // Helpers for dynamic LRFU promotion & FITQ 1.0 GPU code dispatch
  static inline uint8_t fitq_gpu_code(CodeType c) {
    switch (c) {
      case CodeType::T4:   return 0;
      case CodeType::T5:   return 1;
      case CodeType::T6:   return 3;
      case CodeType::T3P5: return 4;
      case CodeType::T3:   return 5;
      default:             return 0xFF;
    }
  }
  static bool is_fitq_gpu_supported(CodeType c) { return fitq_gpu_code(c) != 0xFF; }
  static bool gpu_supported(const HostExpert& he) {
    return is_fitq_gpu_supported(he.gu_code) && is_fitq_gpu_supported(he.dn_code);
  }
  static int expert_bucket(CodeType gu_c, CodeType dn_c) {
    const CodeSpec* sg = code_spec(gu_c);
    const CodeSpec* sd = code_spec(dn_c);
    const int ws = (sg ? sg->W : 32) * 2 + (sd ? sd->W : 32);
    if (ws <= 96) return 0;   // up to (t4, t4)
    if (ws <= 112) return 1;  // up to (t5, t4)
    if (ws <= 128) return 2;  // up to (t5, t5) / (t6, t4)
    return 4;                 // (t6, t5) / (t6, t6) — bucket 3 stays reserved for Q2_LM
  }
  static inline double code_cpu_cost_weight(CodeType c) {
    switch (c) {
      case CodeType::T3P5: return 0.95;
      case CodeType::T4:   return 1.00;
      case CodeType::T3:   return 1.15;
      case CodeType::T5:   return 1.25;
      case CodeType::T6:   return 1.45;
      default:             return 1.00;
    }
  }
  static inline double expert_cpu_cost_weight(CodeType gu_c, CodeType dn_c) {
    return 2.0 * code_cpu_cost_weight(gu_c) + code_cpu_cost_weight(dn_c);
  }
  void poll_async_promote(bool launch_dmas = true, int cur_layer = -1);
  void maybe_promote_expert(int layer, int exp, const int32_t* protected_ids, int n_prot, int min_streak = 2);
  void record_and_prefetch_affinity(int layer, const int32_t* top_ids, int R, bool is_verify);
  void calibrate_roofline();

  // Phase 12A: DuoServe-MoE inter-layer affinity (RAM-only, 0 VRAM), Farthest-Future pin & APEX budget
  std::vector<uint16_t> affinity_mat_;  // [29 * 128 * 128] saturating co-occurrence counts
  uint8_t affinity_top_[spec::kNumLayers - 1][spec::kNumExperts][4];
  uint8_t affinity_w_[spec::kNumLayers - 1][spec::kNumExperts][4];
  uint64_t exp_future_pin_[spec::kNumLayers][spec::kNumExperts] = {};
  int32_t prev_layer_top2_[spec::kMaxVerifyRows][2] = {};
  int apex_extra_budget_ = 0;
  float case_act_ema_[spec::kNumLayers] = {};

  // Phase 12B: FreeToken measured hardware Roofline model (us / GB/s)
  double hw_pcie_gbps_ = 22.0;
  double hw_cpu_fitq_a_ = 45.0;
  double hw_cpu_fitq_b_ = 30.0;
  double hw_cpu_q2_a_ = 25.0;
  double hw_cpu_q2_b_ = 16.0;

  // Optional DFlash multi-layer target feature tap (1.03 MiB VRAM for verify R<=16, pinned RAM for prefill)
  std::vector<int> dflash_tap_layers_;
  int dflash_layer_to_slot_[spec::kNumLayers] = {};
  float* d_dflash_tap_ = nullptr;
  float* h_dflash_tap_ = nullptr;
  PrefillTapCallback dflash_prefill_cb_;
  bool in_prefill_ = false;

  // Pinned host buffers for low-latency hybrid GPU<->CPU exchange
  int32_t* h_top_ids_ = nullptr;
  float* h_top_w_ = nullptr;
  float* h_moe_in_ = nullptr;       // [2816]
  float* h_cpu_moe_sum_ = nullptr;  // [2816]
  bool cpu_sum_inflight_ = false;
  float* h_embed_row_ = nullptr;    // [2816]
  int32_t* h_next_tok_ = nullptr;
  float* h_max_logit_ = nullptr;
  float* h_logits_ = nullptr;       // aliases h_batch_logits_[0..V-1] (0 extra alloc)
  float* h_batch_logits_ = nullptr; // [16 * 262144] pinned host buffer for stochastic MTP/DFlash verify (16 MiB RAM)
  void* h_verify_pkts_ = nullptr;   // [16] StochCandPacket (~131 KiB pinned RAM for lossless verify compaction)
  int32_t* h_verify_rep_ = nullptr; // [16 * 256] repeat-penalty IDs (16 KiB pinned RAM)
  int32_t* h_verify_pos0_ = nullptr;  // 4 B pinned host pos0 staging for verify CUDA Graphs
  int32_t* d_verify_pos0_ = nullptr;  // 4 B device pos0 pointer for verify CUDA Graphs
  void clear_verify_graphs();
  std::unordered_map<uint64_t, cudaGraphExec_t> verify_pre_moe_graphs_;
  std::unordered_map<uint64_t, cudaGraphExec_t> verify_post_router_graphs_;
  bool verify_graph_warned_ = false;
  uint8_t* h_promote_bounce_ = nullptr;  // 5 MiB pinned host bounce buffer for truly async H2D promote

  // CPU scratch buffers (per-expert)
  std::vector<float> cpu_x_rot_;
  std::vector<int8_t> cpu_x_i8_;
  std::vector<float> cpu_gu_out_;
  std::vector<float> cpu_act_;
  std::vector<float> cpu_dn_out_;
};

}  // namespace g4x
