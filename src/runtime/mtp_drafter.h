#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "runtime/gemma4_engine.h"

namespace g4x {

class MtpDrafter {
 public:
  MtpDrafter() = default;
  ~MtpDrafter() { unload(); }

  MtpDrafter(const MtpDrafter&) = delete;
  MtpDrafter& operator=(const MtpDrafter&) = delete;

  bool load(const char* gguf_path, std::string* err = nullptr,
            const std::vector<int32_t>* shortlist_ids = nullptr);
  void unload();

  bool is_loaded() const { return loaded_; }
  bool has_shortlist() const { return d_short_to_vocab_ != nullptr; }
  int vocab_eff() const { return v_eff_; }
  size_t vram_bytes() const { return vram_bytes_; }
  double load_sec() const { return load_sec_; }

  // Draft up to `max_k` tokens following `anchor` at position `pos0`, reading target's
  // post-final-norm hidden state `d_tap_row` ([2816] on GPU) and target KV caches at layers 28 & 29
  // up to `seen = pos0 - 1`. Stops early if top-1 draft probability < `p_min` (when p_min > 0).
  // Returns number of drafted tokens appended to `out_tokens` (0..max_k).
  int draft_tokens(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                   int pos0, int max_k, float p_min,
                   std::vector<int32_t>& out_tokens,
                   double* draft_ms_out = nullptr);

  // Stochastic drafting for lossless Leviathan et al. speculative rejection sampling (temp > 0).
  // Reuses target's d_scratch_logits() (0 extra VRAM!) and h_batch_logits_buf().
  // `history` must end with `anchor`. Returns number of drafted tokens (0..max_k).
  int draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                              int pos0, int max_k, const SamplingParams& sp, uint64_t& rng_state,
                              const std::vector<int32_t>& history,
                              int32_t eos_id, int32_t turn_end_id,
                              std::vector<int32_t>& out_tokens,
                              std::vector<SparseDist>& out_q_dists,
                              double* draft_ms_out = nullptr);

  // Phase 13B: Batched Tree-MTP drafting (B <= 4 frontier nodes, R <= max_nodes <= 16).
  bool draft_tree(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                  int pos0, int max_nodes, int max_depth, SpecTree& out_tree,
                  double* draft_ms_out = nullptr);
  bool draft_tree_stochastic(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                             int pos0, int max_nodes, int max_depth,
                             const SamplingParams& sp, uint64_t& rng_state,
                             const std::vector<int32_t>& history,
                             int32_t eos_id, int32_t turn_end_id,
                             SpecTree& out_tree, std::vector<SparseDist>& out_q_dists,
                             double* draft_ms_out = nullptr);

  // APEX adaptive stochastic MTP horizon feedback (100% lossless; trims wasted verify rows when acc is low).
  void observe_stochastic_accepted(int acc, int drafted) {
    if (drafted <= 0) return;
    const float r = std::min(1.0f, std::max(0.0f, static_cast<float>(acc) / static_cast<float>(drafted)));
    stoch_acc_ema_ = 0.80f * stoch_acc_ema_ + 0.20f * r;
  }
  void reset_stochastic_ema() { stoch_acc_ema_ = 0.45f; }

 private:
  struct DevQ4 {
    uint8_t* qs = nullptr;   // [M, K/2] 16-byte aligned
    __half* sc = nullptr;    // [M, K/32]
    int M = 0;
    int K = 0;
  };

  struct Layer {
    bool is_global = false;
    int target_kv_layer = 28;
    int n_q = 16;
    int n_kv = 8;
    int hd = 256;
    int rot_pairs = 128;
    int window = 1024;
    float layer_scalar = 1.0f;

    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffw_norm = nullptr;

    DevQ4 wq;
    DevQ4 wo;
    DevQ4 ffn_gu;  // concatenated [gate; up] = [16384, 1024]
    DevQ4 ffn_down;
  };

  static constexpr int kNumLayers = 4;
  static constexpr int kDim = 1024;
  static constexpr int kFfn = 8192;
  static constexpr int kBackbone = 2816;
  static constexpr int kVocab = 262144;
  static constexpr int kMaxTreeB = 4;

  bool loaded_ = false;
  int v_eff_ = kVocab;
  int32_t* d_short_to_vocab_ = nullptr;
  std::vector<int32_t> h_short_to_vocab_;
  std::vector<int32_t> vocab_to_short_;  // -1 if not in shortlist (only used if FR-Spec active)
  float stoch_acc_ema_ = 0.45f;
  size_t vram_bytes_ = 0;
  double load_sec_ = 0.0;

  void* d_slab_ = nullptr;
  DevQ4 pre_proj_;
  DevQ4 post_proj_;
  DevQ4 lm_head_;
  float* d_out_norm_ = nullptr;
  Layer layers_[kNumLayers];

  // Scratch device buffers (sized for B <= 4 batched Tree-MTP!)
  void* d_scratch_ = nullptr;
  float* d_in_ = nullptr;        // [4 * 5632] = [embed(2816), h(2816)]
  float* d_hs_ = nullptr;        // [4 * 1024]
  float* d_q_raw_ = nullptr;     // [4 * 8192]
  float* d_q_rot_ = nullptr;     // [4 * 8192]
  float* d_att_ = nullptr;       // [4 * 8192]
  float* d_tmp_ = nullptr;       // [4 * 1024]
  float* d_ff_gu_ = nullptr;     // [4 * 16384]
  float* d_xn_ = nullptr;        // [4 * 1024]
  int8_t* d_xq_ = nullptr;       // [4 * 8192]
  float* d_xd_ = nullptr;        // [4 * 256]
  int32_t* d_xs_ = nullptr;      // [4 * 256]
  float* d_blk_val_ = nullptr;   // [4 * 512 * 3]
  int32_t* d_blk_idx_ = nullptr; // [4 * 512 * 3]
  float* d_blk_lse_ = nullptr;   // [4 * 512]
  int32_t* d_out_tok_ = nullptr; // [4 * 3]
  float* d_out_prob_ = nullptr;  // [4 * 3]
  int32_t* d_pos_seen_ = nullptr;  // [2] = {pos0, seen} for CUDA Graph indirect RoPE/GQA!
  void* d_loop_state_ = nullptr;   // MtpLoopState for CUDA 13.1 Conditional WHILE graph!
  int32_t* d_cur_tok_ = nullptr;   // [4] for zero-copy embed inside stochastic/tree graph
  int32_t* d_rep_ids_ = nullptr;   // [256] deduplicated repeat-penalty ids
  float* d_max_out_ = nullptr;     // [1] max logit for GPU cutoff compaction
  float* d_front_h_[2] = {nullptr, nullptr};  // [4 * 2816] ping-pong parent hidden states for Tree-MTP

  // Pinned host buffers for zero-stall 11 KiB embed H2D & 8-byte result D2H
  float* h_emb_ = nullptr;       // [2816]
  int32_t* h_tok_ = nullptr;     // [4 * 3]
  float* h_prob_ = nullptr;      // [4 * 3]
  int32_t* h_pos_seen_ = nullptr;
  void* h_loop_state_ = nullptr;   // MtpLoopState
  int32_t* h_cur_tok_ = nullptr;   // [4]
  int32_t* h_rep_ids_ = nullptr;
  void* h_stoch_pkt_ = nullptr;    // [4] StochCandPacket (~33 KiB)

  // Single-launch CUDA 13.1 Conditional WHILE Graph (executes ALL 1..max_k steps, skips final post_proj!)
  cudaGraph_t graph_loop_ = nullptr;
  cudaGraphExec_t graph_loop_exec_ = nullptr;
  const int8_t* cap_loop_kv_swa_ = nullptr;
  const int8_t* cap_loop_kv_glob_ = nullptr;
  const uint8_t* cap_loop_emb_u8_ = nullptr;
  bool cond_graph_failed_ = false;

  // Single-launch CUDA Graph capturing the entire 4-layer MTP draft step + LM head + post_proj!
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  const int8_t* cap_kv_swa_ = nullptr;
  const int8_t* cap_kv_glob_ = nullptr;

  // Second CUDA Graph for stochastic MTP drafting (full Q4_0 LM logits -> target scratch buffer, 0 extra VRAM!)
  cudaGraph_t graph_stoch_ = nullptr;
  cudaGraphExec_t graph_stoch_exec_ = nullptr;
  const int8_t* cap_stoch_kv_swa_ = nullptr;
  const int8_t* cap_stoch_kv_glob_ = nullptr;
  float* cap_stoch_d_logits_ = nullptr;
  float* cap_stoch_h_logits_ = nullptr;
  const uint8_t* cap_stoch_emb_u8_ = nullptr;

  // Phase 13.5: CUDA Graphs for Skinny Tree-MTP drafting (B=1 and B=2 frontier nodes)
  cudaGraph_t graph_tree_[2] = {nullptr, nullptr};
  cudaGraphExec_t graph_tree_exec_[2] = {nullptr, nullptr};
  const int8_t* cap_tree_kv_swa_ = nullptr;
  const int8_t* cap_tree_kv_glob_ = nullptr;
  const uint8_t* cap_tree_emb_u8_ = nullptr;
};

}  // namespace g4x
