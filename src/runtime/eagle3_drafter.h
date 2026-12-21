#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "runtime/gemma4_engine.h"

namespace g4x {

class Eagle3Drafter {
 public:
  Eagle3Drafter() = default;
  ~Eagle3Drafter() { unload(); }

  Eagle3Drafter(const Eagle3Drafter&) = delete;
  Eagle3Drafter& operator=(const Eagle3Drafter&) = delete;

  bool load(const std::string& model_dir, int max_ctx, bool rebuild_q4 = false,
            std::string* err = nullptr);
  void unload();

  bool is_loaded() const { return loaded_; }
  size_t vram_bytes() const { return vram_bytes_; }
  double load_sec() const { return load_sec_; }
  int draft_vocab_size() const { return draft_vocab_; }
  const std::vector<int>& target_layer_ids() const { return target_layer_ids_; }

  void reset_kv();

  // Feed prompt tokens [0..R-1] and their target aux hidden states [R, 3 * 2816] (host buffer from prefill callback).
  // Injects pairs (tok[i+1], fc(tap[i])) for i=0..R-2 into draft KV slots [pos0..pos0+R-2],
  // and caches fc(tap[R-1]) in d_pending_h_ for the next draft step 0 paired with anchor=next_tok.
  void inject_prefill_from_host(const Gemma4Engine& target, const int32_t* tokens,
                                const float* h_tap, int R, int pos0);

  // After target verifies [anchor, draft_0, ..., draft_{k-1}] and accepts `acc` drafts:
  // updates draft KV slots [pos0 .. pos0+acc-1] using exact target tap rows 0..acc-1
  // (paired with anchor_prev -> draft_0..draft_{acc-1}) and sets d_pending_h_ = fc(tap[acc]).
  // Note: slot `pos0 - 1` was already written with (anchor, pending_h) during drafting!
  void inject_verified_from_device(const Gemma4Engine& target, const int32_t* h_accepted_drafts,
                                   const float* d_tap_rows, int acc, int pos0);

  // Greedy autoregressive EAGLE-3 drafting up to `max_k` tokens following `anchor` at `pos0`.
  // Stops early if cumulative top-1 probability < `p_min`.
  int draft_tokens(const Gemma4Engine& target, int32_t anchor, int pos0, int max_k, float p_min,
                   std::vector<int32_t>& out_tokens, double* draft_ms_out = nullptr);

  // Lossless stochastic EAGLE-3 drafting for Leviathan et al. rejection sampling (temp > 0).
  int draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, int pos0, int max_k,
                              const SamplingParams& sp, uint64_t& rng_state,
                              const std::vector<int32_t>& history,
                              int32_t eos_id, int32_t turn_end_id,
                              std::vector<int32_t>& out_tokens,
                              std::vector<SparseDist>& out_q_dists,
                              double* draft_ms_out = nullptr);

  void observe_stochastic_accepted(int acc, int drafted) {
    if (drafted <= 0) return;
    const float r = std::min(1.0f, std::max(0.0f, static_cast<float>(acc) / static_cast<float>(drafted)));
    stoch_acc_ema_ = 0.80f * stoch_acc_ema_ + 0.20f * r;
  }
  void reset_stochastic_ema() { stoch_acc_ema_ = 0.45f; }

 private:
  struct DevQ4 {
    uint8_t* qs = nullptr;
    __half* sc = nullptr;
    int M = 0;
    int K = 0;
  };

  void run_project_tap_batch(const float* d_tap_in, int R, float* d_h_out, cudaStream_t s);
  void run_inject_pairs(const Gemma4Engine& target, const int32_t* h_toks,
                        const float* d_h_rows, int R, int kv_pos0, cudaStream_t s,
                        int tok_slot_off = 0);
  void run_single_step_core(const Gemma4Engine& target, const int32_t* d_tok_id, int32_t h_tok_id,
                            const float* d_h_in, int kv_pos, bool need_lm_head,
                            cudaStream_t s);

  static constexpr int kDim = 2816;
  static constexpr int kInter = 2112;
  static constexpr int kNumQ = 16;
  static constexpr int kNumKv = 8;
  static constexpr int kHd = 256;
  static constexpr int kQDim = kNumQ * kHd;     // 4096
  static constexpr int kKvDim = kNumKv * kHd;   // 2048
  static constexpr int kVocab = 262144;
  static constexpr int kMaxChunk = 64;

  bool loaded_ = false;
  int draft_vocab_ = 32000;
  int n_taps_ = 3;
  int kv_cap_ = 8192;
  float rope_theta_ = 10000.0f;
  float rms_eps_ = 1e-6f;
  float stoch_acc_ema_ = 0.45f;
  size_t vram_bytes_ = 0;
  double load_sec_ = 0.0;
  std::vector<int> target_layer_ids_;
  std::vector<int32_t> h_d2t_vocab_;
  std::vector<int32_t> vocab_to_draft_;  // [262144] -> draft index or -1
  bool has_pending_h_ = false;
  bool prefill_carry_valid_ = false;
  int kv_max_written_ = 0;
  std::vector<float> h_prefill_carry_;  // [kDim] fc(tap[last]) carried across multi-chunk prefill
  std::vector<float> h_emb_fallback_;   // CPU embedding fallback if zero-copy GPU mapping failed

  void* d_slab_ = nullptr;
  DevQ4 fc_;
  DevQ4 q_proj_, k_proj_, v_proj_, o_proj_;
  DevQ4 gate_proj_, up_proj_, down_proj_;
  DevQ4 lm_head_;
  float* d_in_norm_ = nullptr;
  float* d_h_norm_ = nullptr;
  float* d_post_attn_norm_ = nullptr;
  float* d_final_norm_ = nullptr;
  int32_t* d_d2t_vocab_ = nullptr;

  // INT8 per-head KV cache (single layer, ring buffer of kv_cap_)
  int8_t* d_k_i8_ = nullptr;
  __half* d_k_sc_ = nullptr;
  int8_t* d_v_i8_ = nullptr;
  __half* d_v_sc_ = nullptr;

  // Scratch buffers
  void* d_scratch_ = nullptr;
  float* d_pending_h_ = nullptr;   // [kDim]
  float* d_h_cur_ = nullptr;       // [kDim]
  float* d_h_next_ = nullptr;      // [kDim]
  float* d_emb_ = nullptr;         // [kMaxChunk * kDim]
  float* d_res_ = nullptr;         // [kDim]
  float* d_mid_ = nullptr;         // [kDim]
  float* d_q_ = nullptr;           // [kQDim]
  float* d_k_ = nullptr;           // [kMaxChunk * kKvDim]
  float* d_v_ = nullptr;           // [kMaxChunk * kKvDim]
  float* d_attn_ = nullptr;        // [kQDim]
  float* d_o_ = nullptr;           // [kDim]
  float* d_gate_ = nullptr;        // [kInter]
  float* d_up_ = nullptr;          // [kInter]
  float* d_down_ = nullptr;        // [kDim]
  float* d_tap_tmp_ = nullptr;     // [kMaxChunk * 3 * kDim]
  float* d_h_tmp_ = nullptr;       // [kMaxChunk * kDim]
  int8_t* d_xq_ = nullptr;         // [kMaxChunk * 3 * kDim]
  float* d_xd_ = nullptr;          // [kMaxChunk * 3 * (kDim/32)]
  int32_t* d_xs_ = nullptr;        // [kMaxChunk * 3 * (kDim/32)]
  float* d_blk_val_ = nullptr;     // [kE3LmMaxBlocks]
  int32_t* d_blk_idx_ = nullptr;   // [kE3LmMaxBlocks]
  float* d_blk_lse_ = nullptr;     // [kE3LmMaxBlocks]
  int32_t* d_out_tok_ = nullptr;   // [1]
  float* d_out_prob_ = nullptr;    // [1]
  int32_t* d_tok_in_ = nullptr;    // [kMaxChunk]
  float* d_logits_ = nullptr;      // [draft_vocab_]
  float* d_stoch_bmax_ = nullptr;  // [256]
  float* d_stoch_max_ = nullptr;   // [1]
  void* d_stoch_pkt_ = nullptr;    // StochCandPacket
  int32_t* d_rep_ids_ = nullptr;   // [4096]

  // Pinned host staging
  int32_t* h_tok_out_ = nullptr;
  float* h_prob_out_ = nullptr;
  int32_t* h_toks_in_ = nullptr;
  int32_t* h_rep_ids_ = nullptr;
  void* h_stoch_pkt_ = nullptr;
};

}  // namespace g4x
