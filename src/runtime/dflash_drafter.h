#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/gemma4_engine.h"

namespace g4x {

struct DFlashBlockController {
  float ema_acc = 4.0f;
  int zero_streak = 0;
  int min_block = 3;
  int max_block = 16;

  explicit DFlashBlockController(int max_b = 16, int min_b = 3)
      : min_block(std::max(2, std::min(min_b, max_b))),
        max_block(std::max(2, std::min(max_b, spec::kMaxVerifyRows))) {}

  int next_block(int rem_tokens) const {
    const int target = (zero_streak >= 2)
                           ? min_block
                           : static_cast<int>(std::lround(ema_acc)) + 2;
    const int clamped = std::max(min_block, std::min(max_block, target));
    return std::max(2, std::min({clamped, spec::kMaxVerifyRows, rem_tokens + 1}));
  }

  void observe(int accepted_drafts) {
    ema_acc = 0.65f * ema_acc + 0.35f * static_cast<float>(accepted_drafts);
    zero_streak = (accepted_drafts == 0) ? (zero_streak + 1) : 0;
  }
};

class DFlashDrafter {
 public:
  DFlashDrafter() = default;
  ~DFlashDrafter() { unload(); }

  DFlashDrafter(const DFlashDrafter&) = delete;
  DFlashDrafter& operator=(const DFlashDrafter&) = delete;

  static int vram_reserve_mib(int max_ctx);
  bool load(const std::string& model_dir, int max_ctx, bool rebuild_q4 = false, std::string* err = nullptr);
  void unload();

  bool is_loaded() const { return loaded_; }
  size_t vram_bytes() const { return vram_bytes_; }
  double load_sec() const { return load_sec_; }
  int block_size() const { return kBlockSize; }
  int mask_token_id() const { return kMaskTokenId; }
  const std::vector<int>& target_layer_ids() const { return target_layer_ids_; }

  void reset_kv();

  // Inject `n_rows` committed context token features `[n_rows, 6 * 2816]` into DFlash INT8 KV cache at `pos0..pos0+n_rows-1`.
  void inject_from_device(const Gemma4Engine& target, const float* d_tap_rows, int n_rows, int pos0);
  void inject_from_host(const Gemma4Engine& target, const float* h_tap_rows, int n_rows, int pos0);

  // Parallel block diffusion greedy draft: proposes `block_size - 1` tokens following `anchor` at `pos0`.
  // Does NOT permanently commit noise KV into cache; caller injects the `acc + 1` accepted rows after target verify.
  int draft_tokens(const Gemma4Engine& target, int32_t anchor, int pos0, int block_size,
                   std::vector<int32_t>& out_tokens, double* draft_ms_out = nullptr);

  // Lossless stochastic drafting for Leviathan et al. rejection sampling (temp > 0).
  int draft_tokens_stochastic(const Gemma4Engine& target, int32_t anchor, int pos0, int block_size,
                              const SamplingParams& sp, uint64_t& rng_state,
                              const std::vector<int32_t>& history,
                              int32_t eos_id, int32_t turn_end_id,
                              std::vector<int32_t>& out_tokens,
                              std::vector<SparseDist>& out_q_dists,
                              double* draft_ms_out = nullptr);

 private:
  struct DevQ4 {
    uint8_t* qs = nullptr;
    uint16_t* sc = nullptr;
    int M = 0;
    int K = 0;
  };

  struct Layer {
    bool is_causal = true;
    int window = 2048;
    int kv_cap = 2080;

    float* d_attn_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;

    DevQ4 qkv;      // [6144, 2816] = [Q(4096); K(1024); V(1024)]
    DevQ4 o_proj;   // [2816, 4096]
    DevQ4 mlp_gu;   // [11264, 2816] = [gate(5632); up(5632)]
    DevQ4 mlp_down; // [2816, 5632]

    int8_t* d_k_i8 = nullptr;
    __half* d_k_sc = nullptr;
    int8_t* d_v_i8 = nullptr;
    __half* d_v_sc = nullptr;
  };

  void run_inject_tap(const float* d_tap_rows, int n_rows, int pos0, cudaStream_t s);
  void run_noise_backbone(const Gemma4Engine& target, int32_t anchor, int pos0, int K, cudaStream_t s);

  static constexpr int kNumLayers = 5;
  static constexpr int kDim = 2816;
  static constexpr int kFfn = 5632;
  static constexpr int kNumQ = 32;
  static constexpr int kNumKv = 8;
  static constexpr int kHd = 128;
  static constexpr int kQDim = kNumQ * kHd;    // 4096
  static constexpr int kKvDim = kNumKv * kHd;  // 1024
  static constexpr int kBlockSize = 16;
  static constexpr int kMaskTokenId = 4;
  static constexpr int kSwaWindow = 2048;
  static constexpr int kSwaKvCap = 2080;
  static constexpr float kEps = 1e-6f;
  static constexpr int kMaxInjectChunk = 1024;

  bool loaded_ = false;
  size_t vram_bytes_ = 0;
  double load_sec_ = 0.0;
  int max_ctx_ = 16384;
  int kv_len_ = 0;
  std::vector<int> target_layer_ids_{1, 6, 11, 17, 22, 27};

  void* d_w_slab_ = nullptr;
  void* d_kv_slab_ = nullptr;
  void* d_scratch_ = nullptr;

  DevQ4 fc_;
  float* d_hidden_norm_ = nullptr;
  float* d_out_norm_ = nullptr;
  Layer layers_[kNumLayers];

  // Scratch buffers for noise drafting (K<=16) and context injection (chunk<=1024)
  float* d_tap_tmp_ = nullptr;    // [1024 * 6 * 2816] (or smaller? Wait: allocate [256 * 6 * 2816] = 16.5 MiB!)
  float* d_ctx_h_ = nullptr;      // [256 * 2816]
  float* d_ctx_kv_ = nullptr;     // [256 * 2048]
  float* d_h_ = nullptr;          // [16 * 2816]
  float* d_qkv_ = nullptr;        // [16 * 6144]
  float* d_q_ = nullptr;          // [16 * 4096]
  float* d_k_noise_ = nullptr;    // [16 * 1024]
  float* d_v_noise_ = nullptr;    // [16 * 1024]
  float* d_att_ = nullptr;        // [16 * 4096]
  float* d_tmp_ = nullptr;        // [16 * 2816]
  float* d_gu_ = nullptr;         // [16 * 11264]
  float* d_out_h_ = nullptr;      // [16 * 2816]
  int8_t* d_xi8_ = nullptr;       // [256 * 16896] (reuse for inject & draft!)
  float* d_xsc_ = nullptr;        // [256]
  int32_t* d_toks_ = nullptr;     // [16]
  int32_t* h_toks_ = nullptr;     // pinned [16]
  float* h_emb_tmp_ = nullptr;    // pinned [16 * 2816] fallback when zero-copy unavailable
  static constexpr int kInjectMicro = 128;
};

}  // namespace g4x
