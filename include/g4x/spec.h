#pragma once

#include <cstdint>

namespace g4x::spec {

// Gemma 4 26B-A4B-it geometry (karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw)
inline constexpr int kNumLayers = 30;
inline constexpr int kHiddenSize = 2816;
inline constexpr int kSharedFfnSize = 2112;
inline constexpr int kExpertFfnSize = 704;
inline constexpr int kNumExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kVocabSize = 262144;

// Attention geometry (25 sliding-window + 5 global k_eq_v layers)
inline constexpr int kNumHeads = 16;
inline constexpr int kSwaKvHeads = 8;
inline constexpr int kSwaHeadDim = 256;
inline constexpr int kSwaWindow = 1024;
inline constexpr int kMaxVerifyRows = 16;
inline constexpr int kMaxPrefillChunk = 1024;
inline constexpr int kSwaKvCap = kSwaWindow + kMaxPrefillChunk;  // 2048: protects live ring slots for R<=1024 prefill & verify!
inline constexpr float kSwaRopeTheta = 10000.0f;

inline constexpr int kGlobalKvHeads = 2;
inline constexpr int kGlobalHeadDim = 512;
inline constexpr float kGlobalRopeTheta = 1000000.0f;
inline constexpr float kGlobalPartialRotary = 0.25f;
inline constexpr int kGlobalRotPairs = 64;
inline constexpr bool kGlobalKEqV = true;

constexpr bool is_global_layer(int layer) { return (layer % 6) == 5; }

inline constexpr int head_dim_for_layer(int layer) {
  return is_global_layer(layer) ? kGlobalHeadDim : kSwaHeadDim;
}
inline constexpr int kv_heads_for_layer(int layer) {
  return is_global_layer(layer) ? kGlobalKvHeads : kSwaKvHeads;
}

// Numerics
inline constexpr float kRmsNormEps = 1e-6f;
inline constexpr float kFinalLogitSoftcap = 30.0f;
inline constexpr float kAttnScale = 1.0f;  // Gemma 4 uses unscaled QK^T

// Target hardware constants (RTX 3070 8GB sm_86 + Ryzen 5 5600 Zen 3 6C/12T)
inline constexpr int kGpuSms = 46;
inline constexpr int kCpuPhysCores = 6;
inline constexpr uint64_t kVramBudgetBytes = 7400ULL << 20;

}  // namespace g4x::spec
