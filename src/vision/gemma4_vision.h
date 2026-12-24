#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "g4x/fitq_format.h"

namespace g4x::vision {

inline constexpr size_t kMaxImages = 8;
inline constexpr int kVitLayers = 27;
inline constexpr int kVitDim = 1152;
inline constexpr int kVitFfn = 4304;
inline constexpr int kVitHeads = 16;
inline constexpr int kVitHeadDim = 72;
inline constexpr int kVitPatch = 16;
inline constexpr int kVitPool = 3;
inline constexpr int kVitMaxSoft = 280;
inline constexpr int kVitPosSize = 10240;
inline constexpr float kVitRopeTheta = 100.0f;
inline constexpr float kVitEps = 1e-6f;

inline constexpr int32_t kBoiTokenId = 255999;    // <|image>
inline constexpr int32_t kImageTokenId = 258880;  // <|image|>
inline constexpr int32_t kEoiTokenId = 258882;    // <image|>

struct VisionResult {
  int orig_w = 0;
  int orig_h = 0;
  int proc_w = 0;
  int proc_h = 0;
  int n_soft_tokens = 0;
  double encode_ms = 0.0;
  std::vector<float> emb_2816;  // [n_soft_tokens * 2816]
};

bool decode_base64(const std::string& in, std::vector<uint8_t>& out);

// Load PNG / JPEG / PPM(P6) from disk or memory, run the 27-layer Gemma 4 Vision Tower
// directly from model.fitq using temporary on-demand VRAM (0 permanent VRAM retained!).
bool encode_image_file(const FitqFile& ff, const std::string& path,
                       VisionResult& out, std::string* err = nullptr);

bool encode_image_bytes(const FitqFile& ff, const uint8_t* data, size_t len,
                        VisionResult& out, std::string* err = nullptr);

}  // namespace g4x::vision
