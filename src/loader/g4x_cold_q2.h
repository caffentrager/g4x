#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "g4x/fitq_format.h"

namespace g4x {
namespace cpu { class SpinPool; }

struct ColdQ2ExpertView {
  const uint8_t* gu_qs = nullptr;
  const uint16_t* gu_sc = nullptr;
  const uint8_t* dn_qs = nullptr;
  const uint16_t* dn_sc = nullptr;
};

// Persistent mmap sidecar holding Q2_LM (2.25 bpw, G=64, integer Lloyd-Max {-10,-3,+3,+10})
// compressed copies of all 3,840 MoE experts for ultra-fast Zen 3 AVX2 cold-RAM execution.
// Original model.fitq and VRAM-resident hot experts remain 100% untouched exact 4.5bpw FITQ.
class ColdQ2Sidecar {
 public:
  static constexpr int kGroupSize = 64;
  static constexpr int kLayers = 30;
  static constexpr int kExperts = 128;
  static constexpr int kGuM = 1408;
  static constexpr int kGuK = 2816;
  static constexpr int kDnM = 2816;
  static constexpr int kDnK = 704;

  static constexpr size_t kGuQsBytes = static_cast<size_t>(kGuM) * (kGuK / 4);          // 991,232 B
  static constexpr size_t kGuScBytes = static_cast<size_t>(kGuM) * (kGuK / 64) * 2;     // 123,904 B
  static constexpr size_t kDnQsBytes = static_cast<size_t>(kDnM) * (kDnK / 4);          // 495,616 B
  static constexpr size_t kDnScBytes = static_cast<size_t>(kDnM) * (kDnK / 64) * 2;     //  61,952 B
  static constexpr size_t kExpertBytes = kGuQsBytes + kGuScBytes + kDnQsBytes + kDnScBytes;  // 1,672,704 B
  static constexpr size_t kHeaderBytes = 64;

  ColdQ2Sidecar() = default;
  ~ColdQ2Sidecar() { close(); }

  ColdQ2Sidecar(const ColdQ2Sidecar&) = delete;
  ColdQ2Sidecar& operator=(const ColdQ2Sidecar&) = delete;

  bool open_or_build(const std::string& model_dir, const FitqFile& ff, cpu::SpinPool& pool,
                     bool rebuild = false, bool verbose = true, std::string* err = nullptr);
  void close();

  bool is_open() const { return base_ != nullptr; }
  uint64_t file_size() const { return file_size_; }

  ColdQ2ExpertView expert_view(int layer, int exp) const;

 private:
  uint8_t* base_ = nullptr;
  uint64_t file_size_ = 0;
  int fd_ = -1;
};

}  // namespace g4x
