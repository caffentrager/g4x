#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "g4x/fitq_format.h"

namespace g4x {

namespace cpu {
class SpinPool;
}

// Persistent pre-converted rotated dense sidecar (v2) storing:
// - Q4_0_MR (4.50 bpw, block=32): w = fp16(sc) * (2*q - 15), q in [0..15]
//   ql[b*16 + j] = (q[j] & 0xF) | ((q[16+j] & 0xF) << 4)
// - Q6_0 (6.50 bpw, block=32): w = fp16(sc) * (u - 32), u in [0..63]
//   ql[b*16 + j] = (u[j] & 0xF) | ((u[16+j] & 0xF) << 4)
//   qh[b*8  + j] = ((u[j]>>4)&3) | (((u[8+j]>>4)&3)<<2) | (((u[16+j]>>4)&3)<<4) | (((u[24+j]>>4)&3)<<6)
struct Q4PackView {
  int32_t M = 0;
  int32_t K = 0;
  const uint8_t* qs = nullptr;   // [M, K/2] bytes (64B-aligned)
  const uint16_t* sc = nullptr;  // [M, K/32] FP16 scales (64B-aligned)
};

struct Q6PackView {
  int32_t M = 0;
  int32_t K = 0;
  const uint8_t* ql = nullptr;   // [M, K/2] bytes (64B-aligned)
  const uint8_t* qh = nullptr;   // [M, K/4] bytes (64B-aligned)
  const uint16_t* sc = nullptr;  // [M, K/32] FP16 scales (64B-aligned)
};

void pack_plain8_rows_q4_mr(const uint8_t* u8, const uint16_t* s_row, int n_rows, int K,
                            uint8_t* qs_out, uint16_t* sc_out);

void pack_plain8_rows_q6(const uint8_t* u8, const uint16_t* s_row, int n_rows, int K,
                         uint8_t* ql_out, uint8_t* qh_out, uint16_t* sc_out);

class Q4Sidecar {
 public:
  Q4Sidecar() = default;
  ~Q4Sidecar();

  Q4Sidecar(const Q4Sidecar&) = delete;
  Q4Sidecar& operator=(const Q4Sidecar&) = delete;

  bool open_or_build(const FitqFile& ff, const std::string& sidecar_path,
                     cpu::SpinPool& pool, bool force_rebuild, bool verbose,
                     std::string* err = nullptr);

  void close();

  bool is_open() const { return base_ != nullptr; }
  bool was_built() const { return built_; }
  uint64_t file_size() const { return file_size_; }
  double build_sec() const { return build_sec_; }

  bool find(const std::string& name, Q4PackView& out) const;
  bool find_q6(const std::string& name, Q6PackView& out) const;

 private:
  bool try_open_valid(const FitqFile& ff, const std::string& sidecar_path, std::string* reason);

  struct EntryView {
    uint32_t kind = 0;  // 1=Q4_0_MR, 2=Q6_0
    int32_t M = 0;
    int32_t K = 0;
    const uint8_t* ql = nullptr;
    const uint8_t* qh = nullptr;
    const uint16_t* sc = nullptr;
  };

  uint8_t* base_ = nullptr;
  uint64_t file_size_ = 0;
  int fd_ = -1;
  bool built_ = false;
  double build_sec_ = 0.0;
  std::vector<EntryView> views_;
  std::unordered_map<std::string, size_t> by_name_;
};

}  // namespace g4x
