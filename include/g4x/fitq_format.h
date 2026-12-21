#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace g4x {

enum class CodeType : uint8_t {
  None = 0,
  T2 = 1,
  T2P5 = 2,
  T3 = 3,
  T3P5 = 4,
  T4 = 5,
  T5 = 6,
  T6 = 7,
};

enum class StorageKind : uint8_t {
  Unknown = 0,
  Packed,
  Plain8,
  Int8Row,
  PackedRow,
  Exact,
  Signs,
};

enum class ExactDtype : uint8_t {
  Unknown = 0,
  BOOL,
  U8,
  I8,
  U16,
  I16,
  U32,
  I32,
  U64,
  I64,
  F16,
  BF16,
  F32,
  F64,
  F8_E4M3,
  F8_E5M2,
};

struct CodeSpec {
  const char* name = "";
  CodeType code = CodeType::None;
  int V = 4;
  int L = 32;
  int kS = 8;
  int W = 16;         // u32 words per 256-value ring (16x16 tile)
  int W_c = 16;       // coarse stream u32 words
  int kS_c = 0;       // coarse bits per step (split-trellis)
  int f_bits = 0;     // fine bits per weight (split-trellis)
  int sc = 0;         // coarse scale multiplier
  int delta = 0;      // fine step multiplier
  int c256 = 0;       // exact integer numerator of centre = c256 / 256.0
  float centre = 0.f;
  bool is_split = false;
  bool is_q2 = false;
};

const CodeSpec* code_spec(CodeType code);
const CodeSpec* code_spec_by_name(const char* name);

struct PartSpan {
  uint64_t offset = 0;
  uint64_t nbytes = 0;
};

struct TensorRecord {
  std::string name;
  StorageKind kind = StorageKind::Unknown;
  CodeType code = CodeType::None;
  ExactDtype dtype = ExactDtype::Unknown;
  int layer = -1;
  int ndim = 0;
  int64_t shape[4] = {0, 0, 0, 0};
  int64_t n = 0;  // for signs records
  int rot_in = 1;
  int rot_out = 1;
  float unit = 0.0f;
  float centre = 0.0f;
  std::string sign_in_name;

  bool has_streams = false;
  bool has_u8 = false;
  bool has_s_row = false;
  bool has_scale = false;
  bool has_out_signs = false;
  bool has_data = false;
  bool has_bits = false;

  PartSpan streams{};
  PartSpan u8{};
  PartSpan s_row{};
  PartSpan scale{};
  PartSpan out_signs{};
  PartSpan data{};
  PartSpan bits{};
};

class FitqFile {
 public:
  FitqFile() = default;
  ~FitqFile();

  FitqFile(const FitqFile&) = delete;
  FitqFile& operator=(const FitqFile&) = delete;
  FitqFile(FitqFile&& other) noexcept;
  FitqFile& operator=(FitqFile&& other) noexcept;

  bool open(const char* path, std::string* err = nullptr);
  void close();

  bool is_open() const { return base_ != nullptr; }
  uint64_t file_size() const { return file_size_; }
  uint64_t header_bytes() const { return header_bytes_; }
  uint64_t payload_offset() const { return payload_offset_; }
  size_t num_tensors() const { return records_.size(); }
  const std::vector<TensorRecord>& records() const { return records_; }

  const TensorRecord* find(const std::string& name) const;
  const uint8_t* raw_base() const { return base_; }
  const uint8_t* part_ptr(const PartSpan& sp) const { return payload_ + sp.offset; }

 private:
  uint8_t* base_ = nullptr;
  uint8_t* payload_ = nullptr;
  uint64_t file_size_ = 0;
  uint64_t header_bytes_ = 0;
  uint64_t payload_offset_ = 0;
  int fd_ = -1;
  std::vector<TensorRecord> records_;
  std::unordered_map<std::string, size_t> by_name_;
};

// Exact FP16/BF16 conversion helpers
float fp16_bits_to_f32(uint16_t bits);
float bf16_bits_to_f32(uint16_t bits);

// FITQ 1.0 §6.2-6.3 reference constants
inline constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
inline constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Decodes one 16x16 tile (256 uint8 values in row-major order) matching FITQ 1.0 bit-for-bit.
bool decode_ring_256_ref(const uint32_t* tile_words, CodeType code, uint8_t q_out[256]);

// Orthonormal FWHT in FP64 (divides each block of size `block` by sqrt(block)).
void fwht_f64_ref(double* x, int n, int block);

// Input rotation: x_rot = FWHT_{rot_in}(D(sign_in) * x)
void rot_in_f64_ref(const double* x, const uint32_t* sign_in, int K, int rot_in, double* x_rot_out);

// Inverse output rotation: y = D(out_signs) * FWHT_{rot_out}(y_rot)
void inv_rot_out_f64_ref(const double* y_rot, const uint32_t* out_signs, int M, int rot_out, double* y_out);

// Full matrix-vector products y = R_out^-1(W_rot * R_in(x)) in FP64.
// Exact §6.7 rotated weight rounding:
//   packed: float(float((float(q) - float(centre)) * unit) * fp16_to_f32(s_row[r]))
//   plain8: fp16_to_f32(s_row[r]) * (float(u8[r*K+c]) - 128.0f)
void packed_matvec_f64_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                           const uint32_t* sign_in, const uint32_t* out_signs,
                           float unit, int rot_in, int rot_out,
                           int M, int K, const float* x, double* y_out);

void packed_matvec_rot_f64_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, const float* x_rot, double* y_rot_out);

void packed_matvec_a8_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                          float unit, int M, int K,
                          const int8_t* x_i8, float x_scale, int32_t x_sum,
                          int32_t* acc_out, float* y_rot_out);

void plain8_matvec_f64_ref(const uint8_t* u8_w, const uint16_t* s_row,
                           const uint32_t* sign_in, const uint32_t* out_signs,
                           int rot_in, int rot_out,
                           int M, int K, const float* x, double* y_out);

void plain8_matvec_rot_f64_ref(const uint8_t* u8_w, const uint16_t* s_row,
                               int M, int K, const float* x_rot, double* y_rot_out);

void plain8_matvec_a8_ref(const uint8_t* u8_w, const uint16_t* s_row,
                          int M, int K,
                          const int8_t* x_i8, float x_scale, int32_t x_sum,
                          int32_t* acc_out, float* y_rot_out);

// Row lookup for int8row tensors (e.g. embed_tokens).
void int8row_lookup_f32_ref(const uint8_t* u8_table, const uint16_t* scales,
                            int64_t row_idx, int d, float* out_f32);

}  // namespace g4x
