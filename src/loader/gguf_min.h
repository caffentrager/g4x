#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace g4x {

enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q2_K = 10,
  Q4_K = 12,
  BF16 = 30,
};

struct GgufTensor {
  std::string name;
  uint32_t ndim = 0;
  uint64_t dims[4] = {};
  GgmlType type = GgmlType::F32;
  uint64_t offset = 0;  // relative to data_start
};

class GgufFile {
 public:
  GgufFile() = default;
  ~GgufFile() { close(); }

  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  bool open(const char* path, std::string* err = nullptr);
  void close();

  const GgufTensor* find(const std::string& name) const;
  const uint8_t* tensor_ptr(const GgufTensor& t) const { return base_ + data_start_ + t.offset; }

 private:
  int fd_ = -1;
  uint8_t* base_ = nullptr;
  size_t size_ = 0;
  uint64_t data_start_ = 0;
  std::unordered_map<std::string, GgufTensor> tensors_;
};

}  // namespace g4x
