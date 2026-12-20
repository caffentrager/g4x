#include "loader/gguf_min.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

namespace g4x {
namespace {

struct Cursor {
  const uint8_t* p = nullptr;
  const uint8_t* end = nullptr;
  bool ok = true;

  template <typename T>
  T read() {
    T v{};
    if (!ok || p + sizeof(T) > end) {
      ok = false;
      return v;
    }
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }

  std::string read_str() {
    const uint64_t n = read<uint64_t>();
    if (!ok || p + n > end) {
      ok = false;
      return {};
    }
    std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
    p += n;
    return s;
  }

  void skip_val(uint32_t t) {
    switch (t) {
      case 0: case 1: case 7: p += 1; break;
      case 2: case 3: p += 2; break;
      case 4: case 5: case 6: p += 4; break;
      case 8: {
        const uint64_t n = read<uint64_t>();
        if (!ok || p + n > end) { ok = false; return; }
        p += n;
        break;
      }
      case 9: {
        const uint32_t et = read<uint32_t>();
        const uint64_t cnt = read<uint64_t>();
        for (uint64_t i = 0; i < cnt && ok; ++i) skip_val(et);
        break;
      }
      case 10: case 11: case 12: p += 8; break;
      default: ok = false; break;
    }
    if (p > end) ok = false;
  }
};

}  // namespace

void GgufFile::close() {
  if (base_ && size_ > 0) {
    munmap(base_, size_);
    base_ = nullptr;
    size_ = 0;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  data_start_ = 0;
  tensors_.clear();
}

bool GgufFile::open(const char* path, std::string* err) {
  close();
  fd_ = ::open(path, O_RDONLY);
  if (fd_ < 0) {
    if (err) *err = std::string("gguf: failed to open ") + path;
    return false;
  }
  struct stat st{};
  if (fstat(fd_, &st) != 0 || st.st_size < 24) {
    if (err) *err = "gguf: invalid file size";
    close();
    return false;
  }
  size_ = static_cast<size_t>(st.st_size);
  void* m = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (m == MAP_FAILED) {
    if (err) *err = "gguf: mmap failed";
    close();
    return false;
  }
  base_ = static_cast<uint8_t*>(m);

  Cursor c{base_, base_ + size_, true};
  if (std::memcmp(c.p, "GGUF", 4) != 0) {
    if (err) *err = "gguf: bad magic";
    close();
    return false;
  }
  c.p += 4;
  const uint32_t ver = c.read<uint32_t>();
  const uint64_t n_tensors = c.read<uint64_t>();
  const uint64_t n_kv = c.read<uint64_t>();
  if (!c.ok || ver < 2 || ver > 3) {
    if (err) *err = "gguf: unsupported version";
    close();
    return false;
  }

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv && c.ok; ++i) {
    const std::string key = c.read_str();
    const uint32_t t = c.read<uint32_t>();
    if (key == "general.alignment" && t == 4) {
      alignment = c.read<uint32_t>();
    } else {
      c.skip_val(t);
    }
  }
  if (!c.ok) {
    if (err) *err = "gguf: failed parsing KV header";
    close();
    return false;
  }

  for (uint64_t i = 0; i < n_tensors && c.ok; ++i) {
    GgufTensor gt;
    gt.name = c.read_str();
    gt.ndim = c.read<uint32_t>();
    for (uint32_t d = 0; d < gt.ndim && d < 4; ++d) gt.dims[d] = c.read<uint64_t>();
    for (uint32_t d = 4; d < gt.ndim; ++d) (void)c.read<uint64_t>();
    gt.type = static_cast<GgmlType>(c.read<uint32_t>());
    gt.offset = c.read<uint64_t>();
    if (c.ok) tensors_.emplace(gt.name, std::move(gt));
  }
  if (!c.ok) {
    if (err) *err = "gguf: failed parsing tensor table";
    close();
    return false;
  }

  const uint64_t pos = static_cast<uint64_t>(c.p - base_);
  data_start_ = (pos + alignment - 1) & ~(alignment - 1);
  return true;
}

const GgufTensor* GgufFile::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return (it == tensors_.end()) ? nullptr : &it->second;
}

}  // namespace g4x
