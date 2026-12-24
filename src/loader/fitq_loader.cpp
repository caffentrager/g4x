#include "g4x/fitq_format.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

#include "loader/json_min.h"

namespace g4x {
namespace {

constexpr std::array<CodeSpec, 7> kCodeSpecs = {{
    // FITQ 1.0 §6.2: unified low-bit SyAv family
    {"t2",   CodeType::T2,   4, 32,  8, 16, 16, 0, 0, 0, 0, 32347, 126.35546875f, false, false},
    {"t2p5", CodeType::T2P5, 4, 32, 10, 20, 20, 0, 0, 0, 0, 32347, 126.35546875f, false, false},
    {"t3",   CodeType::T3,   4, 32, 12, 24, 24, 0, 0, 0, 0, 32347, 126.35546875f, false, false},
    // FITQ 1.0 §6.3: unified V=4 split-trellis family
    {"t3p5", CodeType::T3P5, 4, 24, 14, 28, 12, 6, 2, 1, 4,  5376,  21.0f, true, true},
    {"t4",   CodeType::T4,   4, 32, 16, 32, 16, 8, 2, 1, 4,  7296,  28.5f, true, false},
    {"t5",   CodeType::T5,   4, 32, 20, 40, 16, 8, 3, 4, 7, 29312, 114.5f, true, false},
    {"t6",   CodeType::T6,   4, 32, 24, 48, 16, 8, 4, 4, 3, 28800, 112.5f, true, false},
}};

inline uint32_t read_u32_le(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint16_t read_u16_le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

constexpr uint64_t align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }

StorageKind parse_storage_kind(std::string_view s) {
  if (s == "packed") return StorageKind::Packed;
  if (s == "plain8") return StorageKind::Plain8;
  if (s == "int8row") return StorageKind::Int8Row;
  if (s == "packedrow") return StorageKind::PackedRow;
  if (s == "exact") return StorageKind::Exact;
  if (s == "signs") return StorageKind::Signs;
  return StorageKind::Unknown;
}

ExactDtype parse_exact_dtype(std::string_view s) {
  if (s == "BOOL") return ExactDtype::BOOL;
  if (s == "U8") return ExactDtype::U8;
  if (s == "I8") return ExactDtype::I8;
  if (s == "U16") return ExactDtype::U16;
  if (s == "I16") return ExactDtype::I16;
  if (s == "U32") return ExactDtype::U32;
  if (s == "I32") return ExactDtype::I32;
  if (s == "U64") return ExactDtype::U64;
  if (s == "I64") return ExactDtype::I64;
  if (s == "F16") return ExactDtype::F16;
  if (s == "BF16") return ExactDtype::BF16;
  if (s == "F32") return ExactDtype::F32;
  if (s == "F64") return ExactDtype::F64;
  if (s == "F8_E4M3") return ExactDtype::F8_E4M3;
  if (s == "F8_E5M2") return ExactDtype::F8_E5M2;
  return ExactDtype::Unknown;
}

// Validate the sizes consumed by the CPU decoders and GPU upload paths
// independently of whether each individual span fits in the mapping.
bool valid_parts(const TensorRecord& r) {
  if (r.kind == StorageKind::Exact && r.dtype == ExactDtype::BF16) {
    uint64_t remaining = r.data.nbytes / sizeof(uint16_t);
    for (int d = 0; d < r.ndim; ++d) {
      if (r.shape[d] <= 0) return false;
      remaining /= r.shape[d];
    }
    return r.has_data && remaining >= 1;
  }
  if (r.kind != StorageKind::Packed && r.kind != StorageKind::Plain8 &&
      r.kind != StorageKind::Int8Row) return true;
  if (r.ndim != 2 || r.shape[0] <= 0 || r.shape[1] <= 0 ||
      r.shape[0] > INT32_MAX || r.shape[1] > INT32_MAX) return false;
  const uint64_t m = r.shape[0], k = r.shape[1];
  if (r.has_out_signs && r.out_signs.nbytes != ((m + 31) / 32) * 4) return false;
  if (r.kind == StorageKind::Int8Row) {
    return r.has_u8 && r.u8.nbytes == m * k && r.has_scale && r.scale.nbytes == 2 * m;
  }
  if (!r.has_s_row || r.s_row.nbytes != 2 * m) return false;
  if (r.kind == StorageKind::Plain8) return r.has_u8 && r.u8.nbytes == m * k;
  const auto* cs = code_spec(r.code);
  return cs && r.has_streams && m % 16 == 0 && k % 16 == 0 &&
         r.streams.nbytes == (m / 16) * (k / 16) * cs->W * sizeof(uint32_t);
}

bool parse_span(const json_min::Value& v, PartSpan& out) {
  if (!v.is_array() || v.arr_val.size() != 2) return false;
  if (!v.arr_val[0].is_int() || !v.arr_val[1].is_int()) return false;
  if (v.arr_val[0].int_val < 0 || v.arr_val[1].int_val < 0) return false;
  out.offset = static_cast<uint64_t>(v.arr_val[0].int_val);
  out.nbytes = static_cast<uint64_t>(v.arr_val[1].int_val);
  return true;
}

inline uint32_t extract_window_ring(const uint32_t* words, int nw, int ns, int kS_step, int L, int t) {
  const int B = ns * kS_step;
  int s0 = (t + 1) * kS_step - L;
  s0 %= B;
  if (s0 < 0) s0 += B;
  if (B == 32 * nw) {
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint64_t hi = words[j];
    const uint64_t lo = words[(j + 1 == nw) ? 0 : (j + 1)];
    const uint64_t comb = (hi << 32) | lo;
    const uint64_t mask = (L == 32) ? 0xFFFFFFFFULL : ((1ULL << L) - 1ULL);
    return static_cast<uint32_t>((comb >> (64 - off - L)) & mask);
  }
  uint32_t acc = 0;
  for (int k = 0; k < L; ++k) {
    int pos = s0 + k;
    if (pos >= B) pos -= B;
    const uint32_t bit = (words[pos >> 5] >> (31 - (pos & 31))) & 1u;
    acc = (acc << 1) | bit;
  }
  return acc;
}

inline uint32_t extract_fine_word(const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 2) {
    return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  }
  if (f_bits == 4) {
    return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  }
  // f_bits == 3 (§6.3: 8 steps packed across 3 u32 words per lane)
  const int g = t >> 3;
  const int s = t & 7;
  const uint32_t w0 = wf[3 * g];
  const uint32_t w1 = wf[3 * g + 1];
  const uint32_t w2 = wf[3 * g + 2];
  switch (s) {
    case 0: return w0 & 0x07070707u;
    case 1: return (w0 >> 3) & 0x07070707u;
    case 2: return w1 & 0x07070707u;
    case 3: return (w1 >> 3) & 0x07070707u;
    case 4: return w2 & 0x07070707u;
    case 5: return (w2 >> 3) & 0x07070707u;
    case 6: return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
    default: return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
  }
}

void set_err(std::string* err, const char* msg) {
  if (err) *err = msg;
}

}  // namespace

const CodeSpec* code_spec(CodeType code) {
  const auto idx = static_cast<size_t>(code);
  if (idx == 0 || idx > kCodeSpecs.size()) return nullptr;
  return &kCodeSpecs[idx - 1];
}

const CodeSpec* code_spec_by_name(const char* name) {
  if (!name) return nullptr;
  const std::string_view sv(name);
  for (const auto& cs : kCodeSpecs) {
    if (sv == cs.name) return &cs;
  }
  return nullptr;
}

FitqFile::~FitqFile() { close(); }

FitqFile::FitqFile(FitqFile&& other) noexcept
    : base_(other.base_),
      payload_(other.payload_),
      file_size_(other.file_size_),
      header_bytes_(other.header_bytes_),
      payload_offset_(other.payload_offset_),
      fd_(other.fd_),
      records_(std::move(other.records_)),
      by_name_(std::move(other.by_name_)) {
  other.base_ = nullptr;
  other.payload_ = nullptr;
  other.file_size_ = 0;
  other.header_bytes_ = 0;
  other.payload_offset_ = 0;
  other.fd_ = -1;
}

FitqFile& FitqFile::operator=(FitqFile&& other) noexcept {
  if (this != &other) {
    close();
    base_ = other.base_;
    payload_ = other.payload_;
    file_size_ = other.file_size_;
    header_bytes_ = other.header_bytes_;
    payload_offset_ = other.payload_offset_;
    fd_ = other.fd_;
    records_ = std::move(other.records_);
    by_name_ = std::move(other.by_name_);
    other.base_ = nullptr;
    other.payload_ = nullptr;
    other.file_size_ = 0;
    other.header_bytes_ = 0;
    other.payload_offset_ = 0;
    other.fd_ = -1;
  }
  return *this;
}

void FitqFile::close() {
  if (base_ != nullptr) {
    munmap(base_, static_cast<size_t>(file_size_));
    base_ = nullptr;
    payload_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  file_size_ = 0;
  header_bytes_ = 0;
  payload_offset_ = 0;
  records_.clear();
  by_name_.clear();
}

bool FitqFile::open(const char* path, std::string* err) {
  close();
  if (!path) {
    set_err(err, "fitq: null path");
    return false;
  }
  const int fd = ::open(path, O_RDONLY);
  if (fd < 0) {
    set_err(err, "fitq: failed to open file");
    return false;
  }
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    set_err(err, "fitq: stat failed or file < 16 bytes");
    return false;
  }
  const uint64_t fsz = static_cast<uint64_t>(st.st_size);
  void* mapped = mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    ::close(fd);
    set_err(err, "fitq: mmap failed");
    return false;
  }

  fd_ = fd;
  base_ = static_cast<uint8_t*>(mapped);
  file_size_ = fsz;

  if (std::memcmp(base_, "FITQ", 4) != 0) {
    close();
    set_err(err, "fitq: bad magic");
    return false;
  }
  const uint32_t ver = read_u32_le(base_ + 4);
  if (ver != 1u) {
    close();
    set_err(err, "fitq: unsupported container version (expected 1)");
    return false;
  }
  const uint64_t H = read_u64_le(base_ + 8);
  if (H > file_size_ - 16ULL || ((16ULL + H) & 63ULL) != 0ULL) {
    close();
    set_err(err, "fitq: invalid header length or alignment");
    return false;
  }
  header_bytes_ = H;
  payload_offset_ = 16ULL + H;
  payload_ = base_ + payload_offset_;
  const uint64_t payload_size = file_size_ - payload_offset_;

  size_t text_len = static_cast<size_t>(H);
  while (text_len > 0 && base_[16 + text_len - 1] == 0x20u) --text_len;
  if (align64(16ULL + static_cast<uint64_t>(text_len)) - 16ULL != H) {
    close();
    set_err(err, "fitq: non-minimal header padding");
    return false;
  }

  json_min::Value root;
  const std::string_view hdr_sv(reinterpret_cast<const char*>(base_ + 16), text_len);
  if (!json_min::parse(hdr_sv, root, err)) {
    close();
    return false;
  }
  if (!root.is_object()) {
    close();
    set_err(err, "fitq: root header is not an object");
    return false;
  }
  const auto* fmt = root.find("format");
  const auto* vnum = root.find("version");
  const auto* tensors = root.find("tensors");
  if (!fmt || !fmt->is_string() || fmt->str_val != "FITQ" ||
      !vnum || !vnum->is_int() || vnum->int_val != 1 ||
      !tensors || !tensors->is_object()) {
    close();
    set_err(err, "fitq: invalid top-level format/version/tensors");
    return false;
  }

  records_.reserve(tensors->obj_val.size());
  by_name_.reserve(tensors->obj_val.size() * 2);

  for (const auto& [name, val] : tensors->obj_val) {
    if (!val.is_object()) continue;
    TensorRecord rec;
    rec.name = name;
    if (const auto* k = val.find("kind"); k && k->is_string()) {
      rec.kind = parse_storage_kind(k->str_val);
    }
    if (const auto* c = val.find("code"); c && c->is_string()) {
      if (const CodeSpec* cs = code_spec_by_name(c->str_val.c_str())) {
        rec.code = cs->code;
      }
    }
    if (const auto* dt = val.find("dtype"); dt && dt->is_string()) {
      rec.dtype = parse_exact_dtype(dt->str_val);
    }
    if (const auto* ly = val.find("layer"); ly && ly->is_int()) {
      rec.layer = static_cast<int>(ly->int_val);
    }
    if (const auto* sh = val.find("shape"); sh && sh->is_array()) {
      rec.ndim = static_cast<int>(std::min<size_t>(sh->arr_val.size(), 4));
      for (int i = 0; i < rec.ndim; ++i) {
        if (sh->arr_val[i].is_int()) rec.shape[i] = sh->arr_val[i].int_val;
      }
    }
    if (const auto* n = val.find("n"); n && n->is_int()) {
      rec.n = n->int_val;
    }
    if (const auto* ri = val.find("rot_in"); ri && ri->is_int()) {
      rec.rot_in = static_cast<int>(ri->int_val);
    }
    if (const auto* ro = val.find("rot_out"); ro && ro->is_int()) {
      rec.rot_out = static_cast<int>(ro->int_val);
    }
    if (const auto* u = val.find("unit"); u && u->is_number()) {
      rec.unit = static_cast<float>(u->as_double());
    }
    if (const auto* ce = val.find("centre"); ce && ce->is_number()) {
      rec.centre = static_cast<float>(ce->as_double());
    }
    if (const auto* si = val.find("sign_in"); si && si->is_string()) {
      rec.sign_in_name = si->str_val;
    }
    if (const auto* parts = val.find("parts"); parts && parts->is_object()) {
      auto bind = [&](const char* key, bool& has, PartSpan& dst) -> bool {
        const auto* pv = parts->find(key);
        if (!pv) return true;
        if (!parse_span(*pv, dst)) return false;
        if (dst.offset > payload_size || dst.nbytes > payload_size - dst.offset) return false;
        has = true;
        return true;
      };
      if (!bind("streams", rec.has_streams, rec.streams) ||
          !bind("u8", rec.has_u8, rec.u8) ||
          !bind("s_row", rec.has_s_row, rec.s_row) ||
          !bind("scale", rec.has_scale, rec.scale) ||
          !bind("out_signs", rec.has_out_signs, rec.out_signs) ||
          !bind("data", rec.has_data, rec.data) ||
          !bind("bits", rec.has_bits, rec.bits)) {
        close();
        set_err(err, "fitq: part span out of bounds");
        return false;
      }
    }
    if (!valid_parts(rec) || by_name_.count(name)) {
      close();
      if (err) *err = "fitq: invalid tensor layout or duplicate name: " + name;
      return false;
    }
    const size_t idx = records_.size();
    by_name_.emplace(rec.name, idx);
    records_.push_back(std::move(rec));
  }
  return true;
}

const TensorRecord* FitqFile::find(const std::string& name) const {
  auto it = by_name_.find(name);
  if (it == by_name_.end()) return nullptr;
  return &records_[it->second];
}

float fp16_bits_to_f32(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

float bf16_bits_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool decode_ring_256_ref(const uint32_t* tile_words, CodeType code, uint8_t q_out[256]) {
  const CodeSpec* cs = code_spec(code);
  if (!cs) return false;
  const int ns = 256 / cs->V;  // 64 steps
  if (cs->is_split) {
    const uint32_t* wc = tile_words;
    const uint32_t* wf = tile_words + cs->W_c;
    for (int t = 0; t < ns; ++t) {
      const uint32_t state = extract_window_ring(wc, cs->W_c, ns, cs->kS_c, cs->L, t);
      const uint32_t f = extract_fine_word(wf, t, cs->f_bits);
      const uint32_t A = state * kFitqK0[t & 3];
      uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      if (!cs->is_q2) {
        const uint32_t B_ = state * kFitqK1[t & 3];
        c += (B_ & 0x0F0F0F0Fu);
      }
      const uint32_t r = static_cast<uint32_t>(cs->sc) * c + static_cast<uint32_t>(cs->delta) * f;
      q_out[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
      q_out[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
      q_out[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
      q_out[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
    }
    return true;
  }
  for (int t = 0; t < ns; ++t) {
    const uint32_t state = extract_window_ring(tile_words, cs->W, ns, cs->kS, cs->L, t);
    const uint32_t r1 = state * kSyAvK[t & 3];
    const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
    q_out[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
    q_out[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
    q_out[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
    q_out[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
  }
  return true;
}

void fwht_f64_ref(double* x, int n, int block) {
  if (block <= 1) return;
  const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block));
  for (int off = 0; off < n; off += block) {
    double* p = x + off;
    for (int h = 1; h < block; h <<= 1) {
      const int step = h << 1;
      for (int i = 0; i < block; i += step) {
        for (int j = 0; j < h; ++j) {
          const double a = p[i + j];
          const double b = p[i + j + h];
          p[i + j] = a + b;
          p[i + j + h] = a - b;
        }
      }
    }
    for (int j = 0; j < block; ++j) p[j] *= inv_sqrt;
  }
}

void rot_in_f64_ref(const double* x, const uint32_t* sign_in, int K, int rot_in, double* x_rot_out) {
  for (int c = 0; c < K; ++c) {
    double v = x[c];
    if (rot_in > 1 && sign_in && ((sign_in[c >> 5] >> (c & 31)) & 1u)) v = -v;
    x_rot_out[c] = v;
  }
  if (rot_in > 1) fwht_f64_ref(x_rot_out, K, rot_in);
}

void inv_rot_out_f64_ref(const double* y_rot, const uint32_t* out_signs, int M, int rot_out, double* y_out) {
  for (int r = 0; r < M; ++r) y_out[r] = y_rot[r];
  if (rot_out > 1) {
    fwht_f64_ref(y_out, M, rot_out);
    if (out_signs) {
      for (int r = 0; r < M; ++r) {
        if ((out_signs[r >> 5] >> (r & 31)) & 1u) y_out[r] = -y_out[r];
      }
    }
  }
}

void packed_matvec_rot_f64_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                               float unit, int M, int K, const float* x_rot, double* y_rot_out) {
  const CodeSpec* cs = code_spec(code);
  const int tr_n = M / 16;
  const int tc_n = K / 16;
  uint8_t q[256];
  for (int tr = 0; tr < tr_n; ++tr) {
    double acc[16] = {};
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile_w = streams + static_cast<size_t>(tr * tc_n + tc) * cs->W;
      decode_ring_256_ref(tile_w, code, q);
      for (int lr = 0; lr < 16; ++lr) {
        const float sr = fp16_bits_to_f32(s_row[tr * 16 + lr]);
        for (int lc = 0; lc < 16; ++lc) {
          const float w = ((static_cast<float>(q[lr * 16 + lc]) - cs->centre) * unit) * sr;
          acc[lr] += static_cast<double>(w) * static_cast<double>(x_rot[tc * 16 + lc]);
        }
      }
    }
    for (int lr = 0; lr < 16; ++lr) y_rot_out[tr * 16 + lr] = acc[lr];
  }
}

void packed_matvec_f64_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                           const uint32_t* sign_in, const uint32_t* out_signs,
                           float unit, int rot_in, int rot_out,
                           int M, int K, const float* x, double* y_out) {
  std::vector<double> xd(static_cast<size_t>(K));
  std::vector<double> x_rot(static_cast<size_t>(K));
  for (int c = 0; c < K; ++c) xd[static_cast<size_t>(c)] = static_cast<double>(x[c]);
  rot_in_f64_ref(xd.data(), sign_in, K, rot_in, x_rot.data());

  const CodeSpec* cs = code_spec(code);
  const int tr_n = M / 16;
  const int tc_n = K / 16;
  std::vector<double> y_rot(static_cast<size_t>(M), 0.0);
  uint8_t q[256];
  for (int tr = 0; tr < tr_n; ++tr) {
    double acc[16] = {};
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile_w = streams + static_cast<size_t>(tr * tc_n + tc) * cs->W;
      decode_ring_256_ref(tile_w, code, q);
      for (int lr = 0; lr < 16; ++lr) {
        const float sr = fp16_bits_to_f32(s_row[tr * 16 + lr]);
        for (int lc = 0; lc < 16; ++lc) {
          const float w = ((static_cast<float>(q[lr * 16 + lc]) - cs->centre) * unit) * sr;
          acc[lr] += static_cast<double>(w) * x_rot[static_cast<size_t>(tc * 16 + lc)];
        }
      }
    }
    for (int lr = 0; lr < 16; ++lr) y_rot[static_cast<size_t>(tr * 16 + lr)] = acc[lr];
  }
  inv_rot_out_f64_ref(y_rot.data(), out_signs, M, rot_out, y_out);
}

void packed_matvec_a8_ref(CodeType code, const uint32_t* streams, const uint16_t* s_row,
                          float unit, int M, int K,
                          const int8_t* x_i8, float x_scale, int32_t x_sum,
                          int32_t* acc_out, float* y_rot_out) {
  const CodeSpec* cs = code_spec(code);
  const int tr_n = M / 16;
  const int tc_n = K / 16;
  uint8_t q[256];
  for (int tr = 0; tr < tr_n; ++tr) {
    int32_t acc[16] = {};
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tile_w = streams + static_cast<size_t>(tr * tc_n + tc) * cs->W;
      decode_ring_256_ref(tile_w, code, q);
      for (int lr = 0; lr < 16; ++lr) {
        int32_t s = 0;
        for (int lc = 0; lc < 16; ++lc) {
          s += static_cast<int32_t>(q[lr * 16 + lc]) * static_cast<int32_t>(x_i8[tc * 16 + lc]);
        }
        acc[lr] += s;
      }
    }
    for (int lr = 0; lr < 16; ++lr) {
      const int r = tr * 16 + lr;
      if (acc_out) acc_out[r] = acc[lr];
      if (y_rot_out) {
        const float sr = fp16_bits_to_f32(s_row[r]);
        const int64_t centered =
            256LL * static_cast<int64_t>(acc[lr]) - static_cast<int64_t>(cs->c256) * static_cast<int64_t>(x_sum);
        y_rot_out[r] = static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * (sr * unit);
      }
    }
  }
}

void plain8_matvec_rot_f64_ref(const uint8_t* u8_w, const uint16_t* s_row,
                               int M, int K, const float* x_rot, double* y_rot_out) {
  for (int r = 0; r < M; ++r) {
    const float sr = fp16_bits_to_f32(s_row[r]);
    const uint8_t* row = u8_w + static_cast<size_t>(r) * K;
    double acc = 0.0;
    for (int c = 0; c < K; ++c) {
      const float w = sr * (static_cast<float>(row[c]) - 128.0f);
      acc += static_cast<double>(w) * static_cast<double>(x_rot[c]);
    }
    y_rot_out[r] = acc;
  }
}

void plain8_matvec_f64_ref(const uint8_t* u8_w, const uint16_t* s_row,
                           const uint32_t* sign_in, const uint32_t* out_signs,
                           int rot_in, int rot_out,
                           int M, int K, const float* x, double* y_out) {
  std::vector<double> xd(static_cast<size_t>(K));
  std::vector<double> x_rot(static_cast<size_t>(K));
  for (int c = 0; c < K; ++c) xd[static_cast<size_t>(c)] = static_cast<double>(x[c]);
  rot_in_f64_ref(xd.data(), sign_in, K, rot_in, x_rot.data());

  std::vector<double> y_rot(static_cast<size_t>(M), 0.0);
  for (int r = 0; r < M; ++r) {
    const float sr = fp16_bits_to_f32(s_row[r]);
    const uint8_t* row = u8_w + static_cast<size_t>(r) * K;
    double acc = 0.0;
    for (int c = 0; c < K; ++c) {
      const float w = sr * (static_cast<float>(row[c]) - 128.0f);
      acc += static_cast<double>(w) * x_rot[static_cast<size_t>(c)];
    }
    y_rot[static_cast<size_t>(r)] = acc;
  }
  inv_rot_out_f64_ref(y_rot.data(), out_signs, M, rot_out, y_out);
}

void plain8_matvec_a8_ref(const uint8_t* u8_w, const uint16_t* s_row,
                          int M, int K,
                          const int8_t* x_i8, float x_scale, int32_t x_sum,
                          int32_t* acc_out, float* y_rot_out) {
  for (int r = 0; r < M; ++r) {
    const uint8_t* row = u8_w + static_cast<size_t>(r) * K;
    int32_t acc = 0;
    for (int c = 0; c < K; ++c) {
      acc += static_cast<int32_t>(row[c]) * static_cast<int32_t>(x_i8[c]);
    }
    if (acc_out) acc_out[r] = acc;
    if (y_rot_out) {
      const float sr = fp16_bits_to_f32(s_row[r]);
      const int64_t centered = static_cast<int64_t>(acc) - 128LL * static_cast<int64_t>(x_sum);
      y_rot_out[r] = static_cast<float>(centered) * x_scale * sr;
    }
  }
}

void int8row_lookup_f32_ref(const uint8_t* u8_table, const uint16_t* scales,
                            int64_t row_idx, int d, float* out_f32) {
  const float sc = fp16_bits_to_f32(scales[row_idx]);
  const uint8_t* row = u8_table + row_idx * d;
  for (int c = 0; c < d; ++c) {
    out_f32[c] = sc * (static_cast<float>(row[c]) - 128.0f);
  }
}

}  // namespace g4x
