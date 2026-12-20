#include "runtime/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>

#include "loader/json_min.h"

namespace g4x {
namespace {

inline uint64_t pair_key(int32_t a, int32_t b) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
         static_cast<uint32_t>(b);
}

bool parse_byte_token(std::string_view s, uint8_t& out) {
  // Format: "<0xXX>"
  if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  const int hi = hex(s[3]);
  const int lo = hex(s[4]);
  if (hi < 0 || lo < 0) return false;
  out = static_cast<uint8_t>((hi << 4) | lo);
  return true;
}

// Return length in bytes of one UTF-8 character starting at s[pos].
size_t utf8_char_len(std::string_view s, size_t pos) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c < 0x80u) return 1;
  if ((c & 0xE0u) == 0xC0u) return std::min<size_t>(2, s.size() - pos);
  if ((c & 0xF0u) == 0xE0u) return std::min<size_t>(3, s.size() - pos);
  if ((c & 0xF8u) == 0xF0u) return std::min<size_t>(4, s.size() - pos);
  return 1;
}

constexpr const char* kSpSpace = "\xE2\x96\x81";  // U+2581 '▁'

}  // namespace

std::string Tokenizer::replace_all(std::string_view s, std::string_view from, std::string_view to) {
  std::string out;
  out.reserve(s.size() + 16);
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t found = s.find(from, pos);
    if (found == std::string_view::npos) {
      out.append(s.data() + pos, s.size() - pos);
      break;
    }
    out.append(s.data() + pos, found - pos);
    out.append(to.data(), to.size());
    pos = found + from.size();
  }
  return out;
}

bool Tokenizer::load(const char* path, std::string* err) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    if (err) *err = "tokenizer: cannot open file";
    return false;
  }
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (!in.read(buf.data(), sz)) {
    if (err) *err = "tokenizer: failed to read file";
    return false;
  }

  json_min::Value root;
  if (!json_min::parse(buf, root, err)) return false;
  const auto* model = root.find("model");
  if (!model || !model->is_object()) {
    if (err) *err = "tokenizer: missing model object";
    return false;
  }
  const auto* vocab = model->find("vocab");
  if (!vocab || !vocab->is_object()) {
    if (err) *err = "tokenizer: missing model.vocab";
    return false;
  }

  int32_t max_id = -1;
  for (const auto& [tok, val] : vocab->obj_val) {
    if (val.is_int() && val.int_val > max_id) max_id = static_cast<int32_t>(val.int_val);
  }
  if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
    for (const auto& ent : added->arr_val) {
      if (const auto* idv = ent.find("id"); idv && idv->is_int() && idv->int_val > max_id) {
        max_id = static_cast<int32_t>(idv->int_val);
      }
    }
  }
  if (max_id < 0) {
    if (err) *err = "tokenizer: empty vocab";
    return false;
  }

  id_to_tok_.assign(static_cast<size_t>(max_id + 1), {});
  tok_to_id_.clear();
  tok_to_id_.reserve(static_cast<size_t>(max_id + 1) * 2);
  for (int i = 0; i < 256; ++i) byte_ids_[i] = -1;

  for (const auto& [tok, val] : vocab->obj_val) {
    if (!val.is_int()) continue;
    const int32_t id = static_cast<int32_t>(val.int_val);
    id_to_tok_[static_cast<size_t>(id)] = tok;
    tok_to_id_[tok] = id;
    uint8_t b = 0;
    if (parse_byte_token(tok, b)) byte_ids_[b] = id;
  }

  added_tokens_.clear();
  if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
    for (const auto& ent : added->arr_val) {
      const auto* idv = ent.find("id");
      const auto* cv = ent.find("content");
      if (!idv || !idv->is_int() || !cv || !cv->is_string()) continue;
      const int32_t id = static_cast<int32_t>(idv->int_val);
      id_to_tok_[static_cast<size_t>(id)] = cv->str_val;
      tok_to_id_[cv->str_val] = id;
      added_tokens_.emplace_back(cv->str_val, id);
    }
  }
  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  if (auto it = tok_to_id_.find("<bos>"); it != tok_to_id_.end()) bos_id_ = it->second;
  if (auto it = tok_to_id_.find("<eos>"); it != tok_to_id_.end()) eos_id_ = it->second;
  if (auto it = tok_to_id_.find("<unk>"); it != tok_to_id_.end()) unk_id_ = it->second;
  if (auto it = tok_to_id_.find("<turn|>"); it != tok_to_id_.end()) turn_end_id_ = it->second;

  merge_ranks_.clear();
  if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
    merge_ranks_.reserve(merges->arr_val.size() * 2);
    int32_t rank = 0;
    for (const auto& m : merges->arr_val) {
      std::string_view a, b;
      if (m.is_array() && m.arr_val.size() == 2 && m.arr_val[0].is_string() && m.arr_val[1].is_string()) {
        a = m.arr_val[0].str_val;
        b = m.arr_val[1].str_val;
      } else if (m.is_string()) {
        const size_t sp = m.str_val.find(' ');
        if (sp == std::string::npos) continue;
        a = std::string_view(m.str_val).substr(0, sp);
        b = std::string_view(m.str_val).substr(sp + 1);
      } else {
        continue;
      }
      auto ia = tok_to_id_.find(std::string(a));
      auto ib = tok_to_id_.find(std::string(b));
      if (ia != tok_to_id_.end() && ib != tok_to_id_.end()) {
        std::string combined;
        combined.reserve(a.size() + b.size());
        combined.append(a);
        combined.append(b);
        auto im = tok_to_id_.find(combined);
        if (im != tok_to_id_.end()) {
          merge_ranks_.emplace(pair_key(ia->second, ib->second), MergeInfo{rank, im->second});
        }
      }
      ++rank;
    }
  }
  return true;
}

void Tokenizer::encode_segment(std::string_view seg, std::vector<int32_t>& out) const {
  if (seg.empty()) return;
  const std::string norm = replace_all(seg, " ", kSpSpace);

  // Split into initial UTF-8 pieces (fallback to <0xXX> bytes if unknown)
  std::vector<int32_t> syms;
  syms.reserve(norm.size());
  for (size_t pos = 0; pos < norm.size();) {
    const size_t len = utf8_char_len(norm, pos);
    const std::string ch = norm.substr(pos, len);
    auto it = tok_to_id_.find(ch);
    if (it != tok_to_id_.end()) {
      syms.push_back(it->second);
    } else {
      for (size_t k = 0; k < len; ++k) {
        const uint8_t b = static_cast<uint8_t>(norm[pos + k]);
        syms.push_back(byte_ids_[b] >= 0 ? byte_ids_[b] : unk_id_);
      }
    }
    pos += len;
  }

  // Exact O(N log N) BPE merges using min-heap (rank asc, leftmost pos asc) + doubly-linked list
  const int32_t n = static_cast<int32_t>(syms.size());
  if (n == 0) return;
  if (n == 1) {
    out.push_back(syms[0]);
    return;
  }

  std::vector<int32_t> prev(static_cast<size_t>(n));
  std::vector<int32_t> next(static_cast<size_t>(n));
  std::vector<uint8_t> alive(static_cast<size_t>(n), 1);
  for (int32_t i = 0; i < n; ++i) {
    prev[static_cast<size_t>(i)] = i - 1;
    next[static_cast<size_t>(i)] = (i + 1 < n) ? (i + 1) : -1;
  }

  struct Cand {
    int32_t rank;
    int32_t left;
    int32_t right;
    bool operator>(const Cand& o) const noexcept {
      return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
    }
  };
  std::vector<Cand> heap_buf;
  heap_buf.reserve(static_cast<size_t>(n) * 2);
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq(std::greater<Cand>(), std::move(heap_buf));

  auto push_pair = [&](int32_t l, int32_t r) {
    if (l < 0 || r < 0) return;
    auto it = merge_ranks_.find(pair_key(syms[static_cast<size_t>(l)], syms[static_cast<size_t>(r)]));
    if (it != merge_ranks_.end()) {
      pq.push(Cand{it->second.rank, l, r});
    }
  };
  for (int32_t i = 0; i + 1 < n; ++i) push_pair(i, i + 1);

  while (!pq.empty()) {
    const Cand c = pq.top();
    pq.pop();
    const int32_t l = c.left;
    const int32_t r = c.right;
    if (!alive[static_cast<size_t>(l)] || !alive[static_cast<size_t>(r)] ||
        next[static_cast<size_t>(l)] != r) {
      continue;
    }
    auto it = merge_ranks_.find(pair_key(syms[static_cast<size_t>(l)], syms[static_cast<size_t>(r)]));
    if (it == merge_ranks_.end() || it->second.rank != c.rank) continue;

    syms[static_cast<size_t>(l)] = it->second.merged_id;
    alive[static_cast<size_t>(r)] = 0;
    const int32_t nr = next[static_cast<size_t>(r)];
    next[static_cast<size_t>(l)] = nr;
    if (nr >= 0) prev[static_cast<size_t>(nr)] = l;

    push_pair(prev[static_cast<size_t>(l)], l);
    push_pair(l, nr);
  }

  for (int32_t cur = 0; cur >= 0; cur = next[static_cast<size_t>(cur)]) {
    out.push_back(syms[static_cast<size_t>(cur)]);
  }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
  std::vector<int32_t> out;
  if (add_bos) out.push_back(bos_id_);
  size_t pos = 0;
  size_t seg_start = 0;
  while (pos < text.size()) {
    bool matched = false;
    if (text[pos] == '<') {
      for (const auto& [sp, id] : added_tokens_) {
        if (text.size() - pos >= sp.size() &&
            std::memcmp(text.data() + pos, sp.data(), sp.size()) == 0) {
          if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out);
          out.push_back(id);
          pos += sp.size();
          seg_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) ++pos;
  }
  if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out);
  return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_tok_.size()) return {};
  const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
  uint8_t b = 0;
  if (parse_byte_token(tok, b)) {
    return std::string(1, static_cast<char>(b));
  }
  return replace_all(tok, kSpSpace, " ");
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) out.append(decode_token(id));
  return out;
}

}  // namespace g4x
