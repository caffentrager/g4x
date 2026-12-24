#include "runtime/tokenizer.h"

#include <algorithm>
#include <charconv>
#include "g4x/spec.h"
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
    std::fprintf(stderr, "[g4x] Warning: cannot open tokenizer %s\n", path);
    if (err) *err = "tokenizer: cannot open file";
    return false;
  }
  const auto sz = in.tellg();
  if (sz <= 0) {
    if (err) *err = "tokenizer: invalid file size";
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (!in.read(buf.data(), sz)) {
    if (err) *err = "tokenizer: failed to read file";
    return false;
  }

  if (buf.compare(0, 3, "\xEF\xBB\xBF") == 0) buf.erase(0, 3);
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
    if (!val.is_int() || val.int_val < 0 || val.int_val >= spec::kVocabSize) {
      if (err) *err = "tokenizer: invalid vocabulary ID";
      return false;
    }
    max_id = std::max(max_id, static_cast<int32_t>(val.int_val));
  }
  if (const auto* added = root.find("added_tokens")) {
    if (!added->is_array()) {
      if (err) *err = "tokenizer: invalid added_tokens";
      return false;
    }
    for (const auto& ent : added->arr_val) {
      const auto* id = ent.find("id");
      const auto* content = ent.find("content");
      if (!id || !id->is_int() || id->int_val < 0 || id->int_val >= spec::kVocabSize ||
          !content || !content->is_string() || content->str_val.empty()) {
        if (err) *err = "tokenizer: invalid added token or ID";
        return false;
      }
      max_id = std::max(max_id, static_cast<int32_t>(id->int_val));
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
  if (auto it = tok_to_id_.find("<|tool_response>"); it != tok_to_id_.end()) tool_response_id_ = it->second;
  else tool_response_id_ = -1;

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

namespace {

bool is_hangul_codepoint(uint32_t cp) {
  return (cp >= 0xAC00u && cp <= 0xD7A3u) ||  // Hangul Syllables
         (cp >= 0x1100u && cp <= 0x11FFu) ||  // Hangul Jamo
         (cp >= 0x3130u && cp <= 0x318Fu);    // Hangul Compatibility Jamo
}

bool is_common_ko_punct_cp(uint32_t cp) {
  switch (cp) {
    case 0x2581u:  // '▁' SentencePiece space
    case 0x00B7u:  // '·' middle dot
    case 0x2013u: case 0x2014u: case 0x2018u: case 0x2019u:
    case 0x201Cu: case 0x201Du: case 0x2026u:
    case 0x203Bu: case 0x203Cu: case 0x2049u:  // ※ ‼ ⁉
    case 0x2190u: case 0x2191u: case 0x2192u: case 0x2193u: case 0x2194u:
    case 0x2600u: case 0x2605u: case 0x2606u:  // ☀ ★ ☆
    case 0x2661u: case 0x2665u: case 0x266Au: case 0x266Bu:  // ♡ ♥ ♪ ♫
    case 0x2728u: case 0x2753u: case 0x2757u: case 0x2764u:  // ✨ ❓ ❗ ❤
    case 0x3001u: case 0x3002u: case 0x3008u: case 0x3009u:
    case 0x300Au: case 0x300Bu: case 0x300Cu: case 0x300Du:
    case 0x300Eu: case 0x300Fu: case 0x3010u: case 0x3011u:
    case 0xFE0Fu:  // VS16 emoji variation selector
    case 0xFF01u: case 0xFF08u: case 0xFF09u: case 0xFF0Cu:
    case 0xFF1Au: case 0xFF1Bu: case 0xFF1Fu: case 0xFF5Eu:
    case 0x1F319u:  // 🌙
    case 0x1F4A2u: case 0x1F4A6u: case 0x1F4A7u:  // 💢 💦 💧
    case 0x1F525u:  // 🔥
    case 0x1F60Au: case 0x1F62Du: case 0x1F633u: case 0x1F97Au:  // 😊 😭 😳 🥺
      return true;
    default:
      return false;
  }
}

bool decode_utf8_cp(const std::string& s, size_t& pos, uint32_t& cp) {
  const unsigned char c0 = static_cast<unsigned char>(s[pos]);
  if (c0 < 0x80u) { cp = c0; pos += 1; return true; }
  if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    pos += 2;
    return true;
  }
  if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    cp = ((c0 & 0x0Fu) << 12) |
         ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
         (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    pos += 3;
    return true;
  }
  if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    cp = ((c0 & 0x07u) << 18) |
         ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
         ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
         (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
    pos += 4;
    return true;
  }
  pos += 1;
  cp = 0xFFFDu;
  return false;
}

}  // namespace

std::vector<int32_t> Tokenizer::build_ko_en_shortlist(int target_size) const {
  const int V = static_cast<int>(id_to_tok_.size());
  if (target_size <= 0 || target_size >= V) {
    std::vector<int32_t> full(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) full[static_cast<size_t>(i)] = i;
    return full;
  }
  std::vector<uint8_t> keep(static_cast<size_t>(V), 0);
  int count = 0;
  auto mark = [&](int32_t id) {
    if (id >= 0 && id < V && !keep[static_cast<size_t>(id)]) {
      keep[static_cast<size_t>(id)] = 1;
      ++count;
    }
  };

  // 1. All low/special/byte tokens (<1024) + all added special tokens.
  for (int id = 0; id < std::min(V, 1024); ++id) mark(id);
  for (const auto& [s, id] : added_tokens_) {
    (void)s;
    mark(id);
  }
  mark(bos_id_);
  mark(eos_id_);
  mark(unk_id_);
  mark(turn_end_id_);

  // 2. ALL 1-char and 2-char ASCII / SentencePiece-space ('▁') tokens across the ENTIRE vocab.
  //    Gemma 4 places single-char ASCII punctuation/digits/letters at IDs 236,743..236,880!
  for (int id = 1024; id < V; ++id) {
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    int n_cp = 0;
    bool ok = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (!(cp < 0x80u || cp == 0x2581u)) { ok = false; break; }
      if (++n_cp > 2) { ok = false; break; }
    }
    if (ok && n_cp >= 1 && n_cp <= 2) mark(id);
  }

  // 3. ALL Hangul syllable/jamo tokens and common Korean punctuation tokens.
  for (int id = 1024; id < V; ++id) {
    if (keep[static_cast<size_t>(id)]) continue;
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    bool has_hangul = false;
    bool has_ko_punct = false;
    bool ascii_or_ko_punct = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (is_hangul_codepoint(cp)) {
        has_hangul = true;
      } else if (cp == 0x2581u || cp < 0x80u) {
        // allowed alongside Hangul or Korean punctuation
      } else if (is_common_ko_punct_cp(cp)) {
        has_ko_punct = true;
      } else {
        ascii_or_ko_punct = false;
      }
    }
    if (has_hangul || (has_ko_punct && ascii_or_ko_punct)) mark(id);
  }

  // 3. Ascending pure-ASCII (plus SentencePiece '▁') tokens up to target_size (BPE frequency order).
  for (int id = 1024; id < V && count < target_size; ++id) {
    if (keep[static_cast<size_t>(id)]) continue;
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    bool pure_ascii_sp = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (!(cp < 0x80u || cp == 0x2581u)) { pure_ascii_sp = false; break; }
    }
    if (pure_ascii_sp) mark(id);
  }

  // 4. Fill any remaining slots in ascending token ID order (still frequency-ordered in SentencePiece).
  for (int id = 1024; id < V && count < target_size; ++id) {
    if (!keep[static_cast<size_t>(id)]) mark(id);
  }

  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(count));
  for (int id = 0; id < V; ++id) {
    if (keep[static_cast<size_t>(id)]) out.push_back(id);
  }
  return out;
}

std::vector<int32_t> Tokenizer::build_corpus_shortlist(const std::string& path, int target_size) const {
  const int V = static_cast<int>(id_to_tok_.size());
  if (target_size <= 0 || target_size >= V) return build_ko_en_shortlist(target_size);

  std::ifstream ifs(path);
  if (!ifs) {
    std::fprintf(stderr, "[g4x] Warning: cannot open shortlist %s, using built-in shortlist\n", path.c_str());
    return build_ko_en_shortlist(target_size);
  }
  auto trim = [](std::string_view line) {
    const size_t begin = line.find_first_not_of("\r\n\t ");
    if (begin == std::string_view::npos) return std::string_view{};
    return line.substr(begin, line.find_last_not_of("\r\n\t ") - begin + 1);
  };

  std::vector<int32_t> ranked_ids;
  std::string first_line;
  if (std::getline(ifs, first_line)) {
    if (first_line.compare(0, 3, "\xEF\xBB\xBF") == 0) first_line.erase(0, 3);
    if (trim(first_line) == "G4X_SHORTLIST_V1") {
      std::string line;
      while (std::getline(ifs, line)) {
        const auto field = trim(line);
        if (field.empty() || field.front() == '#') continue;
        int32_t tid = -1;
        const auto end = field.data() + field.size();
        const auto parsed = std::from_chars(field.data(), end, tid);
        if (parsed.ec == std::errc{} && parsed.ptr == end &&
            tid >= 0 && tid < std::min(V, spec::kVocabSize)) {
          ranked_ids.push_back(tid);
        }
      }
    } else {
      std::ostringstream ss;
      ss << first_line << '\n' << ifs.rdbuf();
      const auto ids = encode(ss.str(), false);
      std::unordered_map<int32_t, uint32_t> freq;
      for (int32_t id : ids) freq[id] += 1u;
      ranked_ids.reserve(freq.size());
      for (const auto& [id, cnt] : freq) {
        (void)cnt;
        ranked_ids.push_back(id);
      }
      std::sort(ranked_ids.begin(), ranked_ids.end(), [&](int32_t a, int32_t b) {
        const uint32_t fa = freq[a], fb = freq[b];
        if (fa != fb) return fa > fb;
        return a < b;
      });
    }
  }

  std::vector<uint8_t> keep(static_cast<size_t>(V), 0);
  int count = 0;
  auto mark = [&](int32_t id) {
    if (id >= 0 && id < V && !keep[static_cast<size_t>(id)]) {
      keep[static_cast<size_t>(id)] = 1;
      ++count;
    }
  };

  // (a) Special / low / byte tokens (<1024) + added tokens.
  for (int id = 0; id < std::min(V, 1024); ++id) mark(id);
  for (const auto& [s, id] : added_tokens_) {
    (void)s;
    mark(id);
  }
  mark(bos_id_);
  mark(eos_id_);
  mark(unk_id_);
  mark(turn_end_id_);

  // (b) All 1-2 char ASCII / SentencePiece-space tokens.
  for (int id = 1024; id < V && count < target_size; ++id) {
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    int n_cp = 0;
    bool ok = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (!(cp < 0x80u || cp == 0x2581u)) { ok = false; break; }
      if (++n_cp > 2) { ok = false; break; }
    }
    if (ok && n_cp >= 1 && n_cp <= 2) mark(id);
  }

  // (c) All Hangul syllable/jamo + Korean punctuation & RP symbol tokens.
  for (int id = 1024; id < V && count < target_size; ++id) {
    if (keep[static_cast<size_t>(id)]) continue;
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    bool has_hangul = false;
    bool has_ko_punct = false;
    bool ascii_or_ko_punct = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (is_hangul_codepoint(cp)) {
        has_hangul = true;
      } else if (cp == 0x2581u || cp < 0x80u) {
      } else if (is_common_ko_punct_cp(cp)) {
        has_ko_punct = true;
      } else {
        ascii_or_ko_punct = false;
      }
    }
    if (has_hangul || (has_ko_punct && ascii_or_ko_punct)) mark(id);
  }

  // (d) Corpus-ranked token IDs.
  for (int32_t id : ranked_ids) {
    if (count >= target_size) break;
    mark(id);
  }

  // (e) Fill remaining slots with ascending pure-ASCII tokens, then any remaining IDs.
  for (int id = 1024; id < V && count < target_size; ++id) {
    if (keep[static_cast<size_t>(id)]) continue;
    const std::string& tok = id_to_tok_[static_cast<size_t>(id)];
    if (tok.empty()) continue;
    bool pure_ascii_sp = true;
    size_t pos = 0;
    while (pos < tok.size()) {
      uint32_t cp = 0;
      decode_utf8_cp(tok, pos, cp);
      if (!(cp < 0x80u || cp == 0x2581u)) { pure_ascii_sp = false; break; }
    }
    if (pure_ascii_sp) mark(id);
  }
  for (int id = 1024; id < V && count < target_size; ++id) {
    if (!keep[static_cast<size_t>(id)]) mark(id);
  }

  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(count));
  for (int id = 0; id < V; ++id) {
    if (keep[static_cast<size_t>(id)]) out.push_back(id);
  }
  return out;
}

}  // namespace g4x
