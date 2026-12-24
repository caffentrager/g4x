#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g4x {

// Minimal fast Gemma 4 BPE tokenizer reading HuggingFace tokenizer.json
// Supports:
//   - 262,144 vocab & 514,906 BPE merges
//   - 24 added special tokens (<pad>=0, <eos>=1, <bos>=2, <|turn>=105, <turn|>=106, <|channel>=100, <channel|>=101, ...)
//   - SentencePiece '▁' space normalizer & <0xXX> UTF-8 byte fallback
class Tokenizer {
 public:
  bool load(const char* tokenizer_json_path, std::string* err = nullptr);

  std::vector<int32_t> encode(std::string_view text, bool add_bos = true) const;
  std::string decode_token(int32_t id) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  // Phase 13B: Build FR-Spec KO+EN vocabulary shortlist preserving all special/low tokens (<1024),
  // ALL Hangul syllable/jamo tokens, common Korean punctuation, and ascending pure-ASCII tokens.
  std::vector<int32_t> build_ko_en_shortlist(int target_size = 32768) const;

  // Phase 16: Build corpus-ranked FR-Spec shortlist from either a G4X_SHORTLIST_V1 token-ID file
  // or a raw UTF-8 text corpus (preserving all special/Hangul/KO-punct/1-2 char ASCII tokens first).
  std::vector<int32_t> build_corpus_shortlist(const std::string& path, int target_size = 32768) const;

  size_t vocab_size() const { return id_to_tok_.size(); }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t turn_end_id() const { return turn_end_id_; }
  int32_t tool_response_id() const { return tool_response_id_; }
  bool is_stop_id(int32_t id) const {
    return id == eos_id_ || id == turn_end_id_ || (tool_response_id_ >= 0 && id == tool_response_id_);
  }

 private:
  struct PairHash {
    size_t operator()(uint64_t k) const noexcept {
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      k ^= k >> 33;
      k *= 0xc4ceb9fe1a85ec53ULL;
      k ^= k >> 33;
      return static_cast<size_t>(k);
    }
  };

  struct MergeInfo {
    int32_t rank;
    int32_t merged_id;
  };

  void encode_segment(std::string_view seg, std::vector<int32_t>& out) const;
  static std::string replace_all(std::string_view s, std::string_view from, std::string_view to);

  std::vector<std::string> id_to_tok_;
  std::unordered_map<std::string, int32_t> tok_to_id_;
  std::unordered_map<uint64_t, MergeInfo, PairHash> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> added_tokens_;  // sorted longest-first
  int32_t byte_ids_[256] = {};
  int32_t bos_id_ = 2;
  int32_t eos_id_ = 1;
  int32_t turn_end_id_ = 106;
  int32_t tool_response_id_ = 50;
  int32_t unk_id_ = 3;
};

}  // namespace g4x
