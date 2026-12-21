#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace g4x {

// Cost-gated context Prompt Lookup (n-gram suffix matching) auxiliary drafter.
// Zero GPU/VRAM overhead: searches backward over up to the last `max_window` tokens
// for an exact match of the trailing 4-gram (fallback 3-gram when history >= 64).
// Copies up to `max_k` subsequent tokens (stopping before eos_id / turn_end_id).
inline int try_prompt_lookup(const std::vector<int32_t>& history,
                             int max_k,
                             int32_t eos_id,
                             int32_t turn_end_id,
                             std::vector<int32_t>& out_drafts,
                             size_t max_window = 4096) {
  out_drafts.clear();
  if (max_k <= 0) return 0;
  const size_t n = history.size();
  if (n < 12) return 0;

  const size_t search_end = n - 1;
  const size_t search_start = (search_end > max_window) ? (search_end - max_window) : 0;

  // Try 4-gram first, then 3-gram (only for longer contexts to avoid false positives).
  const int max_ng = 4;
  const int min_ng = (n >= 64) ? 3 : 4;
  for (int ng = max_ng; ng >= min_ng; --ng) {
    const size_t ngram = static_cast<size_t>(ng);
    if (n <= ngram) continue;
    const size_t tail_start = n - ngram;
    if (search_end < ngram) continue;
    // Scan backward so the most recent matching span (most likely code/quote edit) wins.
    for (size_t i = search_end - ngram; i >= search_start; --i) {
      bool match = true;
      for (size_t j = 0; j < ngram; ++j) {
        if (history[i + j] != history[tail_start + j]) {
          match = false;
          break;
        }
      }
      if (match) {
        const size_t copy_from = i + ngram;
        // Require at least 1 token strictly before current tail so we don't just copy noise
        if (copy_from >= tail_start) {
          if (i == search_start) break;
          continue;
        }
        const int take = std::min(max_k, static_cast<int>(tail_start - copy_from));
        for (int k = 0; k < take; ++k) {
          const int32_t tid = history[copy_from + static_cast<size_t>(k)];
          if (tid == eos_id || tid == turn_end_id) break;
          out_drafts.push_back(tid);
        }
        if (!out_drafts.empty()) return static_cast<int>(out_drafts.size());
      }
      if (i == search_start) break;
    }
  }
  return 0;
}

}  // namespace g4x
