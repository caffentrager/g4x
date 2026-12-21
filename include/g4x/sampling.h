#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace g4x {

struct SamplingParams {
  float temperature = 0.0f;        // <= 0 = greedy argmax
  int top_k = 64;                  // <= 0 = disabled (capped to 256)
  float top_p = 0.95f;             // >= 1.0 = disabled
  float min_p = 0.0f;              // <= 0.0 = disabled; keeps tokens with p >= min_p * p_max
  float repeat_penalty = 1.0f;     // 1.0 = disabled
  float presence_penalty = 0.0f;   // 0.0 = disabled; subtracted once from logits of seen tokens
  float frequency_penalty = 0.0f;  // 0.0 = disabled; subtracted * count from logits of seen tokens
  int repeat_last_n = 64;          // penalty lookback window (alias: penalty_last_n)

  bool has_penalties() const {
    return repeat_last_n > 0 &&
           (repeat_penalty > 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f);
  }
  bool is_stochastic() const {
    return temperature > 0.0f || has_penalties();
  }
};

struct ProbEntry {
  int32_t id = 0;
  float prob = 0.0f;
};

struct SparseDist {
  std::vector<ProbEntry> items;  // probabilities sum to 1.0

  float prob_of(int32_t tok) const {
    for (const auto& e : items) {
      if (e.id == tok) return e.prob;
    }
    return 0.0f;
  }
};

struct StochasticVerifyResult {
  int accepted = 0;
  int32_t next_token = 0;
};

inline double splitmix64_uniform01(uint64_t& rng_state) {
  rng_state += 0x9e3779b97f4a7c15ULL;
  uint64_t z = rng_state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

inline float compute_stoch_cutoff_margin(float temperature, float min_p) {
  float margin = 18.0f * std::max(0.05f, temperature);
  if (min_p > 0.0f && temperature > 0.0f) {
    if (min_p >= 1.0f) {
      margin = std::min(margin, 1e-3f);
    } else {
      // Any token with logit < max_v + T * ln(min_p) has exp((lg - max_v)/T) < min_p
      // and is mathematically guaranteed to be pruned by min_p.
      const float mp_margin = -temperature * std::log(min_p) + 1e-3f;
      margin = std::min(margin, mp_margin);
    }
  }
  return margin;
}

inline void finalize_sparse_dist_sorted(const std::vector<std::pair<float, int32_t>>& cands,
                                        const SamplingParams& sp, SparseDist& out) {
  out.items.clear();
  if (cands.empty()) {
    out.items.push_back({0, 1.0f});
    return;
  }
  const size_t keep = cands.size();
  const float inv_t = 1.0f / std::max(1e-5f, sp.temperature);

  // Temperature-scaled unnormalized weights w[i] = exp((logit[i] - logit[0]) / T), with w[0] == 1.0.
  thread_local std::vector<double> probs;
  probs.resize(keep);
  for (size_t i = 0; i < keep; ++i) {
    probs[i] = std::exp(static_cast<double>(cands[i].first - cands[0].first) * static_cast<double>(inv_t));
  }

  // Exact min_p truncation: keep tokens with p[i] >= min_p * p[0] (equiv. w[i] >= min_p), preserving ties at max.
  size_t n_mp = keep;
  if (sp.min_p > 0.0f) {
    const double mp_thr = std::min(1.0, static_cast<double>(sp.min_p));
    n_mp = 1;
    while (n_mp < keep && probs[n_mp] >= mp_thr) ++n_mp;
  }

  double sum = 0.0;
  for (size_t i = 0; i < n_mp; ++i) sum += probs[i];
  const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;

  // Nucleus top-p truncation + exact renormalization to sum == 1.0
  double cum = 0.0;
  size_t n_p = 0;
  for (size_t i = 0; i < n_mp; ++i) {
    probs[i] *= inv_s;
    cum += probs[i];
    ++n_p;
    if (sp.top_p < 1.0f && cum >= static_cast<double>(sp.top_p)) break;
  }
  const double renorm = (cum > 0.0) ? (1.0 / cum) : 0.0;
  out.items.reserve(n_p);
  for (size_t i = 0; i < n_p; ++i) {
    out.items.push_back({cands[i].second, static_cast<float>(probs[i] * renorm)});
  }
}

inline void build_sparse_dist(float* logits, int V, const SamplingParams& sp,
                              const int32_t* recent, size_t n_recent,
                              SparseDist& out) {
  out.items.clear();
  if (V <= 0 || !logits) return;

  // Apply repeat / presence / frequency penalties over the last `repeat_last_n` tokens (in-place on scratch logits)
  if (sp.has_penalties() && recent && n_recent > 0) {
    const size_t start = (n_recent > static_cast<size_t>(sp.repeat_last_n))
                             ? (n_recent - static_cast<size_t>(sp.repeat_last_n))
                             : 0;
    thread_local std::vector<int32_t> seen;
    seen.clear();
    seen.reserve(n_recent - start);
    for (size_t i = start; i < n_recent; ++i) {
      const int32_t tid = recent[i];
      if (tid >= 0 && tid < V) seen.push_back(tid);
    }
    std::sort(seen.begin(), seen.end());
    for (size_t i = 0; i < seen.size();) {
      const int32_t tid = seen[i];
      size_t j = i + 1;
      while (j < seen.size() && seen[j] == tid) ++j;
      const float cnt = static_cast<float>(j - i);
      float& lg = logits[tid];
      if (sp.repeat_penalty > 1.0f) {
        lg = (lg > 0.0f) ? (lg / sp.repeat_penalty) : (lg * sp.repeat_penalty);
      }
      if (sp.presence_penalty != 0.0f) lg -= sp.presence_penalty;
      if (sp.frequency_penalty != 0.0f) lg -= sp.frequency_penalty * cnt;
      i = j;
    }
  }

  // Greedy 1-hot fast path
  if (sp.temperature <= 0.0f) {
    int32_t best_i = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
      if (logits[i] > best_v) {
        best_v = logits[i];
        best_i = i;
      }
    }
    out.items.push_back({best_i, 1.0f});
    return;
  }

  // Top-K candidate selection (capped to 256 for sub-250us latency)
  const int K = std::clamp(sp.top_k > 0 ? sp.top_k : 256, 1, std::min(V, 256));
  float max_v = -1e30f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > max_v) max_v = logits[i];
  }
  const float cutoff = max_v - compute_stoch_cutoff_margin(sp.temperature, sp.min_p);

  thread_local std::vector<std::pair<float, int32_t>> cands;
  cands.clear();
  if (cands.capacity() < 512) cands.reserve(512);
  for (int i = 0; i < V; ++i) {
    if (logits[i] >= cutoff) cands.push_back({logits[i], i});
  }
  if (cands.empty()) {
    out.items.push_back({0, 1.0f});
    return;
  }
  const size_t keep = std::min<size_t>(static_cast<size_t>(K), cands.size());
  std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(keep), cands.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });
  cands.resize(keep);
  finalize_sparse_dist_sorted(cands, sp, out);
}

// Identical Top-K / min_p / top-p / tie-breaking logic operating solely on GPU-compacted candidates above cutoff.
inline void build_sparse_dist_from_cands(const float* cand_vals, const int32_t* cand_ids, int n_cands,
                                         const SamplingParams& sp, SparseDist& out) {
  out.items.clear();
  if (n_cands <= 0 || !cand_vals || !cand_ids) {
    out.items.push_back({0, 1.0f});
    return;
  }

  if (sp.temperature <= 0.0f) {
    int32_t best_i = cand_ids[0];
    float best_v = cand_vals[0];
    for (int i = 1; i < n_cands; ++i) {
      if (cand_vals[i] > best_v || (cand_vals[i] == best_v && cand_ids[i] < best_i)) {
        best_v = cand_vals[i];
        best_i = cand_ids[i];
      }
    }
    out.items.push_back({best_i, 1.0f});
    return;
  }

  const int K = std::clamp(sp.top_k > 0 ? sp.top_k : 256, 1, std::min(n_cands, 256));
  thread_local std::vector<std::pair<float, int32_t>> cands;
  cands.clear();
  if (static_cast<int>(cands.capacity()) < n_cands) cands.reserve(static_cast<size_t>(n_cands));
  for (int i = 0; i < n_cands; ++i) {
    cands.push_back({cand_vals[i], cand_ids[i]});
  }
  const size_t keep = std::min<size_t>(static_cast<size_t>(K), cands.size());
  std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(keep), cands.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });
  cands.resize(keep);
  finalize_sparse_dist_sorted(cands, sp, out);
}

inline int32_t sample_from_dist(const SparseDist& d, uint64_t& rng_state) {
  if (d.items.empty()) return 0;
  if (d.items.size() == 1) return d.items[0].id;
  double total = 0.0;
  for (const auto& e : d.items) total += static_cast<double>(e.prob);
  if (total <= 0.0) return d.items[0].id;
  const double u = splitmix64_uniform01(rng_state) * total;
  double acc = 0.0;
  for (const auto& e : d.items) {
    acc += static_cast<double>(e.prob);
    if (u <= acc) return e.id;
  }
  return d.items.back().id;
}

inline int32_t sample_residual(const SparseDist& p, const SparseDist& q, uint64_t& rng_state) {
  if (p.items.empty()) return 0;
  double rsum = 0.0;
  thread_local std::vector<double> res;
  res.resize(p.items.size());
  for (size_t i = 0; i < p.items.size(); ++i) {
    const double diff = std::max(0.0, static_cast<double>(p.items[i].prob) - static_cast<double>(q.prob_of(p.items[i].id)));
    res[i] = diff;
    rsum += diff;
  }
  if (rsum <= 1e-12) return sample_from_dist(p, rng_state);
  const double u = splitmix64_uniform01(rng_state) * rsum;
  double acc = 0.0;
  for (size_t i = 0; i < p.items.size(); ++i) {
    if (res[i] <= 0.0) continue;
    acc += res[i];
    if (u <= acc) return p.items[i].id;
  }
  for (size_t i = p.items.size(); i > 0; --i) {
    if (res[i - 1] > 0.0) return p.items[i - 1].id;
  }
  return sample_from_dist(p, rng_state);
}

// Lossless Leviathan et al. (2023) speculative rejection sampling.
// `history_before_drafts` must end with the anchor token (verify_in[0]).
// Guarantees mathematically identical token distribution to sampling from target `p` with `sp`.
inline StochasticVerifyResult verify_stochastic_drafts(float* batch_logits, int V, int n_dft,
                                                       const int32_t* drafts,
                                                       const SparseDist* q_dists,
                                                       const SamplingParams& sp,
                                                       uint64_t& rng_state,
                                                       const std::vector<int32_t>& history_before_drafts) {
  StochasticVerifyResult out;
  std::vector<int32_t> hist_tail;
  if (sp.repeat_last_n > 0 && !history_before_drafts.empty()) {
    const size_t keep_n = static_cast<size_t>(sp.repeat_last_n);
    const size_t start = (history_before_drafts.size() > keep_n) ? (history_before_drafts.size() - keep_n) : 0;
    hist_tail.assign(history_before_drafts.begin() + static_cast<ptrdiff_t>(start), history_before_drafts.end());
  }
  hist_tail.reserve(hist_tail.size() + static_cast<size_t>(n_dft) + 1);

  SparseDist p_dist;
  for (int i = 0; i < n_dft; ++i) {
    build_sparse_dist(batch_logits + static_cast<size_t>(i) * V, V, sp,
                      hist_tail.data(), hist_tail.size(), p_dist);
    const int32_t x = drafts[i];
    const double px = static_cast<double>(p_dist.prob_of(x));
    const double qx = static_cast<double>(q_dists[i].prob_of(x));
    const double accept_p = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
    if (splitmix64_uniform01(rng_state) < accept_p) {
      ++out.accepted;
      hist_tail.push_back(x);
    } else {
      out.next_token = sample_residual(p_dist, q_dists[i], rng_state);
      return out;
    }
  }

  build_sparse_dist(batch_logits + static_cast<size_t>(n_dft) * V, V, sp,
                    hist_tail.data(), hist_tail.size(), p_dist);
  out.next_token = sample_from_dist(p_dist, rng_state);
  return out;
}

// Identical Leviathan et al. (2023) rejection loop operating on prebuilt SparseDist rows
// (used by lossless GPU target-verify candidate compaction).
inline StochasticVerifyResult verify_stochastic_drafts_from_cands(const SparseDist* p_dists, int n_dft,
                                                                  const int32_t* drafts,
                                                                  const SparseDist* q_dists,
                                                                  uint64_t& rng_state) {
  StochasticVerifyResult out;
  for (int i = 0; i < n_dft; ++i) {
    const SparseDist& p_dist = p_dists[i];
    const int32_t x = drafts[i];
    const double px = static_cast<double>(p_dist.prob_of(x));
    const double qx = static_cast<double>(q_dists[i].prob_of(x));
    const double accept_p = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
    if (splitmix64_uniform01(rng_state) < accept_p) {
      ++out.accepted;
    } else {
      out.next_token = sample_residual(p_dist, q_dists[i], rng_state);
      return out;
    }
  }
  out.next_token = sample_from_dist(p_dists[n_dft], rng_state);
  return out;
}

}  // namespace g4x
