#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "g4x/prompt_lookup.h"
#include "runtime/dflash_drafter.h"
#include "runtime/gemma4_engine.h"
#include "runtime/mtp_drafter.h"
#include "runtime/tokenizer.h"

struct BenchPrompt {
  const char* name;
  const char* text;
  int gen_tokens;
};

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  if (const char* env = std::getenv("G4X_MODEL_DIR"); env && *env) cfg.model_dir = env;
  cfg.profile = false;
  std::string mtp_path;
  std::string dflash_dir;
  int dflash_block = 8;
  bool rebuild_dflash_q4 = false;
  bool check_dflash_parity = false;
  int spec_k = 5;
  float spec_pmin = 0.55f;
  int gen_limit = 128;
  bool check_mtp_parity = false;
  bool use_prompt_lookup = false;  // Opt-in via --prompt-lookup (beats MTP only on copy-heavy edits)

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
    else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
    else if (a == "--dflash-block" && i + 1 < argc) dflash_block = std::atoi(argv[++i]);
    else if (a == "--rebuild-dflash-q4") rebuild_dflash_q4 = true;
    else if (a == "--check-dflash-parity") check_dflash_parity = true;
    else if (a == "--spec-k" && i + 1 < argc) spec_k = std::atoi(argv[++i]);
    else if (a == "--spec-pmin" && i + 1 < argc) spec_pmin = std::atof(argv[++i]);
    else if (a == "--pcie-frac" && i + 1 < argc) cfg.pcie_frac = std::atof(argv[++i]);
    else if (a == "--expert-profile" && i + 1 < argc) cfg.expert_profile_path = argv[++i];
    else if (a == "--no-pin-ram") cfg.pin_ram_experts = false;
    else if (a == "--prompt-lookup") use_prompt_lookup = true;
    else if (a == "--no-prompt-lookup") use_prompt_lookup = false;
    else if (a == "--check-mtp-parity") check_mtp_parity = true;
    else if (a == "--max-tokens" && i + 1 < argc) gen_limit = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--dense-q8") { cfg.dense_q4 = false; cfg.dense_q4_mask = 0; cfg.dense_q6_mask = 0; }
    else if (a == "--dense-q4-mask" && i + 1 < argc) { cfg.dense_q4_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--dense-q6-mask" && i + 1 < argc) { cfg.dense_q6_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--rebuild-q4") cfg.rebuild_q4_cache = true;
    else if (a == "--kv-fp16") cfg.kv_fp16 = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--profile") cfg.profile = true;
  }
  if (cfg.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model <dir> (or G4X_MODEL_DIR) is required.\n");
    return 1;
  }
  if (!dflash_dir.empty()) cfg.mtp_vram_reserve_mib = 320;
  else if (!mtp_path.empty()) cfg.mtp_vram_reserve_mib = 240;

  g4x::Tokenizer tok;
  std::string err;
  if (!tok.load((cfg.model_dir + "/tokenizer.json").c_str(), &err)) {
    std::fprintf(stderr, "Tokenizer error: %s\n", err.c_str());
    return 1;
  }
  g4x::Gemma4Engine engine;
  if (!engine.load(cfg, &err)) {
    std::fprintf(stderr, "Engine error: %s\n", err.c_str());
    return 1;
  }
  g4x::MtpDrafter mtp;
  g4x::DFlashDrafter dflash;
  if (!dflash_dir.empty()) {
    if (!dflash.load(dflash_dir, cfg.max_ctx, rebuild_dflash_q4, &err)) {
      std::fprintf(stderr, "DFlash error: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(dflash.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      dflash.inject_from_host(engine, h_tap, n_rows, p0);
    });
  } else if (!mtp_path.empty()) {
    if (!mtp.load(mtp_path.c_str(), &err)) {
      std::fprintf(stderr, "MTP error: %s\n", err.c_str());
      return 1;
    }
  }

  const BenchPrompt suite[] = {
      {"en_struct", "Count from 1 to 60 separated by single spaces only.", gen_limit},
      {"en_code", "Write a clean Python function binary_search(nums, target) -> int with docstring.", gen_limit},
      {"ko_code", "파이썬으로 퀵정렬 함수를 구현하고 시간복잡도를 한 줄로 설명해줘.", gen_limit},
      {"ko_prose", "대한민국의 수도 서울과 한강이 도시 발전에 미친 영향을 간결하게 설명해줘.", gen_limit},
      {"en_prose", "Explain why memory bandwidth dominates autoregressive LLM decoding in one clear paragraph.", gen_limit},
  };

  std::vector<double> dec_tps_list;
  std::vector<std::vector<int32_t>> mtp_gens;
  double total_hit = 0, total_exp = 0;

  std::printf("=== g4x E2E Benchmark (Gemma 4 26B-A4B heretic-FITQ-4.5bpw, T=0 greedy, %s) ===\n",
              cfg.exact_f32 ? "EXACT-F32" : "FAST-A8");

  for (const auto& bp : suite) {
    engine.reset_kv();
    engine.reset_profile();
    if (dflash.is_loaded()) dflash.reset_kv();
    const std::string full = std::string("<bos><|turn>user\n") + bp.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    const auto ids = tok.encode(full, false);

    const auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (!engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &next_tok, nullptr, &err)) {
      std::fprintf(stderr, "Prefill error on %s: %s\n", bp.name, err.c_str());
      return 1;
    }
    const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    engine.reset_profile();
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> gen;
    int pos = static_cast<int>(ids.size());
    int64_t total_drafted = 0, total_accepted = 0, total_steps = 0;
    double total_draft_ms = 0.0;

    if (dflash.is_loaded()) {
      std::vector<int32_t> drafts, verify_in, verify_pred;
      while (static_cast<int>(gen.size()) < bp.gen_tokens) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        const int rem = bp.gen_tokens - static_cast<int>(gen.size());
        const int K = std::min({dflash_block, g4x::spec::kMaxVerifyRows, rem + 1});
        const int n_dft = dflash.draft_tokens(engine, next_tok, pos, K, drafts, &total_draft_ms);
        total_drafted += n_dft;

        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        verify_pred.resize(static_cast<size_t>(R));

        if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
          std::fprintf(stderr, "DFlash verify error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
        ++total_steps;

        int acc = 0;
        bool hit_eos = false;
        while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
          const int32_t tok_id = drafts[static_cast<size_t>(acc)];
          if (tok_id == tok.eos_id() || tok_id == tok.turn_end_id()) { hit_eos = true; break; }
          gen.push_back(tok_id);
          ++acc;
          if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        }
        total_accepted += acc;
        dflash.inject_from_device(engine, engine.d_dflash_tap(), acc + 1, pos);
        if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        next_tok = verify_pred[static_cast<size_t>(acc)];
        pos += (acc + 1);
      }
    } else if (!mtp.is_loaded()) {
      for (int g = 0; g < bp.gen_tokens; ++g) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        if (!engine.step_token(next_tok, pos++, true, &next_tok, nullptr, &err)) {
          std::fprintf(stderr, "Decode error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
      }
    } else {
      // Lossless Greedy Speculative Decoding Loop with Gemma 4 MTP Assistant Drafter!
      // After prefill, `next_tok` is the 1st generated token (anchor at `pos`), and
      // `engine.d_tap_rows()` holds the post-final-norm hidden state from `pos - 1`!
      int tap_row_idx = 0;
      int pl_cooldown = 0;
      std::vector<int32_t> history = ids;
      std::vector<int32_t> drafts;
      std::vector<int32_t> verify_in;
      std::vector<int32_t> verify_pred;
      while (static_cast<int>(gen.size()) < bp.gen_tokens) {
        if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
        gen.push_back(next_tok);
        history.push_back(next_tok);
        if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        const int rem = bp.gen_tokens - static_cast<int>(gen.size());
        const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
        bool used_pl = false;
        int n_dft = 0;
        if (use_prompt_lookup && pl_cooldown == 0) {
          const int pl_k = std::min(g4x::spec::kMaxVerifyRows - 1, rem);
          n_dft = g4x::try_prompt_lookup(history, pl_k, tok.eos_id(), tok.turn_end_id(), drafts);
          if (n_dft >= 2) used_pl = true;
          else n_dft = 0;
        }
        if (!used_pl) {
          const float* tap_ptr = engine.d_tap_rows() + static_cast<size_t>(tap_row_idx) * g4x::spec::kHiddenSize;
          n_dft = mtp.draft_tokens(engine, next_tok, tap_ptr, pos, max_k, spec_pmin, drafts, &total_draft_ms);
        }
        total_drafted += n_dft;

        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        verify_pred.resize(static_cast<size_t>(R));

        if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
          std::fprintf(stderr, "Verify error on %s: %s\n", bp.name, err.c_str());
          return 1;
        }
        ++total_steps;

        // Match drafted tokens against exact target greedy predictions!
        int acc = 0;
        bool hit_eos = false;
        while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
          const int32_t tok_id = drafts[static_cast<size_t>(acc)];
          if (tok_id == tok.eos_id() || tok_id == tok.turn_end_id()) {
            hit_eos = true;
            break;
          }
          gen.push_back(tok_id);
          history.push_back(tok_id);
          ++acc;
          if (static_cast<int>(gen.size()) >= bp.gen_tokens) break;
        }
        if (used_pl) {
          pl_cooldown = (acc == 0) ? 4 : 0;
        } else if (pl_cooldown > 0) {
          --pl_cooldown;
        }
        total_accepted += acc;
        if (hit_eos || static_cast<int>(gen.size()) >= bp.gen_tokens) break;

        // Bonus token = verify_pred[acc], its post-final-norm hidden state is at tap row `acc`!
        next_tok = verify_pred[static_cast<size_t>(acc)];
        tap_row_idx = acc;
        pos += (acc + 1);
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double dec_tps = gen.empty() ? 0.0 : (gen.size() * 1000.0 / dec_ms);
    dec_tps_list.push_back(dec_tps);
    if (check_mtp_parity || check_dflash_parity) mtp_gens.push_back(gen);

    const auto& p = engine.stats().prof;
    total_hit += static_cast<double>(p.exp_hits);
    total_exp += static_cast<double>(p.exp_hits + p.exp_misses);
    const double hit_pct = (p.exp_hits + p.exp_misses) ? (100.0 * p.exp_hits / (p.exp_hits + p.exp_misses)) : 0.0;

    std::string preview = tok.decode(gen);
    for (char& c : preview) if (c == '\n' || c == '\r') c = ' ';
    if (preview.size() > 96) {
      size_t cut = 96;
      while (cut > 0 && (static_cast<unsigned char>(preview[cut]) & 0xC0u) == 0x80u) --cut;
      preview.resize(cut);
    }

    if (dflash.is_loaded() || mtp.is_loaded()) {
      const char* tag = dflash.is_loaded() ? "DF" : "MTP";
      const double acc_pct = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
      const double tok_per_step = total_steps > 0 ? (static_cast<double>(gen.size()) / total_steps) : 0.0;
      const double d = total_steps > 0 ? static_cast<double>(total_steps) : 1.0;
      if (cfg.profile) {
        std::printf(
            "[%-9s] pt=%2zu gen=%3zu | DEC=%6.2f tok/s | hit=%5.1f%% | "
            "%s(acc=%5.1f%% st=%lld tok/st=%.2f dft=%.1fms=%.2fms/d) | "
            "ver/st(ap=%.1f kv=%.1f r=%.1f mlp=%.1f ge=%.1f ce=%.1f cb=%.1f lm=%.1f)\n",
            bp.name, ids.size(), gen.size(), dec_tps, hit_pct,
            tag, acc_pct, (long long)total_steps, tok_per_step, total_draft_ms,
            total_drafted > 0 ? (total_draft_ms / total_drafted) : 0.0,
            p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
            p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d);
      } else {
        std::printf(
            "[%-9s] pt=%2zu gen=%3zu | TTFT=%6.1fms | DEC=%6.2f tok/s | hit=%5.1f%% | "
            "%s(acc=%5.1f%% tok/st=%.2f dft=%.1fms) | %s\n",
            bp.name, ids.size(), gen.size(), pp_ms, dec_tps, hit_pct,
            tag, acc_pct, tok_per_step, total_draft_ms, preview.c_str());
      }
    } else {
      const double d = p.tokens > 0 ? static_cast<double>(p.tokens) : 1.0;
      std::printf(
          "[%-9s] pt=%2zu gen=%3zu | TTFT=%6.1fms | DEC=%6.2f tok/s | hit=%5.1f%% | "
          "prof(ap=%.1f kv=%.1f r=%.1f mlp=%.1f ge=%.1f ce=%.1f cb=%.1f lm=%.1f) | %s\n",
          bp.name, ids.size(), gen.size(), pp_ms, dec_tps, hit_pct,
          p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
          p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d,
          preview.c_str());
    }
  }

  std::sort(dec_tps_list.begin(), dec_tps_list.end());
  const double med5 = dec_tps_list[dec_tps_list.size() / 2];
  double mean5 = 0.0;
  for (double v : dec_tps_list) mean5 += v;
  mean5 /= static_cast<double>(dec_tps_list.size());
  std::printf("=== SUMMARY: Med5=%.2f tok/s | Mean5=%.2f tok/s | AvgHit=%.1f%% | VRAM_exp=%d/%d | free_after=%zu MiB ===\n",
              med5, mean5, total_exp ? 100.0 * total_hit / total_exp : 0.0,
              engine.stats().vram_experts, engine.stats().total_experts,
              engine.stats().free_vram_after_load_mib);

  if ((check_mtp_parity && mtp.is_loaded()) || (check_dflash_parity && dflash.is_loaded())) {
    const char* ptag = dflash.is_loaded() ? "DFLASH" : "MTP";
    engine.set_dflash_prefill_cb(nullptr);
    int exact_prompts = 0;
    size_t idx = 0;
    for (const auto& bp : suite) {
      engine.reset_kv();
      const std::string full = std::string("<bos><|turn>user\n") + bp.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
      const auto ids = tok.encode(full, false);
      int32_t nt = 0;
      if (!engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &nt, nullptr, &err)) return 1;
      std::vector<int32_t> ref_gen;
      int pos = static_cast<int>(ids.size());
      for (int g = 0; g < bp.gen_tokens; ++g) {
        if (nt == tok.eos_id() || nt == tok.turn_end_id()) break;
        ref_gen.push_back(nt);
        if (!engine.step_token(nt, pos++, true, &nt, nullptr, &err)) return 1;
      }
      const auto& mg = mtp_gens[idx++];
      int match = 0;
      const int lim = static_cast<int>(std::min(mg.size(), ref_gen.size()));
      while (match < lim && mg[match] == ref_gen[match]) ++match;
      const bool ok = (mg == ref_gen);
      if (ok) ++exact_prompts;
      std::printf("[%s PARITY %-9s] prefix_match=%d/%zu (dft=%zu ref=%zu) %s\n",
                  ptag, bp.name, match, ref_gen.size(), mg.size(), ref_gen.size(), ok ? "EXACT" : "DIFF");
    }
    std::printf("=== %s PARITY: %d/5 EXACT ===\n", ptag, exact_prompts);
  }
  return 0;
}
