#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "runtime/gemma4_engine.h"
#include "runtime/tokenizer.h"

struct BenchPrompt {
  const char* name;
  const char* text;
  int gen_tokens;
};

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  cfg.model_dir = "/home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw";
  cfg.profile = false;
  int gen_limit = 128;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) gen_limit = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--kv-fp16") cfg.kv_fp16 = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--profile") cfg.profile = true;
  }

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

  const BenchPrompt suite[] = {
      {"en_struct", "Count from 1 to 60 separated by single spaces only.", gen_limit},
      {"en_code", "Write a clean Python function binary_search(nums, target) -> int with docstring.", gen_limit},
      {"ko_code", "파이썬으로 퀵정렬 함수를 구현하고 시간복잡도를 한 줄로 설명해줘.", gen_limit},
      {"ko_prose", "대한민국의 수도 서울과 한강이 도시 발전에 미친 영향을 간결하게 설명해줘.", gen_limit},
      {"en_prose", "Explain why memory bandwidth dominates autoregressive LLM decoding in one clear paragraph.", gen_limit},
  };

  std::vector<double> dec_tps_list;
  double total_hit = 0, total_exp = 0;

  std::printf("=== g4x E2E Benchmark (Gemma 4 26B-A4B heretic-FITQ-4.5bpw, T=0 greedy, %s) ===\n",
              cfg.exact_f32 ? "EXACT-F32" : "FAST-A8");

  for (const auto& bp : suite) {
    engine.reset_kv();
    engine.reset_profile();
    const std::string full = std::string("<bos><|turn>user\n") + bp.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    const auto ids = tok.encode(full, false);

    const auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (!engine.step_token(ids[i], static_cast<int>(i), i + 1 == ids.size(), &next_tok, nullptr, &err)) {
        std::fprintf(stderr, "Prefill error on %s: %s\n", bp.name, err.c_str());
        return 1;
      }
    }
    const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    engine.reset_profile();
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> gen;
    int pos = static_cast<int>(ids.size());
    for (int g = 0; g < bp.gen_tokens; ++g) {
      if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
      gen.push_back(next_tok);
      if (!engine.step_token(next_tok, pos++, true, &next_tok, nullptr, &err)) {
        std::fprintf(stderr, "Decode error on %s: %s\n", bp.name, err.c_str());
        return 1;
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double dec_tps = gen.empty() ? 0.0 : (gen.size() * 1000.0 / dec_ms);
    dec_tps_list.push_back(dec_tps);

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

    const double d = p.tokens > 0 ? static_cast<double>(p.tokens) : 1.0;
    std::printf(
        "[%-9s] pt=%2zu gen=%3zu | TTFT=%6.1fms | DEC=%6.2f tok/s | hit=%5.1f%% | "
        "prof(ap=%.1f kv=%.1f r=%.1f mlp=%.1f ge=%.1f ce=%.1f cb=%.1f lm=%.1f) | %s\n",
        bp.name, ids.size(), gen.size(), pp_ms, dec_tps, hit_pct,
        p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
        p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d,
        preview.c_str());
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
  return 0;
}
