#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "runtime/gemma4_engine.h"
#include "runtime/tokenizer.h"

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  cfg.model_dir = "/home/choi/LLM/models/gemma4-heretic-fitq-4.5bpw";
  std::string prompt = "Write a concise Python binary_search function.";
  int max_tokens = 128;
  bool raw_prompt = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--profile") cfg.profile = true;
    else if (a == "--raw") raw_prompt = true;
  }

  g4x::Tokenizer tok;
  std::string err;
  const std::string tok_path = cfg.model_dir + "/tokenizer.json";
  if (!tok.load(tok_path.c_str(), &err)) {
    std::fprintf(stderr, "Tokenizer load error: %s\n", err.c_str());
    return 1;
  }

  g4x::Gemma4Engine engine;
  if (!engine.load(cfg, &err)) {
    std::fprintf(stderr, "Engine load error: %s\n", err.c_str());
    return 1;
  }

  std::string full_prompt = raw_prompt
      ? prompt
      : ("<bos><|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
  std::vector<int32_t> ids = tok.encode(full_prompt, false);
  std::printf("[g4x-cli] Prompt tokens: %zu | mode=%s\n", ids.size(), cfg.exact_f32 ? "EXACT-F32" : "FAST-A8");

  const auto tp0 = std::chrono::steady_clock::now();
  int32_t next_tok = 0;
  float max_logit = 0.0f;
  for (size_t i = 0; i < ids.size(); ++i) {
    const bool last = (i + 1 == ids.size());
    if (!engine.step_token(ids[i], static_cast<int>(i), last, &next_tok, &max_logit, &err)) {
      std::fprintf(stderr, "Prefill error: %s\n", err.c_str());
      return 1;
    }
  }
  const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
  std::printf("[g4x-cli] TTFT: %.1f ms (%.1f tok/s)\n---\n", pp_ms, ids.size() * 1000.0 / pp_ms);

  engine.reset_profile();
  const auto td0 = std::chrono::steady_clock::now();
  std::vector<int32_t> out_ids;
  int pos = static_cast<int>(ids.size());
  for (int g = 0; g < max_tokens; ++g) {
    if (next_tok == tok.eos_id() || next_tok == tok.turn_end_id()) break;
    out_ids.push_back(next_tok);
    const std::string piece = tok.decode_token(next_tok);
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    std::fflush(stdout);
    if (!engine.step_token(next_tok, pos++, true, &next_tok, &max_logit, &err)) {
      std::fprintf(stderr, "\nDecode error: %s\n", err.c_str());
      return 1;
    }
  }
  const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  std::printf("\n---\n");

  const auto& p = engine.stats().prof;
  const int64_t tot_exp = p.exp_hits + p.exp_misses;
  std::printf("[g4x-cli] Generated %zu tokens in %.1f ms (%.2f tok/s) | VRAM expert hit=%.1f%% (%lld/%lld)\n",
              out_ids.size(), dec_ms, out_ids.size() * 1000.0 / dec_ms,
              tot_exp ? 100.0 * p.exp_hits / tot_exp : 0.0,
              static_cast<long long>(p.exp_hits), static_cast<long long>(tot_exp));

  if (cfg.profile && p.tokens > 0) {
    const double d = static_cast<double>(p.tokens);
    std::printf(
        "[PROF ms/tok] attn_proj=%.2f attn_kv=%.2f router=%.2f shared_mlp=%.2f "
        "gpu_exp_tot=%.2f cpu_exp_wall=%.2f combine=%.2f lm_head=%.2f\n",
        p.attn_proj_ms / d, p.attn_kv_ms / d, p.router_ms / d, p.shared_mlp_ms / d,
        p.gpu_exp_ms / d, p.cpu_exp_wall_ms / d, p.combine_ms / d, p.lm_head_ms / d);
  }
  return 0;
}
