#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "g4x/prompt_lookup.h"
#include "runtime/dflash_drafter.h"
#include "runtime/eagle3_drafter.h"
#include "runtime/gemma4_engine.h"
#include "runtime/mtp_drafter.h"
#include "runtime/tokenizer.h"
#include "vision/gemma4_vision.h"

int main(int argc, char** argv) {
  g4x::EngineConfig cfg;
  if (const char* env = std::getenv("G4X_MODEL_DIR"); env && *env) cfg.model_dir = env;
  std::string mtp_path;
  std::string dflash_dir;
  std::string eagle3_dir;
  bool rebuild_eagle3_q4 = false;
  int dflash_block = 16;
  bool dflash_adaptive = true;
  bool rebuild_dflash_q4 = false;
  std::vector<std::string> image_paths;
  std::string prompt = "Write a concise Python binary_search function.";
  int max_tokens = 128;
  int spec_k = 5;
  float spec_pmin = 0.55f;
  bool user_spec_k = false;
  bool user_spec_pmin = false;
  int tree_nodes = 8;
  int tree_depth = 6;
  int tree_mode = -1;  // -1=default linear, 1=opt-in --tree, 0=auto
  bool mtp_full_vocab = false;
  std::string mtp_shortlist_path;
  bool raw_prompt = false;
  bool enable_thinking = false;
  bool use_prompt_lookup = false;  // Opt-in via --prompt-lookup
  g4x::SamplingParams sp;
  uint64_t seed = 42;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
    else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
    else if (a == "--eagle3" && i + 1 < argc) eagle3_dir = argv[++i];
    else if (a == "--rebuild-eagle3-q4") rebuild_eagle3_q4 = true;
    else if (a == "--dflash-block" && i + 1 < argc) dflash_block = std::atoi(argv[++i]);
    else if (a == "--dflash-adaptive") dflash_adaptive = true;
    else if (a == "--no-dflash-adaptive") dflash_adaptive = false;
    else if (a == "--rebuild-dflash-q4") rebuild_dflash_q4 = true;
    else if (a == "--spec-k" && i + 1 < argc) { spec_k = std::atoi(argv[++i]); user_spec_k = true; }
    else if (a == "--spec-pmin" && i + 1 < argc) { spec_pmin = std::atof(argv[++i]); user_spec_pmin = true; }
    else if (a == "--tree-nodes" && i + 1 < argc) tree_nodes = std::atoi(argv[++i]);
    else if (a == "--tree-depth" && i + 1 < argc) tree_depth = std::atoi(argv[++i]);
    else if (a == "--tree") tree_mode = 1;
    else if (a == "--no-tree") tree_mode = -1;
    else if (a == "--moe-topk" && i + 1 < argc) cfg.moe_topk = std::atoi(argv[++i]);
    else if (a == "--moe-wthr" && i + 1 < argc) cfg.moe_wthr = std::atof(argv[++i]);
    else if (a == "--mtp-full-vocab") mtp_full_vocab = true;
    else if (a == "--mtp-shortlist" && i + 1 < argc) mtp_shortlist_path = argv[++i];
    else if (a == "--lm-shortlist" && i + 1 < argc) cfg.lm_shortlist_path = argv[++i];
    else if (a == "--no-verify-graph") cfg.verify_cuda_graph = false;
    else if (a == "--vram-q2") cfg.vram_q2 = true;
    else if (a == "--vram-mixed" && i + 1 < argc) cfg.vram_mixed_exact = std::atoi(argv[++i]);
    else if (a == "--pcie-frac" && i + 1 < argc) cfg.pcie_frac = std::atof(argv[++i]);
    else if (a == "--expert-profile" && i + 1 < argc) cfg.expert_profile_path = argv[++i];
    else if (a == "--expert-profile-ro") cfg.expert_profile_readonly = true;
    else if (a == "--no-pin-ram") cfg.pin_ram_experts = false;
    else if (a == "--prompt-lookup") use_prompt_lookup = true;
    else if (a == "--no-prompt-lookup") use_prompt_lookup = false;
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--prompt-file" && i + 1 < argc) {
      std::ifstream pfs(argv[++i]);
      if (!pfs) { std::fprintf(stderr, "Error: cannot open --prompt-file\n"); return 1; }
      std::ostringstream pss; pss << pfs.rdbuf(); prompt = pss.str();
    }
    else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
    else if (a == "--vram-budget" && i + 1 < argc) cfg.vram_budget_mib = std::atoi(argv[++i]);
    else if (a == "--temp" && i + 1 < argc) sp.temperature = std::atof(argv[++i]);
    else if (a == "--top-k" && i + 1 < argc) sp.top_k = std::atoi(argv[++i]);
    else if (a == "--top-p" && i + 1 < argc) sp.top_p = std::atof(argv[++i]);
    else if (a == "--min-p" && i + 1 < argc) sp.min_p = std::atof(argv[++i]);
    else if (a == "--repeat-penalty" && i + 1 < argc) sp.repeat_penalty = std::atof(argv[++i]);
    else if (a == "--presence-penalty" && i + 1 < argc) sp.presence_penalty = std::atof(argv[++i]);
    else if (a == "--frequency-penalty" && i + 1 < argc) sp.frequency_penalty = std::atof(argv[++i]);
    else if ((a == "--penalty-last-n" || a == "--repeat-last-n") && i + 1 < argc) sp.repeat_last_n = std::max(0, std::atoi(argv[++i]));
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--think") enable_thinking = true;
    else if (a == "--exact") cfg.exact_f32 = true;
    else if (a == "--kv-fp16") cfg.kv_fp16 = true;
    else if (a == "--kv-tq") cfg.kv_tq = true;
    else if (a == "--cold-q2") cfg.cold_q2 = true;
    else if (a == "--cold-q2-thr" && i + 1 < argc) cfg.cold_q2_hobbit_thr = std::atof(argv[++i]);
    else if (a == "--case-skip" && i + 1 < argc) cfg.case_skip_thr = std::atof(argv[++i]);
    else if (a == "--moe-spec-budget" && i + 1 < argc) cfg.moe_spec_budget = std::atoi(argv[++i]);
    else if (a == "--rebuild-cold-q2") { cfg.cold_q2 = true; cfg.rebuild_cold_q2 = true; }
    else if (a == "--auto-balance") cfg.auto_balance = true;
    else if (a == "--dense-q8") { cfg.dense_q4 = false; cfg.dense_q4_mask = 0; cfg.dense_q6_mask = 0; }
    else if (a == "--dense-q4-mask" && i + 1 < argc) { cfg.dense_q4_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--dense-q6-mask" && i + 1 < argc) { cfg.dense_q6_mask = std::atoi(argv[++i]); cfg.dense_q4 = ((cfg.dense_q4_mask | cfg.dense_q6_mask) != 0); }
    else if (a == "--rebuild-q4") cfg.rebuild_q4_cache = true;
    else if (a == "--all-cpu") cfg.all_cpu_experts = true;
    else if (a == "--profile") cfg.profile = true;
    else if (a == "--raw") raw_prompt = true;
  }
  if (cfg.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model <dir> (or G4X_MODEL_DIR) is required.\n");
    return 1;
  }
  if (cfg.max_ctx < 3) {
    std::fprintf(stderr, "Error: --ctx must allow a prompt and generation.\n");
    return 1;
  }
  if (!mtp_path.empty() && (cfg.kv_fp16 || cfg.exact_f32)) {
    std::fprintf(stderr, "Error: --mtp is incompatible with --kv-fp16 or --exact.\n");
    return 1;
  }
  if (image_paths.size() > g4x::vision::kMaxImages ||
      (!image_paths.empty() && (cfg.kv_fp16 || cfg.exact_f32))) {
    std::fprintf(stderr, "Error: Vision accepts up to 8 images and requires --exact and --kv-fp16 disabled.\n");
    return 1;
  }
  if (!dflash_dir.empty()) cfg.mtp_vram_reserve_mib = g4x::DFlashDrafter::vram_reserve_mib(cfg.max_ctx);
  else if (!eagle3_dir.empty()) cfg.mtp_vram_reserve_mib = 165;
  else if (!mtp_path.empty()) cfg.mtp_vram_reserve_mib = mtp_full_vocab ? 240 : 115;
  if (cfg.vram_q2 && !user_spec_k) spec_k = 6;
  if (cfg.vram_q2 && !user_spec_pmin) spec_pmin = 0.45f;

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

  g4x::MtpDrafter mtp;
  g4x::DFlashDrafter dflash;
  g4x::Eagle3Drafter eagle3;
  const int32_t* cur_prefill_toks = nullptr;
  if (!eagle3_dir.empty()) {
    if (!eagle3.load(eagle3_dir, cfg.max_ctx, rebuild_eagle3_q4, &err)) {
      std::fprintf(stderr, "EAGLE-3 load error: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(eagle3.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      if (cur_prefill_toks) eagle3.inject_prefill_from_host(engine, cur_prefill_toks + p0, h_tap, n_rows, p0);
    });
  } else if (!dflash_dir.empty()) {
    if (!dflash.load(dflash_dir, cfg.max_ctx, rebuild_dflash_q4, &err)) {
      std::fprintf(stderr, "DFlash load error: %s\n", err.c_str());
      return 1;
    }
    engine.enable_dflash_tap(dflash.target_layer_ids(), [&](const float* h_tap, int n_rows, int p0) {
      dflash.inject_from_host(engine, h_tap, n_rows, p0);
    });
  } else if (!mtp_path.empty()) {
    std::vector<int32_t> shortlist;
    const std::vector<int32_t>* sl_ptr = nullptr;
    if (!mtp_full_vocab) {
      shortlist = mtp_shortlist_path.empty()
          ? tok.build_ko_en_shortlist(32768)
          : tok.build_corpus_shortlist(mtp_shortlist_path, 32768);
      sl_ptr = &shortlist;
    }
    if (!mtp.load(mtp_path.c_str(), &err, sl_ptr)) {
      std::fprintf(stderr, "MTP load error: %s\n", err.c_str());
      return 1;
    }
  }

  std::vector<int32_t> ids;
  std::vector<std::vector<float>> img_embs;
  std::vector<g4x::Gemma4Engine::ImageSpan> img_spans;
  if (image_paths.empty()) {
    std::string full_prompt = raw_prompt
        ? prompt
        : (enable_thinking
               ? ("<bos><|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n")
               : ("<bos><|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"));
    ids = tok.encode(full_prompt, false);
  } else {
    const std::string prefix = enable_thinking ? "<bos><|turn>user\n" : "<bos><|turn>user\n";
    ids = tok.encode(prefix, false);
    img_embs.resize(image_paths.size());
    for (size_t i = 0; i < image_paths.size(); ++i) {
      int n_soft = 0, pw = 0, ph = 0;
      double vms = 0.0;
      if (!engine.encode_image_file(image_paths[i], img_embs[i], n_soft, pw, ph, vms, &err)) {
        std::fprintf(stderr, "Vision error (%s): %s\n", image_paths[i].c_str(), err.c_str());
        return 1;
      }
      std::printf("[g4x-vision] Encoded %s -> %dx%d -> %d soft tokens in %.1f ms (0 permanent VRAM)\n",
                  image_paths[i].c_str(), pw, ph, n_soft, vms);
      ids.push_back(g4x::vision::kBoiTokenId);
      const int start_idx = static_cast<int>(ids.size());
      for (int k = 0; k < n_soft; ++k) ids.push_back(g4x::vision::kImageTokenId);
      ids.push_back(g4x::vision::kEoiTokenId);
      img_spans.push_back({start_idx, n_soft, img_embs[i].data()});
    }
    const std::string suffix = enable_thinking
        ? (prompt + "<turn|>\n<|turn>model\n<|channel>thought\n")
        : (prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    const auto suf_ids = tok.encode(suffix, false);
    ids.insert(ids.end(), suf_ids.begin(), suf_ids.end());
  }
  const bool stochastic = sp.is_stochastic();
  const bool use_eagle3 = eagle3.is_loaded() && !cfg.exact_f32;
  const bool use_dflash = !use_eagle3 && dflash.is_loaded() && !cfg.exact_f32;
  const bool use_mtp = !use_eagle3 && !use_dflash && mtp.is_loaded() && !cfg.exact_f32;
  const bool use_tree = use_mtp && !cfg.kv_fp16 && tree_nodes > 1 && (tree_mode == 1 || (tree_mode == 0 && stochastic));
  std::printf("[g4x-cli] Prompt tokens: %zu | mode=%s%s%s\n",
              ids.size(), cfg.exact_f32 ? "EXACT-F32" : "FAST-A8",
              use_eagle3 ? (stochastic ? " + EAGLE3-STOCH" : " + EAGLE3")
              : (use_dflash ? (stochastic ? " + DFLASH-STOCH" : " + DFLASH")
                         : (use_mtp ? (use_tree ? (stochastic ? " + TREE-MTP-STOCH" : " + TREE-MTP")
                                                : (stochastic ? " + MTP-STOCH" : " + MTP"))
                                    : (stochastic ? " + SAMPLE" : ""))),
              img_spans.empty() ? "" : " + VISION");

  const auto tp0 = std::chrono::steady_clock::now();
  int32_t next_tok = 0;
  float max_logit = 0.0f;
  cur_prefill_toks = ids.data();
  const bool pp_ok = img_spans.empty()
      ? engine.prefill_tokens(ids.data(), static_cast<int>(ids.size()), 0, &next_tok, &max_logit, &err)
      : engine.prefill_multimodal(ids.data(), static_cast<int>(ids.size()), 0, img_spans, &next_tok, &max_logit, &err);
  cur_prefill_toks = nullptr;
  if (!pp_ok) {
    std::fprintf(stderr, "Prefill error: %s\n", err.c_str());
    return 1;
  }
  if (stochastic) next_tok = engine.sample_last_logits(sp, seed, ids);
  const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
  std::printf("[g4x-cli] TTFT: %.1f ms (%.1f tok/s)\n---\n", pp_ms, ids.size() * 1000.0 / pp_ms);

  engine.reset_profile();
  const auto td0 = std::chrono::steady_clock::now();
  std::vector<int32_t> out_ids;
  std::vector<int32_t> all_ids = ids;
  int pos = static_cast<int>(ids.size());
  int64_t total_drafted = 0, total_accepted = 0, total_steps = 0;

  auto print_tok = [&](int32_t tid) {
    out_ids.push_back(tid);
    all_ids.push_back(tid);
    const std::string piece = tok.decode_token(tid);
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    std::fflush(stdout);
  };

  if (use_eagle3) {
    std::vector<int32_t> drafts, verify_in, verify_pred;
    std::vector<g4x::SparseDist> q_dists;
    while (static_cast<int>(out_ids.size()) < max_tokens) {
      if (tok.is_stop_id(next_tok)) break;
      print_tok(next_tok);
      const int rem = max_tokens - static_cast<int>(out_ids.size());
      if (rem <= 0) break;
      const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
      if (stochastic) {
        const int n_dft = eagle3.draft_tokens_stochastic(
            engine, next_tok, pos, max_k, sp, seed, all_ids,
            tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
        total_drafted += n_dft;
        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        g4x::StochasticVerifyResult vr;
        if (!engine.step_batch_verify_stochastic(
                verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, seed, all_ids, vr, &err)) {
          std::fprintf(stderr, "\nEAGLE-3 verify logits error: %s\n", err.c_str());
          return 1;
        }
        ++total_steps;
        bool hit_eos = false;
        for (int a = 0; a < vr.accepted; ++a) {
          const int32_t tid = drafts[static_cast<size_t>(a)];
          if (tok.is_stop_id(tid)) { hit_eos = true; break; }
          print_tok(tid);
          if (static_cast<int>(out_ids.size()) >= max_tokens) break;
        }
        total_accepted += vr.accepted;
        eagle3.observe_stochastic_accepted(vr.accepted, n_dft);
        engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
        eagle3.inject_verified_from_device(engine, drafts.data(), engine.d_dflash_tap(), vr.accepted, pos);
        if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
        next_tok = vr.next_token;
        pos += (vr.accepted + 1);
        continue;
      }

      const int n_dft = eagle3.draft_tokens(engine, next_tok, pos, max_k, spec_pmin, drafts, nullptr);
      total_drafted += n_dft;
      const int R = 1 + n_dft;
      verify_in.resize(static_cast<size_t>(R));
      verify_in[0] = next_tok;
      for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
      verify_pred.resize(static_cast<size_t>(R));
      if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
        std::fprintf(stderr, "\nEAGLE-3 verify error: %s\n", err.c_str());
        return 1;
      }
      ++total_steps;
      int acc = 0;
      bool hit_eos = false;
      while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
        const int32_t tid = drafts[static_cast<size_t>(acc)];
        if (tok.is_stop_id(tid)) { hit_eos = true; break; }
        print_tok(tid);
        ++acc;
        if (static_cast<int>(out_ids.size()) >= max_tokens) break;
      }
      total_accepted += acc;
      eagle3.inject_verified_from_device(engine, drafts.data(), engine.d_dflash_tap(), acc, pos);
      if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
      next_tok = verify_pred[static_cast<size_t>(acc)];
      pos += (acc + 1);
    }
  } else if (use_dflash) {
    std::vector<int32_t> drafts, verify_in, verify_pred;
    std::vector<g4x::SparseDist> q_dists;
    g4x::DFlashBlockController df_ctrl(dflash_block, 3);
    while (static_cast<int>(out_ids.size()) < max_tokens) {
      if (tok.is_stop_id(next_tok)) break;
      print_tok(next_tok);
      const int rem = max_tokens - static_cast<int>(out_ids.size());
      if (rem <= 0) break;
      const int K = dflash_adaptive ? df_ctrl.next_block(rem)
                                    : std::min({dflash_block, g4x::spec::kMaxVerifyRows, rem + 1});

      if (stochastic) {
        const int n_dft = dflash.draft_tokens_stochastic(
            engine, next_tok, pos, K, sp, seed, all_ids,
            tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
        total_drafted += n_dft;
        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        g4x::StochasticVerifyResult vr;
        if (!engine.step_batch_verify_stochastic(
                verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, seed, all_ids, vr, &err)) {
          std::fprintf(stderr, "\nDFlash verify logits error: %s\n", err.c_str());
          return 1;
        }
        ++total_steps;
        bool hit_eos = false;
        for (int a = 0; a < vr.accepted; ++a) {
          const int32_t tid = drafts[static_cast<size_t>(a)];
          if (tok.is_stop_id(tid)) { hit_eos = true; break; }
          print_tok(tid);
          if (static_cast<int>(out_ids.size()) >= max_tokens) break;
        }
        total_accepted += vr.accepted;
        engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
        if (dflash_adaptive) df_ctrl.observe(vr.accepted);
        dflash.inject_from_device(engine, engine.d_dflash_tap(), vr.accepted + 1, pos);
        if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
        next_tok = vr.next_token;
        pos += (vr.accepted + 1);
        continue;
      }

      const int n_dft = dflash.draft_tokens(engine, next_tok, pos, K, drafts, nullptr);
      total_drafted += n_dft;
      const int R = 1 + n_dft;
      verify_in.resize(static_cast<size_t>(R));
      verify_in[0] = next_tok;
      for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
      verify_pred.resize(static_cast<size_t>(R));
      if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
        std::fprintf(stderr, "\nDFlash verify error: %s\n", err.c_str());
        return 1;
      }
      ++total_steps;
      int acc = 0;
      bool hit_eos = false;
      while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
        const int32_t tid = drafts[static_cast<size_t>(acc)];
        if (tok.is_stop_id(tid)) { hit_eos = true; break; }
        print_tok(tid);
        ++acc;
        if (static_cast<int>(out_ids.size()) >= max_tokens) break;
      }
      total_accepted += acc;
      if (dflash_adaptive) df_ctrl.observe(acc);
      dflash.inject_from_device(engine, engine.d_dflash_tap(), acc + 1, pos);
      if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
      next_tok = verify_pred[static_cast<size_t>(acc)];
      pos += (acc + 1);
    }
  } else if (!use_mtp) {
    for (int g = 0; g < max_tokens; ++g) {
      if (tok.is_stop_id(next_tok)) break;
      print_tok(next_tok);
      if (!engine.step_token(next_tok, pos++, true, &next_tok, &max_logit, &err,
                             stochastic ? &sp : nullptr, stochastic ? &seed : nullptr,
                             stochastic ? &all_ids : nullptr)) {
        std::fprintf(stderr, "\nDecode error: %s\n", err.c_str());
        return 1;
      }
    }
  } else {
    int tap_row_idx = 0;
    int pl_cooldown = 0;
    std::vector<int32_t> drafts, verify_in, verify_pred;
    std::vector<g4x::SparseDist> q_dists;
    while (static_cast<int>(out_ids.size()) < max_tokens) {
      if (tok.is_stop_id(next_tok)) break;
      print_tok(next_tok);
      const int rem = max_tokens - static_cast<int>(out_ids.size());
      if (rem <= 0) break;
      const int max_k = std::min({spec_k, g4x::spec::kMaxVerifyRows - 1, rem});
      const float* tap_ptr = engine.d_tap_rows() + static_cast<size_t>(tap_row_idx) * g4x::spec::kHiddenSize;

      if (use_tree && !(use_prompt_lookup && pl_cooldown == 0)) {
        g4x::SpecTree tree;
        std::vector<int32_t> acc_toks;
        int32_t bonus_tok = 0;
        int tap_row = 0;
        const int eff_nodes = std::min({tree_nodes, g4x::spec::kMaxVerifyRows, rem + 1});
        if (eff_nodes >= 2) {
          if (stochastic) {
            if (!mtp.draft_tree_stochastic(engine, next_tok, tap_ptr, pos, eff_nodes, tree_depth,
                                           sp, seed, all_ids, tok.eos_id(), tok.turn_end_id(),
                                           tree, q_dists, nullptr)) {
              std::fprintf(stderr, "\nTree-MTP stoch draft error\n");
              return 1;
            }
            total_drafted += (tree.n_nodes - 1);
            if (!engine.step_tree_stochastic(tree, q_dists, pos, sp, seed, all_ids,
                                             acc_toks, bonus_tok, tap_row, &err)) {
              std::fprintf(stderr, "\nTree-MTP stoch verify error: %s\n", err.c_str());
              return 1;
            }
          } else {
            if (!mtp.draft_tree(engine, next_tok, tap_ptr, pos, eff_nodes, tree_depth, tree, nullptr)) {
              std::fprintf(stderr, "\nTree-MTP draft error\n");
              return 1;
            }
            total_drafted += (tree.n_nodes - 1);
            if (!engine.step_tree_greedy(tree, pos, acc_toks, bonus_tok, tap_row, &err)) {
              std::fprintf(stderr, "\nTree-MTP verify error: %s\n", err.c_str());
              return 1;
            }
          }
          ++total_steps;
          bool hit_eos = false;
          for (int32_t tid : acc_toks) {
            if (tok.is_stop_id(tid)) { hit_eos = true; break; }
            print_tok(tid);
            if (static_cast<int>(out_ids.size()) >= max_tokens) break;
          }
          total_accepted += static_cast<int64_t>(acc_toks.size());
          if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
          next_tok = bonus_tok;
          tap_row_idx = tap_row;
          pos += static_cast<int>(acc_toks.size()) + 1;
          continue;
        }
      }

      if (stochastic) {
        const int n_dft = mtp.draft_tokens_stochastic(
            engine, next_tok, tap_ptr, pos, max_k, sp, seed, all_ids,
            tok.eos_id(), tok.turn_end_id(), drafts, q_dists, nullptr);
        total_drafted += n_dft;

        const int R = 1 + n_dft;
        verify_in.resize(static_cast<size_t>(R));
        verify_in[0] = next_tok;
        for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
        g4x::StochasticVerifyResult vr;
        if (!engine.step_batch_verify_stochastic(
                verify_in.data(), R, pos, drafts.data(), q_dists.data(), sp, seed, all_ids, vr, &err)) {
          std::fprintf(stderr, "\nVerify logits error: %s\n", err.c_str());
          return 1;
        }
        ++total_steps;
        bool hit_eos = false;
        for (int a = 0; a < vr.accepted; ++a) {
          const int32_t tid = drafts[static_cast<size_t>(a)];
          if (tok.is_stop_id(tid)) { hit_eos = true; break; }
          print_tok(tid);
          if (static_cast<int>(out_ids.size()) >= max_tokens) break;
        }
        total_accepted += vr.accepted;
        mtp.observe_stochastic_accepted(vr.accepted, n_dft);
        engine.set_apex_uncertainty(1.0f - std::min(1.0f, static_cast<float>(vr.accepted) / std::max(1, n_dft)));
        if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
        next_tok = vr.next_token;
        tap_row_idx = vr.accepted;
        pos += (vr.accepted + 1);
        continue;
      }

      bool used_pl = false;
      int n_dft = 0;
      if (use_prompt_lookup && pl_cooldown == 0) {
        const int pl_k = std::min(g4x::spec::kMaxVerifyRows - 1, rem);
        n_dft = g4x::try_prompt_lookup(all_ids, pl_k, tok.eos_id(), tok.turn_end_id(), drafts);
        if (n_dft >= 2) used_pl = true;
        else n_dft = 0;
      }
      if (!used_pl) {
        n_dft = mtp.draft_tokens(engine, next_tok, tap_ptr, pos, max_k, spec_pmin, drafts, nullptr);
      }
      total_drafted += n_dft;

      const int R = 1 + n_dft;
      verify_in.resize(static_cast<size_t>(R));
      verify_in[0] = next_tok;
      for (int i = 0; i < n_dft; ++i) verify_in[static_cast<size_t>(1 + i)] = drafts[static_cast<size_t>(i)];
      verify_pred.resize(static_cast<size_t>(R));
      if (!engine.step_batch(verify_in.data(), R, pos, R, verify_pred.data(), nullptr, &err)) {
        std::fprintf(stderr, "\nVerify error: %s\n", err.c_str());
        return 1;
      }
      ++total_steps;

      int acc = 0;
      bool hit_eos = false;
      while (acc < n_dft && verify_pred[static_cast<size_t>(acc)] == drafts[static_cast<size_t>(acc)]) {
        const int32_t tid = drafts[static_cast<size_t>(acc)];
        if (tok.is_stop_id(tid)) { hit_eos = true; break; }
        print_tok(tid);
        ++acc;
        if (static_cast<int>(out_ids.size()) >= max_tokens) break;
      }
      if (used_pl) pl_cooldown = (acc == 0) ? 4 : 0;
      else if (pl_cooldown > 0) --pl_cooldown;
      total_accepted += acc;
      if (hit_eos || static_cast<int>(out_ids.size()) >= max_tokens) break;
      next_tok = verify_pred[static_cast<size_t>(acc)];
      tap_row_idx = acc;
      pos += (acc + 1);
    }
  }
  const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  std::printf("\n---\n");

  const auto& p = engine.stats().prof;
  const int64_t tot_exp = p.exp_hits + p.exp_misses;
  std::printf("[g4x-cli] Generated %zu tokens in %.1f ms (%.2f tok/s) | VRAM expert hit=%.1f%% (%lld/%lld)",
              out_ids.size(), dec_ms, out_ids.size() * 1000.0 / dec_ms,
              tot_exp ? 100.0 * p.exp_hits / tot_exp : 0.0,
              static_cast<long long>(p.exp_hits), static_cast<long long>(tot_exp));
  if (use_eagle3 || use_dflash || use_mtp) {
    std::printf(" | %s(acc=%.1f%% tok/st=%.2f)",
                use_eagle3 ? "E3" : (use_dflash ? "DF" : "MTP"),
                total_drafted ? 100.0 * total_accepted / total_drafted : 0.0,
                total_steps ? static_cast<double>(out_ids.size()) / total_steps : 0.0);
  }
  if (p.case_skipped > 0 || p.moespec_dropped > 0) {
    std::printf(" | opt(case=%lld/%lld mspec_drop=%lld)",
                static_cast<long long>(p.case_skipped),
                static_cast<long long>(p.case_checked),
                static_cast<long long>(p.moespec_dropped));
  }
  std::printf("\n");
  if (cfg.profile) {
    const double denom = std::max<double>(1.0, static_cast<double>(total_steps ? total_steps : out_ids.size()));
    std::printf(
        "[g4x-prof] total=%.1f ms (%lld steps) | attn_proj=%.1f attn_kv=%.1f router=%.1f "
        "mlp=%.1f gpu_exp=%.1f cpu_exp=%.1f combine=%.1f lm=%.1f ms (per-step: kv=%.2f gpu=%.2f cpu=%.2f lm=%.2f)\n",
        dec_ms, static_cast<long long>(total_steps ? total_steps : out_ids.size()),
        p.attn_proj_ms, p.attn_kv_ms, p.router_ms, p.shared_mlp_ms,
        p.gpu_exp_ms, p.cpu_exp_wall_ms, p.combine_ms, p.lm_head_ms,
        p.attn_kv_ms / denom, p.gpu_exp_ms / denom, p.cpu_exp_wall_ms / denom, p.lm_head_ms / denom);
  }
  return 0;
}
