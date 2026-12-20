#include "runtime/gemma4_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string_view>

#include "g4x/gemma4_ops.h"
#include "g4x/kernels.h"
#include "loader/json_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
  }
}

inline float gelu_tanh_host(float x) {
  return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

std::vector<float> decode_bf16_tensor(const FitqFile& ff, const TensorRecord& rec) {
  size_t elems = 1;
  for (int i = 0; i < rec.ndim; ++i) elems *= static_cast<size_t>(rec.shape[i]);
  std::vector<float> out(elems);
  const auto* p = reinterpret_cast<const uint16_t*>(ff.part_ptr(rec.data));
  for (size_t i = 0; i < elems; ++i) out[i] = bf16_bits_to_f32(p[i]);
  return out;
}

void parse_calib_freqs(const std::string& stats_path,
                       std::vector<std::array<int64_t, spec::kNumExperts>>& freqs) {
  freqs.assign(spec::kNumLayers, {});
  std::ifstream in(stats_path, std::ios::binary | std::ios::ate);
  if (!in) return;
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::string buf(static_cast<size_t>(sz), '\0');
  if (!in.read(buf.data(), sz)) return;
  json_min::Value root;
  if (!json_min::parse(buf, root, nullptr)) return;
  const auto* stats = root.find("stats");
  if (!stats || !stats->is_object()) return;

  for (const auto& [name, val] : stats->obj_val) {
    if (!val.is_object()) continue;
    const auto* role = val.find("role");
    const auto* kind = val.find("kind");
    if (!role || !role->is_string() || role->str_val != "experts") continue;
    if (!kind || !kind->is_string() || kind->str_val != "down") continue;
    const auto* n_val = val.find("n");
    if (!n_val || !n_val->is_int()) continue;

    // Parse "model.language_model.layers.<L>.experts.<E>.down"
    const size_t lp = name.find(".layers.");
    const size_t ep = name.find(".experts.");
    if (lp == std::string::npos || ep == std::string::npos) continue;
    const int l = std::atoi(name.c_str() + lp + 8);
    const int e = std::atoi(name.c_str() + ep + 9);
    if (l >= 0 && l < spec::kNumLayers && e >= 0 && e < spec::kNumExperts) {
      freqs[static_cast<size_t>(l)][static_cast<size_t>(e)] = n_val->int_val;
    }
  }
}

}  // namespace

Gemma4Engine::~Gemma4Engine() { unload(); }

void* Gemma4Engine::d_alloc(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  cuda_chk(cudaMalloc(&ptr, bytes), "cudaMalloc");
  dev_allocs_.push_back(ptr);
  return ptr;
}

void Gemma4Engine::unload() {
  if (stream_main_) {
    cudaStreamSynchronize(stream_main_);
    cudaStreamDestroy(stream_main_);
    stream_main_ = nullptr;
  }
  if (stream_d2h_) {
    cudaStreamDestroy(stream_d2h_);
    stream_d2h_ = nullptr;
  }
  if (stream_pcie_) {
    cudaStreamSynchronize(stream_pcie_);
    cudaStreamDestroy(stream_pcie_);
    stream_pcie_ = nullptr;
  }
  if (ev_router_done_) {
    cudaEventDestroy(ev_router_done_);
    ev_router_done_ = nullptr;
  }
  if (ev_moe_in_ready_) {
    cudaEventDestroy(ev_moe_in_ready_);
    ev_moe_in_ready_ = nullptr;
  }
  if (ev_cpu_sum_sent_) {
    cudaEventDestroy(ev_cpu_sum_sent_);
    ev_cpu_sum_sent_ = nullptr;
  }
  for (int i = 0; i < 2; ++i) {
    if (ev_pcie_ready_[i]) { cudaEventDestroy(ev_pcie_ready_[i]); ev_pcie_ready_[i] = nullptr; }
    if (ev_gpu_stage_done_[i]) { cudaEventDestroy(ev_gpu_stage_done_[i]); ev_gpu_stage_done_[i] = nullptr; }
    d_stage_[i] = nullptr;
  }
  if (ev_promote_done_) { cudaEventDestroy(ev_promote_done_); ev_promote_done_ = nullptr; }
  if (ev_main_before_promote_) { cudaEventDestroy(ev_main_before_promote_); ev_main_before_promote_ = nullptr; }
  promote_inflight_ = false;
  promote_slot_ = promote_layer_ = promote_exp_ = -1;
  cache_slots_.clear();
  cpu_sum_inflight_ = false;
  for (void* p : dev_allocs_) cudaFree(p);
  dev_allocs_.clear();

  if (h_top_ids_) { cudaFreeHost(h_top_ids_); h_top_ids_ = nullptr; }
  if (h_top_w_) { cudaFreeHost(h_top_w_); h_top_w_ = nullptr; }
  if (h_moe_in_) { cudaFreeHost(h_moe_in_); h_moe_in_ = nullptr; }
  if (h_cpu_moe_sum_) { cudaFreeHost(h_cpu_moe_sum_); h_cpu_moe_sum_ = nullptr; }
  if (h_embed_row_) { cudaFreeHost(h_embed_row_); h_embed_row_ = nullptr; }
  if (h_next_tok_) { cudaFreeHost(h_next_tok_); h_next_tok_ = nullptr; }
  if (h_max_logit_) { cudaFreeHost(h_max_logit_); h_max_logit_ = nullptr; }
  if (h_promote_bounce_) { cudaFreeHost(h_promote_bounce_); h_promote_bounce_ = nullptr; }

  delete pool_;
  pool_ = nullptr;
  layers_.clear();
  ff_.close();
  cur_pos_ = 0;
}

bool Gemma4Engine::load(const EngineConfig& cfg, std::string* err) {
  unload();
  cfg_ = cfg;
  stats_ = EngineStats{};
  const auto t0 = std::chrono::steady_clock::now();

  size_t free_b = 0, total_b = 0;
  cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo before");
  stats_.idle_vram_before_mib = (total_b - free_b) >> 20;

  const std::string fitq_path = cfg.model_dir + "/model.fitq";
  if (!ff_.open(fitq_path.c_str(), err)) return false;

  pool_ = new cpu::SpinPool(cfg.cpu_threads);
  cuda_chk(cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking), "stream_main");
  cuda_chk(cudaStreamCreateWithFlags(&stream_d2h_, cudaStreamNonBlocking), "stream_d2h");
  cuda_chk(cudaStreamCreateWithFlags(&stream_pcie_, cudaStreamNonBlocking), "stream_pcie");
  cuda_chk(cudaEventCreateWithFlags(&ev_router_done_, cudaEventDisableTiming), "ev_router");
  cuda_chk(cudaEventCreateWithFlags(&ev_moe_in_ready_, cudaEventDisableTiming), "ev_moe_in");
  cuda_chk(cudaEventCreateWithFlags(&ev_cpu_sum_sent_, cudaEventDisableTiming), "ev_cpu_sum_sent");
  for (int i = 0; i < 2; ++i) {
    cuda_chk(cudaEventCreateWithFlags(&ev_pcie_ready_[i], cudaEventDisableTiming), "ev_pcie_ready");
    cuda_chk(cudaEventCreateWithFlags(&ev_gpu_stage_done_[i], cudaEventDisableTiming), "ev_gpu_stage_done");
  }
  cuda_chk(cudaEventCreateWithFlags(&ev_promote_done_, cudaEventDisableTiming), "ev_promote_done");
  cuda_chk(cudaEventCreateWithFlags(&ev_main_before_promote_, cudaEventDisableTiming), "ev_main_bp");
  promote_inflight_ = false;
  promote_slot_ = promote_layer_ = promote_exp_ = -1;
  global_step_ = 0;
  total_promotions_ = 0;

  // Upload helper lambdas
  auto upload_bytes = [&](const void* src, size_t nb, size_t* counter) -> void* {
    void* dst = d_alloc(nb);
    if (nb > 0) cuda_chk(cudaMemcpy(dst, src, nb, cudaMemcpyHostToDevice), "H2D bytes");
    if (counter) *counter += nb;
    return dst;
  };
  auto upload_f32_vec = [&](const std::vector<float>& v, size_t* counter) -> float* {
    return static_cast<float*>(upload_bytes(v.data(), v.size() * sizeof(float), counter));
  };
  auto upload_signs = [&](const std::string& name, size_t* counter) -> uint32_t* {
    if (name.empty()) return nullptr;
    const auto* r = ff_.find(name);
    if (!r || !r->has_bits) return nullptr;
    return static_cast<uint32_t*>(upload_bytes(ff_.part_ptr(r->bits), r->bits.nbytes, counter));
  };
  auto upload_plain8 = [&](const std::string& name, uint32_t* shared_sign_in,
                           size_t* counter, DevPlain8& out) -> bool {
    const auto* r = ff_.find(name);
    if (!r || r->kind != StorageKind::Plain8) {
      if (err) *err = "missing plain8 tensor: " + name;
      return false;
    }
    out.M = static_cast<int>(r->shape[0]);
    out.K = static_cast<int>(r->shape[1]);
    out.rot_in = r->rot_in;
    out.rot_out = r->rot_out;
    out.u8 = static_cast<uint8_t*>(upload_bytes(ff_.part_ptr(r->u8), r->u8.nbytes, counter));
    out.s_row = static_cast<uint16_t*>(upload_bytes(ff_.part_ptr(r->s_row), r->s_row.nbytes, counter));
    if (r->has_out_signs) {
      out.out_signs = static_cast<uint32_t*>(
          upload_bytes(ff_.part_ptr(r->out_signs), r->out_signs.nbytes, counter));
    }
    out.sign_in = shared_sign_in ? shared_sign_in : upload_signs(r->sign_in_name, counter);
    return true;
  };
  auto upload_bf16_as_f32 = [&](const std::string& name, size_t* counter, float* mean_out = nullptr) -> float* {
    const auto* r = ff_.find(name);
    if (!r || r->kind != StorageKind::Exact) return nullptr;
    const std::vector<float> v = decode_bf16_tensor(ff_, *r);
    if (mean_out && !v.empty()) {
      double s = 0.0;
      for (float x : v) s += x;
      *mean_out = static_cast<float>(s / static_cast<double>(v.size()));
    }
    return upload_f32_vec(v, counter);
  };

  // Non-layer embeddings (kept in RAM) & lm_head / final norm (pinned in VRAM)
  const auto* emb_rec = ff_.find("model.language_model.embed_tokens.weight");
  if (!emb_rec || emb_rec->kind != StorageKind::Int8Row) {
    if (err) *err = "missing embed_tokens";
    return false;
  }
  emb_u8_ = ff_.part_ptr(emb_rec->u8);
  emb_scale_ = reinterpret_cast<const uint16_t*>(ff_.part_ptr(emb_rec->scale));
  emb_dim_ = static_cast<int>(emb_rec->shape[1]);

  d_final_norm_ = upload_bf16_as_f32("model.language_model.norm.weight", &stats_.non_expert_vram_bytes);
  d_lm_sign_in_ = upload_signs("HEAD.in.lm_head", &stats_.non_expert_vram_bytes);
  if (!upload_plain8("lm_head.weight", d_lm_sign_in_, &stats_.non_expert_vram_bytes, lm_head_)) return false;

  // Load 30 layers non-expert weights + KV caches
  layers_.resize(spec::kNumLayers);
  for (int l = 0; l < spec::kNumLayers; ++l) {
    LayerWeights& lw = layers_[static_cast<size_t>(l)];
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    lw.is_global = spec::is_global_layer(l);
    lw.n_kv = spec::kv_heads_for_layer(l);
    lw.hd = spec::head_dim_for_layer(l);
    lw.rot_pairs = lw.is_global ? spec::kGlobalRotPairs : (lw.hd / 2);
    lw.rope_theta = lw.is_global ? spec::kGlobalRopeTheta : spec::kSwaRopeTheta;
    lw.window = lw.is_global ? 0 : spec::kSwaWindow;
    lw.kv_cap = lw.is_global ? cfg.max_ctx : spec::kSwaWindow;

    float* mean_ptr = (l == 0) ? &stats_.layer0_norm_mean : nullptr;
    lw.d_attn_norm = upload_bf16_as_f32(p + "input_layernorm.weight", &stats_.non_expert_vram_bytes, mean_ptr);
    lw.d_attn_post_norm = upload_bf16_as_f32(p + "post_attention_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_q_norm = upload_bf16_as_f32(p + "self_attn.q_norm.weight", &stats_.non_expert_vram_bytes);
    lw.d_k_norm = upload_bf16_as_f32(p + "self_attn.k_norm.weight", &stats_.non_expert_vram_bytes);

    if (const auto* sr = ff_.find(p + "layer_scalar"); sr && sr->has_data) {
      lw.layer_scalar = bf16_bits_to_f32(*reinterpret_cast<const uint16_t*>(ff_.part_ptr(sr->data)));
    }

    lw.d_q_sign_in = upload_signs("L" + std::to_string(l) + ".in.self_attn.q_proj", &stats_.non_expert_vram_bytes);
    lw.d_o_sign_in = upload_signs("L" + std::to_string(l) + ".in.self_attn.o_proj", &stats_.non_expert_vram_bytes);
    if (!upload_plain8(p + "self_attn.q_proj.weight", lw.d_q_sign_in, &stats_.non_expert_vram_bytes, lw.q_proj)) return false;
    if (!upload_plain8(p + "self_attn.k_proj.weight", lw.d_q_sign_in, &stats_.non_expert_vram_bytes, lw.k_proj)) return false;
    if (!lw.is_global) {
      if (!upload_plain8(p + "self_attn.v_proj.weight", lw.d_q_sign_in, &stats_.non_expert_vram_bytes, lw.v_proj)) return false;
    }
    if (!upload_plain8(p + "self_attn.o_proj.weight", lw.d_o_sign_in, &stats_.non_expert_vram_bytes, lw.o_proj)) return false;

    // Shared MLP
    lw.d_ffn_norm = upload_bf16_as_f32(p + "pre_feedforward_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm = upload_bf16_as_f32(p + "post_feedforward_layernorm.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm_1 = upload_bf16_as_f32(p + "post_feedforward_layernorm_1.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_post_norm_2 = upload_bf16_as_f32(p + "post_feedforward_layernorm_2.weight", &stats_.non_expert_vram_bytes);
    lw.d_ffn_pre_norm_2 = upload_bf16_as_f32(p + "pre_feedforward_layernorm_2.weight", &stats_.non_expert_vram_bytes);

    lw.d_mlp_gu_sign_in = upload_signs("L" + std::to_string(l) + ".in.mlp.gate_proj", &stats_.non_expert_vram_bytes);
    lw.d_mlp_dn_sign_in = upload_signs("L" + std::to_string(l) + ".in.mlp.down_proj", &stats_.non_expert_vram_bytes);
    if (!upload_plain8(p + "mlp.gate_proj.weight", lw.d_mlp_gu_sign_in, &stats_.non_expert_vram_bytes, lw.mlp_gate)) return false;
    if (!upload_plain8(p + "mlp.up_proj.weight", lw.d_mlp_gu_sign_in, &stats_.non_expert_vram_bytes, lw.mlp_up)) return false;
    if (!upload_plain8(p + "mlp.down_proj.weight", lw.d_mlp_dn_sign_in, &stats_.non_expert_vram_bytes, lw.mlp_down)) return false;

    // Router
    const auto* rp = ff_.find(p + "router.proj.weight");
    if (!rp || !rp->has_data) {
      if (err) *err = "missing router.proj.weight at layer " + std::to_string(l);
      return false;
    }
    lw.d_router_proj_bf16 = static_cast<uint16_t*>(
        upload_bytes(ff_.part_ptr(rp->data), rp->data.nbytes, &stats_.non_expert_vram_bytes));
    lw.d_router_scale = upload_bf16_as_f32(p + "router.scale", &stats_.non_expert_vram_bytes);
    lw.d_per_expert_scale = upload_bf16_as_f32(p + "router.per_expert_scale", &stats_.non_expert_vram_bytes);

    // Shared expert gate_up input signs
    lw.d_exp_gu_sign_in = upload_signs("L" + std::to_string(l) + ".in.experts.gate_up", &stats_.non_expert_vram_bytes);

    // KV cache (FP16)
    const size_t kv_bytes = static_cast<size_t>(lw.kv_cap) * lw.n_kv * lw.hd * sizeof(__half);
    lw.d_k_cache = static_cast<__half*>(d_alloc(kv_bytes));
    lw.d_v_cache = static_cast<__half*>(d_alloc(kv_bytes));
    stats_.kv_vram_bytes += 2 * kv_bytes;
  }

  // Startup sanity check on RMSNorm weight convention!
  if (cfg.verbose) {
    std::printf("[g4x] Sanity: mean(layers.0.input_layernorm.weight) = %.6f\n", stats_.layer0_norm_mean);
  }
  if (std::abs(stats_.layer0_norm_mean) < 0.25f) {
    if (err) *err = "Unexpected RMSNorm weight mean (~0.0 instead of ~1.0); check (1+w) convention!";
    return false;
  }

  // Allocate scratch activations
  auto salloc = [&](size_t bytes) -> void* {
    stats_.scratch_vram_bytes += bytes;
    return d_alloc(bytes);
  };
  d_x_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_norm_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_q_raw_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_k_raw_ = static_cast<float*>(salloc(2048 * sizeof(float)));
  d_v_raw_ = static_cast<float*>(salloc(2048 * sizeof(float)));
  d_q_rot_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_attn_out_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_o_out_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_mlp_gate_ = static_cast<float*>(salloc(spec::kSharedFfnSize * sizeof(float)));
  d_mlp_up_ = static_cast<float*>(salloc(spec::kSharedFfnSize * sizeof(float)));
  d_mlp_act_ = static_cast<float*>(salloc(spec::kSharedFfnSize * sizeof(float)));
  d_mlp_out_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_moe_in_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_moe_sum_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_moe_tmp_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_exp_gu_ = static_cast<float*>(salloc(2 * spec::kExpertFfnSize * sizeof(float)));
  d_exp_act_ = static_cast<float*>(salloc(spec::kExpertFfnSize * sizeof(float)));
  d_rot_f32_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_y_rot_ = static_cast<float*>(salloc(8192 * sizeof(float)));
  d_x_i8_ = static_cast<int8_t*>(salloc(8192 * sizeof(int8_t)));
  d_x_sc_ = static_cast<float*>(salloc(sizeof(float)));
  d_x_sum_ = static_cast<int32_t*>(salloc(sizeof(int32_t)));
  d_dn_rot_f32_ = static_cast<float*>(salloc(spec::kExpertFfnSize * sizeof(float)));
  d_dn_x_i8_ = static_cast<int8_t*>(salloc(spec::kExpertFfnSize * sizeof(int8_t)));
  d_dn_x_sc_ = static_cast<float*>(salloc(sizeof(float)));
  d_dn_x_sum_ = static_cast<int32_t*>(salloc(sizeof(int32_t)));
  d_top_ids_ = static_cast<int32_t*>(salloc(spec::kTopK * sizeof(int32_t)));
  d_top_w_ = static_cast<float*>(salloc(spec::kTopK * sizeof(float)));
  d_router_tmp_ = static_cast<float*>(salloc(spec::kHiddenSize * sizeof(float)));
  d_router_logits_ = static_cast<float*>(salloc(spec::kNumExperts * sizeof(float)));
  d_lm_blk_val_ = static_cast<float*>(salloc(ops::kLmArgmaxMaxBlocks * sizeof(float)));
  d_lm_blk_idx_ = static_cast<int32_t*>(salloc(ops::kLmArgmaxMaxBlocks * sizeof(int32_t)));
  d_lm_out_val_ = static_cast<float*>(salloc(sizeof(float)));
  d_lm_out_idx_ = static_cast<int32_t*>(salloc(sizeof(int32_t)));

  // Double-buffered PCIe staging slots (sized to max possible expert, ~3.4 MiB each)
  stage_cap_bytes_ = 4ULL << 20;
  d_stage_[0] = static_cast<uint8_t*>(salloc(stage_cap_bytes_));
  d_stage_[1] = static_cast<uint8_t*>(salloc(stage_cap_bytes_));

  // Pinned host buffers
  cuda_chk(cudaMallocHost(&h_top_ids_, spec::kTopK * sizeof(int32_t)), "pin h_top_ids");
  cuda_chk(cudaMallocHost(&h_top_w_, spec::kTopK * sizeof(float)), "pin h_top_w");
  cuda_chk(cudaMallocHost(&h_moe_in_, spec::kHiddenSize * sizeof(float)), "pin h_moe_in");
  cuda_chk(cudaMallocHost(&h_cpu_moe_sum_, spec::kHiddenSize * sizeof(float)), "pin h_cpu_moe_sum");
  cuda_chk(cudaMallocHost(&h_embed_row_, spec::kHiddenSize * sizeof(float)), "pin h_embed_row");
  cuda_chk(cudaMallocHost(&h_next_tok_, sizeof(int32_t)), "pin h_next_tok");
  cuda_chk(cudaMallocHost(&h_max_logit_, sizeof(float)), "pin h_max_logit");
  cuda_chk(cudaMallocHost(&h_promote_bounce_, 4ULL << 20), "pin h_promote_bounce");

  cpu_x_rot_.resize(spec::kHiddenSize);
  cpu_x_i8_.resize(spec::kHiddenSize);
  cpu_gu_out_.resize(2 * spec::kExpertFfnSize);
  cpu_act_.resize(spec::kExpertFfnSize);
  cpu_dn_out_.resize(spec::kHiddenSize);

  // Bind all 3,840 host experts + read calibration routing frequency from fitq_stats.json
  std::vector<std::array<int64_t, spec::kNumExperts>> freqs;
  parse_calib_freqs(cfg.model_dir + "/fitq_stats.json", freqs);

  struct ExpRef { int l; int e; int64_t freq; uint64_t bytes; };
  std::vector<ExpRef> order;
  order.reserve(spec::kNumLayers * spec::kNumExperts);

  for (int l = 0; l < spec::kNumLayers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".experts.";
    const auto* gu_sig_rec = ff_.find("L" + std::to_string(l) + ".in.experts.gate_up");
    const uint32_t* gu_sig_ptr = gu_sig_rec ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu_sig_rec->bits)) : nullptr;

    for (int e = 0; e < spec::kNumExperts; ++e) {
      const std::string ep = p + std::to_string(e);
      const auto* gu = ff_.find(ep + ".gate_up");
      const auto* dn = ff_.find(ep + ".down");
      if (!gu || !dn) {
        if (err) *err = "missing expert tensor at " + ep;
        return false;
      }
      const auto* dn_sig_rec = ff_.find(dn->sign_in_name);
      HostExpert& he = layers_[static_cast<size_t>(l)].host_exp[e];
      he.gu_streams = reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu->streams));
      he.gu_s_row = reinterpret_cast<const uint16_t*>(ff_.part_ptr(gu->s_row));
      he.gu_out_signs = gu->has_out_signs ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(gu->out_signs)) : nullptr;
      he.gu_sign_in = gu_sig_ptr;
      he.gu_unit = gu->unit;
      he.gu_code = gu->code;
      he.gu_stream_bytes = gu->streams.nbytes;
      he.gu_out_sign_bytes = gu->has_out_signs ? gu->out_signs.nbytes : 0;

      he.dn_streams = reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn->streams));
      he.dn_s_row = reinterpret_cast<const uint16_t*>(ff_.part_ptr(dn->s_row));
      he.dn_out_signs = dn->has_out_signs ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn->out_signs)) : nullptr;
      he.dn_sign_in = dn_sig_rec ? reinterpret_cast<const uint32_t*>(ff_.part_ptr(dn_sig_rec->bits)) : nullptr;
      he.dn_unit = dn->unit;
      he.dn_code = dn->code;
      he.dn_stream_bytes = dn->streams.nbytes;
      he.dn_out_sign_bytes = dn->has_out_signs ? dn->out_signs.nbytes : 0;
      he.dn_in_sign_bytes = dn_sig_rec ? dn_sig_rec->bits.nbytes : 0;
      he.calib_freq = freqs[static_cast<size_t>(l)][static_cast<size_t>(e)];

      const uint64_t total_eb = he.gu_stream_bytes + he.dn_stream_bytes +
                                gu->s_row.nbytes + dn->s_row.nbytes +
                                he.gu_out_sign_bytes + he.dn_out_sign_bytes + he.dn_in_sign_bytes;
      order.push_back({l, e, he.calib_freq, total_eb});
    }
  }

  // Sort hottest experts first using fitq_stats.json calibration frequency
  std::sort(order.begin(), order.end(), [](const ExpRef& a, const ExpRef& b) {
    if (a.freq != b.freq) return a.freq > b.freq;
    if (a.bytes != b.bytes) return a.bytes < b.bytes;  // prefer smaller t4 experts on tie
    return (a.l * 128 + a.e) < (b.l * 128 + b.e);
  });

  if (!cfg.all_cpu_experts) {
    cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo before experts");
    const uint64_t used_now = total_b - free_b;
    const uint64_t budget_bytes = static_cast<uint64_t>(cfg.vram_budget_mib) << 20;
    uint64_t avail = (budget_bytes > used_now + (192ULL << 20)) ? (budget_bytes - used_now - (192ULL << 20)) : 0;
    const uint64_t hard_cap = (free_b > (256ULL << 20)) ? (free_b - (256ULL << 20)) : 0;
    avail = std::min(avail, hard_cap);

    auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
    std::vector<ExpRef> chosen;
    uint64_t slab_bytes = 0;
    for (const auto& er : order) {
      const LayerWeights& lw = layers_[static_cast<size_t>(er.l)];
      const HostExpert& he = lw.host_exp[er.e];
      const uint64_t eb = align64(he.gu_stream_bytes) +
                          align64(2 * spec::kExpertFfnSize * sizeof(uint16_t)) +
                          align64(he.gu_out_sign_bytes) +
                          align64(he.dn_stream_bytes) +
                          align64(spec::kHiddenSize * sizeof(uint16_t)) +
                          align64(he.dn_out_sign_bytes) +
                          align64(he.dn_in_sign_bytes);
      if (slab_bytes + eb > avail) continue;
      slab_bytes += eb;
      chosen.push_back(er);
    }

    if (slab_bytes > 0) {
      uint8_t* slab = static_cast<uint8_t*>(d_alloc(static_cast<size_t>(slab_bytes)));
      uint64_t off = 0;
      cache_slots_.clear();
      cache_slots_.reserve(chosen.size());
      for (const auto& er : chosen) {
        LayerWeights& lw = layers_[static_cast<size_t>(er.l)];
        HostExpert& he = lw.host_exp[er.e];
        const uint64_t eb = align64(he.gu_stream_bytes) +
                            align64(2 * spec::kExpertFfnSize * sizeof(uint16_t)) +
                            align64(he.gu_out_sign_bytes) +
                            align64(he.dn_stream_bytes) +
                            align64(spec::kHiddenSize * sizeof(uint16_t)) +
                            align64(he.dn_out_sign_bytes) +
                            align64(he.dn_in_sign_bytes);
        CacheSlot slot;
        slot.ptr = slab + off;
        slot.cap_bytes = eb;
        slot.bucket = expert_bucket(he.gu_code, he.dn_code);
        slot.layer = er.l;
        slot.exp = er.e;
        // Seed initial LRFU score gently from calib freq so cold English experts can still be evicted by hot Korean ones
        slot.score = 1.0f + std::min(3.0f, static_cast<float>(he.calib_freq) / 20000.0f);
        slot.last_step = 0;
        const int sidx = static_cast<int>(cache_slots_.size());
        cache_slots_.push_back(slot);
        lw.exp_score[er.e] = slot.score;
        lw.exp_last_step[er.e] = 0;

        uint64_t loff = 0;
        auto take = [&](const void* src, uint64_t nb) -> void* {
          if (nb == 0 || !src) return nullptr;
          uint8_t* dst = slot.ptr + loff;
          cuda_chk(cudaMemcpyAsync(dst, src, static_cast<size_t>(nb), cudaMemcpyHostToDevice, stream_main_), "H2D exp");
          loff += align64(nb);
          stats_.expert_vram_bytes += nb;
          return dst;
        };
        DevExpert& de = lw.dev_exp[er.e];
        de.gu_streams = static_cast<uint32_t*>(take(he.gu_streams, he.gu_stream_bytes));
        de.gu_s_row = static_cast<uint16_t*>(take(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t)));
        de.gu_out_signs = static_cast<uint32_t*>(take(he.gu_out_signs, he.gu_out_sign_bytes));
        de.gu_sign_in = lw.d_exp_gu_sign_in;
        de.gu_unit = he.gu_unit;
        de.gu_code = he.gu_code;

        de.dn_streams = static_cast<uint32_t*>(take(he.dn_streams, he.dn_stream_bytes));
        de.dn_s_row = static_cast<uint16_t*>(take(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t)));
        de.dn_out_signs = static_cast<uint32_t*>(take(he.dn_out_signs, he.dn_out_sign_bytes));
        de.dn_sign_in = static_cast<uint32_t*>(take(he.dn_sign_in, he.dn_in_sign_bytes));
        de.dn_unit = he.dn_unit;
        de.dn_code = he.dn_code;

        de.slot_idx = sidx;
        de.resident = true;
        he.in_vram = true;
        off += eb;
        ++stats_.vram_experts;
      }
      cuda_chk(cudaStreamSynchronize(stream_main_), "sync expert slab upload");
    }
  }

  cuda_chk(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo after load");
  stats_.free_vram_after_load_mib = free_b >> 20;
  stats_.load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (cfg.verbose) {
    std::printf(
        "[g4x] Loaded in %.2fs | non_exp=%.1f MiB kv=%.1f MiB scratch=%.1f MiB exp=%.1f MiB | "
        "VRAM experts=%d/%d (%.1f%%) | idle_before=%zu MiB free_after=%zu MiB\n",
        stats_.load_sec,
        stats_.non_expert_vram_bytes / (1024.0 * 1024.0),
        stats_.kv_vram_bytes / (1024.0 * 1024.0),
        stats_.scratch_vram_bytes / (1024.0 * 1024.0),
        stats_.expert_vram_bytes / (1024.0 * 1024.0),
        stats_.vram_experts, stats_.total_experts,
        100.0 * stats_.vram_experts / stats_.total_experts,
        stats_.idle_vram_before_mib, stats_.free_vram_after_load_mib);
  }
  return true;
}

void Gemma4Engine::poll_async_promote() {
  if (!promote_inflight_) return;
  if (cudaEventQuery(ev_promote_done_) != cudaSuccess) return;
  // Async DMA finished cleanly: publish the new resident expert!
  LayerWeights& lw = layers_[static_cast<size_t>(promote_layer_)];
  lw.dev_exp[promote_exp_].resident = true;
  lw.host_exp[promote_exp_].in_vram = true;
  lw.exp_miss_streak[promote_exp_] = 0;
  CacheSlot& slot = cache_slots_[static_cast<size_t>(promote_slot_)];
  slot.layer = promote_layer_;
  slot.exp = promote_exp_;
  slot.score = 2.5f;
  slot.last_step = global_step_;
  lw.exp_score[promote_exp_] = 2.5f;
  lw.exp_last_step[promote_exp_] = global_step_;
  promote_inflight_ = false;
  promote_slot_ = promote_layer_ = promote_exp_ = -1;
  ++total_promotions_;
}

void Gemma4Engine::maybe_promote_expert(int layer, int exp, const int32_t* protected_ids, int n_prot) {
  if (cfg_.all_cpu_experts || cache_slots_.empty()) return;
  poll_async_promote();
  if (promote_inflight_) return;  // At most 1 async PCIe promotion in flight -> zero stall!

  LayerWeights& lw = layers_[static_cast<size_t>(layer)];
  if (lw.dev_exp[exp].resident) return;
  const HostExpert& he = lw.host_exp[exp];
  const int bkt = expert_bucket(he.gu_code, he.dn_code);
  if (lw.exp_miss_streak[exp] < 2) return;

  auto align64 = [](uint64_t x) { return (x + 63ULL) & ~63ULL; };
  const uint64_t need = align64(he.gu_stream_bytes) +
                        align64(2 * spec::kExpertFfnSize * sizeof(uint16_t)) +
                        align64(he.gu_out_sign_bytes) +
                        align64(he.dn_stream_bytes) +
                        align64(spec::kHiddenSize * sizeof(uint16_t)) +
                        align64(he.dn_out_sign_bytes) +
                        align64(he.dn_in_sign_bytes);

  static float decay_lut[201];
  static bool lut_init = false;
  if (!lut_init) {
    decay_lut[0] = 1.0f;
    for (int i = 1; i <= 200; ++i) decay_lut[i] = decay_lut[i - 1] * 0.96f;
    lut_init = true;
  }

  int best_slot = -1;
  float best_score = 1e30f;
  for (size_t si = 0; si < cache_slots_.size(); ++si) {
    const CacheSlot& cs = cache_slots_[si];
    if (cs.bucket != bkt || cs.cap_bytes < need) continue;
    if (cs.layer == layer) {
      bool is_prot = false;
      for (int p = 0; p < n_prot; ++p) {
        if (protected_ids[p] == cs.exp) { is_prot = true; break; }
      }
      if (is_prot) continue;
    }
    const uint64_t age = (global_step_ > cs.last_step) ? (global_step_ - cs.last_step) : 0;
    const float eff = cs.score * decay_lut[age > 200 ? 200 : age];
    if (eff < best_score) {
      best_score = eff;
      best_slot = static_cast<int>(si);
    }
  }
  if (best_slot < 0) return;

  // Evict victim immediately (CPU fallback handles it if picked before new expert finishes DMA)
  CacheSlot& victim = cache_slots_[static_cast<size_t>(best_slot)];
  if (victim.layer >= 0 && victim.exp >= 0) {
    LayerWeights& vlw = layers_[static_cast<size_t>(victim.layer)];
    vlw.dev_exp[victim.exp].resident = false;
    vlw.dev_exp[victim.exp].slot_idx = -1;
    vlw.host_exp[victim.exp].in_vram = false;
  }
  victim.layer = -1;
  victim.exp = -1;

  // Pack expert into pinned bounce buffer (single truly-async PCIe DMA, zero host stall!)
  uint64_t loff = 0;
  auto stage = [&](const void* src, uint64_t nb) -> void* {
    if (nb == 0 || !src) return nullptr;
    std::memcpy(h_promote_bounce_ + loff, src, static_cast<size_t>(nb));
    uint8_t* dst = victim.ptr + loff;
    loff += align64(nb);
    return dst;
  };
  DevExpert& de = lw.dev_exp[exp];
  de.gu_streams = static_cast<uint32_t*>(stage(he.gu_streams, he.gu_stream_bytes));
  de.gu_s_row = static_cast<uint16_t*>(stage(he.gu_s_row, 2 * spec::kExpertFfnSize * sizeof(uint16_t)));
  de.gu_out_signs = static_cast<uint32_t*>(stage(he.gu_out_signs, he.gu_out_sign_bytes));
  de.gu_sign_in = lw.d_exp_gu_sign_in;
  de.gu_unit = he.gu_unit;
  de.gu_code = he.gu_code;

  de.dn_streams = static_cast<uint32_t*>(stage(he.dn_streams, he.dn_stream_bytes));
  de.dn_s_row = static_cast<uint16_t*>(stage(he.dn_s_row, spec::kHiddenSize * sizeof(uint16_t)));
  de.dn_out_signs = static_cast<uint32_t*>(stage(he.dn_out_signs, he.dn_out_sign_bytes));
  de.dn_sign_in = static_cast<uint32_t*>(stage(he.dn_sign_in, he.dn_in_sign_bytes));
  de.dn_unit = he.dn_unit;
  de.dn_code = he.dn_code;
  de.slot_idx = best_slot;
  de.resident = false;  // Published ONLY after ev_promote_done_ completes!

  // Ensure all queued GPU work on stream_main_ finishes reading the evicted slot before DMA overwrites it
  cuda_chk(cudaEventRecord(ev_main_before_promote_, stream_main_), "rec main before promote");
  cuda_chk(cudaStreamWaitEvent(stream_pcie_, ev_main_before_promote_, 0), "wait main before promote");
  cuda_chk(cudaMemcpyAsync(victim.ptr, h_promote_bounce_, static_cast<size_t>(loff),
                           cudaMemcpyHostToDevice, stream_pcie_), "H2D pinned promote");
  cuda_chk(cudaEventRecord(ev_promote_done_, stream_pcie_), "rec promote done");
  promote_inflight_ = true;
  promote_slot_ = best_slot;
  promote_layer_ = layer;
  promote_exp_ = exp;
}

void Gemma4Engine::run_plain8(const DevPlain8& w, const float* d_x, float* d_y) {
  if (cfg_.exact_f32) {
    gpu::launch_rot_in_f32(d_x, w.sign_in, 1, w.K, w.rot_in, d_rot_f32_, stream_main_);
    gpu::launch_plain8_gemv_f32(w.u8, w.s_row, w.M, w.K, d_rot_f32_,
                                w.rot_out > 1 ? d_y_rot_ : d_y, stream_main_);
  } else {
    gpu::launch_rot_in_a8(d_x, w.sign_in, 1, w.K, w.rot_in,
                          d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
    gpu::launch_plain8_gemv_a8(w.u8, w.s_row, w.M, w.K,
                               d_x_i8_, d_x_sc_, d_x_sum_,
                               w.rot_out > 1 ? d_y_rot_ : d_y, stream_main_);
  }
  if (w.rot_out > 1) {
    gpu::launch_inv_rot_out(d_y_rot_, w.out_signs, 1, w.M, w.rot_out, d_y, stream_main_);
  }
}

void Gemma4Engine::run_cpu_expert_batch(int layer, const int32_t* ids, const float* weights, int count,
                                        const float* h_moe_in_f32, const int8_t* h_moe_in_i8,
                                        float h_moe_sc, int32_t h_moe_sum, float* h_moe_sum_out) {
  std::memset(h_moe_sum_out, 0, spec::kHiddenSize * sizeof(float));
  if (count <= 0) return;

  const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
  for (int i = 0; i < count; ++i) {
    const HostExpert& he = lw.host_exp[ids[i]];
    const float w = weights[i];
    if (cfg_.exact_f32) {
      cpu::packed_gemv_f32_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                      he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                      h_moe_in_f32, cpu_gu_out_.data());
    } else {
      cpu::packed_gemv_a8_pre_rot_mt(*pool_, he.gu_code, he.gu_streams, he.gu_s_row,
                                     he.gu_unit, 2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                     h_moe_in_i8, h_moe_sc, h_moe_sum, nullptr, cpu_gu_out_.data());
    }
    cpu::inv_rot_out(cpu_gu_out_.data(), he.gu_out_signs, 2 * spec::kExpertFfnSize, 64);
    for (int j = 0; j < spec::kExpertFfnSize; ++j) {
      cpu_act_[static_cast<size_t>(j)] =
          gelu_tanh_host(cpu_gu_out_[static_cast<size_t>(j)]) *
          cpu_gu_out_[static_cast<size_t>(spec::kExpertFfnSize + j)];
    }
    cpu::packed_gemv_mt(*pool_, he.dn_code, he.dn_streams, he.dn_s_row,
                        he.dn_sign_in, he.dn_out_signs,
                        he.dn_unit, 64, 128,
                        spec::kHiddenSize, spec::kExpertFfnSize,
                        cpu_act_.data(), cpu_dn_out_.data(), cfg_.exact_f32);
    for (int j = 0; j < spec::kHiddenSize; ++j) {
      h_moe_sum_out[j] += w * cpu_dn_out_[static_cast<size_t>(j)];
    }
  }
}

bool Gemma4Engine::step_token(int32_t token_id, int pos, bool compute_logits,
                              int32_t* next_token_out, float* max_logit_out,
                              std::string* err) {
  if (pos < 0 || pos >= cfg_.max_ctx) {
    if (err) *err = "position exceeds max_ctx";
    return false;
  }
  const bool prof = cfg_.profile;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms_since = [](auto t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // 1. Embedding lookup on CPU (int8row) + scale by sqrt(2816) + H2D (11 KiB)
  int8row_lookup_f32_ref(emb_u8_, emb_scale_, token_id, emb_dim_, h_embed_row_);
  const float emb_scale = std::sqrt(static_cast<float>(spec::kHiddenSize));
  for (int i = 0; i < emb_dim_; ++i) h_embed_row_[i] *= emb_scale;
  cuda_chk(cudaMemcpyAsync(d_x_, h_embed_row_, emb_dim_ * sizeof(float),
                           cudaMemcpyHostToDevice, stream_main_), "H2D embed");

  // 2. 30 Transformer layers
  for (int l = 0; l < spec::kNumLayers; ++l) {
    poll_async_promote();
    LayerWeights& lw = layers_[static_cast<size_t>(l)];

    auto tp = now();
    // Attention pre-norm
    ops::launch_rms_norm(d_x_, lw.d_attn_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);

    // Q, K, (V) projections (all share d_q_sign_in!)
    if (cfg_.exact_f32) {
      gpu::launch_rot_in_f32(d_norm_, lw.d_q_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.q_proj.u8, lw.q_proj.s_row, lw.q_proj.M, lw.q_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.q_proj.out_signs, 1, lw.q_proj.M, lw.q_proj.rot_out, d_q_raw_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.k_proj.u8, lw.k_proj.s_row, lw.k_proj.M, lw.k_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.k_proj.out_signs, 1, lw.k_proj.M, lw.k_proj.rot_out, d_k_raw_, stream_main_);
      if (!lw.is_global) {
        gpu::launch_plain8_gemv_f32(lw.v_proj.u8, lw.v_proj.s_row, lw.v_proj.M, lw.v_proj.K, d_rot_f32_, d_y_rot_, stream_main_);
        gpu::launch_inv_rot_out(d_y_rot_, lw.v_proj.out_signs, 1, lw.v_proj.M, lw.v_proj.rot_out, d_v_raw_, stream_main_);
      }
    } else {
      gpu::launch_rot_in_a8(d_norm_, lw.d_q_sign_in, 1, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_a8(lw.q_proj.u8, lw.q_proj.s_row, lw.q_proj.M, lw.q_proj.K,
                                 d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.q_proj.out_signs, 1, lw.q_proj.M, lw.q_proj.rot_out, d_q_raw_, stream_main_);
      gpu::launch_plain8_gemv_a8(lw.k_proj.u8, lw.k_proj.s_row, lw.k_proj.M, lw.k_proj.K,
                                 d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.k_proj.out_signs, 1, lw.k_proj.M, lw.k_proj.rot_out, d_k_raw_, stream_main_);
      if (!lw.is_global) {
        gpu::launch_plain8_gemv_a8(lw.v_proj.u8, lw.v_proj.s_row, lw.v_proj.M, lw.v_proj.K,
                                   d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
        gpu::launch_inv_rot_out(d_y_rot_, lw.v_proj.out_signs, 1, lw.v_proj.M, lw.v_proj.rot_out, d_v_raw_, stream_main_);
      }
    }
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

    // QK norm + RoPE + KV store + GQA decode attention (unscaled!)
    ops::launch_qk_norm_rope_kv_store(
        d_q_raw_, d_k_raw_, lw.is_global ? nullptr : d_v_raw_,
        lw.d_q_norm, lw.d_k_norm,
        spec::kNumHeads, lw.n_kv, lw.hd, lw.rot_pairs, lw.rope_theta,
        spec::kRmsNormEps, pos, lw.kv_cap, lw.is_global,
        d_q_rot_, lw.d_k_cache, lw.d_v_cache, stream_main_);
    ops::launch_gqa_decode_attn(
        d_q_rot_, lw.d_k_cache, lw.d_v_cache,
        spec::kNumHeads, lw.n_kv, lw.hd, pos, lw.kv_cap, lw.window,
        d_attn_out_, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_kv_ms += ms_since(tp); tp = now(); }

    // O projection + post_attention_layernorm + residual -> d_x_ (attn_out)
    run_plain8(lw.o_proj, d_attn_out_, d_o_out_);
    ops::launch_residual_add_norm(d_x_, d_o_out_, lw.d_attn_post_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, stream_main_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.attn_proj_ms += ms_since(tp); tp = now(); }

    // Router on d_x_ (attn_out) + async D2H of top-8 & moe_in (overlaps with Shared MLP!)
    ops::launch_rms_norm(d_x_, lw.d_ffn_pre_norm_2, 1, spec::kHiddenSize, spec::kRmsNormEps, d_moe_in_, stream_main_);
    ops::launch_router_topk_gemma4(
        d_x_, lw.d_router_proj_bf16, lw.d_router_scale, lw.d_per_expert_scale,
        spec::kHiddenSize, spec::kNumExperts, spec::kTopK, spec::kRmsNormEps,
        d_top_ids_, d_top_w_, d_router_tmp_, d_router_logits_, stream_main_);
    cuda_chk(cudaEventRecord(ev_router_done_, stream_main_), "rec router");
    cuda_chk(cudaStreamWaitEvent(stream_d2h_, ev_router_done_, 0), "wait router");
    cuda_chk(cudaMemcpyAsync(h_top_ids_, d_top_ids_, spec::kTopK * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H ids");
    cuda_chk(cudaMemcpyAsync(h_top_w_, d_top_w_, spec::kTopK * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H w");
    cuda_chk(cudaMemcpyAsync(h_moe_in_, d_moe_in_, spec::kHiddenSize * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_d2h_), "D2H moe_in");
    cuda_chk(cudaEventRecord(ev_moe_in_ready_, stream_d2h_), "rec moe_in");

    // Shared MLP on GPU (runs concurrently while top-8 + moe_in transfer!)
    ops::launch_rms_norm(d_x_, lw.d_ffn_norm, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
    if (cfg_.exact_f32) {
      gpu::launch_rot_in_f32(d_norm_, lw.d_mlp_gu_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.mlp_gate.u8, lw.mlp_gate.s_row, lw.mlp_gate.M, lw.mlp_gate.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_gate.out_signs, 1, lw.mlp_gate.M, 64, d_mlp_gate_, stream_main_);
      gpu::launch_plain8_gemv_f32(lw.mlp_up.u8, lw.mlp_up.s_row, lw.mlp_up.M, lw.mlp_up.K, d_rot_f32_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_up.out_signs, 1, lw.mlp_up.M, 64, d_mlp_up_, stream_main_);
    } else {
      gpu::launch_rot_in_a8(d_norm_, lw.d_mlp_gu_sign_in, 1, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      gpu::launch_plain8_gemv_a8(lw.mlp_gate.u8, lw.mlp_gate.s_row, lw.mlp_gate.M, lw.mlp_gate.K,
                                 d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_gate.out_signs, 1, lw.mlp_gate.M, 64, d_mlp_gate_, stream_main_);
      gpu::launch_plain8_gemv_a8(lw.mlp_up.u8, lw.mlp_up.s_row, lw.mlp_up.M, lw.mlp_up.K,
                                 d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
      gpu::launch_inv_rot_out(d_y_rot_, lw.mlp_up.out_signs, 1, lw.mlp_up.M, 64, d_mlp_up_, stream_main_);
    }
    ops::launch_gelu_mul(d_mlp_gate_, d_mlp_up_, spec::kSharedFfnSize, d_mlp_act_, stream_main_);
    run_plain8(lw.mlp_down, d_mlp_act_, d_mlp_out_);
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.shared_mlp_ms += ms_since(tp); tp = now(); }

    // Wait for router top-8 + moe_in on host
    cuda_chk(cudaEventSynchronize(ev_moe_in_ready_), "sync moe_in");
    if (prof) { stats_.prof.router_ms += ms_since(tp); tp = now(); }

    int32_t gpu_ids[spec::kTopK], cpu_ids[spec::kTopK];
    float gpu_w[spec::kTopK], cpu_w[spec::kTopK];
    int n_gpu = 0, n_cpu = 0;
    for (int k = 0; k < spec::kTopK; ++k) {
      const int id = h_top_ids_[k];
      if (!cfg_.all_cpu_experts && lw.dev_exp[id].resident) {
        gpu_ids[n_gpu] = id;
        gpu_w[n_gpu] = h_top_w_[k];
        const int si = lw.dev_exp[id].slot_idx;
        if (si >= 0) {
          CacheSlot& cs = cache_slots_[static_cast<size_t>(si)];
          const uint64_t age = (global_step_ > cs.last_step) ? (global_step_ - cs.last_step) : 0;
          cs.score = cs.score * std::pow(0.96f, static_cast<float>(std::min<uint64_t>(age, 200))) + 1.0f;
          cs.last_step = global_step_;
          lw.exp_score[id] = cs.score;
          lw.exp_last_step[id] = global_step_;
        }
        ++n_gpu;
      } else {
        cpu_ids[n_cpu] = id;
        cpu_w[n_cpu] = h_top_w_[k];
        lw.exp_miss_streak[id] += 1;
        ++n_cpu;
      }
    }
    stats_.prof.exp_hits += n_gpu;
    stats_.prof.exp_misses += n_cpu;

    // Queue GPU resident experts (async!) so they overlap with CPU Zen 3 ASM experts!
    ops::launch_zero_f32(d_moe_sum_, spec::kHiddenSize, stream_main_);
    if (n_gpu > 0) {
      if (cfg_.exact_f32) {
        gpu::launch_rot_in_f32(d_moe_in_, lw.d_exp_gu_sign_in, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      } else {
        gpu::launch_rot_in_a8(d_moe_in_, lw.d_exp_gu_sign_in, 1, spec::kHiddenSize, 256,
                              d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      }
      for (int i = 0; i < n_gpu; ++i) {
        const DevExpert& de = lw.dev_exp[gpu_ids[i]];
        if (cfg_.exact_f32) {
          gpu::launch_packed_gemv_f32(de.gu_code, de.gu_streams, de.gu_s_row, de.gu_unit,
                                      2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                      d_rot_f32_, d_y_rot_, stream_main_);
        } else {
          gpu::launch_packed_gemv_a8(de.gu_code, de.gu_streams, de.gu_s_row, de.gu_unit,
                                     2 * spec::kExpertFfnSize, spec::kHiddenSize,
                                     d_x_i8_, d_x_sc_, d_x_sum_, d_y_rot_, stream_main_);
        }
        gpu::launch_inv_rot_out(d_y_rot_, de.gu_out_signs, 1, 2 * spec::kExpertFfnSize, 64, d_exp_gu_, stream_main_);
        ops::launch_gelu_mul(d_exp_gu_, d_exp_gu_ + spec::kExpertFfnSize, spec::kExpertFfnSize, d_exp_act_, stream_main_);

        if (cfg_.exact_f32) {
          gpu::launch_rot_in_f32(d_exp_act_, de.dn_sign_in, 1, spec::kExpertFfnSize, 64, d_dn_rot_f32_, stream_main_);
          gpu::launch_packed_gemv_f32(de.dn_code, de.dn_streams, de.dn_s_row, de.dn_unit,
                                      spec::kHiddenSize, spec::kExpertFfnSize,
                                      d_dn_rot_f32_, d_y_rot_, stream_main_);
        } else {
          gpu::launch_rot_in_a8(d_exp_act_, de.dn_sign_in, 1, spec::kExpertFfnSize, 64,
                                d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_, d_dn_rot_f32_, stream_main_);
          gpu::launch_packed_gemv_a8(de.dn_code, de.dn_streams, de.dn_s_row, de.dn_unit,
                                     spec::kHiddenSize, spec::kExpertFfnSize,
                                     d_dn_x_i8_, d_dn_x_sc_, d_dn_x_sum_, d_y_rot_, stream_main_);
        }
        gpu::launch_inv_rot_out(d_y_rot_, de.dn_out_signs, 1, spec::kHiddenSize, 128, d_moe_tmp_, stream_main_);
        ops::launch_weighted_add(d_moe_sum_, d_moe_tmp_, gpu_w[i], spec::kHiddenSize, stream_main_);
      }
      // Re-rotate moe_in on GPU if needed? No, CPU computes its own rot_in_a8 in ~3 us!
    }

    // Execute CPU cold experts concurrently with GPU resident experts!
    auto tcpu = now();
    if (n_cpu > 0) {
      if (cpu_sum_inflight_) {
        cuda_chk(cudaEventSynchronize(ev_cpu_sum_sent_), "sync prev cpu_sum");
        cpu_sum_inflight_ = false;
      }
      const uint32_t* gu_sig_ptr = lw.host_exp[0].gu_sign_in;
      float cpu_sc = 0.0f;
      int32_t cpu_sum = 0;
      cpu::rot_in_a8(h_moe_in_, gu_sig_ptr, spec::kHiddenSize, 256,
                     cfg_.exact_f32 ? cpu_x_rot_.data() : nullptr,
                     cfg_.exact_f32 ? nullptr : cpu_x_i8_.data(),
                     &cpu_sc, &cpu_sum);
      run_cpu_expert_batch(l, cpu_ids, cpu_w, n_cpu,
                           cpu_x_rot_.data(), cpu_x_i8_.data(), cpu_sc, cpu_sum, h_cpu_moe_sum_);
      cuda_chk(cudaMemcpyAsync(d_moe_tmp_, h_cpu_moe_sum_, spec::kHiddenSize * sizeof(float),
                               cudaMemcpyHostToDevice, stream_main_), "H2D cpu_moe");
      cuda_chk(cudaEventRecord(ev_cpu_sum_sent_, stream_main_), "rec cpu_sum_sent");
      cpu_sum_inflight_ = true;
      ops::launch_vec_add(d_moe_sum_, d_moe_tmp_, spec::kHiddenSize, stream_main_);
    }
    if (prof) {
      stats_.prof.cpu_exp_wall_ms += ms_since(tcpu);
      cudaStreamSynchronize(stream_main_);
      stats_.prof.gpu_exp_ms += ms_since(tp);
      tp = now();
    }

    // Dual-branch combine + residual + layer_scalar
    ops::launch_ffn_combine_scalar(
        d_x_, d_mlp_out_, d_moe_sum_,
        lw.d_ffn_post_norm_1, lw.d_ffn_post_norm_2, lw.d_ffn_post_norm,
        lw.layer_scalar, spec::kHiddenSize, spec::kRmsNormEps, stream_main_);

    // Dynamic LRFU promotion: at most 1 cold expert/layer after current layer experts are queued
    if (!cfg_.all_cpu_experts && n_cpu > 0) {
      for (int ci = 0; ci < n_cpu; ++ci) {
        if (lw.exp_miss_streak[cpu_ids[ci]] >= 2) {
          maybe_promote_expert(l, cpu_ids[ci], h_top_ids_, spec::kTopK);
          break;
        }
      }
    }
    if (prof) { cudaStreamSynchronize(stream_main_); stats_.prof.combine_ms += ms_since(tp); }
  }
  ++global_step_;

  // 3. Final norm + LM head + softcap(30.0) + argmax
  if (compute_logits) {
    auto tl = now();
    ops::launch_rms_norm(d_x_, d_final_norm_, 1, spec::kHiddenSize, spec::kRmsNormEps, d_norm_, stream_main_);
    if (cfg_.exact_f32) {
      gpu::launch_rot_in_f32(d_norm_, d_lm_sign_in_, 1, spec::kHiddenSize, 256, d_rot_f32_, stream_main_);
      ops::launch_plain8_lm_head_f32_argmax(
          lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K, d_rot_f32_,
          spec::kFinalLogitSoftcap, d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
    } else {
      gpu::launch_rot_in_a8(d_norm_, d_lm_sign_in_, 1, spec::kHiddenSize, 256,
                            d_x_i8_, d_x_sc_, d_x_sum_, d_rot_f32_, stream_main_);
      ops::launch_plain8_lm_head_argmax(
          lm_head_.u8, lm_head_.s_row, lm_head_.M, lm_head_.K,
          d_x_i8_, d_x_sc_, d_x_sum_,
          spec::kFinalLogitSoftcap, d_lm_blk_val_, d_lm_blk_idx_, d_lm_out_val_, d_lm_out_idx_, stream_main_);
    }
    cuda_chk(cudaMemcpyAsync(h_next_tok_, d_lm_out_idx_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_main_), "D2H tok");
    cuda_chk(cudaMemcpyAsync(h_max_logit_, d_lm_out_val_, sizeof(float), cudaMemcpyDeviceToHost, stream_main_), "D2H logit");
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync token");
    cpu_sum_inflight_ = false;
    if (prof) stats_.prof.lm_head_ms += ms_since(tl);

    if (next_token_out) *next_token_out = *h_next_tok_;
    if (max_logit_out) *max_logit_out = *h_max_logit_;
  } else {
    cuda_chk(cudaStreamSynchronize(stream_main_), "sync prefill token");
    cpu_sum_inflight_ = false;
  }

  ++stats_.prof.tokens;
  cur_pos_ = pos + 1;
  return true;
}

bool Gemma4Engine::check_finite_residual(bool* is_finite_out, float* l2_out) {
  std::vector<float> host(spec::kHiddenSize);
  cuda_chk(cudaMemcpy(host.data(), d_x_, spec::kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost), "D2H resid");
  double ss = 0.0;
  bool ok = true;
  for (float v : host) {
    if (!std::isfinite(v)) ok = false;
    ss += static_cast<double>(v) * v;
  }
  if (is_finite_out) *is_finite_out = ok;
  if (l2_out) *l2_out = static_cast<float>(std::sqrt(ss));
  return true;
}

}  // namespace g4x
