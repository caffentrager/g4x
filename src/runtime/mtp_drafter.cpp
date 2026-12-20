#include "runtime/mtp_drafter.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "g4x/fitq_format.h"
#include "g4x/gemma4_ops.h"
#include "g4x/spec.h"
#include "gpu_ptx/mtp_kernels.h"
#include "loader/gguf_min.h"

namespace g4x {
namespace {

inline void cuda_chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[g4x MTP FATAL] CUDA %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
  }
}

inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

// Unpack GGML Q4_0 blocks (18 B = uint16 d + uint8 qs[16]) into separate 16B-aligned qs and FP16 sc arrays.
void split_q4_0(const uint8_t* src, int M, int K, std::vector<uint8_t>& qs_out, std::vector<uint16_t>& sc_out) {
  const size_t nblk = static_cast<size_t>(M) * (K / 32);
  qs_out.resize(nblk * 16);
  sc_out.resize(nblk);
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* p = src + b * 18;
    uint16_t d = 0;
    std::memcpy(&d, p, 2);
    sc_out[b] = d;
    std::memcpy(qs_out.data() + b * 16, p + 2, 16);
  }
}

}  // namespace

void MtpDrafter::unload() {
  if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
  if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
  cap_kv_swa_ = nullptr;
  cap_kv_glob_ = nullptr;
  if (d_slab_) { cudaFree(d_slab_); d_slab_ = nullptr; }
  if (d_scratch_) { cudaFree(d_scratch_); d_scratch_ = nullptr; }
  if (h_emb_) { cudaFreeHost(h_emb_); h_emb_ = nullptr; }
  if (h_tok_) { cudaFreeHost(h_tok_); h_tok_ = nullptr; }
  if (h_prob_) { cudaFreeHost(h_prob_); h_prob_ = nullptr; }
  if (h_pos_seen_) { cudaFreeHost(h_pos_seen_); h_pos_seen_ = nullptr; }
  loaded_ = false;
  vram_bytes_ = 0;
}

bool MtpDrafter::load(const char* gguf_path, std::string* err) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  GgufFile gf;
  if (!gf.open(gguf_path, err)) return false;

  auto req_t = [&](const std::string& name, GgmlType expect) -> const GgufTensor* {
    const auto* t = gf.find(name);
    if (!t) {
      if (err) *err = "mtp: missing tensor " + name;
      return nullptr;
    }
    if (t->type != expect) {
      if (err) *err = "mtp: unexpected type for " + name;
      return nullptr;
    }
    return t;
  };

  // Validate required tensors and compute exact contiguous VRAM slab size
  struct PlanItem {
    const GgufTensor* t1 = nullptr;
    const GgufTensor* t2 = nullptr;  // non-null for concatenated [gate; up]
    bool is_q4 = false;
    int M = 0, K = 0;
    size_t qs_off = 0, sc_off = 0, f32_off = 0;
  };
  std::vector<PlanItem> plan;
  size_t slab_bytes = 0;

  auto add_q4 = [&](const std::string& name, int M, int K, int* idx_out) -> bool {
    const auto* t = req_t(name, GgmlType::Q4_0);
    if (!t) return false;
    if (static_cast<int>(t->dims[0]) != K || static_cast<int>(t->dims[1]) != M) {
      if (err) *err = "mtp: shape mismatch for " + name;
      return false;
    }
    PlanItem pi;
    pi.t1 = t; pi.is_q4 = true; pi.M = M; pi.K = K;
    pi.qs_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(M) * (K / 2));
    pi.sc_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(M) * (K / 32) * sizeof(uint16_t));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };
  auto add_q4_cat = [&](const std::string& n1, const std::string& n2, int M_each, int K, int* idx_out) -> bool {
    const auto* t1 = req_t(n1, GgmlType::Q4_0);
    const auto* t2 = req_t(n2, GgmlType::Q4_0);
    if (!t1 || !t2) return false;
    PlanItem pi;
    pi.t1 = t1; pi.t2 = t2; pi.is_q4 = true; pi.M = 2 * M_each; pi.K = K;
    pi.qs_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(pi.M) * (K / 2));
    pi.sc_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(pi.M) * (K / 32) * sizeof(uint16_t));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };
  auto add_f32 = [&](const std::string& name, int elems, int* idx_out) -> bool {
    const auto* t = req_t(name, GgmlType::F32);
    if (!t) return false;
    PlanItem pi;
    pi.t1 = t; pi.is_q4 = false; pi.M = elems;
    pi.f32_off = slab_bytes; slab_bytes += align64(static_cast<size_t>(elems) * sizeof(float));
    *idx_out = static_cast<int>(plan.size());
    plan.push_back(pi);
    return true;
  };

  int i_pre = -1, i_post = -1, i_head = -1, i_onorm = -1;
  if (!add_q4("nextn.pre_projection.weight", kDim, 2 * kBackbone, &i_pre)) return false;
  if (!add_q4("nextn.post_projection.weight", kBackbone, kDim, &i_post)) return false;
  if (!add_q4("token_embd.weight", kVocab, kDim, &i_head)) return false;
  if (!add_f32("output_norm.weight", kDim, &i_onorm)) return false;

  struct LIdx { int an, qn, pan, fn, pfn, wq, wo, fgu, fdn; } lidx[kNumLayers];
  for (int l = 0; l < kNumLayers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    const bool is_glob = (l == 3);
    const int hd = is_glob ? 512 : 256;
    const int qd = 16 * hd;
    Layer& lw = layers_[l];
    lw.is_global = is_glob;
    lw.target_kv_layer = is_glob ? 29 : 28;
    lw.n_q = 16;
    lw.n_kv = is_glob ? 2 : 8;
    lw.hd = hd;
    lw.rot_pairs = is_glob ? 64 : 128;
    lw.window = is_glob ? 0 : 1024;

    const auto* st = req_t(b + "layer_output_scale.weight", GgmlType::F32);
    if (!st) return false;
    std::memcpy(&lw.layer_scalar, gf.tensor_ptr(*st), sizeof(float));

    if (!add_f32(b + "attn_norm.weight", kDim, &lidx[l].an)) return false;
    if (!add_f32(b + "attn_q_norm.weight", hd, &lidx[l].qn)) return false;
    if (!add_f32(b + "post_attention_norm.weight", kDim, &lidx[l].pan)) return false;
    if (!add_f32(b + "ffn_norm.weight", kDim, &lidx[l].fn)) return false;
    if (!add_f32(b + "post_ffw_norm.weight", kDim, &lidx[l].pfn)) return false;
    if (!add_q4(b + "attn_q.weight", qd, kDim, &lidx[l].wq)) return false;
    if (!add_q4(b + "attn_output.weight", kDim, qd, &lidx[l].wo)) return false;
    if (!add_q4_cat(b + "ffn_gate.weight", b + "ffn_up.weight", kFfn, kDim, &lidx[l].fgu)) return false;
    if (!add_q4(b + "ffn_down.weight", kDim, kFfn, &lidx[l].fdn)) return false;
  }

  // Allocate ONE single contiguous VRAM slab for all drafter weights (0 fragmentation!)
  cuda_chk(cudaMalloc(&d_slab_, slab_bytes), "mtp slab alloc");
  auto* base = static_cast<uint8_t*>(d_slab_);

  std::vector<uint8_t> qs_tmp, qs_tmp2;
  std::vector<uint16_t> sc_tmp, sc_tmp2;
  for (const auto& pi : plan) {
    if (pi.is_q4) {
      if (pi.t2 == nullptr) {
        split_q4_0(gf.tensor_ptr(*pi.t1), pi.M, pi.K, qs_tmp, sc_tmp);
        cuda_chk(cudaMemcpy(base + pi.qs_off, qs_tmp.data(), qs_tmp.size(), cudaMemcpyHostToDevice), "mtp H2D qs");
        cuda_chk(cudaMemcpy(base + pi.sc_off, sc_tmp.data(), sc_tmp.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc");
      } else {
        const int half_m = pi.M / 2;
        split_q4_0(gf.tensor_ptr(*pi.t1), half_m, pi.K, qs_tmp, sc_tmp);
        split_q4_0(gf.tensor_ptr(*pi.t2), half_m, pi.K, qs_tmp2, sc_tmp2);
        cuda_chk(cudaMemcpy(base + pi.qs_off, qs_tmp.data(), qs_tmp.size(), cudaMemcpyHostToDevice), "mtp H2D qs1");
        cuda_chk(cudaMemcpy(base + pi.qs_off + qs_tmp.size(), qs_tmp2.data(), qs_tmp2.size(), cudaMemcpyHostToDevice), "mtp H2D qs2");
        cuda_chk(cudaMemcpy(base + pi.sc_off, sc_tmp.data(), sc_tmp.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc1");
        cuda_chk(cudaMemcpy(base + pi.sc_off + sc_tmp.size() * 2, sc_tmp2.data(), sc_tmp2.size() * 2, cudaMemcpyHostToDevice), "mtp H2D sc2");
      }
    } else {
      cuda_chk(cudaMemcpy(base + pi.f32_off, gf.tensor_ptr(*pi.t1),
                          static_cast<size_t>(pi.M) * sizeof(float), cudaMemcpyHostToDevice), "mtp H2D f32");
    }
  }

  auto bind_q4 = [&](int idx) -> DevQ4 {
    const auto& pi = plan[static_cast<size_t>(idx)];
    return {base + pi.qs_off, reinterpret_cast<__half*>(base + pi.sc_off), pi.M, pi.K};
  };
  auto bind_f32 = [&](int idx) -> float* {
    return reinterpret_cast<float*>(base + plan[static_cast<size_t>(idx)].f32_off);
  };

  pre_proj_ = bind_q4(i_pre);
  post_proj_ = bind_q4(i_post);
  lm_head_ = bind_q4(i_head);
  d_out_norm_ = bind_f32(i_onorm);
  for (int l = 0; l < kNumLayers; ++l) {
    Layer& lw = layers_[l];
    lw.d_attn_norm = bind_f32(lidx[l].an);
    lw.d_q_norm = bind_f32(lidx[l].qn);
    lw.d_post_attn_norm = bind_f32(lidx[l].pan);
    lw.d_ffn_norm = bind_f32(lidx[l].fn);
    lw.d_post_ffw_norm = bind_f32(lidx[l].pfn);
    lw.wq = bind_q4(lidx[l].wq);
    lw.wo = bind_q4(lidx[l].wo);
    lw.ffn_gu = bind_q4(lidx[l].fgu);
    lw.ffn_down = bind_q4(lidx[l].fdn);
  }

  // Scratch slab (~256 KiB total)
  size_t scr_off = 0;
  auto take_scr = [&](size_t bytes) -> size_t {
    const size_t o = scr_off;
    scr_off += align64(bytes);
    return o;
  };
  const size_t o_in = take_scr(2 * kBackbone * sizeof(float));
  const size_t o_hs = take_scr(kDim * sizeof(float));
  const size_t o_qr = take_scr(8192 * sizeof(float));
  const size_t o_qrot = take_scr(8192 * sizeof(float));
  const size_t o_att = take_scr(8192 * sizeof(float));
  const size_t o_tmp = take_scr(kDim * sizeof(float));
  const size_t o_fgu = take_scr(2 * kFfn * sizeof(float));
  const size_t o_xn = take_scr(kDim * sizeof(float));
  const size_t o_xq = take_scr(8192 * sizeof(int8_t));
  const size_t o_xd = take_scr(256 * sizeof(float));
  const size_t o_xs = take_scr(256 * sizeof(int32_t));
  const size_t o_bv = take_scr(mtp::kMtpLmMaxBlocks * sizeof(float));
  const size_t o_bi = take_scr(mtp::kMtpLmMaxBlocks * sizeof(int32_t));
  const size_t o_bl = take_scr(mtp::kMtpLmMaxBlocks * sizeof(float));
  const size_t o_ot = take_scr(sizeof(int32_t));
  const size_t o_op = take_scr(sizeof(float));
  const size_t o_ps = take_scr(2 * sizeof(int32_t));

  cuda_chk(cudaMalloc(&d_scratch_, scr_off), "mtp scratch alloc");
  auto* sb = static_cast<uint8_t*>(d_scratch_);
  d_in_ = reinterpret_cast<float*>(sb + o_in);
  d_hs_ = reinterpret_cast<float*>(sb + o_hs);
  d_q_raw_ = reinterpret_cast<float*>(sb + o_qr);
  d_q_rot_ = reinterpret_cast<float*>(sb + o_qrot);
  d_att_ = reinterpret_cast<float*>(sb + o_att);
  d_tmp_ = reinterpret_cast<float*>(sb + o_tmp);
  d_ff_gu_ = reinterpret_cast<float*>(sb + o_fgu);
  d_xn_ = reinterpret_cast<float*>(sb + o_xn);
  d_xq_ = reinterpret_cast<int8_t*>(sb + o_xq);
  d_xd_ = reinterpret_cast<float*>(sb + o_xd);
  d_xs_ = reinterpret_cast<int32_t*>(sb + o_xs);
  d_blk_val_ = reinterpret_cast<float*>(sb + o_bv);
  d_blk_idx_ = reinterpret_cast<int32_t*>(sb + o_bi);
  d_blk_lse_ = reinterpret_cast<float*>(sb + o_bl);
  d_out_tok_ = reinterpret_cast<int32_t*>(sb + o_ot);
  d_out_prob_ = reinterpret_cast<float*>(sb + o_op);
  d_pos_seen_ = reinterpret_cast<int32_t*>(sb + o_ps);

  cuda_chk(cudaMallocHost(&h_emb_, kBackbone * sizeof(float)), "mtp pin h_emb");
  cuda_chk(cudaMallocHost(&h_tok_, sizeof(int32_t)), "mtp pin h_tok");
  cuda_chk(cudaMallocHost(&h_prob_, sizeof(float)), "mtp pin h_prob");
  cuda_chk(cudaMallocHost(&h_pos_seen_, 2 * sizeof(int32_t)), "mtp pin h_pos_seen");

  vram_bytes_ = slab_bytes + scr_off;
  load_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  loaded_ = true;
  std::printf("[g4x] MTP Drafter loaded in %.2fs | vram=%.1f MiB (Q4_0 split-aligned + online softmax)\n",
              load_sec_, vram_bytes_ / (1024.0 * 1024.0));
  return true;
}

int MtpDrafter::draft_tokens(const Gemma4Engine& target, int32_t anchor, const float* d_tap_row,
                             int pos0, int max_k, float p_min,
                             std::vector<int32_t>& out_tokens,
                             double* draft_ms_out) {
  out_tokens.clear();
  if (!loaded_ || max_k <= 0 || pos0 < 1) return 0;

  const auto t0 = std::chrono::steady_clock::now();
  cudaStream_t s = target.main_stream();
  const int seen = pos0 - 1;
  const float emb_scale = std::sqrt(static_cast<float>(kBackbone));

  // Initial h state comes from target's post-final-norm hidden state at pos0 - 1!
  cuda_chk(cudaMemcpyAsync(d_in_ + kBackbone, d_tap_row, kBackbone * sizeof(float),
                           cudaMemcpyDeviceToDevice, s), "mtp D2D tap");

  const auto kv_swa = target.shared_kv_view(28);
  const auto kv_glob = target.shared_kv_view(29);

  // Upload {pos0, seen} once for all draft steps (used indirectly inside CUDA Graph!)
  h_pos_seen_[0] = pos0;
  h_pos_seen_[1] = seen;
  cuda_chk(cudaMemcpyAsync(d_pos_seen_, h_pos_seen_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s), "mtp H2D pos");

  // Lazily capture the entire 34-kernel MTP draft step into ONE single CUDA Graph!
  if (!graph_exec_ || cap_kv_swa_ != kv_swa.v_i8 || cap_kv_glob_ != kv_glob.v_i8) {
    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    // Ensure RoPE constant tables are initialized BEFORE stream capture!
    ops::init_rope_tables();
    cuda_chk(cudaStreamSynchronize(s), "mtp sync before graph capture");
    cuda_chk(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mtp begin capture");
    cuda_chk(cudaMemcpyAsync(d_in_, h_emb_, kBackbone * sizeof(float), cudaMemcpyHostToDevice, s), "cap H2D emb");
    mtp::launch_quantize_q8_1(d_in_, 2 * kBackbone, d_xq_, d_xd_, d_xs_, s);
    mtp::launch_q4_0_gemv(pre_proj_.qs, pre_proj_.sc, pre_proj_.M, pre_proj_.K, d_xq_, d_xd_, d_xs_, d_hs_, s);
    mtp::launch_rms_norm_q8_1(d_hs_, layers_[0].d_attn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, nullptr, s);
    for (int l = 0; l < kNumLayers; ++l) {
      const Layer& lw = layers_[l];
      const auto& kv = lw.is_global ? kv_glob : kv_swa;
      mtp::launch_q4_0_gemv(lw.wq.qs, lw.wq.sc, lw.wq.M, lw.wq.K, d_xq_, d_xd_, d_xs_, d_q_raw_, s);
      ops::launch_q_norm_rope_only(d_q_raw_, lw.d_q_norm, lw.n_q, lw.hd, lw.rot_pairs, spec::kRmsNormEps, 0,
                                   d_q_rot_, s, d_pos_seen_);
      ops::launch_gqa_attn_i8(
          d_q_rot_, kv.k_i8, kv.k_sc, kv.v_i8, kv.v_sc, kv.k_norm,
          1, lw.n_q, kv.n_kv, lw.hd, 0, kv.kv_cap, lw.window, kv.k_eq_v,
          d_att_, nullptr, s, d_pos_seen_ + 1);
      mtp::launch_quantize_q8_1(d_att_, lw.wo.K, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.wo.qs, lw.wo.sc, lw.wo.M, lw.wo.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_attn_norm, 1.0f, lw.d_ffn_norm, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_gu.qs, lw.ffn_gu.sc, lw.ffn_gu.M, lw.ffn_gu.K, d_xq_, d_xd_, d_xs_, d_ff_gu_, s);
      mtp::launch_gelu_mul_q8_1(d_ff_gu_, d_ff_gu_ + kFfn, kFfn, d_xq_, d_xd_, d_xs_, s);
      mtp::launch_q4_0_gemv(lw.ffn_down.qs, lw.ffn_down.sc, lw.ffn_down.M, lw.ffn_down.K, d_xq_, d_xd_, d_xs_, d_tmp_, s);
      const float* next_nw = (l + 1 < kNumLayers) ? layers_[l + 1].d_attn_norm : d_out_norm_;
      mtp::launch_res_add_norm_scale_next_q8_1(
          d_hs_, d_tmp_, lw.d_post_ffw_norm, lw.layer_scalar, next_nw, kDim, spec::kRmsNormEps, d_xq_, d_xd_, d_xs_, s);
    }
    mtp::launch_q4_0_lm_head_argmax_prob(
        lm_head_.qs, lm_head_.sc, kVocab, kDim, d_xq_, d_xd_, d_xs_,
        d_blk_val_, d_blk_idx_, d_blk_lse_, d_out_tok_, d_out_prob_, s);
    mtp::launch_q4_0_gemv(post_proj_.qs, post_proj_.sc, post_proj_.M, post_proj_.K,
                          d_xq_, d_xd_, d_xs_, d_in_ + kBackbone, s);
    cuda_chk(cudaMemcpyAsync(h_tok_, d_out_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "cap D2H tok");
    cuda_chk(cudaMemcpyAsync(h_prob_, d_out_prob_, sizeof(float), cudaMemcpyDeviceToHost, s), "cap D2H prob");
    cuda_chk(cudaStreamEndCapture(s, &graph_), "mtp end capture");
    cuda_chk(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0), "mtp graph instantiate");
    cap_kv_swa_ = kv_swa.v_i8;
    cap_kv_glob_ = kv_glob.v_i8;
  }

  int32_t cur_tok = anchor;
  float cum_prob = 1.0f;
  for (int step = 0; step < max_k; ++step) {
    // 1. Embed cur_tok using target's embed_tokens * sqrt(2816) -> pinned h_emb_
    int8row_lookup_f32_ref(target.emb_u8(), target.emb_scale(), cur_tok, kBackbone, h_emb_);
    for (int i = 0; i < kBackbone; ++i) h_emb_[i] *= emb_scale;

    // 2. Replay entire 34-kernel MTP draft step + H2D/D2H in ONE single CUDA Graph launch!
    cuda_chk(cudaGraphLaunch(graph_exec_, s), "mtp graph launch");
    cuda_chk(cudaStreamSynchronize(s), "mtp sync step");

    const float prob = *h_prob_;
    cum_prob *= prob;
    // Keep-and-stop cumulative confidence gating:
    // We already paid ~0.6ms to compute *h_tok_. Keep it if it still has decent survival probability
    // (>= 0.35, or >= 0.25 on step 0), and only spend another draft step if cum_prob >= p_min!
    if (p_min > 0.0f) {
      const float keep_floor = (step == 0) ? 0.25f : 0.35f;
      if (prob >= keep_floor && cum_prob >= 0.15f) {
        cur_tok = *h_tok_;
        out_tokens.push_back(cur_tok);
      }
      if (cum_prob < p_min) break;
    } else {
      cur_tok = *h_tok_;
      out_tokens.push_back(cur_tok);
    }
  }

  if (draft_ms_out) {
    *draft_ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return static_cast<int>(out_tokens.size());
}

}  // namespace g4x
