#include "vision/gemma4_vision.h"

#include <cuda_runtime.h>
#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "g4x/spec.h"
#include "gpu_ptx/vision_kernels.h"

namespace g4x::vision {
namespace {

constexpr int kMaxPixels = 16'000'000;
bool valid_dimensions(uint64_t w, uint64_t h) {
  return w && h && w <= kMaxPixels / h;
}

struct RgbImage {
  int w = 0;
  int h = 0;
  std::vector<uint8_t> rgb;  // [h * w * 3]
};

bool load_ppm_mem(const uint8_t* data, size_t len, RgbImage& img) {
  if (len < 10 || data[0] != 'P' || data[1] != '6') return false;
  size_t i = 2;
  auto skip_ws = [&]() {
    while (i < len) {
      if (data[i] == '#') {
        while (i < len && data[i] != '\n') ++i;
      } else if (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n') {
        ++i;
      } else {
        break;
      }
    }
  };
  auto read_int = [&]() -> int {
    skip_ws();
    int v = 0;
    while (i < len && data[i] >= '0' && data[i] <= '9') {
      const int digit = data[i++] - '0';
      if (v > (kMaxPixels - digit) / 10) return -1;
      v = v * 10 + digit;
    }
    return v;
  };
  const int w = read_int();
  const int h = read_int();
  const int maxv = read_int();
  if (w <= 0 || h <= 0 || !valid_dimensions(w, h) || maxv != 255 || i >= len ||
      (data[i] != ' ' && data[i] != '\t' && data[i] != '\r' && data[i] != '\n')) return false;
  if (data[i++] == '\r' && i < len && data[i] == '\n') ++i;
  const size_t need = static_cast<size_t>(w) * h * 3;
  if (need > len - i) return false;
  img.w = w;
  img.h = h;
  img.rgb.assign(data + i, data + i + need);
  return true;
}

bool load_png_mem(const uint8_t* data, size_t len, RgbImage& img) {
  if (len < 8 || png_sig_cmp(data, 0, 8) != 0) return false;
  png_image pi{};
  pi.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&pi, data, len)) return false;
  if (!valid_dimensions(pi.width, pi.height)) {
    png_image_free(&pi);
    return false;
  }
  pi.format = PNG_FORMAT_RGB;
  img.w = static_cast<int>(pi.width);
  img.h = static_cast<int>(pi.height);
  img.rgb.resize(PNG_IMAGE_SIZE(pi));
  const bool ok = (png_image_finish_read(&pi, nullptr, img.rgb.data(), 0, nullptr) != 0);
  png_image_free(&pi);
  return ok && img.w > 0 && img.h > 0;
}

struct JpegErrMgr {
  jpeg_error_mgr pub;
  jmp_buf jmp;
};

void jpeg_err_exit(j_common_ptr cinfo) {
  auto* em = reinterpret_cast<JpegErrMgr*>(cinfo->err);
  longjmp(em->jmp, 1);
}

bool load_jpeg_mem(const uint8_t* data, size_t len, RgbImage& img) {
  if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;
  jpeg_decompress_struct cinfo{};
  JpegErrMgr jerr{};
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_err_exit;
  if (setjmp(jerr.jmp)) {
    jpeg_destroy_decompress(&cinfo);
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK ||
      !valid_dimensions(cinfo.image_width, cinfo.image_height)) {
    jpeg_destroy_decompress(&cinfo);
    return false;
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  img.w = static_cast<int>(cinfo.output_width);
  img.h = static_cast<int>(cinfo.output_height);
  const int row_stride = img.w * 3;
  img.rgb.resize(static_cast<size_t>(img.h) * row_stride);
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = img.rgb.data() + static_cast<size_t>(cinfo.output_scanline) * row_stride;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return img.w > 0 && img.h > 0;
}

bool decode_image_mem(const uint8_t* data, size_t len, RgbImage& img, std::string* err) {
  if (load_png_mem(data, len, img)) return true;
  if (load_jpeg_mem(data, len, img)) return true;
  if (load_ppm_mem(data, len, img)) return true;
  if (err) *err = "vision: invalid image (expected PNG, JPEG or PPM P6 up to 16M pixels)";
  return false;
}

void choose_target_size(int orig_w, int orig_h, int& out_w, int& out_h) {
  constexpr int kUnit = kVitPatch * kVitPool;  // 48
  const double max_px = static_cast<double>(kVitMaxSoft) * kUnit * kUnit;
  const double cur_px = static_cast<double>(orig_w) * orig_h;
  const double scale = std::sqrt(max_px / std::max(1.0, cur_px));
  int tw = std::max(kUnit, static_cast<int>(std::floor((orig_w * scale) / kUnit)) * kUnit);
  int th = std::max(kUnit, static_cast<int>(std::floor((orig_h * scale) / kUnit)) * kUnit);
  while ((tw / kUnit) * (th / kUnit) > kVitMaxSoft) {
    if (tw >= th && tw > kUnit) tw -= kUnit;
    else if (th > kUnit) th -= kUnit;
    else break;
  }
  // Ensure side lengths stay well within position_embedding_size
  tw = std::min(tw, (kVitPosSize / kVitPool) * kUnit);
  th = std::min(th, (kVitPosSize / kVitPool) * kUnit);
  out_w = tw;
  out_h = th;
}

void resize_and_patchify_hwc(const RgbImage& src, int dst_w, int dst_h,
                             std::vector<float>& patches, int& n_px, int& n_py) {
  n_px = dst_w / kVitPatch;
  n_py = dst_h / kVitPatch;
  const int n_patches = n_px * n_py;
  constexpr int kPatchDim = kVitPatch * kVitPatch * 3;  // 768
  patches.assign(static_cast<size_t>(n_patches) * kPatchDim, 0.0f);

  std::vector<float> resized(static_cast<size_t>(dst_h) * dst_w * 3);
  const float sx = static_cast<float>(src.w) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src.h) / static_cast<float>(dst_h);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.h - 1));
    const int y0 = static_cast<int>(fy);
    const int y1 = std::min(y0 + 1, src.h - 1);
    const float wy = fy - y0;
    for (int x = 0; x < dst_w; ++x) {
      const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.w - 1));
      const int x0 = static_cast<int>(fx);
      const int x1 = std::min(x0 + 1, src.w - 1);
      const float wx = fx - x0;
      const uint8_t* p00 = src.rgb.data() + (static_cast<size_t>(y0) * src.w + x0) * 3;
      const uint8_t* p01 = src.rgb.data() + (static_cast<size_t>(y0) * src.w + x1) * 3;
      const uint8_t* p10 = src.rgb.data() + (static_cast<size_t>(y1) * src.w + x0) * 3;
      const uint8_t* p11 = src.rgb.data() + (static_cast<size_t>(y1) * src.w + x1) * 3;
      float* dst = resized.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
      for (int c = 0; c < 3; ++c) {
        const float top = p00[c] * (1.0f - wx) + p01[c] * wx;
        const float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
        const float u8v = top * (1.0f - wy) + bot * wy;
        dst[c] = 2.0f * (u8v / 255.0f) - 1.0f;
      }
    }
  }

  // Exact HWC patch order: (py, px) -> (dy, dx, c)
  for (int py = 0; py < n_py; ++py) {
    for (int px = 0; px < n_px; ++px) {
      float* out_p = patches.data() + static_cast<size_t>(py * n_px + px) * kPatchDim;
      int k = 0;
      for (int dy = 0; dy < kVitPatch; ++dy) {
        const int y = py * kVitPatch + dy;
        for (int dx = 0; dx < kVitPatch; ++dx) {
          const int x = px * kVitPatch + dx;
          const float* pxp = resized.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
          out_p[k++] = pxp[0];
          out_p[k++] = pxp[1];
          out_p[k++] = pxp[2];
        }
      }
    }
  }
}

bool cuda_ok(cudaError_t e, const char* msg, std::string* err) {
  if (e == cudaSuccess) return true;
  if (err) *err = std::string("vision CUDA error (") + msg + "): " + cudaGetErrorString(e);
  return false;
}

bool run_vision_tower(const FitqFile& ff, const RgbImage& img, VisionResult& out, std::string* err) {
  const auto t0 = std::chrono::steady_clock::now();
  out = VisionResult{};
  out.orig_w = img.w;
  out.orig_h = img.h;
  choose_target_size(img.w, img.h, out.proc_w, out.proc_h);

  std::vector<float> patches;
  int n_px = 0, n_py = 0;
  resize_and_patchify_hwc(img, out.proc_w, out.proc_h, patches, n_px, n_py);
  const int N_p = n_px * n_py;
  const int N_soft = (n_px / kVitPool) * (n_py / kVitPool);
  out.n_soft_tokens = N_soft;

  // Verify required vision tensors exist in model.fitq
  const auto* r_in_proj = ff.find("model.vision_tower.patch_embedder.input_proj.weight");
  const auto* r_pos_tbl = ff.find("model.vision_tower.patch_embedder.position_embedding_table");
  const auto* r_std_bias = ff.find("model.vision_tower.std_bias");
  const auto* r_std_scale = ff.find("model.vision_tower.std_scale");
  const auto* r_mm_proj = ff.find("model.embed_vision.embedding_projection.weight");
  if (!r_in_proj || !r_pos_tbl || !r_std_bias || !r_std_scale || !r_mm_proj) {
    if (err) *err = "vision: missing vision tower tensors in model.fitq";
    return false;
  }

  // Temporary on-demand GPU buffers (100% freed before returning -> 0 permanent VRAM cost!)
  cudaStream_t s = nullptr;
  if (!cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err)) return false;

  std::vector<void*> allocs;
  auto dalloc = [&](size_t nb) -> void* {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(64, nb)) != cudaSuccess) return nullptr;
    allocs.push_back(p);
    return p;
  };
  auto cleanup = [&]() {
    if (s) cudaStreamSynchronize(s);
    for (void* p : allocs) cudaFree(p);
    if (s) cudaStreamDestroy(s);
  };

  auto upload_bf16 = [&](const TensorRecord& r, uint16_t* dst, size_t elems) {
    if (!r.has_data || r.dtype != ExactDtype::BF16 || r.data.nbytes != elems * sizeof(uint16_t)) {
      if (err) *err = "vision: invalid BF16 tensor " + r.name;
      return false;
    }
    return cuda_ok(cudaMemcpyAsync(dst, ff.part_ptr(r.data), r.data.nbytes, cudaMemcpyHostToDevice, s),
                   r.name.c_str(), err);
  };
  auto upload_int8row = [&](const TensorRecord& r, uint8_t* du8, uint16_t* dsc, int rows, int cols) {
    if (r.kind != StorageKind::Int8Row || r.shape[0] != rows || r.shape[1] != cols) {
      if (err) *err = "vision: invalid int8row tensor " + r.name;
      return false;
    }
    return cuda_ok(cudaMemcpyAsync(du8, ff.part_ptr(r.u8), r.u8.nbytes, cudaMemcpyHostToDevice, s), "H2D u8", err) &&
           cuda_ok(cudaMemcpyAsync(dsc, ff.part_ptr(r.scale), r.scale.nbytes, cudaMemcpyHostToDevice, s), "H2D sc", err);
  };

  constexpr size_t kMaxWU8 = static_cast<size_t>(kVitFfn) * kVitDim;  // 4.73 MiB
  constexpr size_t kMaxWSc = static_cast<size_t>(kVitFfn) * sizeof(uint16_t);
  constexpr size_t kMaxFfn = static_cast<size_t>(kVitFfn);
  const size_t x_bytes = static_cast<size_t>(N_p) * kVitDim * sizeof(float);
  const size_t ffn_bytes = static_cast<size_t>(N_p) * kMaxFfn * sizeof(float);
  const size_t soft_bytes = static_cast<size_t>(N_soft) * kVitDim * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(N_soft) * spec::kHiddenSize * sizeof(float);

  float* d_patch = static_cast<float*>(dalloc(patches.size() * sizeof(float)));
  float* d_x = static_cast<float*>(dalloc(x_bytes));
  float* d_norm = static_cast<float*>(dalloc(x_bytes));
  float* d_q = static_cast<float*>(dalloc(x_bytes));
  float* d_k = static_cast<float*>(dalloc(x_bytes));
  float* d_v = static_cast<float*>(dalloc(x_bytes));
  float* d_attn = static_cast<float*>(dalloc(x_bytes));
  float* d_gate = static_cast<float*>(dalloc(ffn_bytes));
  float* d_up = static_cast<float*>(dalloc(ffn_bytes));
  float* d_soft = static_cast<float*>(dalloc(soft_bytes));
  float* d_out = static_cast<float*>(dalloc(out_bytes));
  uint8_t* d_wu8 = static_cast<uint8_t*>(dalloc(kMaxWU8));
  uint16_t* d_wsc = static_cast<uint16_t*>(dalloc(kMaxWSc));
  uint16_t* d_nw = static_cast<uint16_t*>(dalloc(kVitDim * sizeof(uint16_t)));
  uint16_t* d_qn = static_cast<uint16_t*>(dalloc(kVitHeadDim * sizeof(uint16_t)));
  uint16_t* d_kn = static_cast<uint16_t*>(dalloc(kVitHeadDim * sizeof(uint16_t)));
  uint16_t* d_sb = static_cast<uint16_t*>(dalloc(kVitDim * sizeof(uint16_t)));
  uint16_t* d_ss = static_cast<uint16_t*>(dalloc(kVitDim * sizeof(uint16_t)));
  uint16_t* d_pos = static_cast<uint16_t*>(dalloc(2ULL * kVitPosSize * kVitDim * sizeof(uint16_t)));

  if (!d_patch || !d_x || !d_norm || !d_q || !d_k || !d_v || !d_attn || !d_gate || !d_up ||
      !d_soft || !d_out || !d_wu8 || !d_wsc || !d_nw || !d_qn || !d_kn || !d_sb || !d_ss || !d_pos) {
    cleanup();
    if (err) *err = "vision: temporary cudaMalloc failed (insufficient free VRAM)";
    return false;
  }

  // 1. Patch embedding + 2D learned position embeddings
  if (!cuda_ok(cudaMemcpyAsync(d_patch, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice, s), "H2D patch", err) ||
      !upload_int8row(*r_in_proj, d_wu8, d_wsc, kVitDim, kVitPatch * kVitPatch * 3) ||
      !upload_bf16(*r_pos_tbl, d_pos, 2ULL * kVitPosSize * kVitDim)) {
    cleanup();
    return false;
  }
  gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitPatch * kVitPatch * 3, N_p, d_patch, d_x, s);
  gpu::launch_vit_add_pos2d(d_x, d_pos, n_px, n_py, kVitDim, kVitPosSize, s);

  // 2. 27 ViT Encoder Layers (streaming 1 weight matrix at a time!)
  for (int l = 0; l < kVitLayers; ++l) {
    const std::string p = "model.vision_tower.encoder.layers." + std::to_string(l) + ".";
    const auto* r_in_ln = ff.find(p + "input_layernorm.weight");
    const auto* r_qp = ff.find(p + "self_attn.q_proj.linear.weight");
    const auto* r_kp = ff.find(p + "self_attn.k_proj.linear.weight");
    const auto* r_vp = ff.find(p + "self_attn.v_proj.linear.weight");
    const auto* r_op = ff.find(p + "self_attn.o_proj.linear.weight");
    const auto* r_qnorm = ff.find(p + "self_attn.q_norm.weight");
    const auto* r_knorm = ff.find(p + "self_attn.k_norm.weight");
    const auto* r_post_a = ff.find(p + "post_attention_layernorm.weight");
    const auto* r_pre_f = ff.find(p + "pre_feedforward_layernorm.weight");
    const auto* r_gp = ff.find(p + "mlp.gate_proj.linear.weight");
    const auto* r_up = ff.find(p + "mlp.up_proj.linear.weight");
    const auto* r_dp = ff.find(p + "mlp.down_proj.linear.weight");
    const auto* r_post_f = ff.find(p + "post_feedforward_layernorm.weight");
    if (!r_in_ln || !r_qp || !r_kp || !r_vp || !r_op || !r_qnorm || !r_knorm ||
        !r_post_a || !r_pre_f || !r_gp || !r_up || !r_dp || !r_post_f) {
      cleanup();
      if (err) *err = "vision: missing tensor at ViT layer " + std::to_string(l);
      return false;
    }

    // Input norm
    if (!upload_bf16(*r_in_ln, d_nw, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_rms_norm(d_x, d_nw, N_p, kVitDim, kVitEps, d_norm, s);

    // Q, K, V projections
    if (!upload_int8row(*r_qp, d_wu8, d_wsc, kVitDim, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitDim, N_p, d_norm, d_q, s);
    if (!upload_int8row(*r_kp, d_wu8, d_wsc, kVitDim, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitDim, N_p, d_norm, d_k, s);
    if (!upload_int8row(*r_vp, d_wu8, d_wsc, kVitDim, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitDim, N_p, d_norm, d_v, s);

    // QK norm + V unit norm + 2D Neox RoPE
    if (!upload_bf16(*r_qnorm, d_qn, kVitHeadDim)) { cleanup(); return false; }
    if (!upload_bf16(*r_knorm, d_kn, kVitHeadDim)) { cleanup(); return false; }
    gpu::launch_vit_qkv_norm_rope2d(d_q, d_k, d_v, d_qn, d_kn, n_px, n_py, kVitHeads, kVitHeadDim,
                                    kVitRopeTheta, kVitEps, s);

    // Bidirectional unscaled attention -> O proj -> post_attn norm + residual
    gpu::launch_vit_bidir_attn(d_q, d_k, d_v, N_p, kVitHeads, kVitHeadDim, d_attn, s);
    if (!upload_int8row(*r_op, d_wu8, d_wsc, kVitDim, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitDim, N_p, d_attn, d_norm, s);
    if (!upload_bf16(*r_post_a, d_nw, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_res_add_norm(d_x, d_norm, d_nw, N_p, kVitDim, kVitEps, s);

    // Pre-FFN norm -> gate/up -> gelu_mul -> down -> post_ffn norm + residual
    if (!upload_bf16(*r_pre_f, d_nw, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_rms_norm(d_x, d_nw, N_p, kVitDim, kVitEps, d_norm, s);
    if (!upload_int8row(*r_gp, d_wu8, d_wsc, kVitFfn, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitFfn, kVitDim, N_p, d_norm, d_gate, s);
    if (!upload_int8row(*r_up, d_wu8, d_wsc, kVitFfn, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitFfn, kVitDim, N_p, d_norm, d_up, s);
    gpu::launch_vit_gelu_mul(d_gate, d_up, N_p * kVitFfn, d_gate, s);
    if (!upload_int8row(*r_dp, d_wu8, d_wsc, kVitDim, kVitFfn)) { cleanup(); return false; }
    gpu::launch_vit_int8row_mm(d_wu8, d_wsc, kVitDim, kVitFfn, N_p, d_gate, d_norm, s);
    if (!upload_bf16(*r_post_f, d_nw, kVitDim)) { cleanup(); return false; }
    gpu::launch_vit_res_add_norm(d_x, d_norm, d_nw, N_p, kVitDim, kVitEps, s);
  }

  // 3. 3x3 average pool * sqrt(1152) -> FP32 standardize -> unit RMSNorm -> embed_vision projection
  if (!upload_bf16(*r_std_bias, d_sb, kVitDim)) { cleanup(); return false; }
  if (!upload_bf16(*r_std_scale, d_ss, kVitDim)) { cleanup(); return false; }
  gpu::launch_vit_pool_std_norm(d_x, n_px, n_py, kVitDim, kVitPool, d_sb, d_ss, kVitEps, d_soft, s);
  if (!upload_int8row(*r_mm_proj, d_wu8, d_wsc, spec::kHiddenSize, kVitDim)) { cleanup(); return false; }
  gpu::launch_vit_int8row_mm(d_wu8, d_wsc, spec::kHiddenSize, kVitDim, N_soft, d_soft, d_out, s);

  out.emb_2816.resize(static_cast<size_t>(N_soft) * spec::kHiddenSize);
  const bool copy_ok =
      cuda_ok(cudaMemcpyAsync(out.emb_2816.data(), d_out, out_bytes, cudaMemcpyDeviceToHost, s), "D2H vis out", err) &&
      cuda_ok(cudaStreamSynchronize(s), "sync vis", err);
  cleanup();
  if (!copy_ok) return false;

  out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace

bool decode_base64(const std::string& in, std::vector<uint8_t>& out) {
  static const int8_t kLut[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  out.clear();
  out.reserve((in.size() * 3) / 4);
  uint32_t val = 0;
  int bits = -8, padding = 0;
  for (unsigned char c : in) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    const int8_t d = kLut[c];
    if (d == -2) {
      if (++padding > 2) return false;
      continue;
    }
    if (padding || d < 0) return false;
    val = (val << 6) | d;
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return !out.empty() && bits != -2 && (!padding || bits == -8 + 2 * padding);
}

bool encode_image_bytes(const FitqFile& ff, const uint8_t* data, size_t len,
                        VisionResult& out, std::string* err) {
  RgbImage img;
  if (!decode_image_mem(data, len, img, err)) return false;
  return run_vision_tower(ff, img, out, err);
}

bool encode_image_file(const FitqFile& ff, const std::string& path,
                       VisionResult& out, std::string* err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err) *err = "vision: failed to open image file: " + path;
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    if (err) *err = "vision: empty image file: " + path;
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    if (err) *err = "vision: failed to read image file: " + path;
    return false;
  }
  return encode_image_bytes(ff, buf.data(), buf.size(), out, err);
}

}  // namespace g4x::vision
