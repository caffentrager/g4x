#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cpu_asm/thread_pool.h"
#include "g4x/fitq_format.h"
#include "g4x/kernels.h"
#include "g4x/spec.h"

namespace {

inline void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

uint16_t f32_to_f16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

double cosine_sim(const double* ref, const float* got, int n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (int i = 0; i < n; ++i) {
    const double a = ref[i];
    const double b = static_cast<double>(got[i]);
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_err(const double* ref, const float* got, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    m = std::max(m, std::abs(ref[i] - static_cast<double>(got[i])));
  }
  return m;
}

double max_rel_err(const double* ref, const float* got, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    const double denom = std::max(1e-3, std::abs(ref[i]));
    m = std::max(m, std::abs(ref[i] - static_cast<double>(got[i])) / denom);
  }
  return m;
}

bool test_fwht_gpu_cpu(int K, int rot_in, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> x(static_cast<size_t>(K));
  std::vector<double> xd(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) {
    x[static_cast<size_t>(i)] = dist(rng);
    xd[static_cast<size_t>(i)] = x[static_cast<size_t>(i)];
  }
  const int sign_words = (K + 31) / 32;
  std::vector<uint32_t> sign_in(static_cast<size_t>(sign_words));
  for (int i = 0; i < sign_words; ++i) sign_in[static_cast<size_t>(i)] = rng();

  std::vector<double> ref_rot(static_cast<size_t>(K));
  g4x::rot_in_f64_ref(xd.data(), sign_in.data(), K, rot_in, ref_rot.data());

  // CPU check
  std::vector<float> cpu_rot(static_cast<size_t>(K));
  std::vector<int8_t> cpu_i8(static_cast<size_t>(K));
  float cpu_sc = 0.f;
  int32_t cpu_sum = 0;
  g4x::cpu::rot_in_a8(x.data(), sign_in.data(), K, rot_in, cpu_rot.data(), cpu_i8.data(), &cpu_sc, &cpu_sum);
  const double cpu_err = max_abs_err(ref_rot.data(), cpu_rot.data(), K);

  // GPU check
  float *d_x = nullptr, *d_rot = nullptr, *d_tmp = nullptr, *d_sc = nullptr;
  uint32_t* d_sig = nullptr;
  int8_t* d_i8 = nullptr;
  int32_t* d_sum = nullptr;
  cuda_check(cudaMalloc(&d_x, K * sizeof(float)), "malloc d_x");
  cuda_check(cudaMalloc(&d_rot, K * sizeof(float)), "malloc d_rot");
  cuda_check(cudaMalloc(&d_tmp, K * sizeof(float)), "malloc d_tmp");
  cuda_check(cudaMalloc(&d_sig, sign_words * sizeof(uint32_t)), "malloc d_sig");
  cuda_check(cudaMalloc(&d_i8, K * sizeof(int8_t)), "malloc d_i8");
  cuda_check(cudaMalloc(&d_sc, sizeof(float)), "malloc d_sc");
  cuda_check(cudaMalloc(&d_sum, sizeof(int32_t)), "malloc d_sum");

  cuda_check(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
  cuda_check(cudaMemcpy(d_sig, sign_in.data(), sign_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D sig");

  g4x::gpu::launch_rot_in_f32(d_x, d_sig, 1, K, rot_in, d_rot, nullptr);
  g4x::gpu::launch_rot_in_a8(d_x, d_sig, 1, K, rot_in, d_i8, d_sc, d_sum, d_tmp, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync fwht");

  std::vector<float> gpu_rot(static_cast<size_t>(K));
  std::vector<int8_t> gpu_i8(static_cast<size_t>(K));
  float gpu_sc = 0.f;
  int32_t gpu_sum = 0;
  cuda_check(cudaMemcpy(gpu_rot.data(), d_rot, K * sizeof(float), cudaMemcpyDeviceToHost), "D2H rot");
  cuda_check(cudaMemcpy(gpu_i8.data(), d_i8, K * sizeof(int8_t), cudaMemcpyDeviceToHost), "D2H i8");
  cuda_check(cudaMemcpy(&gpu_sc, d_sc, sizeof(float), cudaMemcpyDeviceToHost), "D2H sc");
  cuda_check(cudaMemcpy(&gpu_sum, d_sum, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H sum");

  cudaFree(d_x);
  cudaFree(d_rot);
  cudaFree(d_tmp);
  cudaFree(d_sig);
  cudaFree(d_i8);
  cudaFree(d_sc);
  cudaFree(d_sum);

  const double gpu_err = max_abs_err(ref_rot.data(), gpu_rot.data(), K);
  int i8_diff = 0;
  for (int i = 0; i < K; ++i) i8_diff = std::max(i8_diff, std::abs(int(cpu_i8[i]) - int(gpu_i8[i])));

  const bool ok = (cpu_err < 1e-4) && (gpu_err < 1e-4) && (i8_diff <= 1);
  std::printf("[%s] FWHT rot_in=%-4d K=%-4d | cpu_err=%.3e gpu_err=%.3e a8_diff=%d sc_diff=%.3e\n",
              ok ? "PASS" : "FAIL", rot_in, K, cpu_err, gpu_err, i8_diff, std::abs(cpu_sc - gpu_sc));
  return ok;
}

bool test_packed_case(g4x::cpu::SpinPool& pool, const char* label, g4x::CodeType code,
                      int M, int K, int rot_in, int rot_out, float unit,
                      const uint32_t* streams, const uint16_t* s_row,
                      const uint32_t* sign_in, const uint32_t* out_signs,
                      std::mt19937& rng) {
  const g4x::CodeSpec* cs = g4x::code_spec(code);
  std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) x[static_cast<size_t>(i)] = xdist(rng);

  // FP64 reference full matvec
  std::vector<double> ref_y(static_cast<size_t>(M));
  g4x::packed_matvec_f64_ref(code, streams, s_row, sign_in, out_signs, unit, rot_in, rot_out, M, K, x.data(), ref_y.data());

  // Pre-rotated vector for exact integer A8 parity check
  std::vector<float> x_rot(static_cast<size_t>(K));
  std::vector<int8_t> x_i8(static_cast<size_t>(K));
  float x_scale = 0.f;
  int32_t x_sum = 0;
  g4x::cpu::rot_in_a8(x.data(), sign_in, K, rot_in, x_rot.data(), x_i8.data(), &x_scale, &x_sum);

  // Scalar A8 reference
  std::vector<int32_t> ref_acc(static_cast<size_t>(M));
  std::vector<float> ref_y_rot_a8(static_cast<size_t>(M));
  g4x::packed_matvec_a8_ref(code, streams, s_row, unit, M, K, x_i8.data(), x_scale, x_sum, ref_acc.data(), ref_y_rot_a8.data());

  // CPU ASM exact FP32 + A8 pre-rot + full A8
  std::vector<float> cpu_y_f32(static_cast<size_t>(M));
  std::vector<float> cpu_y_a8(static_cast<size_t>(M));
  std::vector<int32_t> cpu_acc(static_cast<size_t>(M));
  std::vector<float> cpu_y_rot_a8(static_cast<size_t>(M));

  g4x::cpu::packed_gemv_mt(pool, code, streams, s_row, sign_in, out_signs, unit, rot_in, rot_out, M, K, x.data(), cpu_y_f32.data(), true);
  g4x::cpu::packed_gemv_mt(pool, code, streams, s_row, sign_in, out_signs, unit, rot_in, rot_out, M, K, x.data(), cpu_y_a8.data(), false);
  g4x::cpu::packed_gemv_a8_pre_rot_mt(pool, code, streams, s_row, unit, M, K, x_i8.data(), x_scale, x_sum, cpu_acc.data(), cpu_y_rot_a8.data());

  int cpu_max_acc_diff = 0;
  for (int r = 0; r < M; ++r) {
    cpu_max_acc_diff = std::max(cpu_max_acc_diff, std::abs(cpu_acc[r] - ref_acc[r]));
  }

  // GPU PTX exact FP32 + A8
  const size_t stream_bytes = static_cast<size_t>(M / 16) * (K / 16) * cs->W * sizeof(uint32_t);
  const size_t sig_in_bytes = static_cast<size_t>((K + 31) / 32) * sizeof(uint32_t);
  const size_t sig_out_bytes = static_cast<size_t>((M + 31) / 32) * sizeof(uint32_t);

  uint32_t *d_streams = nullptr, *d_sig_in = nullptr, *d_sig_out = nullptr;
  uint16_t* d_s_row = nullptr;
  float *d_x = nullptr, *d_x_rot = nullptr, *d_y_rot = nullptr, *d_y = nullptr, *d_x_sc = nullptr;
  int8_t* d_x_i8 = nullptr;
  int32_t *d_x_sum = nullptr, *d_acc = nullptr;

  cuda_check(cudaMalloc(&d_streams, stream_bytes), "malloc streams");
  cuda_check(cudaMalloc(&d_s_row, M * sizeof(uint16_t)), "malloc s_row");
  cuda_check(cudaMalloc(&d_sig_in, sig_in_bytes), "malloc sig_in");
  cuda_check(cudaMalloc(&d_sig_out, sig_out_bytes), "malloc sig_out");
  cuda_check(cudaMalloc(&d_x, K * sizeof(float)), "malloc x");
  cuda_check(cudaMalloc(&d_x_rot, K * sizeof(float)), "malloc x_rot");
  cuda_check(cudaMalloc(&d_x_i8, K * sizeof(int8_t)), "malloc x_i8");
  cuda_check(cudaMalloc(&d_x_sc, sizeof(float)), "malloc x_sc");
  cuda_check(cudaMalloc(&d_x_sum, sizeof(int32_t)), "malloc x_sum");
  cuda_check(cudaMalloc(&d_y_rot, M * sizeof(float)), "malloc y_rot");
  cuda_check(cudaMalloc(&d_y, M * sizeof(float)), "malloc y");
  cuda_check(cudaMalloc(&d_acc, M * sizeof(int32_t)), "malloc acc");

  cuda_check(cudaMemcpy(d_streams, streams, stream_bytes, cudaMemcpyHostToDevice), "H2D streams");
  cuda_check(cudaMemcpy(d_s_row, s_row, M * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D s_row");
  if (sign_in) cuda_check(cudaMemcpy(d_sig_in, sign_in, sig_in_bytes, cudaMemcpyHostToDevice), "H2D sig_in");
  if (out_signs) cuda_check(cudaMemcpy(d_sig_out, out_signs, sig_out_bytes, cudaMemcpyHostToDevice), "H2D sig_out");
  cuda_check(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
  cuda_check(cudaMemcpy(d_x_i8, x_i8.data(), K * sizeof(int8_t), cudaMemcpyHostToDevice), "H2D x_i8");
  cuda_check(cudaMemcpy(d_x_sc, &x_scale, sizeof(float), cudaMemcpyHostToDevice), "H2D x_sc");
  cuda_check(cudaMemcpy(d_x_sum, &x_sum, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D x_sum");

  std::vector<float> gpu_y_f32(static_cast<size_t>(M));
  std::vector<float> gpu_y_a8(static_cast<size_t>(M));
  std::vector<int32_t> gpu_acc(static_cast<size_t>(M));

  // GPU exact FP32 (rot_in -> gemv_f32 -> inv_rot_out)
  g4x::gpu::launch_rot_in_f32(d_x, sign_in ? d_sig_in : nullptr, 1, K, rot_in, d_x_rot, nullptr);
  g4x::gpu::launch_packed_gemv_f32(code, d_streams, d_s_row, unit, M, K, d_x_rot, d_y_rot, nullptr);
  g4x::gpu::launch_inv_rot_out(d_y_rot, out_signs ? d_sig_out : nullptr, 1, M, rot_out, d_y, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync gpu f32");
  cuda_check(cudaMemcpy(gpu_y_f32.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost), "D2H gpu_y_f32");

  // GPU A8 pre-rotated (for exact acc diff == 0) + inv_rot_out
  g4x::gpu::launch_packed_gemv_a8(code, d_streams, d_s_row, unit, M, K, d_x_i8, d_x_sc, d_x_sum, d_y_rot, nullptr, d_acc);
  g4x::gpu::launch_inv_rot_out(d_y_rot, out_signs ? d_sig_out : nullptr, 1, M, rot_out, d_y, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync gpu a8");
  cuda_check(cudaMemcpy(gpu_acc.data(), d_acc, M * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H gpu_acc");
  cuda_check(cudaMemcpy(gpu_y_a8.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost), "D2H gpu_y_a8");

  cudaFree(d_streams);
  cudaFree(d_s_row);
  cudaFree(d_sig_in);
  cudaFree(d_sig_out);
  cudaFree(d_x);
  cudaFree(d_x_rot);
  cudaFree(d_x_i8);
  cudaFree(d_x_sc);
  cudaFree(d_x_sum);
  cudaFree(d_y_rot);
  cudaFree(d_y);
  cudaFree(d_acc);

  int gpu_max_acc_diff = 0;
  for (int r = 0; r < M; ++r) {
    gpu_max_acc_diff = std::max(gpu_max_acc_diff, std::abs(gpu_acc[r] - ref_acc[r]));
  }

  const double cpu_f32_err = max_abs_err(ref_y.data(), cpu_y_f32.data(), M);
  const double gpu_f32_err = max_abs_err(ref_y.data(), gpu_y_f32.data(), M);
  const double cpu_f32_rel = max_rel_err(ref_y.data(), cpu_y_f32.data(), M);
  const double gpu_f32_rel = max_rel_err(ref_y.data(), gpu_y_f32.data(), M);
  const double cpu_f32_cos = cosine_sim(ref_y.data(), cpu_y_f32.data(), M);
  const double gpu_f32_cos = cosine_sim(ref_y.data(), gpu_y_f32.data(), M);
  const double cpu_a8_cos = cosine_sim(ref_y.data(), cpu_y_a8.data(), M);
  const double gpu_a8_cos = cosine_sim(ref_y.data(), gpu_y_a8.data(), M);

  const bool ok =
      (cpu_max_acc_diff == 0) &&
      (gpu_max_acc_diff == 0) &&
      (cpu_f32_err < 1e-3 || cpu_f32_rel < 1e-4) &&
      (gpu_f32_err < 1e-3 || gpu_f32_rel < 1e-4) &&
      (cpu_f32_cos > 0.999999) &&
      (gpu_f32_cos > 0.999999) &&
      (cpu_a8_cos > 0.9995) &&
      (gpu_a8_cos > 0.9995);

  std::printf(
      "[%s] %-32s %-2s [%4d,%4d] r(%d,%d) | acc_diff(cpu/gpu)=(%d/%d) | "
      "f32_abs(cpu/gpu)=(%.2e/%.2e) cos=(%.7f/%.7f) | a8_cos=(%.6f/%.6f)\n",
      ok ? "PASS" : "FAIL", label, cs->name, M, K, rot_in, rot_out,
      cpu_max_acc_diff, gpu_max_acc_diff,
      cpu_f32_err, gpu_f32_err, cpu_f32_cos, gpu_f32_cos, cpu_a8_cos, gpu_a8_cos);
  return ok;
}

bool test_plain8_case(const char* label, int M, int K, int rot_in, int rot_out,
                      const uint8_t* u8_w, const uint16_t* s_row,
                      const uint32_t* sign_in, const uint32_t* out_signs,
                      std::mt19937& rng) {
  std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) x[static_cast<size_t>(i)] = xdist(rng);

  std::vector<double> ref_y(static_cast<size_t>(M));
  g4x::plain8_matvec_f64_ref(u8_w, s_row, sign_in, out_signs, rot_in, rot_out, M, K, x.data(), ref_y.data());

  std::vector<float> x_rot(static_cast<size_t>(K));
  std::vector<int8_t> x_i8(static_cast<size_t>(K));
  float x_scale = 0.f;
  int32_t x_sum = 0;
  g4x::cpu::rot_in_a8(x.data(), sign_in, K, rot_in, x_rot.data(), x_i8.data(), &x_scale, &x_sum);

  std::vector<int32_t> ref_acc(static_cast<size_t>(M));
  g4x::plain8_matvec_a8_ref(u8_w, s_row, M, K, x_i8.data(), x_scale, x_sum, ref_acc.data(), nullptr);

  const size_t w_bytes = static_cast<size_t>(M) * K;
  const size_t sig_in_bytes = static_cast<size_t>((K + 31) / 32) * sizeof(uint32_t);
  const size_t sig_out_bytes = static_cast<size_t>((M + 31) / 32) * sizeof(uint32_t);

  uint8_t* d_u8 = nullptr;
  uint16_t* d_s_row = nullptr;
  uint32_t *d_sig_in = nullptr, *d_sig_out = nullptr;
  float *d_x = nullptr, *d_x_rot = nullptr, *d_y_rot = nullptr, *d_y = nullptr, *d_x_sc = nullptr;
  int8_t* d_x_i8 = nullptr;
  int32_t *d_x_sum = nullptr, *d_acc = nullptr;

  cuda_check(cudaMalloc(&d_u8, w_bytes), "malloc u8");
  cuda_check(cudaMalloc(&d_s_row, M * sizeof(uint16_t)), "malloc s_row");
  cuda_check(cudaMalloc(&d_sig_in, sig_in_bytes), "malloc sig_in");
  cuda_check(cudaMalloc(&d_sig_out, sig_out_bytes), "malloc sig_out");
  cuda_check(cudaMalloc(&d_x, K * sizeof(float)), "malloc x");
  cuda_check(cudaMalloc(&d_x_rot, K * sizeof(float)), "malloc x_rot");
  cuda_check(cudaMalloc(&d_x_i8, K * sizeof(int8_t)), "malloc x_i8");
  cuda_check(cudaMalloc(&d_x_sc, sizeof(float)), "malloc x_sc");
  cuda_check(cudaMalloc(&d_x_sum, sizeof(int32_t)), "malloc x_sum");
  cuda_check(cudaMalloc(&d_y_rot, M * sizeof(float)), "malloc y_rot");
  cuda_check(cudaMalloc(&d_y, M * sizeof(float)), "malloc y");
  cuda_check(cudaMalloc(&d_acc, M * sizeof(int32_t)), "malloc acc");

  cuda_check(cudaMemcpy(d_u8, u8_w, w_bytes, cudaMemcpyHostToDevice), "H2D u8");
  cuda_check(cudaMemcpy(d_s_row, s_row, M * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D s_row");
  if (sign_in) cuda_check(cudaMemcpy(d_sig_in, sign_in, sig_in_bytes, cudaMemcpyHostToDevice), "H2D sig_in");
  if (out_signs) cuda_check(cudaMemcpy(d_sig_out, out_signs, sig_out_bytes, cudaMemcpyHostToDevice), "H2D sig_out");
  cuda_check(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
  cuda_check(cudaMemcpy(d_x_i8, x_i8.data(), K * sizeof(int8_t), cudaMemcpyHostToDevice), "H2D x_i8");
  cuda_check(cudaMemcpy(d_x_sc, &x_scale, sizeof(float), cudaMemcpyHostToDevice), "H2D x_sc");
  cuda_check(cudaMemcpy(d_x_sum, &x_sum, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D x_sum");

  std::vector<float> gpu_y_f32(static_cast<size_t>(M));
  std::vector<float> gpu_y_a8(static_cast<size_t>(M));
  std::vector<int32_t> gpu_acc(static_cast<size_t>(M));

  g4x::gpu::launch_rot_in_f32(d_x, sign_in ? d_sig_in : nullptr, 1, K, rot_in, d_x_rot, nullptr);
  g4x::gpu::launch_plain8_gemv_f32(d_u8, d_s_row, M, K, d_x_rot, d_y_rot, nullptr);
  g4x::gpu::launch_inv_rot_out(d_y_rot, out_signs ? d_sig_out : nullptr, 1, M, rot_out, d_y, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync plain8 f32");
  cuda_check(cudaMemcpy(gpu_y_f32.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost), "D2H plain8 f32");

  g4x::gpu::launch_plain8_gemv_a8(d_u8, d_s_row, M, K, d_x_i8, d_x_sc, d_x_sum, d_y_rot, nullptr, d_acc);
  g4x::gpu::launch_inv_rot_out(d_y_rot, out_signs ? d_sig_out : nullptr, 1, M, rot_out, d_y, nullptr);
  cuda_check(cudaDeviceSynchronize(), "sync plain8 a8");
  cuda_check(cudaMemcpy(gpu_acc.data(), d_acc, M * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H plain8 acc");
  cuda_check(cudaMemcpy(gpu_y_a8.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost), "D2H plain8 a8");

  cudaFree(d_u8);
  cudaFree(d_s_row);
  cudaFree(d_sig_in);
  cudaFree(d_sig_out);
  cudaFree(d_x);
  cudaFree(d_x_rot);
  cudaFree(d_x_i8);
  cudaFree(d_x_sc);
  cudaFree(d_x_sum);
  cudaFree(d_y_rot);
  cudaFree(d_y);
  cudaFree(d_acc);

  int acc_diff = 0;
  for (int r = 0; r < M; ++r) acc_diff = std::max(acc_diff, std::abs(gpu_acc[r] - ref_acc[r]));
  const double f32_err = max_abs_err(ref_y.data(), gpu_y_f32.data(), M);
  const double f32_rel = max_rel_err(ref_y.data(), gpu_y_f32.data(), M);
  const double f32_cos = cosine_sim(ref_y.data(), gpu_y_f32.data(), M);
  const double a8_cos = cosine_sim(ref_y.data(), gpu_y_a8.data(), M);

  const bool ok = (acc_diff == 0) && (f32_err < 1e-3 || f32_rel < 1e-4) && (f32_cos > 0.999999) && (a8_cos > 0.9995);
  std::printf("[%s] %-32s p8 [%4d,%4d] r(%d,%d) | acc_diff(gpu)=%d | f32_abs=%.2e cos=%.7f | a8_cos=%.6f\n",
              ok ? "PASS" : "FAIL", label, M, K, rot_in, rot_out, acc_diff, f32_err, f32_cos, a8_cos);
  return ok;
}

bool test_synthetic_packed(g4x::cpu::SpinPool& pool, const char* label, g4x::CodeType code,
                           int M, int K, int rot_in, int rot_out, std::mt19937& rng) {
  const g4x::CodeSpec* cs = g4x::code_spec(code);
  const size_t n_words = static_cast<size_t>(M / 16) * (K / 16) * cs->W;
  std::vector<uint32_t> streams(n_words);
  for (auto& w : streams) w = rng();
  std::vector<uint16_t> s_row(static_cast<size_t>(M));
  std::uniform_real_distribution<float> sdist(0.005f, 0.05f);
  for (auto& s : s_row) s = f32_to_f16_bits(sdist(rng));
  std::vector<uint32_t> sign_in(static_cast<size_t>((K + 31) / 32));
  for (auto& s : sign_in) s = rng();
  std::vector<uint32_t> out_signs(static_cast<size_t>((M + 31) / 32));
  for (auto& s : out_signs) s = rng();
  return test_packed_case(pool, label, code, M, K, rot_in, rot_out, 0.08f,
                          streams.data(), s_row.data(),
                          rot_in > 1 ? sign_in.data() : nullptr,
                          rot_out > 1 ? out_signs.data() : nullptr,
                          rng);
}

bool test_synthetic_plain8(const char* label, int M, int K, int rot_in, int rot_out, std::mt19937& rng) {
  std::vector<uint8_t> u8_w(static_cast<size_t>(M) * K);
  for (auto& b : u8_w) b = static_cast<uint8_t>(rng() & 0xFFu);
  std::vector<uint16_t> s_row(static_cast<size_t>(M));
  std::uniform_real_distribution<float> sdist(0.001f, 0.02f);
  for (auto& s : s_row) s = f32_to_f16_bits(sdist(rng));
  std::vector<uint32_t> sign_in(static_cast<size_t>((K + 31) / 32));
  for (auto& s : sign_in) s = rng();
  std::vector<uint32_t> out_signs(static_cast<size_t>((M + 31) / 32));
  for (auto& s : out_signs) s = rng();
  return test_plain8_case(label, M, K, rot_in, rot_out,
                          u8_w.data(), s_row.data(),
                          rot_in > 1 ? sign_in.data() : nullptr,
                          rot_out > 1 ? out_signs.data() : nullptr,
                          rng);
}

}  // namespace

int main(int argc, char** argv) {
  bool all_ok = true;
  std::mt19937 rng(42);
  g4x::cpu::SpinPool pool(g4x::spec::kCpuPhysCores);

  std::printf("=== g4x FITQ 1.0 Conformance Suite ===\n");

  if (argc >= 2) {
    const char* path = argv[1];
    g4x::FitqFile ff;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ff.open(path, &err)) {
      std::fprintf(stderr, "Failed to open %s: %s\n", path, err.c_str());
      return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[INFO] Opened %s (%zu records, header=%llu B, %.2f ms)\n",
                path, ff.num_tensors(), static_cast<unsigned long long>(ff.header_bytes()), ms);

    const char* packed_names[] = {
        "model.language_model.layers.0.experts.0.gate_up",
        "model.language_model.layers.0.experts.0.down",
        "model.language_model.layers.5.experts.0.gate_up",
        "model.language_model.layers.5.experts.0.down",
    };
    for (const char* name : packed_names) {
      const auto* rec = ff.find(name);
      if (!rec) {
        std::printf("[FAIL] Missing tensor %s\n", name);
        all_ok = false;
        continue;
      }
      const auto* sig_in = rec->sign_in_name.empty() ? nullptr : ff.find(rec->sign_in_name);
      const uint32_t* sig_in_ptr = sig_in ? reinterpret_cast<const uint32_t*>(ff.part_ptr(sig_in->bits)) : nullptr;
      const uint32_t* sig_out_ptr = rec->has_out_signs ? reinterpret_cast<const uint32_t*>(ff.part_ptr(rec->out_signs)) : nullptr;
      all_ok &= test_packed_case(
          pool, name + 21, rec->code,
          static_cast<int>(rec->shape[0]), static_cast<int>(rec->shape[1]),
          rec->rot_in, rec->rot_out, rec->unit,
          reinterpret_cast<const uint32_t*>(ff.part_ptr(rec->streams)),
          reinterpret_cast<const uint16_t*>(ff.part_ptr(rec->s_row)),
          sig_in_ptr, sig_out_ptr, rng);
    }

    // Auto-discover and verify at least one packed tensor for every CodeType present (t3/t3p5/t4/t5/t6)
    const g4x::CodeType all_codes[] = {
        g4x::CodeType::T3, g4x::CodeType::T3P5, g4x::CodeType::T4, g4x::CodeType::T5, g4x::CodeType::T6};
    for (g4x::CodeType ct : all_codes) {
      for (const auto& rec : ff.records()) {
        if (rec.kind != g4x::StorageKind::Packed || rec.code != ct) continue;
        const auto* sig_in = rec.sign_in_name.empty() ? nullptr : ff.find(rec.sign_in_name);
        const uint32_t* sig_in_ptr = sig_in ? reinterpret_cast<const uint32_t*>(ff.part_ptr(sig_in->bits)) : nullptr;
        const uint32_t* sig_out_ptr = rec.has_out_signs ? reinterpret_cast<const uint32_t*>(ff.part_ptr(rec.out_signs)) : nullptr;
        const char* short_name = (rec.name.size() > 21 && rec.name.compare(0, 21, "model.language_model.") == 0)
                                     ? (rec.name.c_str() + 21)
                                     : rec.name.c_str();
        all_ok &= test_packed_case(
            pool, short_name, rec.code,
            static_cast<int>(rec.shape[0]), static_cast<int>(rec.shape[1]),
            rec.rot_in, rec.rot_out, rec.unit,
            reinterpret_cast<const uint32_t*>(ff.part_ptr(rec.streams)),
            reinterpret_cast<const uint16_t*>(ff.part_ptr(rec.s_row)),
            sig_in_ptr, sig_out_ptr, rng);
        break;
      }
    }

    const char* p8_names[] = {
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.5.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
    };
    for (const char* name : p8_names) {
      const auto* rec = ff.find(name);
      if (!rec) {
        std::printf("[FAIL] Missing tensor %s\n", name);
        all_ok = false;
        continue;
      }
      const auto* sig_in = rec->sign_in_name.empty() ? nullptr : ff.find(rec->sign_in_name);
      const uint32_t* sig_in_ptr = sig_in ? reinterpret_cast<const uint32_t*>(ff.part_ptr(sig_in->bits)) : nullptr;
      const uint32_t* sig_out_ptr = rec->has_out_signs ? reinterpret_cast<const uint32_t*>(ff.part_ptr(rec->out_signs)) : nullptr;
      all_ok &= test_plain8_case(
          name + 21, static_cast<int>(rec->shape[0]), static_cast<int>(rec->shape[1]),
          rec->rot_in, rec->rot_out,
          ff.part_ptr(rec->u8),
          reinterpret_cast<const uint16_t*>(ff.part_ptr(rec->s_row)),
          sig_in_ptr, sig_out_ptr, rng);
    }

    // Also test a 1024-row slice of lm_head (rot_out=1) & embed_tokens row lookup
    if (const auto* lm = ff.find("lm_head.weight")) {
      const auto* sig_in = lm->sign_in_name.empty() ? nullptr : ff.find(lm->sign_in_name);
      const uint32_t* sig_in_ptr = sig_in ? reinterpret_cast<const uint32_t*>(ff.part_ptr(sig_in->bits)) : nullptr;
      all_ok &= test_plain8_case("lm_head[0:1024]", 1024, static_cast<int>(lm->shape[1]),
                                 lm->rot_in, lm->rot_out,
                                 ff.part_ptr(lm->u8),
                                 reinterpret_cast<const uint16_t*>(ff.part_ptr(lm->s_row)),
                                 sig_in_ptr, nullptr, rng);
    }
    if (const auto* emb = ff.find("model.language_model.embed_tokens.weight")) {
      const int d = static_cast<int>(emb->shape[1]);
      std::vector<float> row(static_cast<size_t>(d));
      g4x::int8row_lookup_f32_ref(ff.part_ptr(emb->u8), reinterpret_cast<const uint16_t*>(ff.part_ptr(emb->scale)), 2, d, row.data());
      double norm2 = 0.0;
      for (float v : row) norm2 += static_cast<double>(v) * v;
      const bool ok = std::isfinite(norm2) && norm2 > 0.0;
      std::printf("[%s] embed_tokens[2] lookup d=%d l2=%.5f\n", ok ? "PASS" : "FAIL", d, std::sqrt(norm2));
      all_ok &= ok;
    }
  } else {
    // Synthetic FWHT tests
    all_ok &= test_fwht_gpu_cpu(704, 64, rng);
    all_ok &= test_fwht_gpu_cpu(2816, 128, rng);
    all_ok &= test_fwht_gpu_cpu(2816, 256, rng);
    all_ok &= test_fwht_gpu_cpu(4096, 4096, rng);
    all_ok &= test_fwht_gpu_cpu(8192, 8192, rng);

    // Synthetic Gemma 4 packed shapes (t3, t3p5, t4, t5, t6)
    all_ok &= test_synthetic_packed(pool, "syn_exp_gate_up_t3",   g4x::CodeType::T3,   1408, 2816, 256, 64, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_down_t3p5",    g4x::CodeType::T3P5, 2816,  704,  64, 128, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_gate_up_t4",   g4x::CodeType::T4,   1408, 2816, 256, 64, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_down_t4",      g4x::CodeType::T4,   2816,  704,  64, 128, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_gate_up_t5",   g4x::CodeType::T5,   1408, 2816, 256, 64, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_down_t5",      g4x::CodeType::T5,   2816,  704,  64, 128, rng);
    all_ok &= test_synthetic_packed(pool, "syn_exp_down_t6",      g4x::CodeType::T6,   2816,  704,  64, 128, rng);

    // Synthetic Gemma 4 plain8 shapes
    all_ok &= test_synthetic_plain8("syn_swa_q_proj",   4096, 2816,  256, 128, rng);
    all_ok &= test_synthetic_plain8("syn_swa_o_proj",   2816, 4096, 4096, 128, rng);
    all_ok &= test_synthetic_plain8("syn_glob_o_proj",  2816, 8192, 8192, 128, rng);
    all_ok &= test_synthetic_plain8("syn_mlp_down",     2816, 2112,   64, 128, rng);
    all_ok &= test_synthetic_plain8("syn_lm_head_1024", 1024, 2816,  256,   1, rng);
  }

  std::printf("=== RESULT: %s ===\n", all_ok ? "ALL PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
