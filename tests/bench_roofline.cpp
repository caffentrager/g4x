#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void bench_gpu_packed(const char* name, g4x::CodeType code, int M, int K, int pool_bytes_target) {
  const g4x::CodeSpec* cs = g4x::code_spec(code);
  const size_t mat_words = static_cast<size_t>(M / 16) * (K / 16) * cs->W;
  const size_t mat_bytes = mat_words * sizeof(uint32_t);
  const size_t srow_bytes = static_cast<size_t>(M) * sizeof(uint16_t);
  const size_t per_mat_bytes = mat_bytes + srow_bytes;
  const int n_mats = std::max(4, static_cast<int>((pool_bytes_target + per_mat_bytes - 1) / per_mat_bytes));

  std::mt19937 rng(123);
  std::vector<uint32_t> h_streams(mat_words * n_mats);
  for (size_t i = 0; i < h_streams.size(); i += 7) h_streams[i] = rng();
  std::vector<uint16_t> h_srow(static_cast<size_t>(M) * n_mats, f32_to_f16_bits(0.01f));
  std::vector<int8_t> h_x_i8(static_cast<size_t>(K), 17);
  std::vector<float> h_x_f32(static_cast<size_t>(K), 0.125f);
  float h_sc = 0.01f;
  int32_t h_sum = K * 17;

  uint32_t* d_streams = nullptr;
  uint16_t* d_srow = nullptr;
  int8_t* d_x_i8 = nullptr;
  float *d_x_f32 = nullptr, *d_sc = nullptr, *d_y = nullptr;
  int32_t* d_sum = nullptr;

  cuda_check(cudaMalloc(&d_streams, h_streams.size() * sizeof(uint32_t)), "malloc streams");
  cuda_check(cudaMalloc(&d_srow, h_srow.size() * sizeof(uint16_t)), "malloc srow");
  cuda_check(cudaMalloc(&d_x_i8, K * sizeof(int8_t)), "malloc x_i8");
  cuda_check(cudaMalloc(&d_x_f32, K * sizeof(float)), "malloc x_f32");
  cuda_check(cudaMalloc(&d_sc, sizeof(float)), "malloc sc");
  cuda_check(cudaMalloc(&d_sum, sizeof(int32_t)), "malloc sum");
  cuda_check(cudaMalloc(&d_y, M * sizeof(float)), "malloc y");

  cuda_check(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D streams");
  cuda_check(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D srow");
  cuda_check(cudaMemcpy(d_x_i8, h_x_i8.data(), K * sizeof(int8_t), cudaMemcpyHostToDevice), "H2D x_i8");
  cuda_check(cudaMemcpy(d_x_f32, h_x_f32.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x_f32");
  cuda_check(cudaMemcpy(d_sc, &h_sc, sizeof(float), cudaMemcpyHostToDevice), "H2D sc");
  cuda_check(cudaMemcpy(d_sum, &h_sum, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D sum");

  cudaEvent_t e0, e1;
  cuda_check(cudaEventCreate(&e0), "ev0");
  cuda_check(cudaEventCreate(&e1), "ev1");

  const int iters = 3;
  // Warmup
  for (int i = 0; i < n_mats; ++i) {
    g4x::gpu::launch_packed_gemv_a8(code, d_streams + i * mat_words, d_srow + i * M, 0.05f, M, K,
                                    d_x_i8, d_sc, d_sum, d_y, nullptr);
  }
  cuda_check(cudaDeviceSynchronize(), "warmup a8");

  cuda_check(cudaEventRecord(e0), "rec0 a8");
  for (int it = 0; it < iters; ++it) {
    for (int i = 0; i < n_mats; ++i) {
      g4x::gpu::launch_packed_gemv_a8(code, d_streams + i * mat_words, d_srow + i * M, 0.05f, M, K,
                                      d_x_i8, d_sc, d_sum, d_y, nullptr);
    }
  }
  cuda_check(cudaEventRecord(e1), "rec1 a8");
  cuda_check(cudaEventSynchronize(e1), "sync a8");
  float ms_a8 = 0.f;
  cuda_check(cudaEventElapsedTime(&ms_a8, e0, e1), "elapsed a8");
  const double total_gb = static_cast<double>(per_mat_bytes) * n_mats * iters / 1e9;
  const double gbs_a8 = total_gb / (ms_a8 * 1e-3);
  const double us_a8 = (ms_a8 * 1000.0) / (n_mats * iters);

  // FP32 exact
  for (int i = 0; i < n_mats; ++i) {
    g4x::gpu::launch_packed_gemv_f32(code, d_streams + i * mat_words, d_srow + i * M, 0.05f, M, K,
                                     d_x_f32, d_y, nullptr);
  }
  cuda_check(cudaDeviceSynchronize(), "warmup f32");

  cuda_check(cudaEventRecord(e0), "rec0 f32");
  for (int it = 0; it < iters; ++it) {
    for (int i = 0; i < n_mats; ++i) {
      g4x::gpu::launch_packed_gemv_f32(code, d_streams + i * mat_words, d_srow + i * M, 0.05f, M, K,
                                       d_x_f32, d_y, nullptr);
    }
  }
  cuda_check(cudaEventRecord(e1), "rec1 f32");
  cuda_check(cudaEventSynchronize(e1), "sync f32");
  float ms_f32 = 0.f;
  cuda_check(cudaEventElapsedTime(&ms_f32, e0, e1), "elapsed f32");
  const double gbs_f32 = total_gb / (ms_f32 * 1e-3);
  const double us_f32 = (ms_f32 * 1000.0) / (n_mats * iters);

  std::printf("[GPU] %-22s %s [%4d,%4d] pool=%.1f MiB | A8: %6.1f GB/s (%5.1f us) | F32: %6.1f GB/s (%5.1f us)\n",
              name, cs->name, M, K, (double)per_mat_bytes * n_mats / (1024.0 * 1024.0),
              gbs_a8, us_a8, gbs_f32, us_f32);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_streams);
  cudaFree(d_srow);
  cudaFree(d_x_i8);
  cudaFree(d_x_f32);
  cudaFree(d_sc);
  cudaFree(d_sum);
  cudaFree(d_y);
}

void bench_gpu_plain8(const char* name, int M, int K, int pool_bytes_target) {
  const size_t w_bytes = static_cast<size_t>(M) * K;
  const size_t srow_bytes = static_cast<size_t>(M) * sizeof(uint16_t);
  const size_t per_mat_bytes = w_bytes + srow_bytes;
  const int n_mats = std::max(1, static_cast<int>((pool_bytes_target + per_mat_bytes - 1) / per_mat_bytes));

  std::vector<uint8_t> h_u8(w_bytes * n_mats, 0x5Au);
  std::vector<uint16_t> h_srow(static_cast<size_t>(M) * n_mats, f32_to_f16_bits(0.01f));
  std::vector<int8_t> h_x_i8(static_cast<size_t>(K), 17);
  std::vector<float> h_x_f32(static_cast<size_t>(K), 0.125f);
  float h_sc = 0.01f;
  int32_t h_sum = K * 17;

  uint8_t* d_u8 = nullptr;
  uint16_t* d_srow = nullptr;
  int8_t* d_x_i8 = nullptr;
  float *d_x_f32 = nullptr, *d_sc = nullptr, *d_y = nullptr;
  int32_t* d_sum = nullptr;

  cuda_check(cudaMalloc(&d_u8, h_u8.size()), "malloc u8");
  cuda_check(cudaMalloc(&d_srow, h_srow.size() * sizeof(uint16_t)), "malloc srow");
  cuda_check(cudaMalloc(&d_x_i8, K * sizeof(int8_t)), "malloc x_i8");
  cuda_check(cudaMalloc(&d_x_f32, K * sizeof(float)), "malloc x_f32");
  cuda_check(cudaMalloc(&d_sc, sizeof(float)), "malloc sc");
  cuda_check(cudaMalloc(&d_sum, sizeof(int32_t)), "malloc sum");
  cuda_check(cudaMalloc(&d_y, M * sizeof(float)), "malloc y");

  cuda_check(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice), "H2D u8");
  cuda_check(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D srow");
  cuda_check(cudaMemcpy(d_x_i8, h_x_i8.data(), K * sizeof(int8_t), cudaMemcpyHostToDevice), "H2D x_i8");
  cuda_check(cudaMemcpy(d_x_f32, h_x_f32.data(), K * sizeof(float), cudaMemcpyHostToDevice), "H2D x_f32");
  cuda_check(cudaMemcpy(d_sc, &h_sc, sizeof(float), cudaMemcpyHostToDevice), "H2D sc");
  cuda_check(cudaMemcpy(d_sum, &h_sum, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D sum");

  cudaEvent_t e0, e1;
  cuda_check(cudaEventCreate(&e0), "ev0");
  cuda_check(cudaEventCreate(&e1), "ev1");

  const int iters = (w_bytes > (256ULL << 20)) ? 2 : 4;
  for (int i = 0; i < n_mats; ++i) {
    g4x::gpu::launch_plain8_gemv_a8(d_u8 + i * w_bytes, d_srow + i * M, M, K, d_x_i8, d_sc, d_sum, d_y, nullptr);
  }
  cuda_check(cudaDeviceSynchronize(), "warmup p8");

  cuda_check(cudaEventRecord(e0), "rec0 p8");
  for (int it = 0; it < iters; ++it) {
    for (int i = 0; i < n_mats; ++i) {
      g4x::gpu::launch_plain8_gemv_a8(d_u8 + i * w_bytes, d_srow + i * M, M, K, d_x_i8, d_sc, d_sum, d_y, nullptr);
    }
  }
  cuda_check(cudaEventRecord(e1), "rec1 p8");
  cuda_check(cudaEventSynchronize(e1), "sync p8");
  float ms_a8 = 0.f;
  cuda_check(cudaEventElapsedTime(&ms_a8, e0, e1), "elapsed p8");
  const double total_gb = static_cast<double>(per_mat_bytes) * n_mats * iters / 1e9;
  const double gbs_a8 = total_gb / (ms_a8 * 1e-3);
  const double us_a8 = (ms_a8 * 1000.0) / (n_mats * iters);

  std::printf("[GPU] %-22s p8 [%6d,%4d] pool=%.1f MiB | A8: %6.1f GB/s (%6.1f us)\n",
              name, M, K, (double)per_mat_bytes * n_mats / (1024.0 * 1024.0), gbs_a8, us_a8);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_u8);
  cudaFree(d_srow);
  cudaFree(d_x_i8);
  cudaFree(d_x_f32);
  cudaFree(d_sc);
  cudaFree(d_sum);
  cudaFree(d_y);
}

void bench_cpu_packed(g4x::cpu::SpinPool& pool, const char* name, g4x::CodeType code,
                      int M, int K, int pool_bytes_target) {
  const g4x::CodeSpec* cs = g4x::code_spec(code);
  const size_t mat_words = static_cast<size_t>(M / 16) * (K / 16) * cs->W;
  const size_t mat_bytes = mat_words * sizeof(uint32_t);
  const size_t srow_bytes = static_cast<size_t>(M) * sizeof(uint16_t);
  const size_t per_mat_bytes = mat_bytes + srow_bytes;
  const int n_mats = std::max(8, static_cast<int>((pool_bytes_target + per_mat_bytes - 1) / per_mat_bytes));

  std::mt19937 rng(456);
  std::vector<uint32_t> h_streams(mat_words * n_mats);
  for (size_t i = 0; i < h_streams.size(); i += 7) h_streams[i] = rng();
  std::vector<uint16_t> h_srow(static_cast<size_t>(M) * n_mats, f32_to_f16_bits(0.01f));
  std::vector<int8_t> h_x_i8(static_cast<size_t>(K), 17);
  std::vector<float> h_x_f32(static_cast<size_t>(K), 0.125f);
  std::vector<float> h_y(static_cast<size_t>(M));
  float x_sc = 0.01f;
  int32_t x_sum = K * 17;

  // Warmup
  for (int i = 0; i < std::min(4, n_mats); ++i) {
    g4x::cpu::packed_gemv_a8_pre_rot_mt(pool, code, h_streams.data() + i * mat_words, h_srow.data() + i * M,
                                        0.05f, M, K, h_x_i8.data(), x_sc, x_sum, nullptr, h_y.data());
  }

  const int iters = 3;
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < iters; ++it) {
    for (int i = 0; i < n_mats; ++i) {
      g4x::cpu::packed_gemv_a8_pre_rot_mt(pool, code, h_streams.data() + i * mat_words, h_srow.data() + i * M,
                                          0.05f, M, K, h_x_i8.data(), x_sc, x_sum, nullptr, h_y.data());
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double sec_a8 = std::chrono::duration<double>(t1 - t0).count();
  const double total_gb = static_cast<double>(per_mat_bytes) * n_mats * iters / 1e9;
  const double gbs_a8 = total_gb / sec_a8;
  const double us_a8 = (sec_a8 * 1e6) / (n_mats * iters);

  const auto f0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n_mats; ++i) {
    g4x::cpu::packed_gemv_f32_pre_rot_mt(pool, code, h_streams.data() + i * mat_words, h_srow.data() + i * M,
                                         0.05f, M, K, h_x_f32.data(), h_y.data());
  }
  const auto f1 = std::chrono::steady_clock::now();
  const double sec_f32 = std::chrono::duration<double>(f1 - f0).count();
  const double gbs_f32 = (static_cast<double>(per_mat_bytes) * n_mats / 1e9) / sec_f32;
  const double us_f32 = (sec_f32 * 1e6) / n_mats;

  std::printf("[CPU] %-22s %s [%4d,%4d] pool=%.1f MiB | A8: %5.2f GB/s (%6.1f us) | F32: %5.2f GB/s (%6.1f us)\n",
              name, cs->name, M, K, (double)per_mat_bytes * n_mats / (1024.0 * 1024.0),
              gbs_a8, us_a8, gbs_f32, us_f32);
}

}  // namespace

int main() {
  std::printf("=== g4x Cold-Cache Roofline Benchmark (RTX 3070 sm_86 + Ryzen 5 5600 6C Zen 3) ===\n");

  const int gpu_pool = 64 << 20;  // 64 MiB >> 4 MiB L2
  bench_gpu_packed("expert_gate_up", g4x::CodeType::T4, 1408, 2816, gpu_pool);
  bench_gpu_packed("expert_down",    g4x::CodeType::T4, 2816,  704, gpu_pool);
  bench_gpu_packed("expert_gate_up", g4x::CodeType::T5, 1408, 2816, gpu_pool);
  bench_gpu_packed("expert_down",    g4x::CodeType::T5, 2816,  704, gpu_pool);
  bench_gpu_plain8("swa_q_proj",       4096, 2816, gpu_pool);
  bench_gpu_plain8("glob_o_proj",      2816, 8192, gpu_pool);
  bench_gpu_plain8("lm_head",        262144, 2816, 705 << 20);

  g4x::cpu::SpinPool pool(g4x::spec::kCpuPhysCores);
  const int cpu_pool = 96 << 20;  // 96 MiB >> 32 MiB L3
  bench_cpu_packed(pool, "expert_gate_up_6c", g4x::CodeType::T4, 1408, 2816, cpu_pool);
  bench_cpu_packed(pool, "expert_down_6c",    g4x::CodeType::T4, 2816,  704, cpu_pool);
  bench_cpu_packed(pool, "expert_gate_up_6c", g4x::CodeType::T5, 1408, 2816, cpu_pool);
  bench_cpu_packed(pool, "expert_down_6c",    g4x::CodeType::T5, 2816,  704, cpu_pool);

  return 0;
}
