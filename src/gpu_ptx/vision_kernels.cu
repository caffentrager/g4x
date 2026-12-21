#include "gpu_ptx/vision_kernels.h"

#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>

namespace g4x::vision::gpu {
namespace {

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_sum_v(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

// Tiled SMEM FP32 GEMM against int8row weights:
// Block tile: BM=32 (M output cols), BN=32 (N_rows), BK=32; 256 threads (16x16 -> 2x2 outputs/thread).
__global__ void vit_int8row_mm_kernel(const uint8_t* __restrict__ u8,
                                      const uint16_t* __restrict__ sc,
                                      int M, int K, int N_rows,
                                      const float* __restrict__ x,
                                      float* __restrict__ y) {
  __shared__ float sm_x[32][33];  // [r][k]
  __shared__ float sm_w[32][33];  // [m][k]

  const int tid = threadIdx.x;  // 0..255
  const int ty = tid >> 4;      // 0..15 -> rows 2*ty, 2*ty+1
  const int tx = tid & 15;      // 0..15 -> cols 2*tx, 2*tx+1
  const int r_blk = blockIdx.y * 32;
  const int m_blk = blockIdx.x * 32;

  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

  // Load row scales for the 32 output columns once
  __shared__ float sm_sc[32];
  if (tid < 32) {
    const int gm = m_blk + tid;
    sm_sc[tid] = (gm < M) ? __half2float(__ushort_as_half(__ldg(sc + gm))) : 0.0f;
  }
  __syncthreads();

  for (int kk = 0; kk < K; kk += 32) {
    // Load X[32, 32] (1024 floats / 256 threads = 4 floats/thread)
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int idx = tid + s * 256;
      const int lr = idx >> 5;
      const int lk = idx & 31;
      const int gr = r_blk + lr;
      const int gk = kk + lk;
      sm_x[lr][lk] = (gr < N_rows && gk < K) ? __ldg(x + static_cast<size_t>(gr) * K + gk) : 0.0f;
      const int gm = m_blk + lr;
      sm_w[lr][lk] = (gm < M && gk < K)
                         ? (static_cast<float>(__ldg(u8 + static_cast<size_t>(gm) * K + gk)) - 128.0f)
                         : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float x0 = sm_x[2 * ty][k];
      const float x1 = sm_x[2 * ty + 1][k];
      const float w0 = sm_w[2 * tx][k];
      const float w1 = sm_w[2 * tx + 1][k];
      acc00 = __fmaf_rn(x0, w0, acc00);
      acc01 = __fmaf_rn(x0, w1, acc01);
      acc10 = __fmaf_rn(x1, w0, acc10);
      acc11 = __fmaf_rn(x1, w1, acc11);
    }
    __syncthreads();
  }

  const int r0 = r_blk + 2 * ty;
  const int r1 = r0 + 1;
  const int m0 = m_blk + 2 * tx;
  const int m1 = m0 + 1;
  const float s0 = sm_sc[2 * tx];
  const float s1 = sm_sc[2 * tx + 1];
  if (r0 < N_rows) {
    if (m0 < M) y[static_cast<size_t>(r0) * M + m0] = acc00 * s0;
    if (m1 < M) y[static_cast<size_t>(r0) * M + m1] = acc01 * s1;
  }
  if (r1 < N_rows) {
    if (m0 < M) y[static_cast<size_t>(r1) * M + m0] = acc10 * s0;
    if (m1 < M) y[static_cast<size_t>(r1) * M + m1] = acc11 * s1;
  }
}

__global__ void vit_add_pos2d_kernel(float* __restrict__ x,
                                     const uint16_t* __restrict__ pos_tbl,
                                     int n_px, int n_py, int dim, int pos_size) {
  const int p = blockIdx.x;
  if (p >= n_px * n_py) return;
  const int py = p / n_px;
  const int px = p - py * n_px;
  const uint16_t* tx = pos_tbl + static_cast<size_t>(px) * dim;
  const uint16_t* ty = pos_tbl + static_cast<size_t>(pos_size + py) * dim;
  float* xr = x + static_cast<size_t>(p) * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    xr[d] += bf16_to_f32_d(__ldg(tx + d)) + bf16_to_f32_d(__ldg(ty + d));
  }
}

__global__ void vit_rms_norm_kernel(const float* __restrict__ x,
                                    const uint16_t* __restrict__ w,
                                    int width, float eps, float* __restrict__ out) {
  constexpr int kWarps = 8;
  __shared__ float sm[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* xr = x + static_cast<size_t>(blockIdx.x) * width;
  float* yr = out + static_cast<size_t>(blockIdx.x) * width;
  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = xr[i];
    ss += v * v;
  }
  ss = warp_sum_v(ss);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm[lane] : 0.0f;
    tot = warp_sum_v(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int i = tid; i < width; i += 256) {
    const float wt = w ? bf16_to_f32_d(__ldg(w + i)) : 1.0f;
    yr[i] = xr[i] * inv * wt;
  }
}

__global__ void vit_qkv_norm_rope2d_kernel(float* __restrict__ q,
                                           float* __restrict__ k,
                                           float* __restrict__ v,
                                           const uint16_t* __restrict__ qn,
                                           const uint16_t* __restrict__ kn,
                                           int n_px, int n_heads, int hd,
                                           float rope_theta, float eps) {
  // 1 block per patch p; 1 warp per head? n_heads=16 -> 16 warps = 512 threads, or loop heads with 8 warps!
  constexpr int kWarps = 8;
  const int p = blockIdx.x;
  const int py = p / n_px;
  const int px = p - py * n_px;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int half = hd >> 1;  // 36
  const int qtr = half >> 1; // 18

  for (int h = wid; h < n_heads; h += kWarps) {
    const size_t base = (static_cast<size_t>(p) * n_heads + h) * hd;
    float* qp = q + base;
    float* kp = k + base;
    float* vp = v + base;

    // 1. RMSNorm Q, K, V
    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
    for (int d = lane; d < hd; d += 32) {
      const float qv = qp[d], kv = kp[d], vv = vp[d];
      sq += qv * qv;
      sk += kv * kv;
      sv += vv * vv;
    }
    sq = warp_sum_v(sq);
    sk = warp_sum_v(sk);
    sv = warp_sum_v(sv);
    const float iq = rsqrtf(sq / static_cast<float>(hd) + eps);
    const float ik = rsqrtf(sk / static_cast<float>(hd) + eps);
    const float iv = rsqrtf(sv / static_cast<float>(hd) + eps);

    // Store normed V immediately
    for (int d = lane; d < hd; d += 32) {
      vp[d] = vp[d] * iv;
    }

    // 2. 2D Neox RoPE on Q and K (first half = px, second half = py)
    // Load & norm pairs (i, i+qtr) and (half+i, half+i+qtr) for i < qtr
    if (lane < qtr) {
      const float freq = powf(rope_theta, -2.0f * static_cast<float>(lane) / static_cast<float>(half));
      float sx, cx, sy, cy;
      __sincosf(static_cast<float>(px) * freq, &sx, &cx);
      __sincosf(static_cast<float>(py) * freq, &sy, &cy);

      // X half: [0..half)
      const float qx0 = qp[lane] * iq * bf16_to_f32_d(__ldg(qn + lane));
      const float qx1 = qp[lane + qtr] * iq * bf16_to_f32_d(__ldg(qn + lane + qtr));
      qp[lane] = qx0 * cx - qx1 * sx;
      qp[lane + qtr] = qx1 * cx + qx0 * sx;

      const float kx0 = kp[lane] * ik * bf16_to_f32_d(__ldg(kn + lane));
      const float kx1 = kp[lane + qtr] * ik * bf16_to_f32_d(__ldg(kn + lane + qtr));
      kp[lane] = kx0 * cx - kx1 * sx;
      kp[lane + qtr] = kx1 * cx + kx0 * sx;

      // Y half: [half..hd)
      const int o0 = half + lane;
      const int o1 = o0 + qtr;
      const float qy0 = qp[o0] * iq * bf16_to_f32_d(__ldg(qn + o0));
      const float qy1 = qp[o1] * iq * bf16_to_f32_d(__ldg(qn + o1));
      qp[o0] = qy0 * cy - qy1 * sy;
      qp[o1] = qy1 * cy + qy0 * sy;

      const float ky0 = kp[o0] * ik * bf16_to_f32_d(__ldg(kn + o0));
      const float ky1 = kp[o1] * ik * bf16_to_f32_d(__ldg(kn + o1));
      kp[o0] = ky0 * cy - ky1 * sy;
      kp[o1] = ky1 * cy + ky0 * sy;
    }
    __syncwarp();
  }
}

__global__ void vit_bidir_attn_kernel(const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      int N_p, int n_heads, int hd,
                                      float* __restrict__ out) {
  // 1 block per (patch, head), 128 threads = 4 warps! Unscaled kq_scale = 1.0f.
  constexpr int kWarps = 4;
  constexpr int kMaxHd = 72;
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int stride = n_heads * hd;

  __shared__ float sm_q[kMaxHd];
  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_o[kWarps][kMaxHd];

  const float* qp = q + static_cast<size_t>(q_idx) * stride + h * hd;
  if (tid < hd) sm_q[tid] = qp[tid];
  __syncthreads();

  float m_loc = -FLT_MAX;
  float l_loc = 0.0f;
  float o_loc[3] = {0.0f, 0.0f, 0.0f};  // max 3 elems/lane for hd=72 (32*3=96>=72)

  for (int j = wid; j < N_p; j += kWarps) {
    const float* kj = k + static_cast<size_t>(j) * stride + h * hd;
    float dot = 0.0f;
    for (int d = lane; d < hd; d += 32) dot += sm_q[d] * __ldg(kj + d);
    dot = warp_sum_v(dot);

    const float m_new = fmaxf(m_loc, dot);
    const float a_prev = (m_loc == -FLT_MAX) ? 0.0f : __expf(m_loc - m_new);
    const float a_cur = __expf(dot - m_new);
    l_loc = l_loc * a_prev + a_cur;
    m_loc = m_new;

    const float* vj = v + static_cast<size_t>(j) * stride + h * hd;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < hd) o_loc[i] = o_loc[i] * a_prev + a_cur * __ldg(vj + d);
    }
  }

  if (lane == 0) {
    sm_m[wid] = m_loc;
    sm_l[wid] = l_loc;
  }
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int d = lane + i * 32;
    if (d < hd) sm_o[wid][d] = o_loc[i];
  }
  __syncthreads();

  if (tid < hd) {
    float gm = -FLT_MAX;
    for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, sm_m[w]);
    float gl = 0.0f;
    float go = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      if (sm_l[w] > 0.0f) {
        const float sc = __expf(sm_m[w] - gm);
        gl += sm_l[w] * sc;
        go += sm_o[w][tid] * sc;
      }
    }
    out[static_cast<size_t>(q_idx) * stride + h * hd + tid] = (gl > 0.0f) ? (go / gl) : 0.0f;
  }
}

__global__ void vit_gelu_mul_kernel(const float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    int n, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = gelu_tanh_f(gate[i]) * up[i];
}

__global__ void vit_res_add_norm_kernel(float* __restrict__ x,
                                        const float* __restrict__ sub,
                                        const uint16_t* __restrict__ w,
                                        int width, float eps) {
  constexpr int kWarps = 8;
  __shared__ float sm[kWarps];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float* xr = x + static_cast<size_t>(blockIdx.x) * width;
  const float* sr = sub + static_cast<size_t>(blockIdx.x) * width;
  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = sr[i];
    ss += v * v;
  }
  ss = warp_sum_v(ss);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm[lane] : 0.0f;
    tot = warp_sum_v(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / static_cast<float>(width) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int i = tid; i < width; i += 256) {
    const float wt = w ? bf16_to_f32_d(__ldg(w + i)) : 1.0f;
    xr[i] += sr[i] * inv * wt;
  }
}

__global__ void vit_pool_std_norm_kernel(const float* __restrict__ x,
                                         int n_px, int n_py, int dim, int pool_k,
                                         const uint16_t* __restrict__ std_bias,
                                         const uint16_t* __restrict__ std_scale,
                                         float eps, float* __restrict__ out) {
  constexpr int kWarps = 8;
  __shared__ float sm[kWarps];
  const int out_x = n_px / pool_k;
  const int o_idx = blockIdx.x;
  const int oy = o_idx / out_x;
  const int ox = o_idx - oy * out_x;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float norm_pool = sqrtf(static_cast<float>(dim)) / static_cast<float>(pool_k * pool_k);

  float* yr = out + static_cast<size_t>(o_idx) * dim;
  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float acc = 0.0f;
    for (int dy = 0; dy < pool_k; ++dy) {
      const int py = oy * pool_k + dy;
      for (int dx = 0; dx < pool_k; ++dx) {
        const int px = ox * pool_k + dx;
        acc += x[(static_cast<size_t>(py) * n_px + px) * dim + d];
      }
    }
    float v = acc * norm_pool;
    // CRITICAL: FP32 standardization (std_bias can reach ~5.4e4 -> FP16 overflows!)
    if (std_bias && std_scale) {
      v = (v - bf16_to_f32_d(__ldg(std_bias + d))) * bf16_to_f32_d(__ldg(std_scale + d));
    }
    yr[d] = v;
    ss += v * v;
  }
  ss = warp_sum_v(ss);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < kWarps) ? sm[lane] : 0.0f;
    tot = warp_sum_v(tot);
    if (lane == 0) sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int d = tid; d < dim; d += 256) {
    yr[d] *= inv;
  }
}

}  // namespace

void launch_vit_int8row_mm(const uint8_t* d_u8, const uint16_t* d_sc_fp16,
                           int M, int K, int N_rows,
                           const float* d_x, float* d_y, cudaStream_t s) {
  const dim3 grid((M + 31) / 32, (N_rows + 31) / 32);
  vit_int8row_mm_kernel<<<grid, 256, 0, s>>>(d_u8, d_sc_fp16, M, K, N_rows, d_x, d_y);
}

void launch_vit_add_pos2d(float* d_x, const uint16_t* d_pos_tbl_bf16,
                          int n_px, int n_py, int dim, int pos_size, cudaStream_t s) {
  vit_add_pos2d_kernel<<<n_px * n_py, 256, 0, s>>>(d_x, d_pos_tbl_bf16, n_px, n_py, dim, pos_size);
}

void launch_vit_rms_norm(const float* d_x, const uint16_t* d_w_bf16,
                         int rows, int width, float eps, float* d_out, cudaStream_t s) {
  vit_rms_norm_kernel<<<rows, 256, 0, s>>>(d_x, d_w_bf16, width, eps, d_out);
}

void launch_vit_qkv_norm_rope2d(float* d_q, float* d_k, float* d_v,
                                const uint16_t* d_qn_bf16, const uint16_t* d_kn_bf16,
                                int n_px, int n_py, int n_heads, int hd,
                                float rope_theta, float eps, cudaStream_t s) {
  vit_qkv_norm_rope2d_kernel<<<n_px * n_py, 256, 0, s>>>(
      d_q, d_k, d_v, d_qn_bf16, d_kn_bf16, n_px, n_heads, hd, rope_theta, eps);
}

void launch_vit_bidir_attn(const float* d_q, const float* d_k, const float* d_v,
                           int N_p, int n_heads, int hd, float* d_out, cudaStream_t s) {
  const dim3 grid(N_p, n_heads);
  vit_bidir_attn_kernel<<<grid, 128, 0, s>>>(d_q, d_k, d_v, N_p, n_heads, hd, d_out);
}

void launch_vit_gelu_mul(const float* d_gate, const float* d_up, int n, float* d_out, cudaStream_t s) {
  vit_gelu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(d_gate, d_up, n, d_out);
}

void launch_vit_res_add_norm(float* d_x, const float* d_sub, const uint16_t* d_w_bf16,
                             int rows, int width, float eps, cudaStream_t s) {
  vit_res_add_norm_kernel<<<rows, 256, 0, s>>>(d_x, d_sub, d_w_bf16, width, eps);
}

void launch_vit_pool_std_norm(const float* d_x, int n_px, int n_py, int dim, int pool_k,
                              const uint16_t* d_std_bias_bf16, const uint16_t* d_std_scale_bf16,
                              float eps, float* d_out, cudaStream_t s) {
  const int n_out = (n_px / pool_k) * (n_py / pool_k);
  vit_pool_std_norm_kernel<<<n_out, 256, 0, s>>>(
      d_x, n_px, n_py, dim, pool_k, d_std_bias_bf16, d_std_scale_bf16, eps, d_out);
}

}  // namespace g4x::vision::gpu
