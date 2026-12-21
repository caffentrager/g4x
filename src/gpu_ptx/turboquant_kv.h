#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace g4x::tq {

// Google TurboQuant KV Cache (ICLR 2026: FWHT + Lloyd-Max + 1-bit QJL residual correction)
// - SWA (hd=256):
//   - K: 3-bit N(0,1) Lloyd-Max + 1-bit QJL sign packed into 1 nibble/elem -> 128 B/head
//        + FP16 sigma_k (2 B) + FP16 qjl_scale (2 B) = 132 B/head (vs 258 B INT8 -> 1.95x smaller!)
//   - V: 4-bit N(0,1) Lloyd-Max packed into 1 nibble/elem -> 128 B/head
//        + FP16 sigma_v (2 B) = 130 B/head (vs 258 B INT8 -> 1.98x smaller!)
// - Global k_eq_v (hd=512):
//   - V (shared K & V): 4-bit N(0,1) Lloyd-Max packed into 1 nibble/elem -> 256 B/head
//                       + FP16 sigma_v (2 B) = 258 B/head (vs 514 B INT8 -> 1.99x smaller!)
// Total KV @ 16K ctx: ~142.7 MiB (vs 281.9 MiB INT8 -> -139.2 MiB, +46 VRAM experts!)

void init_tq_rope_tables();

void launch_qk_norm_rope_kv_store_tq4(
    const float* d_q_raw, const float* d_k_raw, const float* d_v_raw,
    const float* d_q_norm, const float* d_k_norm,
    int R, int n_q, int n_kv, int hd, int rot_pairs,
    float eps, int pos0, int kv_cap, bool k_eq_v,
    float* d_q_out,
    uint8_t* d_k_tq4, __half* d_k_sc, __half* d_k_qjl_sc,
    uint8_t* d_v_tq4, __half* d_v_sc,
    cudaStream_t s,
    const uint32_t* d_q_out_signs = nullptr,
    const uint32_t* d_k_out_signs = nullptr,
    const uint32_t* d_v_out_signs = nullptr,
    int q_row_stride = 0, int kv_row_stride = 0,
    const int32_t* d_tree_pos = nullptr);

void launch_gqa_attn_tq4(
    const float* d_q,
    const uint8_t* d_k_tq4, const __half* d_k_sc, const __half* d_k_qjl_sc,
    const uint8_t* d_v_tq4, const __half* d_v_sc,
    const float* d_k_norm,
    int R, int n_q, int n_kv, int hd, int kv_end0, int kv_cap, int window, bool k_eq_v,
    float* d_out, float* d_split_buf, cudaStream_t s,
    const int32_t* d_kv_end = nullptr,
    int bidir_start = 0, int bidir_end = 0,
    bool kv_end_fixed = false,
    const int32_t* d_tree_pos = nullptr,
    const uint16_t* d_tree_mask = nullptr,
    int tree_R = 0);

void launch_kv_compact_tree_tq4(
    uint8_t* d_k_tq4, __half* d_k_sc, __half* d_k_qjl_sc,
    uint8_t* d_v_tq4, __half* d_v_sc,
    int n_kv, int hd, int pos0, int kv_cap, bool k_eq_v,
    const int32_t* d_path, int n_acc, cudaStream_t s);

void launch_prep_glob_keqv_fp16_strip_tq4(
    const uint8_t* d_v_tq4, const __half* d_v_sc,
    const float* d_k_norm,
    int tile_off, int tile_len,
    int n_kv, int kv_cap,
    __half* d_v_fp16, __half* d_kr_fp16,
    cudaStream_t s);

// Helper: expose FWHT self-inverse check for unit testing
void launch_test_fwht_roundtrip(const float* d_in, float* d_out, int hd, cudaStream_t s);

}  // namespace g4x::tq
