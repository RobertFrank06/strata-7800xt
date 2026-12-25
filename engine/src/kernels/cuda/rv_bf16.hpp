// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// rv_bf16.hpp - bf16 matrix (rows of 2048) times 1-8 FP32 vectors on RDNA3 (gfx11), for the small per-layer jobs: the expert router and the
// recurrence's alpha / beta rows.  A block owns RPB rows; its 8 waves own 256 columns each, a lane 8 of them for every token in registers.
// The same FP32 products as the kernels it replaces in another summation order.  STRATA_BF16_RV=0 turns it off.
#pragma once
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include <cstdlib>
#include <cstring>
#include "s26_tsum.cuh"
#define STRATA_RV_BF16_BUILD 1
namespace strata::kernels { namespace rvbf {
inline bool on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_BF16_RV"); if (e) return std::atoi(e) != 0; hipDeviceProp_t p{}; int d = 0; return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0; }();
    return v;
}
inline bool wide_on() { static const bool v = [] { const char* e = std::getenv("STRATA_WIDE_RV"); return e == nullptr || std::atoi(e) != 0; }(); return v; }   // 9..16 tokens too
// GDN: rows 0 .. heads-1 are alpha (w), the next `heads` beta (w2), with the recurrence's activations; otherwise y = W x
template <int T, int RPB, bool GDN>
__global__ void __launch_bounds__(256) rv_bf16_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, const uint16_t* __restrict__ w2,
                                                           float* __restrict__ y, float* __restrict__ y2, int64_t ldy, int heads, const float* __restrict__ dt, const float* __restrict__ sa) {
    constexpr int P = s26ts::pow2_ceil(T);
    __shared__ float red[RPB][T][8];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, col = warp * 256 + lane * 8;
    int r0 = blockIdx.x * RPB; const bool second = GDN && r0 >= heads; if (second) r0 -= heads;
    const uint16_t* wr = (second ? w2 : w) + (size_t) r0 * 2048 + col;
    const int tk = s26ts::tsum_token<P>(lane); const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    uint4 q[RPB]; float4 a[T], b[T];
#pragma unroll
    for (int r = 0; r < RPB; ++r) q[r] = *(const uint4*) (wr + (size_t) r * 2048);
#pragma unroll
    for (int k = 0; k < T; ++k) { a[k] = *(const float4*) (x + (size_t) k * ldx + col); b[k] = *(const float4*) (x + (size_t) k * ldx + col + 4); }
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const uint4 v = q[r]; float acc[P];
        const float w0 = __uint_as_float(v.x << 16), w1 = __uint_as_float(v.x & 0xffff0000u), w2_ = __uint_as_float(v.y << 16), w3 = __uint_as_float(v.y & 0xffff0000u);
        const float w4 = __uint_as_float(v.z << 16), w5 = __uint_as_float(v.z & 0xffff0000u), w6 = __uint_as_float(v.w << 16), w7 = __uint_as_float(v.w & 0xffff0000u);
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float s = w0 * a[k].x; s = fmaf(w1, a[k].y, s); s = fmaf(w2_, a[k].z, s); s = fmaf(w3, a[k].w, s);
            s = fmaf(w4, b[k].x, s); s = fmaf(w5, b[k].y, s); s = fmaf(w6, b[k].z, s); acc[k] = fmaf(w7, b[k].w, s);
        }
        const float s = s26ts::tsum<P>(acc, lane);
        if (owner) red[r][tk][warp] = s;
    }
    __syncthreads();
    if (t >= RPB * T) return;
    const int r = t / T, k = t - r * T, row = r0 + r;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[r][k][i];
    if constexpr (GDN) {
        if (second) y2[(size_t) k * ldy + row] = 1.0f / (1.0f + __expf(-s));
        else { const float v = s + dt[row], sp = v > 20.0f ? v : log1pf(__expf(v)); y[(size_t) k * ldy + row] = sp * sa[row]; }
    } else y[(size_t) k * ldy + row] = s;
}
// false: not this kernel's shape
template <bool GDN, int RPB = 8>
inline bool launch(const float* x, int64_t ldx, const uint16_t* w, const uint16_t* w2, float* y, float* y2, int64_t ldy, int n_in, int n_out, int n_tok, const float* dt, const float* sa, cudaStream_t st) {
    if (!on() || n_in != 2048 || n_tok < 1 || n_tok > (wide_on() ? 16 : 8) || n_out <= 0 || n_out % RPB != 0) return false;
    const unsigned nb = (unsigned) (n_out / RPB) * (GDN ? 2 : 1);
    switch (n_tok) {
#define STRATA_RV_CASE(T) case T: rv_bf16_rows_kernel<T, RPB, GDN><<<nb, 256, 0, st>>>(x, ldx, w, w2, y, y2, ldy, n_out, dt, sa); break;
        STRATA_RV_CASE(1) STRATA_RV_CASE(2) STRATA_RV_CASE(3) STRATA_RV_CASE(4) STRATA_RV_CASE(5) STRATA_RV_CASE(6) STRATA_RV_CASE(7) STRATA_RV_CASE(8)
        STRATA_RV_CASE(9) STRATA_RV_CASE(10) STRATA_RV_CASE(11) STRATA_RV_CASE(12) STRATA_RV_CASE(13) STRATA_RV_CASE(14) STRATA_RV_CASE(15) STRATA_RV_CASE(16)
#undef STRATA_RV_CASE
    }
    return true;
}
} }
#endif
