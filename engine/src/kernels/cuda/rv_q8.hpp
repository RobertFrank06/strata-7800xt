// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// rv_q8.hpp - Q8_0 matrix times 1-8 Q8_1 vectors on RDNA3 (gfx11), for the dense projections (attention, recurrence, shared expert).
// Wave w of a block owns columns 256 w .. 256 w + 255, a lane 8 of them for every token in registers; the weights stream past, AH rows
// loaded ahead.  The same integer dots as native_mmvq_multi_kernel, their FP32 sum in another order.  Off unless STRATA_Q8_RV=1.
#pragma once
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "s26_tsum.cuh"
namespace strata::kernels { namespace rvq8 {
template <bool wide>
inline bool on() {   // up to 8 tokens: opt-in: faster alone, no clear gain in the engine (7800xt/experiments/README.md)
    static const bool v = [] {
        const char* e = std::getenv(wide ? "STRATA_WIDE_RV" : "STRATA_Q8_RV");
        if (e == nullptr ? !wide : std::atoi(e) == 0) return false;
        hipDeviceProp_t p{}; int d = 0;
        return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return v;
}
typedef uint2 __attribute__((aligned(2))) U2;   // the 34-byte blocks are 2-byte aligned
struct W { uint2 q; float d; };
constexpr int WB = 34, XB = 36;                 // bytes of a Q8_0 weight block and of a Q8_1 activation block
__device__ __forceinline__ W load(const uint8_t* blk, int o) {
    const U2 v = *(const U2*) (blk + 2 + 8 * o);
    W w; w.q.x = v.x; w.q.y = v.y; w.d = __half2float(*(const half*) blk);
    return w;
}
template <int T, int NW, int RB, int AH>
__global__ void __launch_bounds__(NW * 32) rv_q8_rows_kernel(const uint8_t* __restrict__ w_, const uint8_t* __restrict__ x, float* __restrict__ y, int n_out) {
    static_assert(RB % AH == 0);
    constexpr int P = s26ts::pow2_ceil(T);
    constexpr size_t RS = (size_t) NW * 8 * WB, XS = (size_t) NW * 8 * XB;   // bytes of a weight row and of a token's activations
    __shared__ float red[RB * T][NW];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, blk = warp * 8 + (lane >> 2), o = lane & 3;
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    const uint8_t* wb = w_ + (size_t) blockIdx.x * RB * RS + (size_t) blk * WB;
    W w[AH];
#pragma unroll
    for (int j = 0; j < AH; ++j) w[j] = load(wb + (size_t) j * RS, o);
    uint2 q[T]; float s[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const uint8_t* b = x + (size_t) k * XS + (size_t) blk * XB;
        q[k] = *(const uint2*) (b + 4 + 8 * o);
        s[k] = __half2float(*(const half*) b);
    }
#pragma nounroll
    for (int r = 0; r < RB; r += AH) {
        W nx[AH];
        if constexpr (AH < RB) {
#pragma unroll
            for (int j = 0; j < AH; ++j) nx[j] = load(wb + (size_t) min(r + AH + j, RB - 1) * RS, o);
        }
#pragma unroll
        for (int j = 0; j < AH; ++j) {
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k)
                acc[k] = (w[j].d * s[k]) * (float) STRATA_DP4A((int) w[j].q.y, (int) q[k].y, STRATA_DP4A((int) w[j].q.x, (int) q[k].x, 0));
            const float v = s26ts::tsum<P>(acc, lane);
            if (owner) red[(r + j) * T + tk][warp] = v;
        }
        if constexpr (AH < RB) {
#pragma unroll
            for (int j = 0; j < AH; ++j) w[j] = nx[j];
        }
    }
    __syncthreads();
    for (int i = t; i < RB * T; i += NW * 32) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) v += red[i][j];
        y[(size_t) (i % T) * n_out + blockIdx.x * RB + i / T] = v;
    }
}
// rv_q8_rows_kernel with a block's four lanes summed as integers first (exact), so one conversion a block instead of four.
// Bench, T = 8, 4 rows a group: 20.1 -> 19.6 and 36.1 -> 35.0 us (a pure read of the weights: 17.5 and 32.3).  Slower at T = 5, 6.
template <int O> __device__ __forceinline__ int xmovi(int v) { return __float_as_int(s26ts::xmov<O>(__int_as_float(v))); }
template <int O, class V> __device__ __forceinline__ V xm(V v) { if constexpr (std::is_same_v<V, int>) return xmovi<O>(v); else return s26ts::xmov<O>(v); }
template <int O, int H, class V> __device__ __forceinline__ void fold(V* v, int lane) {   // 2H values -> H, a lane keeps the half its bit O names
    const bool hi = (lane & O) != 0;
#pragma unroll
    for (int j = 0; j < H; ++j) { const V send = hi ? v[j] : v[j + H], keep = hi ? v[j + H] : v[j]; v[j] = keep + xm<O>(send); }
}
template <int P> __device__ __forceinline__ int tok_of(int l) {
    const int b1 = (l >> 1) & 1, b0 = l & 1, b4 = (l >> 4) & 1;
    return P == 8 ? b1 * 4 + b0 * 2 + b4 : P == 4 ? b1 * 2 + b0 : P == 2 ? b1 : 0;
}
template <int T, int NW, int RB, int AH>
__global__ void __launch_bounds__(NW * 32) rv_q8_int_rows_kernel(const uint8_t* __restrict__ w_, const uint8_t* __restrict__ x, float* __restrict__ y, int n_out) {
    constexpr int P = s26ts::pow2_ceil(T), PL = P == 8 ? 2 : 1;   // PL: tokens a lane still holds after the block's own sums
    constexpr size_t RS = (size_t) NW * 8 * WB, XS = (size_t) NW * 8 * XB;
    __shared__ float red[RB * T][NW];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, blk = warp * 8 + (lane >> 2), o = lane & 3;
    const int tk = tok_of<P>(lane), own = P == 8 ? 12 : P == 4 ? 28 : P == 2 ? 29 : 31;
    const bool owner = (lane & own) == 0 && tk < T;
    const uint8_t* wb = w_ + (size_t) blockIdx.x * RB * RS + (size_t) blk * WB;
    W w[AH];
#pragma unroll
    for (int j = 0; j < AH; ++j) w[j] = load(wb + (size_t) j * RS, o);
    uint2 q[T]; float s[PL];
#pragma unroll
    for (int k = 0; k < T; ++k) q[k] = *(const uint2*) (x + (size_t) k * XS + (size_t) blk * XB + 4 + 8 * o);
    const int k0 = P == 8 ? (tk & ~1) : tk;
#pragma unroll
    for (int k = 0; k < PL; ++k) s[k] = k0 + k < T ? __half2float(*(const half*) (x + (size_t) (k0 + k) * XS + (size_t) blk * XB)) : 0.0f;
#pragma nounroll
    for (int r = 0; r < RB; r += AH) {
        W nx[AH];
        if constexpr (AH < RB) {
#pragma unroll
            for (int j = 0; j < AH; ++j) nx[j] = load(wb + (size_t) min(r + AH + j, RB - 1) * RS, o);
        }
#pragma unroll
        for (int j = 0; j < AH; ++j) {
            int a[P];
#pragma unroll
            for (int k = 0; k < P; ++k) a[k] = 0;
#pragma unroll
            for (int k = 0; k < T; ++k) a[k] = STRATA_DP4A((int) w[j].q.y, (int) q[k].y, STRATA_DP4A((int) w[j].q.x, (int) q[k].x, 0));
            if constexpr (P == 8) { fold<2, 4>(a, lane); fold<1, 2>(a, lane); }
            else if constexpr (P == 4) { fold<2, 2>(a, lane); fold<1, 1>(a, lane); }
            else if constexpr (P == 2) { fold<2, 1>(a, lane); a[0] += xmovi<1>(a[0]); }
            else { a[0] += xmovi<2>(a[0]); a[0] += xmovi<1>(a[0]); }
            float f[PL];
#pragma unroll
            for (int k = 0; k < PL; ++k) f[k] = (w[j].d * s[k]) * (float) a[k];
            if constexpr (P == 8) fold<16, 1>(f, lane); else f[0] += s26ts::xmov<16>(f[0]);
            f[0] += s26ts::xmov<8>(f[0]); f[0] += s26ts::xmov<4>(f[0]);
            if (owner) red[(r + j) * T + tk][warp] = f[0];
        }
        if constexpr (AH < RB) {
#pragma unroll
            for (int j = 0; j < AH; ++j) w[j] = nx[j];
        }
    }
    __syncthreads();
    for (int i = t; i < RB * T; i += NW * 32) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) v += red[i][j];
        y[(size_t) (i % T) * n_out + blockIdx.x * RB + i / T] = v;
    }
}
template <int T, int NW, int RB, int AH>
inline void run(const void* w, const void* x, float* y, int n_out, cudaStream_t st) {
    rv_q8_rows_kernel<T, NW, RB, AH><<<(unsigned) (n_out / RB), NW * 32, 0, st>>>((const uint8_t*) w, (const uint8_t*) x, y, n_out);
}
// false: not a shape this kernel was faster at (2048 -> 512 is not: 6.7 against 5.8 us)
template <int T>
inline bool launch(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t st) {
    if (!on<(T > 8)>() || n_out % 8 != 0 || (T <= 8 && n_out < 2048)) return false;
    if constexpr (T > 8) {   // one read of the weights where two launches of the narrow kernels would take two
        if (n_out < 512) return false;
        if (n_in == 512) run<T, 2, 8, 4>(w, x, y, n_out, st);
        else if (n_in == 2048) run<T, 8, 8, 4>(w, x, y, n_out, st);
        else if (n_in == 4096) run<T, 16, 8, 4>(w, x, y, n_out, st);
        else return false;
        return true;
    }
    static const bool four = [] { const char* e = std::getenv("STRATA_Q8_RV"); return e != nullptr && std::atoi(e) >= 2; }();   // 4 rows a group: a shorter tail
    if (four && (n_in == 2048 || n_in == 4096)) {
        if constexpr (T == 8 || T == 4) {
            if (n_in == 2048) rv_q8_int_rows_kernel<T, 8, 4, 4><<<(unsigned) (n_out / 4), 256, 0, st>>>((const uint8_t*) w, (const uint8_t*) x, y, n_out);
            else rv_q8_int_rows_kernel<T, 16, 4, 4><<<(unsigned) (n_out / 4), 512, 0, st>>>((const uint8_t*) w, (const uint8_t*) x, y, n_out);
        } else if (n_in == 2048) run<T, 8, 4, 4>(w, x, y, n_out, st);
        else run<T, 16, 4, 4>(w, x, y, n_out, st);
        return true;
    }
    if (n_in == 512) run<T, 2, 8, 4>(w, x, y, n_out, st);
    else if (n_in == 2048) run<T, 8, 8, 8>(w, x, y, n_out, st);
    else if (n_in == 4096) run<T, 16, 8, 8>(w, x, y, n_out, st);
    else return false;
    return true;
}
} }
#endif
