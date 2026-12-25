// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// rv_head.hpp - a two-stage output head for RDNA3 (gfx11): Q6_K matrix of 2048 columns times 1-16 Q8_1 vectors.
// Stage 1 scores every row from a 2-bit copy of the matrix (a third of the bytes).  Stage 2 computes the rows near each column's best
// again from the Q6_K matrix, with rdna_q6k_kernel's arithmetic, and writes them over the estimates.  y is laid out as native_mmvq's.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include "strata/kernels/dp4a.hpp"
#include "s26_tsum.cuh"
namespace strata::kernels { namespace rvhead {
constexpr int NIN = 2048, LANES = 64, RB = 128, CH = 4, CAP = 512, BINS = 128;   // rows a block / a chunk, exact rows a column at most
inline int64_t chunks(int64_t rows) { return ((rows + RB - 1) / RB) * (RB / CH); }
inline size_t code_bytes(int64_t rows) { return (size_t) chunks(rows) * LANES * 32; }
inline size_t bytes(int64_t rows) { return code_bytes(rows) + (size_t) chunks(rows) * LANES * 8; }
struct B32 { uint32_t v[2 * CH]; };   // one lane's 32 columns of CH rows, 2 bits each
struct H4 { half v[CH]; };

__device__ __forceinline__ int level(float w, float s) { return min(3, max(0, (int) floorf(w / s + 2.0f))); }
// one thread per (row, group of 32 columns)
__global__ inline void pack_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ vocab, int64_t rows, uint8_t* __restrict__ out, size_t scales_at) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * LANES) return;
    const int64_t row = i / LANES; const int g = (int) (i % LANES), sb = g >> 3, sub = g & 7, half_ = sub >> 2, quad = sub & 3;
    const uint8_t* b = w + ((size_t) (vocab ? vocab[row] : row) * (NIN / 256) + sb) * 210;
    const float d = __half2float(*(const half*) (b + 208));
    const uint8_t *ql = b + half_ * 64 + ((quad & 1) ? 32 : 0), *qh = b + 128 + half_ * 32; const int8_t* sc = (const int8_t*) (b + 192 + half_ * 8);
    float v[32], amax = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const int q = (((ql[l] >> ((quad & 2) ? 4 : 0)) & 15) | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
        v[l] = d * (float) sc[2 * quad + (l >> 4)] * (float) q; amax = fmaxf(amax, fabsf(v[l]));
    }
    uint32_t c[2] = {0u, 0u}; float s = 0.0f;
    if (amax > 1e-7f) {   // the step of least squared error, then stretched so the estimate keeps the group's energy
        float best = 1e30f, ss = amax / 1.5f;
        for (int t = 0; t < 12; ++t) {
            const float st = amax / 1.5f * (1.0f - 0.05f * (float) t); float e = 0.0f;
            for (int l = 0; l < 32; ++l) { const float r = ((float) level(v[l], st) - 1.5f) * st - v[l]; e += r * r; }
            if (e < best) { best = e; ss = st; }
        }
        float ww = 0.0f, wr = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const int q = level(v[l], ss); c[l >> 4] |= (uint32_t) q << (8 * (l & 3) + 2 * ((l >> 2) & 3));
            ww += v[l] * v[l]; wr += v[l] * ((float) q - 1.5f) * ss;
        }
        s = wr > 0.0f ? ss * ww / wr : 0.0f;
    }
    const size_t at = (size_t) (row / CH) * LANES + g; const int r = (int) (row % CH);
    ((B32*) out)[at].v[2 * r] = c[0]; ((B32*) out)[at].v[2 * r + 1] = c[1];
    ((H4*) (out + scales_at))[at].v[r] = __float2half(s);
}

template <int T>
__global__ void __launch_bounds__(LANES) score_kernel(const uint8_t* __restrict__ screen, size_t scales_at, const uint8_t* __restrict__ x, float* __restrict__ y, float* __restrict__ bmax, int n_out) {
    constexpr int P = s26ts::pow2_ceil(T);
    __shared__ float red[2][RB / 2 * T][2], top[2];   // [row half][row * T + token][wave]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    const size_t base = (size_t) blockIdx.x * (RB / CH) * LANES + t;
    const B32* wp = (const B32*) screen + base; const H4* sp = (const H4*) (screen + scales_at) + base;
    B32 w = *wp; H4 s = *sp;
    int q[T][8]; float xd[T], xb[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const uint8_t* b = x + ((size_t) k * LANES + t) * 36; int sum = 0;
        const float d = __half2float(*(const half*) b);
#pragma unroll
        for (int j = 0; j < 8; ++j) { q[k][j] = ((const int*) (b + 4))[j]; sum = STRATA_DP4A(0x01010101, q[k][j], sum); }
        xd[k] = d; xb[k] = -1.5f * d * (float) sum;
    }
#pragma nounroll
    for (int c = 0; c < RB / CH; ++c) {
        const int n = min(c + 1, RB / CH - 1) * LANES;
        B32 wn; H4 sn; wn = wp[n]; sn = sp[n];
#pragma unroll
        for (int r = 0; r < CH; ++r) {
            const uint32_t a = w.v[2 * r], b = w.v[2 * r + 1]; const float sc = __half2float(s.v[r]);
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
            int m[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) { m[j] = (int) ((a >> (2 * j)) & 0x03030303u); m[4 + j] = (int) ((b >> (2 * j)) & 0x03030303u); }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                int d = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) d = STRATA_DP4A(m[j], q[k][j], d);
                acc[k] = sc * fmaf(xd[k], (float) d, xb[k]);
            }
            const float v = s26ts::tsum<P>(acc, lane);
            const int row = c * CH + r;
            if (owner) red[row >> 6][(row & 63) * T + tk][warp] = v;
        }
        w = wn; s = sn;
    }
    __syncthreads();
    const int r0 = blockIdx.x * RB;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float m = -1e30f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float v = red[h][t * T + k][0] + red[h][t * T + k][1]; const int row = r0 + h * 64 + t;
            if (row < n_out) { y[(size_t) k * n_out + row] = v; m = fmaxf(m, v); }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) top[warp] = m;
        __syncthreads();
        if (t == 0) bmax[(size_t) k * gridDim.x + blockIdx.x] = fmaxf(top[0], top[1]);
        __syncthreads();
    }
}
// one block per token
__global__ inline void __launch_bounds__(1024) exact_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ vocab, const uint8_t* __restrict__ x_, float* __restrict__ y_, const float* __restrict__ bmax_, int n_out, int nb, float width) {
    __shared__ int hist[BINS]; __shared__ int list[CAP]; __shared__ int cnt; __shared__ float wm[32]; __shared__ float cut_;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, col = blockIdx.x;
    const float* bm = bmax_ + (size_t) col * nb; float* y = y_ + (size_t) col * n_out; const uint8_t* x = x_ + (size_t) col * LANES * 36;
    float m = -1e30f;
    for (int i = t; i < nb; i += 1024) m = fmaxf(m, bm[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) wm[warp] = m;
    if (t < BINS) hist[t] = 0;
    if (t == 0) cnt = 0;
    __syncthreads();
    for (int i = 0; i < 32; ++i) m = fmaxf(m, wm[i]);
    const float lo = m - width, sc = (float) BINS / width;
    for (int b = warp; b < nb; b += 32) if (bm[b] >= lo)
        for (int r = b * RB + lane; r < min(n_out, (b + 1) * RB); r += 32) { const float v = y[r]; if (v >= lo) atomicAdd(&hist[min(BINS - 1, (int) ((m - v) * sc))], 1); }
    __syncthreads();
    if (t == 0) { int a = 0, k = 0; while (k < BINS && a + hist[k] <= CAP) a += hist[k++]; cut_ = m - (float) max(k, 1) / sc; }
    __syncthreads();
    const float cut = cut_;
    for (int b = warp; b < nb; b += 32) if (bm[b] >= cut)
        for (int r = b * RB + lane; r < min(n_out, (b + 1) * RB); r += 32) if (y[r] > cut) { const int p = atomicAdd(&cnt, 1); if (p < CAP) list[p] = r; }
    __syncthreads();
    const int n = min(cnt, CAP), h = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    int q[8][2]; float xd[8];
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) { const uint8_t* b = x + (sb * 8 + h * 4 + qd) * 36; xd[sb] = __half2float(*(const half*) b); q[sb][0] = *(const int*) (b + 4 + l); q[sb][1] = *(const int*) (b + 8 + l); }
    for (int i = warp; i < n; i += 32) {
        const int r = list[i]; const uint8_t* wr = w + (size_t) (vocab ? vocab[r] : r) * 8 * 210; float acc = 0.0f;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* b = wr + sb * 210; const int ns = qd >= 2 ? 4 : 0, hs = 2 * qd;
            const uint32_t l0 = *(const uint32_t*) (b + h * 64 + (qd & 1) * 32 + l), l1 = *(const uint32_t*) (b + h * 64 + (qd & 1) * 32 + l + 4);
            const uint32_t h0 = *(const uint32_t*) (b + 128 + h * 32 + l), h1 = *(const uint32_t*) (b + 128 + h * 32 + l + 4);
            const float ds = __half2float(*(const half*) (b + 208)) * (float) (int) (int8_t) b[192 + h * 8 + (l >> 4) + 2 * qd];
            const int w0 = (int) (((((l0 >> ns) & 0x0f0f0f0fu) | (((h0 >> hs) & 0x03030303u) << 4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int w1 = (int) (((((l1 >> ns) & 0x0f0f0f0fu) | (((h1 >> hs) & 0x03030303u) << 4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            acc = fmaf(ds * xd[sb], (float) STRATA_DP4A(w1, q[sb][1], STRATA_DP4A(w0, q[sb][0], 0)), acc);
        }
        acc = s26ts::tplain<1>(acc); acc += s26ts::xmov<2>(acc); acc += s26ts::xmov<4>(acc); acc += s26ts::xmov<8>(acc); acc += s26ts::xmov16(acc);   // rdna_q6k_kernel's order
        if (lane == 0) y[r] = acc;
    }
}
inline void pack(const void* w, const int32_t* vocab, int64_t rows, void* screen, cudaStream_t st) {
    cudaMemsetAsync(screen, 0, bytes(rows), st);
    pack_kernel<<<(unsigned) ((rows * LANES + 255) / 256), 256, 0, st>>>((const uint8_t*) w, vocab, rows, (uint8_t*) screen, code_bytes(rows));
}
// bmax: 16 * ceil(n_out / 128) floats of scratch
inline void run(const void* screen, const void* w, const int32_t* vocab, const void* x, float* y, int n_out, int T, float* bmax, float width, cudaStream_t st) {
    const unsigned nb = (unsigned) ((n_out + RB - 1) / RB); const auto* s = (const uint8_t*) screen; const auto* xb = (const uint8_t*) x; const size_t at = code_bytes(n_out);
    switch (T) {
#define RVH(K) case K: score_kernel<K><<<nb, LANES, 0, st>>>(s, at, xb, y, bmax, n_out); break;
        RVH(1) RVH(2) RVH(3) RVH(4) RVH(5) RVH(6) RVH(7) RVH(8) RVH(9) RVH(10) RVH(11) RVH(12) RVH(13) RVH(14) RVH(15) RVH(16)
#undef RVH
        default: return;
    }
    exact_kernel<<<(unsigned) T, 1024, 0, st>>>((const uint8_t*) w, vocab, xb, y, bmax, n_out, (int) nb, width);
}
} }
