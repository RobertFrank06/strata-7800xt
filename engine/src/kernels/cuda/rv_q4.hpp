// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// rv_q4.hpp - the drafter's tiled Q4_0 matrices times 1-8 vectors on RDNA3 (gfx11), the design of rv_q8.hpp: wave w of a block owns
// step w (512 values) of the reduction axis, a lane 16 of them for every token in registers, and the weights stream past a group of
// 8 rows at a time, the next group loaded ahead.  The same integer products as gemm4_rows_kernel, their FP32 sum in another order.
// Included by dflash2.cu after Df2Segs / df2_pick.  STRATA_DF2_RV4=7 turns it on for every shape.
#pragma once
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include <cstdlib>
#include <cstring>
namespace rv4 {
inline int mask() {   // bit 0: matrices of 2048 inputs, bit 1: 6144, bit 2: 10240
    static const int v = [] {
        const char* e = std::getenv("STRATA_DF2_RV4");
        if (e == nullptr || std::atoi(e) == 0) return 0;
        hipDeviceProp_t p{}; int d = 0;
        return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? std::atoi(e) : 0;
    }();
    return v;
}
struct G { uint2 q[8]; __half d[8]; };
__device__ __forceinline__ void load(G& g, const int8_t* q, const __half* d) {
#pragma unroll
    for (int r = 0; r < 8; ++r) { g.q[r] = *(const uint2*) (q + r * 256); g.d[r] = d[r * 16]; }
}
template <int T, int NW, int RB>
__global__ void __launch_bounds__(NW * 32) rv_q4_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd) {
    constexpr int P = strata::kernels::s26ts::pow2_ceil(T), NI = NW * 512, NB = NW * 16, GR = RB / 8;
    __shared__ float red[RB * T][NW];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int tk = strata::kernels::s26ts::tsum_token<P>(lane);
    const bool owner = lane == strata::kernels::s26ts::tsum_lane<P>(tk) && tk < T;
    const int row_g = blockIdx.x * RB;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int8_t* __restrict__ wq = sg.q + (size_t) row0 * (NI / 2) + warp * 2048 + lane * 8;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * NB + warp * 128 + (lane >> 1);
    G cur;
    load(cur, wq, wd);
    int4 x[T];
    float s[T];
    int off[T];   // -8 * the sum of the lane's codes: the weights' nibbles are used as 0 .. 15
#pragma unroll
    for (int k = 0; k < T; ++k) {
        x[k] = *(const int4*) (xq + (size_t) k * NI + warp * 512 + lane * 16);
        s[k] = xd[(size_t) k * NB + warp * 16 + (lane >> 1)];
        int a = STRATA_DP4A(0x01010101, x[k].x, 0);
        a = STRATA_DP4A(0x01010101, x[k].y, a);
        a = STRATA_DP4A(0x01010101, x[k].z, a);
        a = STRATA_DP4A(0x01010101, x[k].w, a);
        off[k] = -8 * a;
    }
#pragma nounroll
    for (int g = 0; g < GR; ++g) {
        G nx;
        if constexpr (GR > 1) {
            const int n = min(g + 1, GR - 1);
            load(nx, wq + (size_t) n * 8 * (NI / 2), wd + (size_t) n * 8 * NB);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int a = (int) (cur.q[r].x & 0x0F0F0F0Fu), b = (int) ((cur.q[r].x >> 4) & 0x0F0F0F0Fu);
            const int c = (int) (cur.q[r].y & 0x0F0F0F0Fu), e = (int) ((cur.q[r].y >> 4) & 0x0F0F0F0Fu);
            const float d = __half2float(cur.d[r]);
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                int i = STRATA_DP4A(a, x[k].x, off[k]);
                i = STRATA_DP4A(b, x[k].y, i);
                i = STRATA_DP4A(c, x[k].z, i);
                i = STRATA_DP4A(e, x[k].w, i);
                acc[k] = (d * s[k]) * (float) i;
            }
            const float v = strata::kernels::s26ts::tsum<P>(acc, lane);
            if (owner) red[(g * 8 + r) * T + tk][warp] = v;
        }
        if constexpr (GR > 1) cur = nx;
    }
    __syncthreads();
    for (int i = t; i < RB * T; i += NW * 32) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) v += red[i][j];
        sg.y[(size_t) (i % T) * sg.n_out + row0 + i / T] = v;
    }
}
template <int T, int NW, int RB>
inline void run(const Df2Segs& segs, const int8_t* xq, const float* xd, int rows, cudaStream_t st) {
    rv_q4_kernel<T, NW, RB><<<(unsigned) (rows / RB), NW * 32, 0, st>>>(segs, xq, xd);
}
// Rows a group by bench, cold weights, 8 tokens (us, before -> now): context 10240 -> 2048 63.7 -> 33.4 (5 tokens 27.5), gate+up 46.6 -> 34.4,
// down 31.7 -> 21.7, q/k/v 14.7 -> 11.3, o 12.6 -> 10.9, 512 rows 6.4 -> 5.8.  False: not a shape for this kernel.
template <int T>
inline bool launch_t(const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows, cudaStream_t st) {
    const int m = mask();
    auto fits = [&](int rb) { if (rows % rb) return false; for (int i = 0; i < segs.n; ++i) if (segs.s[i].row0 % rb) return false; return true; };
    if (n_in == 2048 && (m & 1)) {
        if (rows >= 8192 && fits(64)) run<T, 4, 64>(segs, xq, xd, rows, st);
        else if (rows > 640 && fits(32)) run<T, 4, 32>(segs, xq, xd, rows, st);
        else if (fits(8)) run<T, 4, 8>(segs, xq, xd, rows, st);
        else return false;
    } else if (n_in == 6144 && (m & 2) && fits(8)) run<T, 12, 8>(segs, xq, xd, rows, st);
    else if (n_in == 10240 && (m & 4) && fits(8)) run<T, 20, 8>(segs, xq, xd, rows, st);
    else return false;
    return true;
}
inline bool launch(const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows, int ncols, cudaStream_t st) {
    if (mask() == 0) return false;
    switch (ncols) {
        case 1: return launch_t<1>(segs, xq, xd, n_in, rows, st);
        case 2: return launch_t<2>(segs, xq, xd, n_in, rows, st);
        case 3: return launch_t<3>(segs, xq, xd, n_in, rows, st);
        case 4: return launch_t<4>(segs, xq, xd, n_in, rows, st);
        case 5: return launch_t<5>(segs, xq, xd, n_in, rows, st);
        case 6: return launch_t<6>(segs, xq, xd, n_in, rows, st);
        case 7: return launch_t<7>(segs, xq, xd, n_in, rows, st);
        case 8: return launch_t<8>(segs, xq, xd, n_in, rows, st);
        default: return false;
    }
}
}  // namespace rv4
#endif
