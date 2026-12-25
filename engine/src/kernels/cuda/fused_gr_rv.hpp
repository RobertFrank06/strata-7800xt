// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// fused_gr_rv.hpp - the Q8_0 hyper-connection read for RDNA3 (gfx11), included by fused_gr.cu inside its namespace.
// The other Q8_0 kernels fetch every multiply's input from shared memory.  Here a lane keeps its 8 columns of every token in registers and the
// weights stream past.  The same FP32 arithmetic in another summation order (differences near 1e-7).  STRATA_GR_RV=0 turns it off.
#pragma once
struct GrMultiW { FusedGrArgs a[16]; };   // a window of 9..16 tokens (STRATA_WIDE_RV)
template <int T> using RvArgs = std::conditional_t<(T <= kFusedGrMaxT), GrMulti, GrMultiW>;
typedef uint2 __attribute__((aligned(2))) RvU2;
struct RvW { uint2 q; float d; };
__device__ __forceinline__ RvW rv_ld(const uint8_t* blk, int o) { RvW w; const RvU2 v = *(const RvU2*) (blk + 2 + 8 * o); w.q.x = v.x; w.q.y = v.y; w.d = q8_half(*(const uint16_t*) blk); return w; }
__device__ __forceinline__ void rv_cvt(const RvW& w, float* f) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { f[j] = (float) (int8_t) ((w.q.x >> (8 * j)) & 255u); f[j + 4] = (float) (int8_t) ((w.q.y >> (8 * j)) & 255u); }
}
__device__ __forceinline__ float rv_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float rv_sig(float x) { return rv_rcp(1.0f + __builtin_amdgcn_exp2f(x * -1.44269504088896f)); }

// down: a wave covers 256 of a block's 1024 columns; RB rows a block, AH of them loaded ahead
template <int T, int RB, int AH>
__global__ void __launch_bounds__(128) gr_down_rv_kernel(RvArgs<T> m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T), WV = Q8_KC / 256;
    static_assert(WV == 4 && LR % RB == 0 && RB % AH == 0);
    __shared__ float red[RB][WV][T];
    __shared__ float rs[WV][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == LR / RB;
    const int nrows = inj ? (m.a[0].q8_inject != nullptr ? HC : 0) : RB, row0 = inj ? 0 : rg * RB;
    const int col = kc * Q8_KC + warp * 256 + lane * 8;
    const int tk = tsum_token<P>(lane); const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    const uint8_t* wb = (inj ? m.a[0].q8_inject : m.a[0].q8_down) + (size_t) (col / 32) * Q8B;
    constexpr size_t RS = (size_t) (D / 32) * Q8B;
    if (nrows == 0) return;
    float x[T][8], ssp[P];
    {
        float4 r0[T], r1[T], b0[T], b1[T]; float gw[T];
        const float4 g0 = *(const float4*) (m.a[0].w_norm + col), g1 = *(const float4*) (m.a[0].w_norm + col + 4);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            r0[k] = *(const float4*) (a.R + col); r1[k] = *(const float4*) (a.R + col + 4); gw[k] = 0.0f;
            if (a.apply) { b0[k] = *(const float4*) (a.bo_prev + col - c * N); b1[k] = *(const float4*) (a.bo_prev + col - c * N + 4); gw[k] = a.inj_prev[c]; }
        }
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = r0[k], s = r1[k];
            if (m.a[k].apply) {
                const float w = 2.0f * sigmoidf_(gw[k] / (float) HC); const float4 b = b0[k], e = b1[k];
                r.x = fmaf(b.x, w, r.x); r.y = fmaf(b.y, w, r.y); r.z = fmaf(b.z, w, r.z); r.w = fmaf(b.w, w, r.w);
                s.x = fmaf(e.x, w, s.x); s.y = fmaf(e.y, w, s.y); s.z = fmaf(e.z, w, s.z); s.w = fmaf(e.w, w, s.w);
            }
            ssp[k] = gr_ssp4_released(r) + gr_ssp4_released(s);
            x[k][0] = r.x * g0.x; x[k][1] = r.y * g0.y; x[k][2] = r.z * g0.z; x[k][3] = r.w * g0.w;
            x[k][4] = s.x * g1.x; x[k][5] = s.y * g1.y; x[k][6] = s.z * g1.z; x[k][7] = s.w * g1.w;
        }
    }
    RvW w[AH];
#pragma unroll
    for (int j = 0; j < AH; ++j) w[j] = rv_ld(wb + (size_t) min(row0 + j, row0 + nrows - 1) * RS, lane & 3);
#pragma nounroll
    for (int r = 0; r < nrows; r += AH) {
        RvW nx[AH];
#pragma unroll
        for (int j = 0; j < AH; ++j) nx[j] = rv_ld(wb + (size_t) (row0 + min(r + AH + j, nrows - 1)) * RS, lane & 3);
#pragma unroll
        for (int j = 0; j < AH; ++j) {
            float f[8], acc[P]; rv_cvt(w[j], f);
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float a = f[0] * x[k][0];
#pragma unroll
                for (int i = 1; i < 8; ++i) a = fmaf(f[i], x[k][i], a);
                acc[k] = a * w[j].d;
            }
            const float v = tsum<P>(acc, lane);
            if (owner) red[r + j][warp][tk] = v;
        }
#pragma unroll
        for (int j = 0; j < AH; ++j) w[j] = nx[j];
    }
    if (rg == 0) { const float v = tsum<P>(ssp, lane); if (owner) rs[warp][tk] = v; }
    __syncthreads();
    for (int i = t; i < nrows * T; i += 128) {
        const int k = i % T, r = i / T;
        part[((size_t) k * Q8_NKC + kc) * PR + (inj ? LR : row0) + r] = (red[r][0][k] + red[r][1][k]) + (red[r][2][k] + red[r][3][k]);
    }
    if (rg == 0 && t < T) ssg[t * Q8_NKC + kc] = (rs[0][t] + rs[1][t]) + (rs[2][t] + rs[3][t]);
}


// up: 32 columns of all streams a block, everything it reads is asked for before the first barrier
template <int T>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_rf_kernel(RvArgs<T> m, const float* __restrict__ part, const float* __restrict__ ssg) {
    static_assert(LR == 256 && T <= Q32_WARPS);
    constexpr int MH = T * LR / 4 > Q32_THREADS ? 2 : 1;   // groups of four values of `lo` a thread makes
    constexpr int P = pow2_ceil(T), RPW = HC * Q32_COLS / Q32_WARPS;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC], gwS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = blockIdx.x * Q32_COLS;
    const int tk = tsum_token<P>(lane); const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    const bool ap = m.a[0].apply;   // one site: every token's
    RvW w[RPW]; float rv[RPW], wn[RPW], bo[RPW], sg[Q8_CPS]; float4 pp[MH][HC][Q8_CPS]; float ip = 0.0f, eps = 0.0f;
    float* rout = nullptr;
    if (owner) rout = m.a[tk].R_out;
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = warp + j * Q32_WARPS, c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
        w[j] = rv_ld(m.a[0].q8_up + ((size_t) i * (LR / 32) + (lane >> 2)) * Q8B, lane & 3);
    }
    if (owner) {
        const float* R = m.a[tk].R; const float* B = m.a[tk].bo_prev;
#pragma unroll
        for (int j = 0; j < RPW; ++j) { const int r = warp + j * Q32_WARPS, c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd; rv[j] = R[i]; wn[j] = m.a[0].w_norm[i]; if (ap) bo[j] = B[d0 + dd]; }
    }
    // four values of one token's 256 a thread; the inject values are the first block's
    static_assert(T * LR / 4 <= MH * Q32_THREADS && PR % 4 == 0);
    const int qk0 = t / (LR / 4), qr = (t % (LR / 4)) * 4; const bool injb = blockIdx.x == 0 && t >= Q32_THREADS - T && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr);
#pragma unroll
    for (int h = 0; h < MH; ++h) if (const int qk = qk0 + h * (Q32_THREADS / (LR / 4)); qk < T)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) pp[h][c][j] = *(const float4*) (part + ((size_t) qk * Q8_NKC + c * Q8_CPS + j) * PR + qr);
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) sg[j] = ssg[k * Q8_NKC + c * Q8_CPS + j];
        if (ap) ip = m.a[k].inj_prev[c];
        eps = m.a[k].eps;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += sg[j];
        const float r = rsqrtf(ss / (float) N + eps);
        rsS[k][c] = r; gwS[k][c] = 2.0f * rv_sig(ip * (1.0f / HC));
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < MH; ++h) if (const int qk = qk0 + h * (Q32_THREADS / (LR / 4)); qk < T) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float4 p = pp[h][c][0]; const float rr = rsS[qk][c];
#pragma unroll
            for (int j = 1; j < Q8_CPS; ++j) { p.x += pp[h][c][j].x; p.y += pp[h][c][j].y; p.z += pp[h][c][j].z; p.w += pp[h][c][j].w; }
            s.x = fmaf(rr, p.x, s.x); s.y = fmaf(rr, p.y, s.y); s.z = fmaf(rr, p.z, s.z); s.w = fmaf(rr, p.w, s.w);
        }
        s.x *= 1.0f / HC; s.y *= 1.0f / HC; s.z *= 1.0f / HC; s.w *= 1.0f / HC;
        s.x *= rv_sig(s.x); s.y *= rv_sig(s.y); s.z *= rv_sig(s.z); s.w *= rv_sig(s.w);
        *(float4*) &lo[qk][qr] = s;
        
    }
    if (injb) {
        const int k = t - (Q32_THREADS - T); float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f); const float rr = rsS[k][c];
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) { const float4 q = *(const float4*) (part + ((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR); p.x += q.x; p.y += q.y; p.z += q.z; p.w += q.w; }
            s.x = fmaf(rr, p.x, s.x); s.y = fmaf(rr, p.y, s.y); s.z = fmaf(rr, p.z, s.z); s.w = fmaf(rr, p.w, s.w);
        }
        *(float4*) m.a[k].inject_out = s;
    }
    __syncthreads();
    float x[T][8];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4 a = *(const float4*) &lo[k][lane * 8], b = *(const float4*) &lo[k][lane * 8 + 4];
        x[k][0] = a.x; x[k][1] = a.y; x[k][2] = a.z; x[k][3] = a.w; x[k][4] = b.x; x[k][5] = b.y; x[k][6] = b.z; x[k][7] = b.w;
    }
    constexpr int CPW = HC;
    float rsA[CPW], gwA[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) { rsA[c] = rsS[min(tk, T - 1)][c]; gwA[c] = gwS[min(tk, T - 1)][c]; }
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = warp + j * Q32_WARPS, c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd, cj = j * Q32_WARPS / Q32_COLS;
        float acc[P], f[8]; rv_cvt(w[j], f);
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) { float a = f[0] * x[k][0];
#pragma unroll
            for (int q = 1; q < 8; ++q) a = fmaf(f[q], x[k][q], a);
            acc[k] = a * w[j].d; }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            float v = rv[j];
            if (ap) { v = fmaf(bo[j], gwA[cj], v); rout[i] = v; }
            g[tk][c][dd] = v * wn[j] * rsA[cj] * rv_sig(mine);
        }
    }
    __syncthreads();
    if (warp < T) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[warp][c][lane];
        const float xi = sum * (1.0f / HC);
        m.a[warp].mixed[d0 + lane] = xi;
        if (m.a[0].q8_mixed != nullptr) {
            float amax = fabsf(xi), s = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
            y->qs[lane] = q8_1_quant(xi, d, amax);
            if (lane == 0) y->ds = q8_1_ds(d, s);
        }
    }
}

