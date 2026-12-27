#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#define __shared__ __attribute__((shared))
constexpr int IDX_DIM=128, IDX_HEADS=4, kStepCount=8, kStepNBid=3;
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 1
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
#define __launch_bounds__(...)
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif STRATA_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __trap();
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if STRATA_SEL_GFX12 || STRATA_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + SEL_KOFF(g);
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ sel_f8 wm(const h16& a, const h16& b, const sel_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
constexpr int F2_ITER = 8;
// QT tiles of 16 queries a block, 4 waves; keys split once per 16 rows and used for every query tile
template <int QT>
__global__ void f2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t nq,
                          int64_t max_blocks, int64_t reach, float* __restrict__ out) {
    __shared__ __align__(16) _Float16 sq[2][IDX_HEADS][QT * 16][IDX_DIM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * QT * 16;
    for (int i = t; i < QT * 16 * IDX_HEADS * (IDX_DIM / 8); i += 128) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8), qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            const float4 a = qp[0], b = qp[1];
            x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
        }
        h8 hi, lo;
#pragma unroll
        for (int j = 0; j < 8; ++j) { hi[j] = (_Float16) x[j]; lo[j] = (_Float16) (x[j] - (float) hi[j]); }
        const int off = (c8 ^ (qr & 7)) * 8;
        *reinterpret_cast<h8*>(&sq[0][h][qr][off]) = hi;
        *reinterpret_cast<h8*>(&sq[1][h][qr][off]) = lo;
    }
    int hi_nbid = 0, nb_q[QT];
#pragma unroll
    for (int u = 0; u < QT; ++u) {
        const int64_t qi = q0 + u * 16 + l16;
        nb_q[u] = qi < nq ? steps[qi * kStepCount + kStepNBid] : 0;
        hi_nbid = max(hi_nbid, nb_q[u]);
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor(hi_nbid, o));
    __syncthreads();
    for (int it = 0; it < F2_ITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * F2_ITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const float4* kp = reinterpret_cast<const float4*>(pooled + (rv ? row : 0) * IDX_DIM);
        sel_f8 acc[QT][IDX_HEADS], cor[QT][IDX_HEADS];
#pragma unroll
        for (int u = 0; u < QT; ++u)
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[u][h] = cor[u][h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float4 nx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) nx[j] = kp[j];
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float4 kv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { kv[j] = nx[j]; nx[j] = kp[min(kk + 1, IDX_DIM / 16 - 1) * 4 + j]; }
            h16 Ah, Al;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4& f = kv[j / 4];
                float x = (j & 3) == 0 ? f.x : (j & 3) == 1 ? f.y : (j & 3) == 2 ? f.z : f.w;
                if (!rv) x = 0.0f;
                Ah[j] = (_Float16) x; Al[j] = (_Float16) (x - (float) Ah[j]);
            }
            const int o0 = ((2 * kk) ^ (l16 & 7)) * 8, o1 = ((2 * kk + 1) ^ (l16 & 7)) * 8;
#pragma unroll
            for (int u = 0; u < QT; ++u) {
                h16 Bh[IDX_HEADS];
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    Bh[h].lo = *reinterpret_cast<const h8*>(&sq[0][h][u * 16 + l16][o0]);
                    Bh[h].hi = *reinterpret_cast<const h8*>(&sq[0][h][u * 16 + l16][o1]);
                    acc[u][h] = wm(Ah, Bh[h], acc[u][h]);
                }
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) cor[u][h] = wm(Al, Bh[h], cor[u][h]);
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    h16 Bl;
                    Bl.lo = *reinterpret_cast<const h8*>(&sq[1][h][u * 16 + l16][o0]);
                    Bl.hi = *reinterpret_cast<const h8*>(&sq[1][h][u * 16 + l16][o1]);
                    cor[u][h] = wm(Ah, Bl, cor[u][h]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < QT; ++u) {
            const int64_t qi = q0 + u * 16 + l16;
            if (qi >= nq) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q[u] || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) { const float d = acc[u][h][i] + cor[u][h][i]; score += d > 0.0f ? d : 0.0f; }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
int main(int argc, char** argv) {
    const int64_t nq = 192, mb = argc > 1 ? atoi(argv[1]) : 37500, reach = mb;
    std::mt19937 r(1); std::normal_distribution<float> n(0, 1);
    std::vector<float> K(mb * 128), Q(nq * 4 * 128); std::vector<int32_t> st(nq * kStepCount);
    std::vector<float> c(128 * 32); for (auto& x : c) x = n(r);
    for (int64_t i = 0; i < mb; ++i) { double s = 0; for (int k = 0; k < 128; ++k) { K[i * 128 + k] = n(r) + c[(i / 40 % 32) * 128 + k]; s += (double) K[i * 128 + k] * K[i * 128 + k]; } for (int k = 0; k < 128; ++k) K[i * 128 + k] *= sqrt(128 / s); }
    for (int64_t i = 0; i < nq * 4; ++i) { double s = 0; for (int k = 0; k < 128; ++k) { Q[i * 128 + k] = n(r) + c[(i % 32) * 128 + k]; s += (double) Q[i * 128 + k] * Q[i * 128 + k]; } for (int k = 0; k < 128; ++k) Q[i * 128 + k] *= sqrt(128 / s); }
    for (int64_t q = 0; q < nq; ++q) st[q * kStepCount + kStepNBid] = mb - (nq - q) / 4 - 1;
    float *dK, *dQ, *o; int32_t* dS; hipMalloc(&dK, K.size() * 4); hipMalloc(&dQ, Q.size() * 4); hipMalloc(&o, nq * mb * 4); hipMalloc(&dS, st.size() * 4);
    hipMemcpy(dK, K.data(), K.size() * 4, hipMemcpyHostToDevice); hipMemcpy(dQ, Q.data(), Q.size() * 4, hipMemcpyHostToDevice); hipMemcpy(dS, st.data(), st.size() * 4, hipMemcpyHostToDevice);
    std::vector<double> ref(4 * mb);
    for (int q = 0; q < 4; ++q) for (int64_t b = 0; b < mb; ++b) { double s = 0; for (int h = 0; h < 4; ++h) { double d = 0; for (int k = 0; k < 128; ++k) d += (double) K[b * 128 + k] * Q[(q * 50 * 4 + h) * 128 + k]; s += d > 0 ? d : 0; } ref[q * mb + b] = s; }
    for (int v = 0; v < 3; ++v) {
        hipMemset(o, 0, nq * mb * 4);
        auto run = [&] {
            if (v == 0) { const int64_t per = 4 * WITER * 16; block_scores_wmma_kernel<<<dim3((reach + per - 1) / per, (nq + 15) / 16), 128>>>(dK, dQ, dS, nq, mb, reach, o); }
            const int64_t per = 4 * F2_ITER * 16;
            if (v == 1) f2_kernel<1><<<dim3((reach + per - 1) / per, (nq + 15) / 16), 128>>>(dK, dQ, dS, nq, mb, reach, o);
            if (v == 2) f2_kernel<2><<<dim3((reach + per - 1) / per, (nq + 31) / 32), 128>>>(dK, dQ, dS, nq, mb, reach, o);
        };
        run(); hipDeviceSynchronize();
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a); for (int i = 0; i < 40; ++i) run(); hipEventRecord(b); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b);
        std::vector<float> h(nq * mb); hipMemcpy(h.data(), o, h.size() * 4, hipMemcpyDeviceToHost);
        double mx = 0, sc = 0; int same = 0, tot = 0;
        for (int q = 0; q < 4; ++q) {
            const int64_t nb = st[q * 50 * kStepCount + kStepNBid]; std::vector<int> x(nb), y(nb);
            for (int64_t b = 0; b < nb; ++b) { mx = std::max(mx, fabs(h[q * 50 * mb + b] - ref[q * mb + b])); sc = std::max(sc, ref[q * mb + b]); x[b] = y[b] = b; }
            std::partial_sort(x.begin(), x.begin() + 512, x.end(), [&](int i, int j) { return ref[q * mb + i] > ref[q * mb + j]; });
            std::partial_sort(y.begin(), y.begin() + 512, y.end(), [&](int i, int j) { return h[q * 50 * mb + i] > h[q * 50 * mb + j]; });
            std::sort(x.begin(), x.begin() + 512); std::sort(y.begin(), y.begin() + 512);
            std::vector<int> z; std::set_intersection(x.begin(), x.begin() + 512, y.begin(), y.begin() + 512, std::back_inserter(z)); same += z.size(); tot += 512;
        }
        printf("%s %.3f ms, largest error %.2e of the top score, chosen blocks the same as exact %d of %d\n", v == 0 ? "today     " : v == 1 ? "two halves" : "same, 32 q", ms / 40, mx / sc, same, tot);
    }
}
