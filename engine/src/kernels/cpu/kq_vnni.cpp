// src/kernels/cpu/kq_vnni.cpp - see kq_vnni.hpp.
//
// A block's weights are decoded once for all the tokens of the expert's group.  A sub-block of 32 weights is one vpdpbusd (four products a lane:
// at most 63 * 128 * 4 = 32256, so the lane fits 16 bits) and one vpdpwssd, whose scale word is (scale, 0): the low half carries the lane, the
// high half (its sign) is multiplied by zero.  The integer lanes are the ones the AVX2 dots add up and the float steps are in their order, so the
// results are the same bits.
#include "strata/kernels/cpu/kq_vnni.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVXVNNI__)
#include <immintrin.h>

namespace strata::kernels::cpu {
namespace {

constexpr int kMaxNt = 4;        // tokens a pass: more spill the accumulators
constexpr int kMaxBlocks = 16;   // rows of up to 4096 weights
constexpr size_t kAct = 292;     // an activation block: float d, int8 qs[256], int16 bsums[16]

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline float h2f(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return _cvtsh_ss(h); }
inline __m256i ld256(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }

// what a row needs of the activations besides qs, computed once a call: d, and bsums (Q6_K) or their pair sums (Q4_K / Q5_K)
struct Act {
    alignas(32) __m256i bs[kMaxBlocks][kMaxNt];
    float d[kMaxBlocks][kMaxNt];
    const uint8_t* y[kMaxNt];
};
inline void prepare(Act& a, int type, int nb, const void* const* act, int nt) {
    for (int t = 0; t < nt; ++t) {
        a.y[t] = (const uint8_t*) act[t] + 4;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = (const uint8_t*) act[t] + (size_t) i * kAct;
            std::memcpy(&a.d[i][t], yb, 4);
            const __m256i b = ld256(yb + 260);
            a.bs[i][t] = type == 14 ? b : _mm256_add_epi16(b, _mm256_srli_epi32(b, 16));
        }
    }
}

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}

template <int NT>
inline __attribute__((always_inline)) void sub(__m256i* s, __m256i w, __m256i sc, const uint8_t* const* y, size_t off) {
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t)
        s[t] = _mm256_dpwssd_avx_epi32(s[t], _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, ld256(y[t] + off)), sc);
}

template <int TYPE, int NT>
inline __attribute__((always_inline)) void row_dot(const uint8_t* xr, int nb, const Act& a, float* res) {
    constexpr size_t kBlock = TYPE == 12 ? 144 : TYPE == 13 ? 176 : 210;
    const __m256i low = _mm256_set1_epi8(0x0f);
    __m256 acc[NT], accm[NT];
    float accs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = accm[t] = _mm256_setzero_ps(); accs[t] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t) i * kBlock;
        const size_t yo = (size_t) i * kAct;
        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();
        if constexpr (TYPE == 14) {
            const __m256i hm = _mm256_set1_epi8(0x30);
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (xb + 192)));
            const __m256i sl = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(sc16));
            const __m256i sh = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(sc16, 1));
            const __m256i i0 = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), i1 = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
            const __m256i i2 = _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), i3 = _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7);
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                const __m256i A = ld256(xb + 64 * h), B = ld256(xb + 64 * h + 32), H = ld256(xb + 128 + 32 * h);
                const __m256i sv = h == 0 ? sl : sh;
                const size_t o = yo + 128 * (size_t) h;
                sub<NT>(s, _mm256_or_si256(_mm256_and_si256(A, low), _mm256_and_si256(_mm256_slli_epi16(H, 4), hm)), _mm256_permutevar8x32_epi32(sv, i0), a.y, o);
                sub<NT>(s, _mm256_or_si256(_mm256_and_si256(B, low), _mm256_and_si256(_mm256_slli_epi16(H, 2), hm)), _mm256_permutevar8x32_epi32(sv, i1), a.y, o + 32);
                sub<NT>(s, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(A, 4), low), _mm256_and_si256(H, hm)), _mm256_permutevar8x32_epi32(sv, i2), a.y, o + 64);
                sub<NT>(s, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(B, 4), low), _mm256_and_si256(_mm256_srli_epi16(H, 2), hm)), _mm256_permutevar8x32_epi32(sv, i3), a.y, o + 96);
            }
            const float dw = h2f(xb + 208);
            for (int t = 0; t < NT; ++t) {
                const __m256i l = _mm256_sub_epi32(s[t], _mm256_slli_epi32(_mm256_madd_epi16(a.bs[i][t], sc16), 5));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * a.d[i][t]), _mm256_cvtepi32_ps(l), acc[t]);
            }
        } else {
            const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
            const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
            const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
            const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
            alignas(32) uint32_t sc[8];
            _mm256_store_si256((__m256i*) sc, _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) sc_lo | ((uint64_t) sc_hi << 32)))));
            const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) m_lo | ((uint64_t) m_hi << 32))));
            const uint8_t* q = xb + (TYPE == 13 ? 48 : 16);
            const __m256i b4 = _mm256_set1_epi8(0x10);
            const __m256i H = TYPE == 13 ? ld256(xb + 16) : _mm256_setzero_si256();
#pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                const __m256i v = ld256(q + 32 * g);
                __m256i lo = _mm256_and_si256(v, low), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
                if constexpr (TYPE == 13) {   // bit j of H is the fifth bit of sub-block j
                    const __m256i h0 = g == 0 ? _mm256_slli_epi16(H, 4) : g == 1 ? _mm256_slli_epi16(H, 2) : g == 2 ? H : _mm256_srli_epi16(H, 2);
                    const __m256i h1 = g == 0 ? _mm256_slli_epi16(H, 3) : g == 1 ? _mm256_slli_epi16(H, 1) : g == 2 ? _mm256_srli_epi16(H, 1) : _mm256_srli_epi16(H, 3);
                    lo = _mm256_or_si256(lo, _mm256_and_si256(h0, b4));
                    hi = _mm256_or_si256(hi, _mm256_and_si256(h1, b4));
                }
                sub<NT>(s, lo, _mm256_set1_epi32((int) sc[2 * g]), a.y, yo + 64 * (size_t) g);
                sub<NT>(s, hi, _mm256_set1_epi32((int) sc[2 * g + 1]), a.y, yo + 64 * (size_t) g + 32);
            }
            const float dw = h2f(xb), dmin = h2f(xb + 2);
            for (int t = 0; t < NT; ++t) {
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * a.d[i][t]), _mm256_cvtepi32_ps(s[t]), acc[t]);
                const __m256i p = _mm256_madd_epi16(a.bs[i][t], mm);
                if constexpr (TYPE == 12) {
                    accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * a.d[i][t]), _mm256_cvtepi32_ps(_mm256_add_epi32(p, _mm256_srli_epi64(p, 32))), accm[t]);
                } else {
                    const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
                    const int m = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
                    accs[t] = std::fma(dmin * a.d[i][t], (float) m, accs[t]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = TYPE == 12 ? tree8(acc[t]) - tree4_even(accm[t]) : TYPE == 13 ? tree8(acc[t]) - accs[t] : tree8(acc[t]);
}

inline void ahead(const uint8_t* p, size_t bytes) {
    for (size_t k = 0; k < bytes; k += 64) _mm_prefetch((const char*) p + k, _MM_HINT_T0);
}
int pf_rows() {
    static const int v = [] { const char* e = std::getenv("STRATA_KQ_VNNI_PF"); return e ? std::atoi(e) : 0; }();
    return v;
}

template <int TYPE, int NT>
void gu_t(const uint8_t* blob, size_t rb, size_t up_off, int nb, const Act& a, float* const* ff, int r0, int r1) {
    const int pf = pf_rows();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * rb;
        const uint8_t* ur = gr + up_off;
        if (pf > 0) { ahead(gr + (size_t) pf * rb, rb); ahead(ur + (size_t) pf * rb, rb); }
        float g[NT], u[NT];
        row_dot<TYPE, NT>(gr, nb, a, g);
        row_dot<TYPE, NT>(ur, nb, a, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}
template <int TYPE, int NT>
void rows_t(const uint8_t* w, size_t rb, int nb, const Act& a, float* const* out, int r0, int r1) {
    const int pf = pf_rows();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * rb;
        if (pf > 0) ahead(wr + (size_t) pf * rb, rb);
        float s[NT];
        row_dot<TYPE, NT>(wr, nb, a, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}
#define KQV_NT(CALL) switch (m) { case 1: CALL(1); break; case 2: CALL(2); break; case 3: CALL(3); break; default: CALL(4); break; }
}  // namespace

bool kqv_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_KQ_VNNI");
        if (e != nullptr && e[0] == '0') return false;
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
               __builtin_cpu_supports("avxvnni");
    }();
    return on;
}

void kqv_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int r0, int r1) {
    const int nb = n / 256;
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {
        const int m = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        Act a;
        prepare(a, type, nb, act + t0, m);
#define C(N) (type == 12 ? gu_t<12, N> : type == 13 ? gu_t<13, N> : gu_t<14, N>)(blob, gu_row, up_off, nb, a, ff + t0, r0, r1)
        KQV_NT(C)
#undef C
    }
}
void kqv_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1) {
    const int nb = n / 256;
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {
        const int m = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        Act a;
        prepare(a, type, nb, act + t0, m);
#define C(N) (type == 12 ? rows_t<12, N> : type == 13 ? rows_t<13, N> : rows_t<14, N>)(w, row_bytes, nb, a, out + t0, r0, r1)
        KQV_NT(C)
#undef C
    }
}
}  // namespace strata::kernels::cpu
#else
namespace strata::kernels::cpu {
bool kqv_on() { return false; }
void kqv_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) { std::abort(); }
void kqv_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) { std::abort(); }
}  // namespace strata::kernels::cpu
#endif
