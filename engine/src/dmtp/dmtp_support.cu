// The few shared kernels and switches dmtp_poly.cu takes from PolyStrata's kernels.cu / fattn.cu, reduced to what an AMD build uses.
#include "draft_head_q4.hpp"
#include "fattn.hpp"
#include "poly_pdl.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {

bool& poly_pdl_scope() {
    static thread_local bool on = false;
    return on;
}

// The drafter's ring attention for AMD (ours).  PolyStrata's portable kernel walks the 2,048-token window one key at a time; here the window is cut into chunks of 64
// keys that run side by side.  A block takes one chunk and one K/V head: it scores the 64 queries that share that head (8 heads x 8 rows) with FP16 dot products,
// does the softmax over its own keys and sums their values; a second kernel joins the chunks.  Same formula, up to rounding.
namespace {
constexpr int kD = 256, kKeys = 64, kQ = 64, kMaxChunks = 64;
typedef _Float16 fh2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float wave_sum32(float v) {
    for (int k = 16; k; k >>= 1) v += __shfl_xor(v, k, 32);
    return v;
}
__device__ __forceinline__ float wave_max32(float v) {
    for (int k = 16; k; k >>= 1) v = fmaxf(v, __shfl_xor(v, k, 32));
    return v;
}

__global__ void __launch_bounds__(256) ring_part_kernel(const float* __restrict__ q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
                                                        const int32_t* __restrict__ pos_dev, long long pos0, long long window, long long min_pos, int cap, int n, int nh,
                                                        int nkv, float scale, int chunks, float* __restrict__ stat, float* __restrict__ part) {
    __shared__ fh2 qs[kQ * (kD / 2)];
    __shared__ float sc[kQ * kKeys];
    const int t = threadIdx.x, c = blockIdx.x, kvh = blockIdx.y, group = nh / nkv;
    const long long p0 = pos_dev ? (long long) *pos_dev : pos0;
    const long long lo = window > 0 ? max(min_pos, p0 - window + 1) : min_pos, hi = p0 + n;
    const long long first = lo + (long long) c * kKeys;
    const int nk = (int) min((long long) kKeys, hi - first);   // this chunk's keys
    if (nk <= 0) {
        if (t < kQ) { float* st = stat + ((size_t) (kvh * kQ + t) * chunks + c) * 2; st[0] = -1e30f; st[1] = 0.0f; }
        return;
    }
    const int slot0 = (int) (first % cap);
    for (int i = t; i < kQ * (kD / 2); i += 256) {
        const int qi = i / (kD / 2), d = (i % (kD / 2)) * 2, tok = qi / group, h = kvh * group + qi % group;
        const float* src = q + ((size_t) tok * nh + h) * kD + d;
        const bool on = tok < n;
        fh2 v;
        v.x = on ? (_Float16) src[0] : (_Float16) 0;
        v.y = on ? (_Float16) src[1] : (_Float16) 0;
        qs[i] = v;
    }
    __syncthreads();
    {   // scores: a thread takes one key and 16 queries
        const int key = t & 63, qb = (t >> 6) * 16;
        float acc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        int slot = slot0 + (key < nk ? key : 0);
        if (slot >= cap) slot -= cap;
        const fh2* kr = reinterpret_cast<const fh2*>(K + ((size_t) slot * nkv + kvh) * kD);
        for (int d = 0; d < kD / 2; ++d) {
            const fh2 kv = kr[d];
#pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = __builtin_amdgcn_fdot2(qs[(qb + i) * (kD / 2) + d], kv, acc[i], false);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) sc[(qb + i) * kKeys + key] = key < nk ? acc[i] * scale : -1e30f;
    }
    __syncthreads();
    {   // softmax over the chunk: a wave takes 8 queries
        const int lane = t & 31;
        for (int i = 0; i < kQ / 8; ++i) {
            const int qi = (t >> 5) * (kQ / 8) + i;
            const float a = sc[qi * kKeys + lane], b = sc[qi * kKeys + lane + 32];
            const float m = wave_max32(fmaxf(a, b)), pa = expf(a - m), pb = expf(b - m), l = wave_sum32(pa + pb);
            sc[qi * kKeys + lane] = pa;
            sc[qi * kKeys + lane + 32] = pb;
            if (lane == 0) { float* st = stat + ((size_t) (kvh * kQ + qi) * chunks + c) * 2; st[0] = m; st[1] = l; }
        }
    }
    __syncthreads();
    float acc[kQ];   // values: a thread takes one of the 256 dimensions
#pragma unroll
    for (int i = 0; i < kQ; ++i) acc[i] = 0.0f;
    for (int key = 0; key < nk; ++key) {
        int slot = slot0 + key;
        if (slot >= cap) slot -= cap;
        const float v = (float) reinterpret_cast<const _Float16*>(V)[((size_t) slot * nkv + kvh) * kD + t];
#pragma unroll
        for (int i = 0; i < kQ; ++i) acc[i] = fmaf(sc[i * kKeys + key], v, acc[i]);
    }
#pragma unroll
    for (int i = 0; i < kQ; ++i) part[((size_t) (kvh * kQ + i) * chunks + c) * kD + t] = acc[i];
}

__global__ void __launch_bounds__(256) ring_join_kernel(const float* __restrict__ stat, const float* __restrict__ part, int chunks, int nh, int nkv,
                                                        const float* __restrict__ gate_q, float* __restrict__ out) {
    const int h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x, group = nh / nkv;
    const size_t row = (size_t) ((h / group) * kQ + tok * group + h % group) * chunks;
    float m = -1e30f;
    for (int c = 0; c < chunks; ++c) m = fmaxf(m, stat[(row + c) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float lc = stat[(row + c) * 2 + 1];
        if (lc <= 0.0f) continue;
        const float w = expf(stat[(row + c) * 2] - m);
        l += w * lc;
        acc = fmaf(w, part[(row + c) * kD + d], acc);
    }
    float o = l > 0.0f ? acc / l : 0.0f;
    const size_t i = ((size_t) tok * nh + h);
    if (gate_q) o /= 1.0f + expf(-gate_q[(i * 2 + 1) * kD + d]);
    out[i * kD + d] = o;
}
}  // namespace

void fdec_xor_warmup(int) {}
size_t fdec_xor_ring_scratch_floats(int n_head, int n, int) { return (size_t) n_head * (size_t) n * kMaxChunks * (kD + 2); }
bool fdec_xor_ring_f16(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const FdecRingParams& p, int n, int dim, int n_head, int n_kv, float scale,
                       float* scratch, size_t scratch_floats, float* out, const float* gate_q, void* stream) {
    static const bool off = [] { const char* e = std::getenv("STRATA_DMTP_ATTN"); return e && e[0] == '0'; }();   // =0: PolyStrata's portable kernel
    if (off || dim != kD || n_kv < 1 || n_head % n_kv != 0 || (n_head / n_kv) * n != kQ || p.window <= 0 || p.causal) return false;
    const int chunks = (int) ((p.window - 1 + n + kKeys - 1) / kKeys);
    const size_t rows = (size_t) n_head * n * chunks;
    if (chunks > kMaxChunks || rows * (kD + 2) > scratch_floats || p.cap < kKeys) return false;
    float *stat = scratch, *part = scratch + rows * 2;
    ring_part_kernel<<<dim3((unsigned) chunks, (unsigned) n_kv), 256, 0, (cudaStream_t) stream>>>(q, k_ring, v_ring, p.pos_dev, (long long) p.pos0, (long long) p.window,
                                                                                                (long long) p.min_pos, (int) p.cap, n, n_head, n_kv, scale, chunks, stat, part);
    ring_join_kernel<<<dim3((unsigned) n_head, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(stat, part, chunks, n_head, n_kv, gate_q, out);
    return true;
}
bool fdec_xor_ring_q8(const float*, Kvq8, Kvq8, const FdecRingParams&, int, int, int, int, float, float*, size_t, float*,
                      const float*, void*) {
    return false;
}

// Unquantized heads are not used here (the target's head is Q8_0 / Q6_K, read by native_mmvq).
void gemv_f32(const float*, const float*, float*, int, int, int, int, void*) {
    throw std::runtime_error("dmtp: an F32 output head is not supported");
}
void gemv_bf16(const uint16_t*, const float*, float*, int, int, int, int, void*) {
    throw std::runtime_error("dmtp: a BF16 output head is not supported");
}

__global__ void dmtp_axpy_kernel(const float* __restrict__ x, float a, float* acc, int n, bool add) {
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x))
        acc[i] = add ? acc[i] + a * x[i] : a * x[i];
}
void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    dmtp_axpy_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, a, acc, n, add);
}

// PolyStrata's opt-in 4-bit draft head (LoadOptions::head_q4, never set here).
size_t q4_draft_head_bytes(int, int64_t) { throw std::runtime_error("dmtp: the 4-bit draft head is not in this build"); }
size_t q4_draft_head_act_bytes(int, int) { throw std::runtime_error("dmtp: the 4-bit draft head is not in this build"); }
void q4_draft_head_pack(const void*, uint32_t, int, int64_t, const int32_t*, int64_t, void*, void*) { throw std::runtime_error("dmtp: the 4-bit draft head is not in this build"); }
void q4_draft_head_gemv(const void*, const float*, void*, float*, int, int64_t, int, float, void*) { throw std::runtime_error("dmtp: the 4-bit draft head is not in this build"); }
void q4_draft_head_gemv_topk(const void*, const float*, void*, float*, int32_t*, int, int64_t, int, int, float, void*) { throw std::runtime_error("dmtp: the 4-bit draft head is not in this build"); }

}  // namespace strata::poly
