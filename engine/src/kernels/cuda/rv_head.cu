// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
#include "strata/kernels/rv_head.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "rv_head.hpp"
#endif
namespace strata::kernels {
struct RvHead { const void* w; const int32_t* vocab; int n_out; void* screen; float* bmax; float width; };
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
RvHead* rv_head_create(const void* w, int type, int n_in, int n_out, const char* name, const int32_t* vocab) {
    const char* e = std::getenv("STRATA_HEAD_SCREEN");
    if (e == nullptr || std::atoi(e) == 0 || w == nullptr || type != 14 || n_in != rvhead::NIN || n_out < 4096) return nullptr;
    hipDeviceProp_t p{}; int d = 0;
    if (hipGetDevice(&d) != hipSuccess || hipGetDeviceProperties(&p, d) != hipSuccess || std::strncmp(p.gcnArchName, "gfx11", 5) != 0) return nullptr;
    const char* we = std::getenv("STRATA_HEAD_SCREEN_WIDTH");
    auto* h = new RvHead{w, vocab, n_out, nullptr, nullptr, we ? (float) std::atof(we) : std::strcmp(name, "drafter") == 0 ? 12.0f : 18.0f};
    const size_t nb = ((size_t) n_out + rvhead::RB - 1) / rvhead::RB, by = rvhead::bytes(n_out);
    if (cudaMalloc(&h->screen, by) != cudaSuccess || cudaMalloc((void**) &h->bmax, 16 * nb * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); rv_head_destroy(h); return nullptr; }
    rvhead::pack(w, vocab, n_out, h->screen, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { (void) cudaGetLastError(); rv_head_destroy(h); return nullptr; }
    std::fprintf(stderr, "strata: two-stage head for the %s: %d rows, +%.1f MiB of VRAM (STRATA_HEAD_SCREEN=0 turns it off)\n", name, n_out, (double) by / 1048576.0);
    return h;
}
void rv_head_run(const RvHead* h, const void* xq, float* y, int T, void* stream) {
    rvhead::run(h->screen, h->w, h->vocab, xq, y, h->n_out, T, h->bmax, h->width, (cudaStream_t) stream);
}
#else
RvHead* rv_head_create(const void*, int, int, int, const char*, const int32_t*) { return nullptr; }
void rv_head_run(const RvHead*, const void*, float*, int, void*) {}
#endif
void rv_head_destroy(RvHead* h) {
    if (h == nullptr) return;
    if (h->screen) cudaFree(h->screen);
    if (h->bmax) cudaFree(h->bmax);
    delete h;
}
}  // namespace strata::kernels
