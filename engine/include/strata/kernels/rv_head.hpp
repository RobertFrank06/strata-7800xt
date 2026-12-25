// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// rv_head.hpp - the two-stage output head for RDNA3 (src/kernels/cuda/rv_head.cu).  STRATA_HEAD_SCREEN=1 turns it on (gfx11 HIP builds only).
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
struct RvHead;
/// A 2-bit copy of a Q6_K matrix of 2048 columns, beside the matrix.  nullptr: off, not this card or shape, or no memory.
/// vocab (device, kept by the caller): output row r is the matrix's row vocab[r]; nullptr: row r.
RvHead* rv_head_create(const void* weights, int gguf_type, int n_in, int n_out, const char* name, const int32_t* vocab = nullptr);
void rv_head_destroy(RvHead* h);
/// y[t * n_out + row]: exact (native_mmvq's bits) for the rows near token t's best, an estimate for the others.  1 <= T <= 16.
void rv_head_run(const RvHead* h, const void* xq_q8_1, float* y, int T, void* stream);
}  // namespace strata::kernels
