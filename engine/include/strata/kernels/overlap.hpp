// Copyright (c) 2026 the Strata contributors
// SPDX-License-Identifier: MIT
//
// overlap.hpp - jobs of one stream side by side (HIP on gfx11 with 7800xt/pm4 loaded; without that library a mark is an empty job and the order stays strict).
// STRATA_OVERLAP, bits: 1 the recurrence's gate rows beside its input projection, 2 the output gate's projection beside the recurrence,
// 4 the input projection's weights read into the card's 64 MB cache beside the hyper-connection read before it,
// 8 an attention layer's projections beside each other, 16 the CPU's expert rows beside the card's experts, which then write into the same buffer.
#pragma once
#include <cstddef>
namespace strata::kernels {
int overlap_bits();
/// The next job on `stream` may start before the last one is done.  Only between jobs that do not read or write each other's results.
void overlap_mark(void* stream);
/// Reads [p, p + n) and drops it.
void cache_touch(const void* p, size_t n, void* stream);
/// The next fused_gr_read_multi reads these bytes ahead beside its two jobs (consumed by it, or by cache_hint(nullptr, 0)).
void cache_hint(const void* p, size_t n);
bool cache_hint_take(const void** p, size_t* n);
}  // namespace strata::kernels
