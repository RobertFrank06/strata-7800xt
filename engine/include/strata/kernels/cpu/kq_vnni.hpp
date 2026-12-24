// src/kernels/cpu/kq_vnni.hpp - Q4_K / Q5_K / Q6_K expert rows on AVX-VNNI (256-bit; Alder Lake and later, no AVX-512).
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {
/// The CPU has AVX2, FMA, F16C and AVX-VNNI, and STRATA_KQ_VNNI is not 0.
bool kqv_on();
inline bool kqv_supported(int type) { return type == 12 || type == 13 || type == 14; }
/// Rows [r0, r1) of gate/up with SwiGLU, and of a plain matrix: the same bits as the per-token AVX2 dots, any nt.
void kqv_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int r0, int r1);
void kqv_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1);
}  // namespace strata::kernels::cpu
