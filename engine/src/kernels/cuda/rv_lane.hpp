#pragma once
// Values handed from lane to lane inside one wave on gfx11 without local memory: __shfl_xor_sync compiles to ds_bpermute, these to one DPP / permlane move.
// Every lane of the wave must be active, as for __shfl_xor_sync with a full mask.
#if defined(__HIPCC__)
namespace rvlane {
template <int O>
__device__ __forceinline__ int xor_lane(int v) {
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16, "a power of two below 32");
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);   // row_xmask
}
template <int O>
__device__ __forceinline__ float xor_lane(float v) { return __int_as_float(xor_lane<O>(__float_as_int(v))); }
// The largest value of the wave and its id; the smaller id on a tie.
template <int O = 16>
__device__ __forceinline__ void arg_max(float& best, int& id) {
    const float other = xor_lane<O>(best); const int other_id = xor_lane<O>(id);
    const bool take = (other > best) | ((other == best) & (other_id < id));
    best = take ? other : best; id = take ? other_id : id;
    if constexpr (O > 1) arg_max<O / 2>(best, id);
}
template <int O = 16>
__device__ __forceinline__ float sum(float v) { v += xor_lane<O>(v); if constexpr (O > 1) return sum<O / 2>(v); else return v; }
}  // namespace rvlane
#endif
